import sqlite3
import time
from typing import Dict, List, Any
from core.storage import get_db_connection


class InstitutionalStockMemory:
    """
    Persists canonical institutional deals and footprint events in SQLite
    with checksum deduplication and stock-level historical lookup.
    """

    @staticmethod
    def ensure_tables():
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS institutional_deals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                client_name TEXT,
                exchange TEXT NOT NULL,
                deal_type TEXT,
                side TEXT,
                quantity REAL,
                price REAL,
                deal_value REAL,
                deal_date TEXT,
                deal_date_iso TEXT,
                is_paired INTEGER DEFAULT 0,
                pairing_status TEXT DEFAULT 'UNPAIRED',
                checksum TEXT UNIQUE,
                retrieved_at REAL
            )
        """)
        try:
            cur.execute("ALTER TABLE institutional_deals ADD COLUMN pairing_status TEXT DEFAULT 'UNPAIRED'")
        except sqlite3.OperationalError:
            pass
        try:
            cur.execute("ALTER TABLE institutional_deals ADD COLUMN deal_date_iso TEXT")
        except sqlite3.OperationalError:
            pass
        cur.execute("CREATE INDEX IF NOT EXISTS idx_inst_deals_sym_date ON institutional_deals(symbol, deal_date_iso DESC, id DESC)")
        cur.execute("SELECT id, deal_date FROM institutional_deals WHERE deal_date_iso IS NULL AND deal_date IS NOT NULL AND deal_date != ''")
        unmigrated = cur.fetchall()
        if unmigrated:
            import pandas as pd
            for row in unmigrated:
                try:
                    iso_val = pd.to_datetime(row["deal_date"]).strftime("%Y-%m-%d")
                except Exception:
                    iso_val = ""
                cur.execute("UPDATE institutional_deals SET deal_date_iso = ? WHERE id = ?", (iso_val, row["id"]))
        cur.execute("""
            CREATE TABLE IF NOT EXISTS institutional_source_health (
                source TEXT PRIMARY KEY,
                status TEXT,
                last_success_ts REAL,
                last_error TEXT,
                record_count INTEGER DEFAULT 0,
                updated_at REAL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS institutional_footprints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                deal_date TEXT,
                classification TEXT,
                footprint_score REAL,
                bias TEXT,
                confidence TEXT,
                net_disclosed_value REAL,
                created_at REAL
            )
        """)
        conn.commit()
        conn.close()

    @classmethod
    def save_canonical_deals(cls, deals: List[Dict[str, Any]]) -> int:
        cls.ensure_tables()
        conn = get_db_connection()
        cur = conn.cursor()
        inserted = 0
        now = time.time()
        for d in deals:
            raw_dt = str(d.get("deal_date") or "")
            iso_dt = ""
            if raw_dt:
                try:
                    import pandas as pd
                    iso_dt = pd.to_datetime(raw_dt).strftime("%Y-%m-%d")
                except Exception:
                    iso_dt = ""
            try:
                cur.execute(
                    """
                    INSERT OR IGNORE INTO institutional_deals
                    (symbol, client_name, exchange, deal_type, side, quantity, price, deal_value, deal_date, deal_date_iso, is_paired, pairing_status, checksum, retrieved_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        d.get("symbol"),
                        d.get("client_name"),
                        d.get("exchange"),
                        d.get("deal_type"),
                        d.get("side"),
                        d.get("quantity", 0.0),
                        d.get("price", 0.0),
                        d.get("deal_value", 0.0),
                        raw_dt,
                        iso_dt,
                        1 if d.get("is_paired") else 0,
                        d.get("pairing_status", "UNPAIRED"),
                        d.get("checksum"),
                        now,
                    ),
                )
                if cur.rowcount > 0:
                    inserted += 1
            except sqlite3.Error:
                continue
        conn.commit()
        conn.close()
        return inserted

    @classmethod
    def get_stock_history(cls, symbol: str, limit: int = 20) -> List[Dict[str, Any]]:
        cls.ensure_tables()
        clean_sym = symbol.replace(".NS", "").replace(".BO", "").strip().upper()
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute(
            "SELECT * FROM institutional_deals WHERE symbol = ? ORDER BY deal_date_iso DESC, id DESC LIMIT ?",
            (clean_sym, limit),
        )
        rows = [dict(r) for r in cur.fetchall()]
        conn.close()
        return rows

    @classmethod
    def save_footprint_event(cls, symbol: str, deal_date: str, footprint: Dict[str, Any], net_val: float) -> None:
        cls.ensure_tables()
        clean_sym = symbol.replace(".NS", "").replace(".BO", "").strip().upper()
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute(
            "SELECT id FROM institutional_footprints WHERE symbol = ? AND deal_date = ? AND classification = ?",
            (clean_sym, deal_date, footprint.get("classification")),
        )
        if not cur.fetchone():
            cur.execute(
                """
                INSERT INTO institutional_footprints
                (symbol, deal_date, classification, footprint_score, bias, confidence, net_disclosed_value, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_sym,
                    deal_date,
                    footprint.get("classification"),
                    footprint.get("footprint_score", 0),
                    footprint.get("bias", "UNKNOWN"),
                    footprint.get("confidence", "NONE"),
                    net_val,
                    time.time(),
                ),
            )
            conn.commit()
        conn.close()

    @classmethod
    def save_source_health(cls, health_map: Dict[str, Dict[str, Any]]) -> None:
        cls.ensure_tables()
        conn = get_db_connection()
        cur = conn.cursor()
        now = time.time()
        for src, h in health_map.items():
            cur.execute(
                """
                INSERT INTO institutional_source_health (source, status, last_success_ts, last_error, record_count, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(source) DO UPDATE SET
                    status=excluded.status,
                    last_success_ts=COALESCE(excluded.last_success_ts, institutional_source_health.last_success_ts),
                    last_error=excluded.last_error,
                    record_count=excluded.record_count,
                    updated_at=excluded.updated_at
                """,
                (src, h.get("status", "UNKNOWN"), h.get("last_success_ts"), h.get("last_error"), h.get("record_count", 0), now),
            )
        conn.commit()
        conn.close()

    @classmethod
    def get_source_health(cls) -> Dict[str, Dict[str, Any]]:
        cls.ensure_tables()
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute("SELECT * FROM institutional_source_health")
        res = {r["source"]: dict(r) for r in cur.fetchall()}
        conn.close()
        return res
