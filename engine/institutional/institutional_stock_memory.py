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
                is_paired INTEGER DEFAULT 0,
                checksum TEXT UNIQUE,
                retrieved_at REAL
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
            try:
                cur.execute(
                    """
                    INSERT OR IGNORE INTO institutional_deals
                    (symbol, client_name, exchange, deal_type, side, quantity, price, deal_value, deal_date, is_paired, checksum, retrieved_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                        d.get("deal_date", ""),
                        1 if d.get("is_paired") else 0,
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
            "SELECT * FROM institutional_deals WHERE symbol = ? ORDER BY id DESC LIMIT ?",
            (clean_sym, limit),
        )
        rows = [dict(r) for r in cur.fetchall()]
        conn.close()
        return rows
