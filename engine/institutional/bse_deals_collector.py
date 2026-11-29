import os
import time
import requests
from typing import Dict, List, Any
from engine.institutional.deal_normalizer import DealNormalizer


class BSEDealsCollector:
    """
    Collects BSE Bulk & Block deals with retry, validation, and source-health tracking.
    Treats BSE web endpoints as best-effort secondary exchange sources (fail-closed on error).
    """

    BSE_BULK_URL = "https://api.bseindia.com/BseIndiaAPI/api/BulkBlockDeal/w"

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": os.getenv(
                "NSE_MCP_UA",
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            ),
            "Referer": "https://www.bseindia.com/",
            "Accept": "application/json, text/plain, */*",
        })
        self.health: Dict[str, Any] = {
            "source": "BSE",
            "status": "UNKNOWN",
            "last_success_ts": None,
            "last_error": None,
            "record_count": 0,
        }

    def collect(self, max_retries: int = 1) -> List[Dict[str, Any]]:
        retrieved_at = time.time()
        last_err = None
        for attempt in range(max_retries + 1):
            try:
                resp = self.session.get(self.BSE_BULK_URL, timeout=8)
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}")
                data = resp.json()
                if isinstance(data, dict):
                    if "Table" not in data or not isinstance(data["Table"], list):
                        raise ValueError("INVALID_SCHEMA: BSE response dict missing 'Table' list")
                    rows = data["Table"]
                elif isinstance(data, list):
                    rows = data
                else:
                    raise ValueError("INVALID_SCHEMA: Unexpected BSE response type")

                enriched = []
                rejected_count = 0
                for r in rows:
                    if not isinstance(r, dict):
                        rejected_count += 1
                        continue
                    sym = str(r.get("SCRIP_NAME") or r.get("ScripName") or r.get("symbol") or "").strip().upper()
                    client = str(r.get("CLIENT_NAME") or r.get("ClientName") or "").strip()
                    raw_side = str(r.get("BUY_SELL") or r.get("BuySell") or r.get("SIDE") or "").strip().upper()
                    deal_date = str(r.get("DEAL_DATE") or r.get("Date") or "").strip()
                    raw_dt_type = str(r.get("DEAL_TYPE") or r.get("DealType") or r.get("TYPE") or "").strip().upper()
                    deal_type = "BLOCK" if "BLOCK" in raw_dt_type else ("BULK" if "BULK" in raw_dt_type else "")
                    try:
                        qty = float(str(r.get("QTY") or r.get("Quantity") or 0).replace(",", ""))
                        prc = float(str(r.get("PRICE") or r.get("Price") or 0).replace(",", ""))
                    except (ValueError, TypeError):
                        rejected_count += 1
                        continue
                    if (
                        not sym
                        or not client
                        or raw_side not in ("BUY", "SELL", "B", "S", "PURCHASE", "SALE")
                        or not deal_type
                        or not deal_date
                        or qty <= 0
                        or prc <= 0
                    ):
                        rejected_count += 1
                        continue
                    rec = {
                        "symbol": sym,
                        "client_name": client,
                        "buy_sell": raw_side,
                        "quantity": qty,
                        "price": prc,
                        "date": deal_date,
                        "type": deal_type,
                        "source": "BSE",
                        "retrieved_at": retrieved_at,
                    }
                    rec["checksum"] = DealNormalizer.compute_checksum(rec)
                    enriched.append(rec)

                if len(rows) == 0:
                    bse_status = "EMPTY"
                elif len(enriched) == 0 and rejected_count > 0:
                    bse_status = "INVALID_DATA"
                elif len(enriched) > 0 and rejected_count > 0:
                    bse_status = "PARTIAL"
                else:
                    bse_status = "HEALTHY"

                self.health.update({
                    "status": bse_status,
                    "last_success_ts": retrieved_at if bse_status in ("HEALTHY", "EMPTY", "PARTIAL") else None,
                    "last_error": "All returned rows failed validation" if bse_status == "INVALID_DATA" else None,
                    "record_count": len(enriched),
                    "rejected_count": rejected_count,
                })
                return enriched
            except Exception as e:
                last_err = str(e)
                if attempt < max_retries:
                    time.sleep(0.5)

        self.health.update({
            "status": "UNHEALTHY",
            "last_error": last_err,
            "record_count": 0,
        })
        return []
