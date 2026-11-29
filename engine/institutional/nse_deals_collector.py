import time
from typing import Dict, List, Any
from engine.market.nse_data_engine import NSEDataEngine
from engine.institutional.deal_normalizer import DealNormalizer


class NSEDealsCollector:
    """
    Collects NSE Bulk & Block deals via NSEDataEngine with source-health tracking,
    retry handling, and raw record checksums.
    """

    def __init__(self, nse_engine: NSEDataEngine = None):
        self.nse_engine = nse_engine or NSEDataEngine()
        self.health: Dict[str, Any] = {
            "source": "NSE",
            "status": "UNKNOWN",
            "last_success_ts": None,
            "last_error": None,
            "record_count": 0,
        }

    def collect(self, max_retries: int = 2) -> List[Dict[str, Any]]:
        retrieved_at = time.time()
        last_err = None
        for attempt in range(max_retries + 1):
            try:
                raw_deals = self.nse_engine.get_large_deals()
                if not isinstance(raw_deals, list):
                    raise ValueError("NSE large deals response is not a list")

                enriched = []
                for r in raw_deals:
                    rec = dict(r)
                    rec["source"] = "NSE"
                    rec["retrieved_at"] = retrieved_at
                    rec["checksum"] = DealNormalizer.compute_checksum(rec)
                    enriched.append(rec)

                self.health.update({
                    "status": "HEALTHY" if enriched else "EMPTY",
                    "last_success_ts": retrieved_at,
                    "last_error": None,
                    "record_count": len(enriched),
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
