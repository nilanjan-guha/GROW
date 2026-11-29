import hashlib
import json
from typing import Dict, List, Any, Tuple


class DealNormalizer:
    """
    Normalizes raw NSE/BSE bulk & block deal records into a canonical schema,
    deduplicates identical records, and detects paired buy/sell transactions
    (e.g., cross/block transfers between two parties on the same stock/date/price/qty).
    """

    @staticmethod
    def compute_checksum(record: Dict[str, Any]) -> str:
        # Exclude volatile retrieval metadata so repeated fetches of the same deal share one checksum
        stable_fields = {k: v for k, v in record.items() if k not in ("retrieved_at", "checksum")}
        canonical = json.dumps(stable_fields, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def normalize_deal(raw: Dict[str, Any], source: str = "NSE") -> Dict[str, Any]:
        symbol = str(raw.get("symbol") or "").replace(".NS", "").replace(".BO", "").strip().upper()
        client_name = str(
            raw.get("client") or raw.get("client_name") or raw.get("clientName") or raw.get("name") or "UNKNOWN"
        ).strip()
        deal_type = str(raw.get("type") or raw.get("deal_type") or raw.get("dealType") or "BULK").strip().upper()
        raw_side = str(raw.get("action") or raw.get("buy_sell") or raw.get("buySell") or raw.get("side") or "").strip().upper()

        if raw_side in ("BUY", "B", "PURCHASE"):
            side = "BUY"
        elif raw_side in ("SELL", "S", "SALE"):
            side = "SELL"
        else:
            side = "UNKNOWN"

        try:
            qty = float(str(raw.get("quantity") or raw.get("qty") or 0).replace(",", ""))
        except (ValueError, TypeError):
            qty = 0.0

        try:
            price = float(str(raw.get("price") or raw.get("trade_price") or 0).replace(",", ""))
        except (ValueError, TypeError):
            price = 0.0

        deal_value = round(qty * price, 2) if qty > 0 and price > 0 else 0.0
        deal_date = str(raw.get("date") or raw.get("deal_date") or "").strip()

        normalized = {
            "symbol": symbol,
            "client_name": client_name,
            "exchange": source.upper(),
            "deal_type": deal_type,
            "side": side,
            "quantity": qty,
            "price": price,
            "deal_value": deal_value,
            "deal_date": deal_date,
            "is_paired": False,
            "pairing_status": "UNPAIRED",
            "checksum": raw.get("checksum") or DealNormalizer.compute_checksum(raw),
        }
        return normalized

    @classmethod
    def deduplicate_and_detect_paired(cls, deals: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int, int]:
        """
        Deduplicates deals by (exchange, deal_date, symbol, client_name, side, quantity, price)
        and marks paired buy/sell deals (same symbol, date, quantity, and ~price on opposite sides).
        Returns: (canonical_deals, duplicate_count, paired_count)
        """
        seen_keys = set()
        unique_deals: List[Dict[str, Any]] = []
        dup_count = 0

        for d in deals:
            if not d.get("symbol") or d.get("quantity", 0) <= 0:
                continue
            key = (
                d.get("exchange"),
                d.get("deal_date"),
                d.get("symbol"),
                d.get("client_name"),
                d.get("side"),
                round(float(d.get("quantity", 0)), 2),
                round(float(d.get("price", 0)), 2),
            )
            if key in seen_keys:
                dup_count += 1
                continue
            seen_keys.add(key)
            unique_deals.append(d)

        # Detect paired deals: same symbol + date + quantity + price within 0.5% on opposite sides
        paired_count = 0
        n = len(unique_deals)
        for i in range(n):
            if unique_deals[i]["is_paired"]:
                continue
            for j in range(i + 1, n):
                if unique_deals[j]["is_paired"]:
                    continue
                di, dj = unique_deals[i], unique_deals[j]
                if (
                    di["exchange"] == dj["exchange"]
                    and di["symbol"] == dj["symbol"]
                    and di["deal_date"] == dj["deal_date"]
                    and di["side"] != dj["side"]
                    and di["side"] in ("BUY", "SELL")
                    and dj["side"] in ("BUY", "SELL")
                    and abs(di["quantity"] - dj["quantity"]) <= 1.0
                    and di["price"] > 0
                    and abs(di["price"] - dj["price"]) / di["price"] <= 0.005
                ):
                    di["is_paired"] = True
                    dj["is_paired"] = True
                    di["pairing_status"] = "POSSIBLE_PAIRED_TRANSFER"
                    dj["pairing_status"] = "POSSIBLE_PAIRED_TRANSFER"
                    paired_count += 2
                    break

        return unique_deals, dup_count, paired_count
