from collections import defaultdict
from typing import Dict, List, Any, Optional


class ClientActivityAnalyzer:
    """
    Aggregates canonical deals per stock and client.
    Strictly separates unpaired directional deals from paired block transfers
    so paired deals are never mistaken for net buying or selling.
    """

    @staticmethod
    def analyze_symbol(
        symbol: str,
        canonical_deals: List[Dict[str, Any]],
        avg_turnover: Optional[float] = None,
    ) -> Dict[str, Any]:
        clean_sym = symbol.replace(".NS", "").replace(".BO", "").strip().upper()
        sym_deals = [d for d in canonical_deals if d.get("symbol") == clean_sym]

        if not sym_deals:
            return {
                "symbol": clean_sym,
                "deal_count": 0,
                "directional_deal_count": 0,
                "unpaired_buy_qty": 0.0,
                "unpaired_sell_qty": 0.0,
                "net_disclosed_qty": 0.0,
                "unpaired_buy_value": 0.0,
                "unpaired_sell_value": 0.0,
                "net_disclosed_value": 0.0,
                "paired_transfer_value": 0.0,
                "turnover_significance_pct": None,
                "repeated_buyers": [],
                "repeated_sellers": [],
                "has_conflicting_flow": False,
            }

        client_buys = defaultdict(float)
        client_sells = defaultdict(float)
        client_buy_sessions = defaultdict(set)
        client_sell_sessions = defaultdict(set)

        unpaired_buy_qty = 0.0
        unpaired_sell_qty = 0.0
        unpaired_buy_val = 0.0
        unpaired_sell_val = 0.0
        paired_val = 0.0
        directional_deal_count = 0

        for d in sym_deals:
            qty = float(d.get("quantity") or 0.0)
            val = float(d.get("deal_value") or 0.0)
            side = d.get("side", "UNKNOWN")
            client = d.get("client_name", "UNKNOWN")
            dt = d.get("deal_date", "")

            if d.get("is_paired"):
                paired_val += val
                continue

            if side == "BUY":
                directional_deal_count += 1
                unpaired_buy_qty += qty
                unpaired_buy_val += val
                client_buys[client] += qty
                if dt:
                    client_buy_sessions[client].add(dt)
            elif side == "SELL":
                directional_deal_count += 1
                unpaired_sell_qty += qty
                unpaired_sell_val += val
                client_sells[client] += qty
                if dt:
                    client_sell_sessions[client].add(dt)

        net_qty = round(unpaired_buy_qty - unpaired_sell_qty, 2)
        net_val = round(unpaired_buy_val - unpaired_sell_val, 2)

        repeated_buyers = [c for c, dates in client_buy_sessions.items() if len(dates) >= 2]
        repeated_sellers = [c for c, dates in client_sell_sessions.items() if len(dates) >= 2]

        turnover_sig = None
        if avg_turnover and avg_turnover > 0:
            turnover_sig = round((abs(net_val) / avg_turnover) * 100.0, 2)

        has_conflict = unpaired_buy_val > 0 and unpaired_sell_val > 0 and min(unpaired_buy_val, unpaired_sell_val) >= 0.4 * max(unpaired_buy_val, unpaired_sell_val)

        return {
            "symbol": clean_sym,
            "deal_count": len(sym_deals),
            "directional_deal_count": directional_deal_count,
            "unpaired_buy_qty": round(unpaired_buy_qty, 2),
            "unpaired_sell_qty": round(unpaired_sell_qty, 2),
            "net_disclosed_qty": net_qty,
            "unpaired_buy_value": round(unpaired_buy_val, 2),
            "unpaired_sell_value": round(unpaired_sell_val, 2),
            "net_disclosed_value": net_val,
            "paired_transfer_value": round(paired_val, 2),
            "turnover_significance_pct": turnover_sig,
            "repeated_buyers": repeated_buyers,
            "repeated_sellers": repeated_sellers,
            "has_conflicting_flow": has_conflict,
        }
