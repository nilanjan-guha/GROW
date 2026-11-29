from typing import Dict, Any, Optional


class InstitutionalFootprintScorer:
    """
    Classifies a stock's institutional footprint into one of:
    - ACCUMULATION_CANDIDATE
    - DISTRIBUTION_CANDIDATE
    - REPEATED_INSTITUTIONAL_BUYING
    - REPEATED_INSTITUTIONAL_SELLING
    - BLOCK_DEAL_TRANSFER
    - CONFLICTING_FLOW
    - INSUFFICIENT_DATA

    Never converts UNKNOWN or CONFLICTING_FLOW into bullish or bearish.
    """

    @staticmethod
    def score(
        activity: Dict[str, Any],
        eod_metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        eod = eod_metrics or {}
        deal_count = activity.get("deal_count", 0)
        dir_count = activity.get("directional_deal_count", 0)
        net_val = float(activity.get("net_disclosed_value", 0.0))
        paired_val = float(activity.get("paired_transfer_value", 0.0))
        has_conflict = bool(activity.get("has_conflicting_flow", False))
        rep_buyers = activity.get("repeated_buyers", [])
        rep_sellers = activity.get("repeated_sellers", [])
        deliv_chg = eod.get("delivery_change_pct")
        eod_ret = eod.get("eod_return_pct")

        if deal_count == 0:
            return {
                "classification": "INSUFFICIENT_DATA",
                "footprint_score": 0,
                "bias": "UNKNOWN",
                "confidence": "NONE",
                "evidence": ["No disclosed bulk/block deals"],
            }

        if paired_val > 0 and abs(net_val) < 1e-6:
            return {
                "classification": "BLOCK_DEAL_TRANSFER",
                "footprint_score": 0,
                "bias": "NEUTRAL",
                "confidence": "LOW",
                "evidence": [f"Paired block/cross transfer of ₹{paired_val:,.0f}; net directional flow is zero"],
            }

        if has_conflict:
            return {
                "classification": "CONFLICTING_FLOW",
                "footprint_score": 0,
                "bias": "NEUTRAL",
                "confidence": "LOW",
                "evidence": ["Significant opposing buy and sell disclosures in the same window"],
            }

        evidence = []
        score = 50

        if net_val > 0:
            evidence.append(f"Net disclosed buying: ₹{net_val:,.0f}")
            if rep_buyers:
                score += 20
                evidence.append(f"Repeated buyers across sessions: {', '.join(rep_buyers[:3])}")
                classification = "REPEATED_INSTITUTIONAL_BUYING"
            else:
                classification = "ACCUMULATION_CANDIDATE"
            if deliv_chg is not None and deliv_chg > 0:
                score += 15
                evidence.append(f"Delivery % up +{deliv_chg:.1f}%")
            if eod_ret is not None and -1.5 <= eod_ret <= 3.0:
                score += 10
                evidence.append(f"Controlled price response ({eod_ret:+.2f}%)")
            is_high_conf = bool(score >= 75 and dir_count >= 3 and rep_buyers and deliv_chg is not None)
            return {
                "classification": classification,
                "footprint_score": min(100, score),
                "bias": "BULLISH",
                "confidence": "HIGH" if is_high_conf else ("MODERATE" if dir_count >= 2 else "LOW"),
                "evidence": evidence,
            }

        if net_val < 0:
            evidence.append(f"Net disclosed selling: ₹{abs(net_val):,.0f}")
            if rep_sellers:
                score += 20
                evidence.append(f"Repeated sellers across sessions: {', '.join(rep_sellers[:3])}")
                classification = "REPEATED_INSTITUTIONAL_SELLING"
            else:
                classification = "DISTRIBUTION_CANDIDATE"
            if deliv_chg is not None and deliv_chg > 0:
                score += 15
                evidence.append(f"Delivery % up +{deliv_chg:.1f}% on selling")
            if eod_ret is not None and -3.0 <= eod_ret <= 1.5:
                score += 10
                evidence.append(f"Controlled price response ({eod_ret:+.2f}%)")
            is_high_conf = bool(score >= 75 and dir_count >= 3 and rep_sellers and deliv_chg is not None)
            return {
                "classification": classification,
                "footprint_score": min(100, score),
                "bias": "BEARISH",
                "confidence": "HIGH" if is_high_conf else ("MODERATE" if dir_count >= 2 else "LOW"),
                "evidence": evidence,
            }

        return {
            "classification": "INSUFFICIENT_DATA",
            "footprint_score": 0,
            "bias": "UNKNOWN",
            "confidence": "NONE",
            "evidence": ["No directional net flow"],
        }
