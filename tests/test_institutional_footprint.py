import unittest
import pandas as pd
from engine.institutional.deal_normalizer import DealNormalizer
from engine.institutional.client_activity_analyzer import ClientActivityAnalyzer
from engine.institutional.institutional_footprint_scorer import InstitutionalFootprintScorer
from engine.institutional.event_backtester import EventBacktester


class TestInstitutionalFootprint(unittest.TestCase):
    def test_deduplication_and_paired_deal_detection(self):
        raw = [
            {"symbol": "RELIANCE", "client_name": "Fund A", "buy_sell": "BUY", "quantity": 100000, "price": 2500.0, "date": "29-Nov-2026"},
            {"symbol": "RELIANCE", "client_name": "Fund A", "buy_sell": "BUY", "quantity": 100000, "price": 2500.0, "date": "29-Nov-2026"},  # duplicate
            {"symbol": "RELIANCE", "client_name": "Fund B", "buy_sell": "SELL", "quantity": 100000, "price": 2500.0, "date": "29-Nov-2026"},  # paired
        ]
        norm = [DealNormalizer.normalize_deal(r, "NSE") for r in raw]
        canonical, dups, paired = DealNormalizer.deduplicate_and_detect_paired(norm)
        self.assertEqual(dups, 1)
        self.assertEqual(paired, 2)
        self.assertEqual(len(canonical), 2)

        activity = ClientActivityAnalyzer.analyze_symbol("RELIANCE", canonical)
        self.assertEqual(activity["net_disclosed_value"], 0.0)
        footprint = InstitutionalFootprintScorer.score(activity)
        self.assertEqual(footprint["classification"], "BLOCK_DEAL_TRANSFER")
        self.assertEqual(footprint["bias"], "NEUTRAL")

    def test_missing_data_is_unknown(self):
        activity = ClientActivityAnalyzer.analyze_symbol("TCS", [])
        footprint = InstitutionalFootprintScorer.score(activity)
        self.assertEqual(footprint["classification"], "INSUFFICIENT_DATA")
        self.assertEqual(footprint["bias"], "UNKNOWN")

    def test_repeated_institutional_buying(self):
        raw = [
            {"symbol": "INFY", "client_name": "Alpha Fund", "buy_sell": "BUY", "quantity": 50000, "price": 1500.0, "date": "28-Nov-2026"},
            {"symbol": "INFY", "client_name": "Alpha Fund", "buy_sell": "BUY", "quantity": 60000, "price": 1510.0, "date": "29-Nov-2026"},
        ]
        norm = [DealNormalizer.normalize_deal(r, "NSE") for r in raw]
        canonical, _, _ = DealNormalizer.deduplicate_and_detect_paired(norm)
        activity = ClientActivityAnalyzer.analyze_symbol("INFY", canonical)
        footprint = InstitutionalFootprintScorer.score(activity, {"delivery_change_pct": 5.0, "eod_return_pct": 1.2})
        self.assertEqual(footprint["classification"], "REPEATED_INSTITUTIONAL_BUYING")
        self.assertEqual(footprint["bias"], "BULLISH")
        self.assertGreaterEqual(footprint["footprint_score"], 75)

    def test_event_backtester_forward_returns(self):
        df = pd.DataFrame({"Close": [100.0, 102.0, 101.0, 105.0, 104.0, 110.0]})
        res = EventBacktester.evaluate_forward_returns(df, 0)
        self.assertEqual(res["ret_1d"], 2.0)
        self.assertEqual(res["ret_3d"], 5.0)
        self.assertEqual(res["ret_5d"], 10.0)


if __name__ == "__main__":
    unittest.main()
