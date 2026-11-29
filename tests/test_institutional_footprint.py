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

    def test_cross_exchange_not_paired_and_confidence_gating(self):
        raw_nse = DealNormalizer.normalize_deal(
            {"symbol": "TCS", "client": "Fund A", "action": "BUY", "qty": 1000, "price": 3500.0, "date": "29-Nov-2026"},
            "NSE",
        )
        raw_bse = DealNormalizer.normalize_deal(
            {"symbol": "TCS", "client_name": "Fund B", "buy_sell": "SELL", "quantity": 1000, "price": 3500.0, "date": "29-Nov-2026"},
            "BSE",
        )
        canonical, dups, paired = DealNormalizer.deduplicate_and_detect_paired([raw_nse, raw_bse])
        self.assertEqual(dups, 0)
        self.assertEqual(paired, 0)  # Must NOT pair across NSE and BSE

        # Single deal without delivery data must NOT get HIGH confidence
        act = ClientActivityAnalyzer.analyze_symbol("TCS", [raw_nse])
        fp = InstitutionalFootprintScorer.score(act, eod_metrics={"delivery_change_pct": None})
        self.assertNotEqual(fp["confidence"], "HIGH")

    def test_event_backtester_by_date_incomplete_window(self):
        idx = pd.to_datetime(["2026-11-27", "2026-11-28", "2026-11-29"])
        df = pd.DataFrame({"Close": [100.0, 103.0, 106.0]}, index=idx)
        res = EventBacktester.evaluate_event_by_date(df, "2026-11-27")
        self.assertEqual(res["ret_1d"], 3.0)
        self.assertIsNone(res["ret_3d"])
        self.assertIsNone(res["ret_5d"])

    def test_directional_deal_count_excludes_paired_and_unknown(self):
        deals = [
            DealNormalizer.normalize_deal({"symbol": "SBIN", "client": "F1", "action": "BUY", "qty": 100, "price": 800, "date": "29-Nov-2026"}, "NSE"),
            DealNormalizer.normalize_deal({"symbol": "SBIN", "client": "F2", "action": "UNKNOWN", "qty": 200, "price": 800, "date": "29-Nov-2026"}, "NSE"),
        ]
        act = ClientActivityAnalyzer.analyze_symbol("SBIN", deals)
        self.assertEqual(act["deal_count"], 2)
        self.assertEqual(act["directional_deal_count"], 1)

    def test_eod_missing_columns_returns_unknown(self):
        from engine.institutional.eod_data_collector import EODDataCollector
        df = pd.DataFrame({"Open": [100.0, 101.0]})
        res = EODDataCollector.extract_eod_metrics(df)
        self.assertEqual(res["status"], "UNKNOWN")

    def test_eod_nan_and_zero_prices_return_unknown(self):
        from engine.institutional.eod_data_collector import EODDataCollector
        df = pd.DataFrame({"Close": [0.0, float("nan")], "Volume": [1000, 2000]})
        res = EODDataCollector.extract_eod_metrics(df)
        self.assertEqual(res["status"], "UNKNOWN")

    def test_eod_inf_and_negative_volume_return_unknown(self):
        from engine.institutional.eod_data_collector import EODDataCollector
        df_inf = pd.DataFrame({"Close": [100.0, float("inf")], "Volume": [1000, 2000]})
        self.assertEqual(EODDataCollector.extract_eod_metrics(df_inf)["status"], "UNKNOWN")

        df_neg_vol = pd.DataFrame({"Close": [100.0, 102.0], "Volume": [1000, -50]})
        self.assertEqual(EODDataCollector.extract_eod_metrics(df_neg_vol)["status"], "UNKNOWN")

    def test_bse_collector_fixtures_status(self):
        from unittest.mock import MagicMock
        from engine.institutional.bse_deals_collector import BSEDealsCollector

        col = BSEDealsCollector()
        # 1. EMPTY
        col.session.get = MagicMock(return_value=MagicMock(status_code=200, json=lambda: {"Table": []}))
        self.assertEqual(col.collect(max_retries=0), [])
        self.assertEqual(col.health["status"], "EMPTY")

        # 2. INVALID_DATA
        col.session.get = MagicMock(return_value=MagicMock(status_code=200, json=lambda: {"Table": [{"SCRIP_NAME": ""}]}))
        self.assertEqual(col.collect(max_retries=0), [])
        self.assertEqual(col.health["status"], "INVALID_DATA")

        # 3. PARTIAL (1 valid + 1 malformed)
        col.session.get = MagicMock(return_value=MagicMock(status_code=200, json=lambda: {
            "Table": [
                {"SCRIP_NAME": "RELIANCE", "CLIENT_NAME": "Fund A", "BUY_SELL": "BUY", "DEAL_TYPE": "BULK", "QTY": 1000, "PRICE": 2500, "DEAL_DATE": "29/11/2026"},
                {"SCRIP_NAME": "TCS", "CLIENT_NAME": "", "BUY_SELL": "BUY", "QTY": 0, "PRICE": 3000, "DEAL_DATE": ""},
            ]
        }))
        res = col.collect(max_retries=0)
        self.assertEqual(len(res), 1)
        self.assertEqual(col.health["status"], "PARTIAL")
        self.assertEqual(col.health["rejected_count"], 1)

    def test_eod_invalid_previous_session_and_zero_volume(self):
        from engine.institutional.eod_data_collector import EODDataCollector
        df_bad_prev = pd.DataFrame({"Close": [100.0, float("nan"), 105.0], "Volume": [1000, 1000, 1500]})
        self.assertEqual(EODDataCollector.extract_eod_metrics(df_bad_prev)["status"], "UNKNOWN")

        df_zero_vol = pd.DataFrame({"Close": [100.0, 105.0], "Volume": [1000, 0]})
        self.assertEqual(EODDataCollector.extract_eod_metrics(df_zero_vol)["status"], "UNKNOWN")

    def test_legacy_deal_date_iso_migration_and_ordering(self):
        import os
        import sqlite3
        import tempfile
        from unittest.mock import patch
        from engine.institutional.institutional_stock_memory import InstitutionalStockMemory

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_inst.db")

            def _temp_conn():
                conn = sqlite3.connect(db_path)
                conn.row_factory = sqlite3.Row
                return conn

            with patch("engine.institutional.institutional_stock_memory.get_db_connection", side_effect=_temp_conn):
                InstitutionalStockMemory.ensure_tables()
                conn = _temp_conn()
                cur = conn.cursor()
                cur.execute(
                    "INSERT INTO institutional_deals (symbol, client_name, exchange, deal_type, side, quantity, price, deal_value, deal_date, deal_date_iso, checksum) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)",
                    ("TESTMIG", "C1", "NSE", "BULK", "BUY", 10, 100, 1000, "2026-11-20", "mig_chk_1"),
                )
                cur.execute(
                    "INSERT INTO institutional_deals (symbol, client_name, exchange, deal_type, side, quantity, price, deal_value, deal_date, deal_date_iso, checksum) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)",
                    ("TESTMIG", "C2", "NSE", "BULK", "BUY", 10, 100, 1000, "invalid-date", "mig_chk_2"),
                )
                cur.execute(
                    "INSERT INTO institutional_deals (symbol, client_name, exchange, deal_type, side, quantity, price, deal_value, deal_date, deal_date_iso, checksum) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)",
                    ("TESTMIG", "C3", "NSE", "BULK", "BUY", 10, 100, 1000, "29-Nov-2026", "mig_chk_3"),
                )
                cur.execute(
                    "INSERT INTO institutional_deals (symbol, client_name, exchange, deal_type, side, quantity, price, deal_value, deal_date, deal_date_iso, checksum) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)",
                    ("TESTMIG", "C4", "NSE", "BULK", "BUY", 10, 100, 1000, "", "mig_chk_4"),
                )
                conn.commit()
                conn.close()

                # Trigger backfill twice (idempotency check)
                InstitutionalStockMemory.ensure_tables()
                InstitutionalStockMemory.ensure_tables()
                hist = InstitutionalStockMemory.get_stock_history("TESTMIG", limit=10)
                self.assertEqual(len(hist), 4)
                self.assertEqual(hist[0]["deal_date"], "29-Nov-2026")
                self.assertEqual(hist[0]["deal_date_iso"], "2026-11-29")
                self.assertEqual(hist[1]["deal_date"], "2026-11-20")


if __name__ == "__main__":
    unittest.main()
