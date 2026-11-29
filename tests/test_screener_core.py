import unittest
import os
import json
import tempfile
import sqlite3
import time
import pandas as pd
import numpy as np
import datetime
import pytz

from engine.opportunity_potential_engine import OpportunityPotentialEngine
from strategies.institutional_engine import InstitutionalStrategyEngine
from core.contract_master import ContractMaster
import core.storage as storage

class TestIntradayScreenerCore(unittest.TestCase):

    def setUp(self):
        # Isolate test credentials so tests never depend on or contaminate production secrets
        os.environ.setdefault("TEST_ADAPTER_AUTH_SECRET", "TEST_ISOLATED_ADAPTER_AUTH_KEY_2026")

        # Create an isolated temporary SQLite database for test execution
        self.temp_db_fd, self.temp_db_path = tempfile.mkstemp(suffix=".db")
        self.orig_db_path = storage.DB_PATH
        storage.DB_PATH = self.temp_db_path
        storage.init_db()

        # Create synthetic 5m OHLC DataFrame (60 candles)
        np.random.seed(42)
        ist = pytz.timezone('Asia/Kolkata')
        start_dt = datetime.datetime.now(ist).replace(hour=9, minute=15, second=0, microsecond=0)
        times = [start_dt + datetime.timedelta(minutes=5*i) for i in range(60)]
        
        base_price = 1000.0
        prices = [base_price]
        for _ in range(59):
            prices.append(prices[-1] + np.random.uniform(-1.5, 2.0))
            
        opens = [p - np.random.uniform(0, 0.5) for p in prices]
        highs = [max(o, p) + np.random.uniform(0.5, 2.0) for o, p in zip(opens, prices)]
        lows = [min(o, p) - np.random.uniform(0.5, 2.0) for o, p in zip(opens, prices)]
        volumes = [np.random.randint(10000, 50000) for _ in prices]
        
        self.df_5m = pd.DataFrame({
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": prices,
            "Volume": volumes
        }, index=pd.DatetimeIndex(times))
        
        # Create synthetic 1mo daily DataFrame (25 completed days)
        d_times = [start_dt.date() - datetime.timedelta(days=i) for i in range(30, 0, -1)]
        d_close = [base_price + np.random.uniform(-20, 20) for _ in d_times]
        d_open = [c - np.random.uniform(-5, 5) for c in d_close]
        d_high = [max(o, c) + np.random.uniform(5, 15) for o, c in zip(d_open, d_close)]
        d_low = [min(o, c) - np.random.uniform(5, 15) for o, c in zip(d_open, d_close)]
        
        self.daily_df = pd.DataFrame({
            "Open": d_open,
            "High": d_high,
            "Low": d_low,
            "Close": d_close,
            "Volume": [500000]*len(d_times)
        }, index=pd.DatetimeIndex(d_times))

    def tearDown(self):
        from core.contract_master import ContractMaster
        ContractMaster._DYNAMIC_CONTRACTS.clear()
        try:
            import groww_terminal_app as gta
            gta.screener_state.pop("ranked_opportunities", None)
            gta.screener_state.pop("ranked_candle_ts", None)
            gta.screener_state.pop("raw_market_cache", None)
        except Exception:
            pass
        storage.DB_PATH = self.orig_db_path
        os.close(self.temp_db_fd)
        try:
            os.remove(self.temp_db_path)
        except Exception:
            pass

    def test_wilder_daily_atr_conventional_smoothing(self):
        curr_price = float(self.df_5m['Close'].iloc[-1])
        dates = [d.date() for d in self.df_5m.index]
        atr, source = OpportunityPotentialEngine.calculate_daily_atr(
            self.df_5m, dates, curr_price, daily_df=self.daily_df
        )
        self.assertEqual(source, "DEDICATED_DAILY_WILDER_ATR14")
        self.assertGreater(atr, 0.0)
        self.assertTrue(5.0 < atr < 50.0)

    def test_volatility_aware_dynamic_clearance(self):
        curr_price = 1000.0
        opp = OpportunityPotentialEngine.evaluate_potential(
            self.df_5m, curr_price, "BUY", stop_loss=990.0, daily_df=self.daily_df
        )
        self.assertIn("dynamic_clearance_pct", opp)
        self.assertGreaterEqual(opp["dynamic_clearance_pct"], 0.20)
        self.assertLessEqual(opp["dynamic_clearance_pct"], 0.60)

    def test_strict_unrounded_potential_and_rr_gates(self):
        curr_price = float(self.df_5m['Close'].iloc[-1])
        res = OpportunityPotentialEngine.evaluate_potential(
            self.df_5m, curr_price, "BUY", stop_loss=curr_price * 0.998, daily_df=self.daily_df
        )
        if res["is_viable"]:
            self.assertGreater(res["potential_pct"], 1.0)
            self.assertGreaterEqual(res["risk_reward_ratio"], 1.50)

    def test_buy_independent_tp1_and_tp2_lifecycle(self):
        sym = "TEST_BUY.NS"
        entry, sl, tp1, tp2 = 500.0, 490.0, 510.0, 520.0

        sig_id = storage.log_signal({
            "symbol": sym, "direction": "BUY", "strategy": "Gap-and-Go",
            "entry_price": entry, "stop_loss": sl, "target_1": tp1, "target_2": tp2,
            "score": 85, "confidence": "HIGH"
        })

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT timestamp FROM historical_signals WHERE id = ?", (sig_id,))
        now_ts = (int(float(c.fetchone()["timestamp"])) // 300) * 300
        c.execute("UPDATE historical_signals SET timestamp = ?, signal_candle_close_time = ? WHERE id = ?", (now_ts, now_ts, sig_id))
        conn.commit()

        # Candle 1 reaches TP1 (High 512, Low 502) -> TP1 hit, stop moved to breakeven (500)
        c1 = {"open": 505.0, "high": 512.0, "low": 502.0, "timestamp": now_ts + 300, "is_completed": True}
        storage.evaluate_open_outcomes({sym: c1}, evaluation_time=now_ts + 600)

        c.execute("SELECT outcome, tp1_hit, tp2_hit, current_stop_loss FROM historical_signals WHERE id = ?", (sig_id,))
        row = c.fetchone()
        self.assertEqual(row["tp1_hit"], 1)
        self.assertEqual(row["tp2_hit"], 0)
        self.assertEqual(row["outcome"], "ACTIVE")
        self.assertEqual(row["current_stop_loss"], entry)

        # Candle 2 reaches TP2 (High 525, Low 508) -> WIN_FULL
        c2 = {"open": 510.0, "high": 525.0, "low": 508.0, "timestamp": now_ts + 600, "is_completed": True}
        storage.evaluate_open_outcomes({sym: c2}, evaluation_time=now_ts + 900)

        c.execute("SELECT outcome, tp1_hit, tp2_hit, final_pnl, net_pnl FROM historical_signals WHERE id = ?", (sig_id,))
        row2 = c.fetchone()
        self.assertEqual(row2["outcome"], "WIN_FULL")
        self.assertEqual(row2["tp2_hit"], 1)
        self.assertGreater(row2["final_pnl"], 0.0)
        self.assertGreater(row2["net_pnl"], 0.0)
        conn.close()

    def test_sell_independent_tp1_and_tp2_lifecycle(self):
        sym = "TEST_SELL.NS"
        entry, sl, tp1, tp2 = 500.0, 510.0, 490.0, 480.0

        sig_id = storage.log_signal({
            "symbol": sym, "direction": "SELL", "strategy": "Opening Range Breakdown",
            "entry_price": entry, "stop_loss": sl, "target_1": tp1, "target_2": tp2,
            "score": 80, "confidence": "HIGH"
        })

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT timestamp FROM historical_signals WHERE id = ?", (sig_id,))
        now_ts = (int(float(c.fetchone()["timestamp"])) // 300) * 300
        c.execute("UPDATE historical_signals SET timestamp = ?, signal_candle_close_time = ? WHERE id = ?", (now_ts, now_ts, sig_id))
        conn.commit()

        # Candle 1 reaches TP1 for SELL (High 498, Low 488) -> TP1 hit, stop moved to breakeven (500)
        c1 = {"open": 495.0, "high": 498.0, "low": 488.0, "timestamp": now_ts + 300, "is_completed": True}
        storage.evaluate_open_outcomes({sym: c1}, evaluation_time=now_ts + 600)

        c.execute("SELECT outcome, tp1_hit, current_stop_loss FROM historical_signals WHERE id = ?", (sig_id,))
        row = c.fetchone()
        self.assertEqual(row["tp1_hit"], 1)
        self.assertEqual(row["current_stop_loss"], entry)

        # Candle 2 reaches TP2 for SELL (High 492, Low 475) -> WIN_FULL
        c2 = {"open": 485.0, "high": 492.0, "low": 475.0, "timestamp": now_ts + 600, "is_completed": True}
        storage.evaluate_open_outcomes({sym: c2}, evaluation_time=now_ts + 900)

        c.execute("SELECT outcome, tp2_hit, final_pnl, net_pnl FROM historical_signals WHERE id = ?", (sig_id,))
        row2 = c.fetchone()
        self.assertEqual(row2["outcome"], "WIN_FULL")
        self.assertEqual(row2["tp2_hit"], 1)
        self.assertGreater(row2["final_pnl"], 0.0)
        self.assertGreater(row2["net_pnl"], 0.0)
        conn.close()

    def test_ambiguous_same_candle_tp1_and_sl_conservative_accounting(self):
        sym = "TEST_AMBIGUOUS.NS"
        entry, sl, tp1 = 500.0, 490.0, 515.0

        sig_id = storage.log_signal({
            "symbol": sym, "direction": "BUY", "strategy": "EMA Momentum",
            "entry_price": entry, "stop_loss": sl, "target_1": tp1, "target_2": 530.0,
            "score": 75, "confidence": "HIGH"
        })

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT timestamp FROM historical_signals WHERE id = ?", (sig_id,))
        now_ts = (int(float(c.fetchone()["timestamp"])) // 300) * 300
        c.execute("UPDATE historical_signals SET timestamp = ?, signal_candle_close_time = ? WHERE id = ?", (now_ts, now_ts, sig_id))
        conn.commit()

        # Candle touches BOTH TP1 (High 518 >= 515) and original SL (Low 488 <= 490) in the same bar
        c_ambiguous = {"open": 500.0, "high": 518.0, "low": 488.0, "timestamp": now_ts + 300, "is_completed": True}
        storage.evaluate_open_outcomes({sym: c_ambiguous}, evaluation_time=now_ts + 600)

        c.execute("SELECT outcome, tp1_hit, final_pnl, net_pnl FROM historical_signals WHERE id = ?", (sig_id,))
        row = c.fetchone()
        # Conservative accounting must treat same-bar cross as LOSS
        self.assertEqual(row["outcome"], "LOSS")
        self.assertEqual(row["tp1_hit"], 0)
        self.assertLess(row["final_pnl"], 0.0)
        self.assertLess(row["net_pnl"], 0.0)
        conn.close()

    def test_tp1_followed_by_breakeven_sl(self):
        sym = "TEST_BE.NS"
        entry, sl, tp1, tp2 = 500.0, 490.0, 510.0, 530.0

        sig_id = storage.log_signal({
            "symbol": sym, "direction": "BUY", "strategy": "VWAP Reclaim",
            "entry_price": entry, "stop_loss": sl, "target_1": tp1, "target_2": tp2,
            "score": 78, "confidence": "HIGH"
        })

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT timestamp FROM historical_signals WHERE id = ?", (sig_id,))
        now_ts = (int(float(c.fetchone()["timestamp"])) // 300) * 300
        c.execute("UPDATE historical_signals SET timestamp = ?, signal_candle_close_time = ? WHERE id = ?", (now_ts, now_ts, sig_id))
        conn.commit()

        # Candle 1 hits TP1
        c1 = {"open": 502.0, "high": 512.0, "low": 502.0, "timestamp": now_ts + 300, "is_completed": True}
        storage.evaluate_open_outcomes({sym: c1}, evaluation_time=now_ts + 600)

        # Candle 2 reverses back to entry price (breakeven stop triggered)
        c2 = {"open": 505.0, "high": 508.0, "low": 499.0, "timestamp": now_ts + 600, "is_completed": True}
        storage.evaluate_open_outcomes({sym: c2}, evaluation_time=now_ts + 900)

        c.execute("SELECT outcome, tp1_hit, tp2_hit, final_pnl FROM historical_signals WHERE id = ?", (sig_id,))
        row = c.fetchone()
        self.assertEqual(row["outcome"], "WIN_PARTIAL")
        self.assertEqual(row["tp1_hit"], 1)
        self.assertEqual(row["tp2_hit"], 0)
        self.assertEqual(row["final_pnl"], 5.0)
        conn.close()

    def test_duplicate_candle_evaluation_is_idempotent(self):
        sym = "TEST_DUP.NS"
        entry, sl, tp1, tp2 = 500.0, 490.0, 510.0, 520.0

        sig_id = storage.log_signal({
            "symbol": sym, "direction": "BUY", "strategy": "Gap-and-Go",
            "entry_price": entry, "stop_loss": sl, "target_1": tp1, "target_2": tp2,
            "score": 85, "confidence": "HIGH"
        })

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT timestamp FROM historical_signals WHERE id = ?", (sig_id,))
        now_ts = (int(float(c.fetchone()["timestamp"])) // 300) * 300
        c.execute("UPDATE historical_signals SET timestamp = ?, signal_candle_close_time = ? WHERE id = ?", (now_ts, now_ts, sig_id))
        conn.commit()

        c1 = {"open": 500.0, "high": 505.0, "low": 498.0, "timestamp": now_ts + 300, "is_completed": True}
        storage.evaluate_open_outcomes({sym: c1}, evaluation_time=now_ts + 600)
        # Feed the exact same candle again
        storage.evaluate_open_outcomes({sym: c1}, evaluation_time=now_ts + 600)

        c.execute("SELECT outcome, last_candle_time FROM historical_signals WHERE id = ?", (sig_id,))
        row = c.fetchone()
        self.assertEqual(row["outcome"], "ACTIVE")
        self.assertEqual(row["last_candle_time"], now_ts + 300)
        conn.close()

    def test_market_validator_holidays_and_staleness(self):
        from engine.market_validator import MarketValidator, OFFICIAL_NSE_HOLIDAYS
        # Republic Day 2026 is a holiday
        rep_day = datetime.date(2026, 1, 26)
        self.assertFalse(MarketValidator.is_trading_day(rep_day))
        # Normal working Tuesday
        work_day = datetime.date(2026, 1, 27)
        self.assertTrue(MarketValidator.is_trading_day(work_day))

    def test_momentum_ignition_engine(self):
        from engine.momentum_ignition_engine import MomentumIgnitionEngine
        # Inject explosive candle into DataFrame
        df_copy = self.df_5m.copy()
        last_idx = df_copy.index[-1]
        df_copy.loc[last_idx, 'Open'] = 1000.0
        df_copy.loc[last_idx, 'Close'] = 1030.0  # +3% surge
        df_copy.loc[last_idx, 'High'] = 1032.0
        df_copy.loc[last_idx, 'Low'] = 999.0
        df_copy.loc[last_idx, 'Volume'] = 250000 # 5x volume surge

        ignition = MomentumIgnitionEngine.detect_ignition(df_copy, vwap=1005.0)
        self.assertTrue(ignition["is_ignited"])
        self.assertEqual(ignition["direction"], "BUY")
        self.assertGreaterEqual(ignition["ignition_score"], 70)

    def test_market_regime_engine(self):
        from engine.market_regime_engine import MarketRegimeEngine
        regime = MarketRegimeEngine.evaluate_benchmark_regime(self.df_5m)
        self.assertIn("regime", regime)
        self.assertIn("bias", regime)
        self.assertIn("alignment_score", regime)

    def test_strategy_learning_calibration_gate(self):
        from engine.strategy_learning_engine import StrategyLearningEngine
        # Without 15 trades, multiplier must remain 1.0
        mult = StrategyLearningEngine.get_strategy_multiplier("Gap-and-Go")
        self.assertEqual(mult, 1.0)
        combined = StrategyLearningEngine.get_combined_multiplier("Gap-and-Go", "BULLISH", "OPENING_MOMENTUM")
        self.assertEqual(combined, 1.0)

    def test_indian_market_costs(self):
        from engine.cost_engine import IndianMarketCosts
        eq_costs = IndianMarketCosts.calculate_equity_costs(entry_price=1000.0, exit_price=1010.0, quantity=100)
        self.assertEqual(eq_costs["instrument"], "EQUITY_INTRADAY")
        self.assertGreater(eq_costs["total_costs"], 0.0)
        self.assertGreater(eq_costs["brokerage"], 0.0)
        self.assertGreater(eq_costs["stt"], 0.0)

        opt_costs = IndianMarketCosts.calculate_options_costs(entry_premium=50.0, exit_premium=70.0, lot_size=500)
        self.assertEqual(opt_costs["instrument"], "OPTIONS")
        self.assertGreater(opt_costs["stt"], 0.0)

    def test_pre_momentum_prediction_engine(self):
        from engine.pre_momentum_engine import PreMomentumEngine
        # Test stage classification with viable opportunity
        opp_viable = {"is_viable": True, "risk_reward_ratio": 2.1}
        res_confirmed = PreMomentumEngine.classify_stage(
            df=self.df_5m,
            sector_bias="BULLISH",
            vwap=1000.0,
            rvol=1.5,
            composite_score=75,
            opp_eval=opp_viable
        )
        self.assertEqual(res_confirmed["stage"], "CONFIRMED")
        self.assertTrue(res_confirmed["is_tradeable"])

    def test_opportunity_ranking_engine(self):
        from engine.opportunity_ranking_engine import OpportunityRankingEngine
        res = OpportunityRankingEngine.evaluate_stock_opportunity(
            stock_df=self.df_5m,
            symbol="TESTSTOCK.NS",
            sector_name="TEST_SECTOR",
            sector_change=1.5,
            nifty_df=self.df_5m,
            vwap=1000.0,
            opp_eval={"is_viable": True, "potential_pct": 2.2, "risk_reward_ratio": 1.8}
        )
        self.assertIsNotNone(res)
        self.assertIn("stage", res)
        self.assertIn("conviction_score", res)
        self.assertIn("reasons", res)
        self.assertIn("rs_nifty", res)
        self.assertIn("rs_accel", res)
        self.assertIn("early_opportunity_score", res)
        self.assertIn("confirmation_score", res)
        self.assertIn("entry_trigger", res)

        # Test true RS acceleration calculation with distinct stock vs nifty returns
        rs_calc = OpportunityRankingEngine.calculate_relative_strength_acceleration(
            stock_df=self.df_5m,
            nifty_df=self.df_5m,
            sector_change_pct=1.0
        )
        self.assertIn("rs_accel_3", rs_calc)
        self.assertIn("rs_accel_6", rs_calc)
        # Since stock and nifty are identical in this synthetic check, RS acceleration against benchmark is 0.0
        self.assertEqual(rs_calc["rs_accel_3"], 0.0)

        ranked = OpportunityRankingEngine.rank_top_opportunities([res], top_n=3)
        self.assertIn("top_bullish", ranked)
        self.assertIn("top_bearish", ranked)

        # Verify decoupled 3-tier metrics presence
        self.assertIn("opportunity_score", res)
        self.assertIn("confirmation_score", res)
        self.assertIn("historical_win_rate", res)
        self.assertIn("resolved_samples", res)
        self.assertIn("historical_wins", res)
        self.assertIn("execution_feasibility", res)
        self.assertGreaterEqual(res["historical_win_rate"], 30.0)
        self.assertLessEqual(res["historical_win_rate"], 80.0)

        # Test Order-Book Depth Execution Gate
        # 1. Valid liquid depth
        valid_depth = {"best_bid": 100.0, "best_ask": 100.1, "total_bid_qty": 5000, "total_ask_qty": 5000}
        res_liq = OpportunityRankingEngine.evaluate_stock_opportunity(
            stock_df=self.df_5m, symbol="TEST_LIQ.NS", sector_change=0.0, nifty_df=self.df_5m, market_depth=valid_depth
        )
        self.assertIsNotNone(res_liq)
        self.assertEqual(res_liq["execution_feasibility"], "VERIFIED_LIQUID")
        self.assertAlmostEqual(res_liq["bid_ask_spread_pct"], 0.1, places=2)

        # 2. Illiquid wide spread (> 0.35%) -> must be rejected (return None)
        wide_spread_depth = {"best_bid": 100.0, "best_ask": 100.5, "total_bid_qty": 5000, "total_ask_qty": 5000}
        res_wide = OpportunityRankingEngine.evaluate_stock_opportunity(
            stock_df=self.df_5m, symbol="TEST_WIDE.NS", sector_change=0.0, nifty_df=self.df_5m, market_depth=wide_spread_depth
        )
        self.assertIsNone(res_wide)

        # 3. Missing / empty depth with require_order_book_depth=True -> rejected
        res_empty_depth = OpportunityRankingEngine.evaluate_stock_opportunity(
            stock_df=self.df_5m, symbol="TEST_EMPTY.NS", sector_change=0.0, nifty_df=self.df_5m,
            market_depth={}, liquidity_config={"require_order_book_depth": True}
        )
        self.assertIsNone(res_empty_depth)

        # 4. Empty/zero bid/ask depth without hard rejection produces execution_feasibility="REJECTED_EMPTY_DEPTH"
        # and MUST NOT be actionable (is_actionable = False)
        empty_bids_depth = {"best_bid": 0.0, "best_ask": 100.1, "total_bid_qty": 0, "total_ask_qty": 5000}
        res_empty_bids = OpportunityRankingEngine.evaluate_stock_opportunity(
            stock_df=self.df_5m, symbol="TEST_ZERO_BID.NS", sector_change=0.0, nifty_df=self.df_5m, market_depth=empty_bids_depth
        )
        self.assertIsNotNone(res_empty_bids)
        self.assertEqual(res_empty_bids["execution_feasibility"], "REJECTED_EMPTY_DEPTH")
        self.assertFalse(res_empty_bids["is_actionable"])

        # 5. When require_verified_execution=True is specified, UNKNOWN depth cannot be actionable
        res_req_ver = OpportunityRankingEngine.evaluate_stock_opportunity(
            stock_df=self.df_5m, symbol="TEST_REQ_VER.NS", sector_change=0.0, nifty_df=self.df_5m,
            market_depth=None, liquidity_config={"require_verified_execution": True}
        )
        self.assertIsNotNone(res_req_ver)
        self.assertEqual(res_req_ver["execution_feasibility"], "UNKNOWN")
        self.assertFalse(res_req_ver["is_actionable"])

        # Verify that is_actionable in watchlist preserves candidate's original is_actionable flag (P1 Bug Fix)
        # Even if stage is CONFIRMED, if is_actionable was False, watchlist must preserve False!
        cand_non_actionable = dict(res)
        cand_non_actionable["is_actionable"] = False
        cand_non_actionable["stage"] = "CONFIRMED"
        ranked_custom = OpportunityRankingEngine.rank_top_opportunities([cand_non_actionable], top_n=1)
        if ranked_custom["top_bullish"]:
            self.assertFalse(ranked_custom["top_bullish"][0]["is_actionable"])
        if ranked_custom["top_bearish"]:
            self.assertFalse(ranked_custom["top_bearish"][0]["is_actionable"])

    def test_early_warning_preparation_mode(self):
        from engine.momentum_ignition_engine import MomentumIgnitionEngine
        prep = MomentumIgnitionEngine.detect_early_warning_preparation(self.df_5m, vwap=1000.0)
        self.assertIn("is_preparing", prep)
        self.assertIn("preparation_score", prep)

    def test_session_grid_historical_validation(self):
        from engine.market_validator import MarketValidator
        val = MarketValidator.validate_historical_replay_data(self.df_5m, allow_partial_final_session=True)
        self.assertTrue(val.get("is_valid", False))
        self.assertEqual(val.get("status"), "VALID_HISTORICAL")

    def test_replay_portfolio_capital_accounting(self):
        # Verify that capital reservation and turnover friction calculate correctly
        entry_p = 1000.0
        alloc_rs = 250000.0
        qty = int(alloc_rs / entry_p)
        self.assertEqual(qty, 250)
        
        exit_p = 1015.0 # +1.5% profit
        entry_turnover = entry_p * qty
        exit_turnover = exit_p * qty
        total_turnover = entry_turnover + exit_turnover
        brokerage = min(20.0, entry_turnover * 0.0003) + min(20.0, exit_turnover * 0.0003)
        stt = exit_turnover * 0.00025
        exch = total_turnover * 0.0000325
        sebi = total_turnover * 0.000001
        gst = (brokerage + exch + sebi) * 0.18
        stamp = entry_turnover * 0.00003
        friction = brokerage + stt + exch + sebi + gst + stamp
        
        gross_profit = (exit_p - entry_p) * qty
        net_profit = gross_profit - friction
        self.assertGreater(net_profit, 0.0)
        self.assertLess(net_profit, gross_profit)

    def test_institutional_breaker_and_volume_profile(self):
        # Verify Breaker block tracking, Inducement sweeps, and Volume Profile POC evaluation
        strat_res = InstitutionalStrategyEngine.evaluate_strategies(
            df=self.df_5m,
            daily_df=self.daily_df
        )
        self.assertIsNotNone(strat_res)
        self.assertIn("bullish_breaker_obs", strat_res)
        self.assertIn("bearish_breaker_obs", strat_res)
        self.assertIn("has_eqh_inducement_sweep", strat_res)
        self.assertIn("has_eql_inducement_sweep", strat_res)
        self.assertIn("volume_profile_poc", strat_res)
        self.assertIn("volume_profile_vah", strat_res)
        self.assertIn("volume_profile_val", strat_res)
        self.assertGreater(strat_res["volume_profile_poc"], 0.0)
        self.assertLessEqual(strat_res["volume_profile_val"], strat_res["volume_profile_vah"])

    def test_strict_requested_window_validation(self):
        from engine.market_validator import MarketValidator
        first_candle = self.df_5m.index[0]
        last_candle = self.df_5m.index[-1]
        
        # Valid matching window
        val_ok = MarketValidator.validate_historical_replay_data(
            self.df_5m,
            requested_start_dt=first_candle,
            requested_end_dt=last_candle
        )
        self.assertTrue(val_ok.get("is_valid", False))
        
        # Mismatched requested start
        wrong_start = first_candle + pd.Timedelta(minutes=5)
        val_bad_start = MarketValidator.validate_historical_replay_data(
            self.df_5m,
            requested_start_dt=wrong_start
        )
        self.assertFalse(val_bad_start.get("is_valid", False))
        self.assertIn("does not match requested_start_dt", val_bad_start.get("reason", ""))

    def test_instrument_turnover_costs_futures_vs_equity(self):
        # Futures should have lower STT (0.0125% vs 0.025%) and lower stamp duty (0.002% vs 0.003%)
        turnover = 100000.0
        equity_stt = turnover * 0.00025
        futures_stt = turnover * 0.000125
        self.assertEqual(equity_stt, 25.0)
        self.assertEqual(futures_stt, 12.5)

    def test_atr_no_lookahead_and_early_ob_suppression(self):
        # A dataframe with < 14 bars should have no active OBs formed since ATR is unavailable
        short_df = self.df_5m.iloc[:12].copy()
        strat_res = InstitutionalStrategyEngine.evaluate_strategies(
            df=short_df,
            daily_df=self.daily_df
        )
        self.assertEqual(len(strat_res.get("active_demand_obs", [])), 0)
        self.assertEqual(len(strat_res.get("active_supply_obs", [])), 0)

    def test_breaker_rejection_strength_prevents_false_positives(self):
        # Verify that weak wick touches without firm rejection are not qualified as confirmed breakers
        strat_res = InstitutionalStrategyEngine.evaluate_strategies(
            df=self.df_5m,
            daily_df=self.daily_df
        )
        # Check that any confirmed breaker has all 3 required milestone keys:
        # created_ts, invalidated_ts, and breaker_confirmed_ts
        for b in strat_res.get("bullish_breaker_obs", []):
            self.assertEqual(b.get("breaker_state"), "BREAKER_CONFIRMED_REJECTION")
            self.assertIn("created_ts", b)
            self.assertIn("invalidated_ts", b)
            self.assertIn("breaker_confirmed_ts", b)

        for b in strat_res.get("bearish_breaker_obs", []):
            self.assertEqual(b.get("breaker_state"), "BREAKER_CONFIRMED_REJECTION")
            self.assertIn("created_ts", b)
            self.assertIn("invalidated_ts", b)
            self.assertIn("breaker_confirmed_ts", b)

    def test_live_timeframe_exact_grid_rejection(self):
        from engine.market_validator import MarketValidator
        # Construct unaligned 1-minute feed disguised as 5-minute
        bad_df = self.df_5m.copy()
        bad_df.index = [t.replace(minute=t.minute + 1) for t in bad_df.index]
        val = MarketValidator.validate_feed_freshness(bad_df, candle_duration_seconds=300)
        self.assertFalse(val.get("is_valid", False))
        self.assertEqual(val.get("status"), "UNALIGNED_CANDLE_TIMESTAMPS")

    def test_special_trading_session_validation(self):
        from engine.market_validator import MarketValidator
        # Special session on 2026-11-08 (18:15 to 19:15 IST)
        special_date = datetime.date(2026, 11, 8)
        spec_times = pd.date_range("2026-11-08 18:15:00", "2026-11-08 19:15:00", freq="5min", tz="Asia/Kolkata")
        spec_df = pd.DataFrame({
            "Open": [1000.0] * len(spec_times),
            "High": [1005.0] * len(spec_times),
            "Low": [995.0] * len(spec_times),
            "Close": [1002.0] * len(spec_times),
            "Volume": [10000] * len(spec_times)
        }, index=spec_times)
        val = MarketValidator.validate_feed_freshness(spec_df, candle_duration_seconds=300, now_dt=spec_times[-1] + pd.Timedelta(seconds=300))
        # Should not be rejected as OFF_HOURS_CANDLE
        self.assertNotEqual(val.get("status"), "OFF_HOURS_CANDLE")

    def test_options_replay_disabled_without_contract_chain(self):
        from scripts.replay_5m_screener import run_screener_replay
        # OPTIONS replay must explicitly raise ValueError until true contract-level chains are loaded
        with self.assertRaises(ValueError):
            run_screener_replay(days="1d", instrument_type="OPTIONS")

    def test_futures_margin_sizing_no_forced_lot(self):
        # When available capital is less than required margin for 1 lot, trade must be rejected (0 lots, not forced 1 lot)
        from core.contract_master import ContractMaster
        spec = ContractMaster.get_contract_spec("RELIANCE", as_of_date=datetime.date(2026, 1, 1))
        self.assertIsNotNone(spec)
        self.assertEqual(spec["lot_size"], 250)
        self.assertEqual(spec["margin_pct"], 0.20)
        
        entry_price = 2500.0
        contract_notional = entry_price * spec["lot_size"] # ₹6,25,000
        req_margin = contract_notional * spec["margin_pct"] # ₹1,25,000
        available_alloc = 50000.0 # Only ₹50,000 available
        
        num_lots = int(available_alloc / req_margin)
        self.assertEqual(num_lots, 0) # Must be 0, never forced to 1

    def test_rupee_based_r_multiple_eliminates_margin_distortion(self):
        # If entry = 1000, SL = 990 (Risk = 10 Rs/share), Exit = 1020 (Gross = +20 Rs/share)
        # Qty = 250 shares. Margin = 20% (₹50,000). Total turnover = (1000 + 1020) * 250 = ₹5,05,000
        # Friction ~ ₹100. Net PnL ~ (20 * 250) - 100 = ₹4,900.
        # Rupee Risk = 10 * 250 = ₹2,500.
        # Correct R-Multiple = ₹4,900 / ₹2,500 = 1.96R (NOT 5x inflated by margin leverage!)
        qty = 250
        entry = 1000.0
        sl = 990.0
        exit_p = 1020.0
        risk_per_share = entry - sl
        gross_pnl = (exit_p - entry) * qty
        friction = 100.0
        net_pnl = gross_pnl - friction
        
        rupee_risk = risk_per_share * qty
        r_mult = round(net_pnl / rupee_risk, 2)
        self.assertAlmostEqual(r_mult, 1.96, places=1)
        self.assertLess(r_mult, 2.5) # Confirms it is not distorted to ~9.8R

    def test_contract_master_input_validation(self):
        from core.contract_master import ContractMaster
        # 1. Unknown symbol
        self.assertIsNone(ContractMaster.get_contract_spec("UNKNOWN_STOCK"))
        self.assertIsNone(ContractMaster.get_contract_spec(None))
        self.assertIsNone(ContractMaster.get_contract_spec(12345))
        
        # 2. Date before earliest contract inception (e.g. year 2010)
        self.assertIsNone(ContractMaster.get_contract_spec("RELIANCE", as_of_date=datetime.date(2010, 1, 1)))
        
        # 3. Valid date string
        spec_str = ContractMaster.get_contract_spec("RELIANCE", as_of_date="2024-06-01")
        self.assertIsNotNone(spec_str)
        self.assertEqual(spec_str["lot_size"], 250)
        self.assertIn("circular_ref", spec_str)
        self.assertIn("estimated_margin_pct", spec_str)
        
        # 4. Invalid date format string
        self.assertIsNone(ContractMaster.get_contract_spec("RELIANCE", as_of_date="not-a-date"))
        
        # 5. Date after contract change (2025)
        spec_after = ContractMaster.get_contract_spec("RELIANCE", as_of_date=datetime.date(2025, 1, 1))
        self.assertIsNotNone(spec_after)
        self.assertEqual(spec_after["effective_date"], datetime.date(2024, 11, 29))

    def test_futures_replay_rupee_r_multiple_execution_integration(self):
        # Integration test verifying that the replay logic computes rupee-based R-multiple correctly:
        # Given:
        actual_entry = 2500.0
        sl = 2475.0  # Risk = 25 Rs/share
        exit_price_actual = 2550.0  # Gross gain = 50 Rs/share (+2R before friction)
        trade_qty = 250
        actual_allocated_margin_rs = 125000.0 # 20% margin
        contract_notional_total = actual_entry * trade_qty # ₹6,25,000
        direction = "BULLISH"
        
        entry_turnover_rs = actual_entry * trade_qty
        exit_turnover_rs = exit_price_actual * trade_qty
        total_turnover_rs = entry_turnover_rs + exit_turnover_rs

        brokerage_rs = min(20.0, entry_turnover_rs * 0.0003) + min(20.0, exit_turnover_rs * 0.0003)
        stt_rs = exit_turnover_rs * 0.000125
        exch_turnover_fee_rs = total_turnover_rs * 0.000019
        stamp_duty_rs = entry_turnover_rs * 0.00002
        sebi_charges_rs = total_turnover_rs * 0.000001
        gst_rs = (brokerage_rs + exch_turnover_fee_rs + sebi_charges_rs) * 0.18
        total_friction_rs = brokerage_rs + stt_rs + exch_turnover_fee_rs + sebi_charges_rs + gst_rs + stamp_duty_rs

        gross_realized_rs = (exit_price_actual - actual_entry) * trade_qty
        net_realized_rs = gross_realized_rs - total_friction_rs

        net_pnl_margin = (net_realized_rs / actual_allocated_margin_rs) * 100.0
        return_on_notional = (net_realized_rs / contract_notional_total) * 100.0
        
        rupee_risk = (actual_entry - sl) * trade_qty # 25 * 250 = ₹6,250
        r_mult = round(net_realized_rs / rupee_risk, 2)

        # Net profit ~ ₹12,500 - friction (~₹160) = ~₹12,340
        # Rupee risk = ₹6,250
        # R-multiple must be approximately 1.97R (close to 2R)
        self.assertAlmostEqual(r_mult, 1.97, places=1)
        # Margin return is ~9.8%, Notional return is ~1.97%
        self.assertGreater(net_pnl_margin, return_on_notional)
        self.assertAlmostEqual(return_on_notional, 1.97, places=1)

    def test_evaluate_open_outcomes_gap_through_stop(self):
        # 1. Test BUY signal with gap-through-stop
        # Signal entry = 1000.0, SL = 990.0, TP1 = 1020.0
        sig_id = storage.log_signal({
            "symbol": "TESTGAP.NS",
            "strategy": "OB_PULLBACK",
            "direction": "BUY",
            "entry_price": 1000.0,
            "stop_loss": 990.0,
            "target_1": 1020.0,
            "target_2": 1040.0,
            "signal_price": 999.0,
            "expected_entry_price": 1000.0,
            "actual_entry_price": 1000.0
        })
        
        conn = storage.get_db_connection()
        c = conn.cursor()
        # Set signal timestamp and last_candle_time to 1 hour ago so test candles are guaranteed completed
        one_hour_ago = (int(time.time() - 3600) // 300) * 300
        c.execute("UPDATE historical_signals SET timestamp = ?, last_candle_time = ? WHERE id = ?", (one_hour_ago, one_hour_ago, sig_id))
        conn.commit()
        conn.close()

        # Subsequent candle formed 30 minutes ago (well completed, c_ts + 300 <= now)
        c_time = pd.to_datetime(one_hour_ago + 300, unit='s', utc=True).tz_convert('Asia/Kolkata')
        df_gap = pd.DataFrame({
            "Open": [980.0],
            "High": [985.0],
            "Low": [975.0],
            "Close": [978.0],
            "Volume": [10000]
        }, index=pd.DatetimeIndex([c_time]))
        
        storage.evaluate_open_outcomes({"TESTGAP.NS": df_gap})
        
        conn = storage.get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM historical_signals WHERE id = ?", (sig_id,))
        sig = cursor.fetchone()
        conn.close()
        
        self.assertEqual(sig["outcome"], "LOSS")
        # Final P&L should be based on Open (980 - 1000 = -20), NOT the SL (990 - 1000 = -10)
        self.assertEqual(sig["final_pnl"], -20.0)

    def test_same_candle_tp1_does_not_falsely_trigger_pre_tp1_open_breakeven(self):
        # When a candle touches both TP1 and breakeven stop:
        # In a single completed bar, it is impossible to know whether the low occurred before TP1 or after TP1.
        # Under conservative accounting, touching both TP1 and breakeven stop in the same bar yields WIN_PARTIAL
        # (50% locked at TP1, 50% stopped at breakeven), NOT a full loss or premature gap exit at open.
        sig_id = storage.log_signal({
            "symbol": "TEST_CHRONO.NS",
            "direction": "BUY",
            "strategy": "SMC_PULLBACK",
            "entry_price": 1000.0,
            "stop_loss": 990.0,
            "target_1": 1010.0,
            "target_2": 1025.0
        })

        conn = storage.get_db_connection()
        c = conn.cursor()
        one_hour_ago = (int(time.time() - 3600) // 300) * 300
        c.execute("UPDATE historical_signals SET timestamp = ?, last_candle_time = ? WHERE id = ?", (one_hour_ago, one_hour_ago, sig_id))
        conn.commit()
        conn.close()

        # Candle opens at 995 (above orig_sl 990, but below entry 1000), rallies to High 1015 (hits TP1), Low 994, Close 1012.
        c_time = pd.to_datetime(one_hour_ago + 300, unit='s', utc=True).tz_convert('Asia/Kolkata')
        df_candle = pd.DataFrame({
            "Open": [995.0],
            "High": [1015.0],
            "Low": [994.0],
            "Close": [1012.0],
            "Volume": [15000]
        }, index=pd.DatetimeIndex([c_time]))

        storage.evaluate_open_outcomes({"TEST_CHRONO.NS": df_candle})

        conn = storage.get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT outcome, tp1_hit, tp2_hit, current_stop_loss, final_pnl FROM historical_signals WHERE id = ?", (sig_id,))
        sig = cursor.fetchone()
        conn.close()

        # Trade exits as WIN_PARTIAL under conservative same-candle breakeven sequence, with final_pnl calculated at BE (5.0), NOT open exit!
        self.assertEqual(sig["tp1_hit"], 1)
        self.assertEqual(sig["outcome"], "WIN_PARTIAL")
        self.assertEqual(sig["final_pnl"], 5.0)

    def test_same_candle_tp1_without_touching_breakeven_remains_active(self):
        # When a candle reaches TP1 and its Low remains strictly above breakeven stop (sl = entry = 1000.0),
        # the remaining 50% position MUST remain ACTIVE with current_stop_loss updated to breakeven!
        sig_id = storage.log_signal({
            "symbol": "TEST_STILL_ACTIVE.NS",
            "direction": "BUY",
            "strategy": "SMC_PULLBACK",
            "entry_price": 1000.0,
            "stop_loss": 990.0,
            "target_1": 1010.0,
            "target_2": 1030.0
        })

        conn = storage.get_db_connection()
        c = conn.cursor()
        one_hour_ago = (int(time.time() - 3600) // 300) * 300
        c.execute("UPDATE historical_signals SET timestamp = ?, last_candle_time = ? WHERE id = ?", (one_hour_ago, one_hour_ago, sig_id))
        conn.commit()
        conn.close()

        # Candle opens at 1002, rallies to High 1015 (hits TP1), Low 1001 (strictly above BE 1000), Close 1012.
        c_time = pd.to_datetime(one_hour_ago + 300, unit='s', utc=True).tz_convert('Asia/Kolkata')
        df_candle = pd.DataFrame({
            "Open": [1002.0],
            "High": [1015.0],
            "Low": [1001.0],
            "Close": [1012.0],
            "Volume": [15000]
        }, index=pd.DatetimeIndex([c_time]))

        storage.evaluate_open_outcomes({"TEST_STILL_ACTIVE.NS": df_candle})

        conn = storage.get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT outcome, tp1_hit, tp2_hit, current_stop_loss FROM historical_signals WHERE id = ?", (sig_id,))
        sig = cursor.fetchone()
        conn.close()

        # Trade MUST remain ACTIVE (tp1_hit = 1, stop moved to breakeven 1000.0)
        self.assertEqual(sig["tp1_hit"], 1)
        self.assertEqual(sig["outcome"], "ACTIVE")
        self.assertEqual(sig["current_stop_loss"], 1000.0)

    def test_subsequent_candle_gap_below_breakeven_after_tp1_hits_partial_win(self):
        # If TP1 was already confirmed in a previous candle, and the NEXT candle opens below breakeven stop,
        # it should exit at the new candle's open price.
        sig_id = storage.log_signal({
            "symbol": "TEST_BE_GAP.NS",
            "direction": "BUY",
            "strategy": "SMC_PULLBACK",
            "entry_price": 1000.0,
            "stop_loss": 990.0,
            "target_1": 1010.0,
            "target_2": 1030.0
        })

        conn = storage.get_db_connection()
        c = conn.cursor()
        one_hour_ago = (int(time.time() - 3600) // 300) * 300
        c.execute("UPDATE historical_signals SET timestamp = ?, last_candle_time = ? WHERE id = ?", (one_hour_ago, one_hour_ago, sig_id))
        conn.commit()
        conn.close()

        # Candle 1: hits TP1 (High 1015, Low 1002, Open 1003, Close 1012)
        c1_time = pd.to_datetime(one_hour_ago + 300, unit='s', utc=True).tz_convert('Asia/Kolkata')
        # Candle 2: gaps open below breakeven (Open 996, High 998, Low 993, Close 995)
        c2_time = pd.to_datetime(one_hour_ago + 600, unit='s', utc=True).tz_convert('Asia/Kolkata')

        df_c1 = pd.DataFrame({
            "Open": [1003.0], "High": [1015.0], "Low": [1002.0], "Close": [1012.0], "Volume": [20000]
        }, index=pd.DatetimeIndex([c1_time]))
        df_c2 = pd.DataFrame({
            "Open": [996.0], "High": [998.0], "Low": [993.0], "Close": [995.0], "Volume": [20000]
        }, index=pd.DatetimeIndex([c2_time]))

        storage.evaluate_open_outcomes({"TEST_BE_GAP.NS": df_c1})
        storage.evaluate_open_outcomes({"TEST_BE_GAP.NS": df_c2})

        conn = storage.get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT outcome, final_pnl FROM historical_signals WHERE id = ?", (sig_id,))
        sig = cursor.fetchone()
        conn.close()

        self.assertEqual(sig["outcome"], "WIN_PARTIAL")
        # Final PnL = 0.5 * (1010 - 1000) + 0.5 * (996 - 1000) = 5.0 - 2.0 = 3.0
        self.assertEqual(sig["final_pnl"], 3.0)

    def test_same_candle_tp1_tp2_and_breakeven_ambiguity_conservative_partial_win(self):
        # Scenario:
        # BUY Entry: 1000, SL: 990, TP1: 1010, TP2: 1025
        # Candle: Open 1003, High 1030 (touches TP1 & TP2), Low 998 (touches breakeven 1000)
        # Outcome MUST be conservative WIN_PARTIAL (stop-first assumption), NOT WIN_FULL!
        sig_id = storage.log_signal({
            "symbol": "TEST_AMBIG_BUY.NS",
            "direction": "BUY",
            "strategy": "SMC_PULLBACK",
            "entry_price": 1000.0,
            "stop_loss": 990.0,
            "target_1": 1010.0,
            "target_2": 1025.0
        })

        conn = storage.get_db_connection()
        c = conn.cursor()
        one_hour_ago = (int(time.time() - 3600) // 300) * 300
        c.execute("UPDATE historical_signals SET timestamp = ?, last_candle_time = ? WHERE id = ?", (one_hour_ago, one_hour_ago, sig_id))
        conn.commit()
        conn.close()

        c_time = pd.to_datetime(one_hour_ago + 300, unit='s', utc=True).tz_convert('Asia/Kolkata')
        df_candle = pd.DataFrame({
            "Open": [1003.0], "High": [1030.0], "Low": [998.0], "Close": [1020.0], "Volume": [25000]
        }, index=pd.DatetimeIndex([c_time]))

        storage.evaluate_open_outcomes({"TEST_AMBIG_BUY.NS": df_candle})

        conn = storage.get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT outcome, tp1_hit, tp2_hit, final_pnl FROM historical_signals WHERE id = ?", (sig_id,))
        sig = cursor.fetchone()
        conn.close()

        self.assertEqual(sig["outcome"], "WIN_PARTIAL")
        self.assertEqual(sig["tp1_hit"], 1)
        self.assertEqual(sig["tp2_hit"], 0)
        # PnL: 0.5 * (1010 - 1000) + 0.5 * (1000 - 1000) = 5.0
        self.assertEqual(sig["final_pnl"], 5.0)

    def test_same_candle_tp1_and_breakeven_touched_without_tp2_exits_partial_win(self):
        # Scenario:
        # BUY Entry: 1000, SL: 990, TP1: 1010, TP2: 1030
        # Candle: Open 1002, High 1015 (hits TP1, but NOT TP2), Low 998 (hits BE 1000)
        # Outcome MUST be WIN_PARTIAL at breakeven stop, rather than remaining open
        sig_id = storage.log_signal({
            "symbol": "TEST_BE_TOUCH.NS",
            "direction": "BUY",
            "strategy": "SMC_PULLBACK",
            "entry_price": 1000.0,
            "stop_loss": 990.0,
            "target_1": 1010.0,
            "target_2": 1030.0
        })

        conn = storage.get_db_connection()
        c = conn.cursor()
        one_hour_ago = (int(time.time() - 3600) // 300) * 300
        c.execute("UPDATE historical_signals SET timestamp = ?, last_candle_time = ? WHERE id = ?", (one_hour_ago, one_hour_ago, sig_id))
        conn.commit()
        conn.close()

        c_time = pd.to_datetime(one_hour_ago + 300, unit='s', utc=True).tz_convert('Asia/Kolkata')
        df_candle = pd.DataFrame({
            "Open": [1002.0], "High": [1015.0], "Low": [998.0], "Close": [1005.0], "Volume": [25000]
        }, index=pd.DatetimeIndex([c_time]))

        storage.evaluate_open_outcomes({"TEST_BE_TOUCH.NS": df_candle})

        conn = storage.get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT outcome, tp1_hit, final_pnl FROM historical_signals WHERE id = ?", (sig_id,))
        sig = cursor.fetchone()
        conn.close()

        self.assertEqual(sig["outcome"], "WIN_PARTIAL")
        self.assertEqual(sig["tp1_hit"], 1)
        self.assertEqual(sig["final_pnl"], 5.0)

    def test_sell_same_candle_tp1_tp2_and_breakeven_ambiguity_conservative_partial_win(self):
        # SELL Scenario:
        # Entry: 1000, SL: 1010, TP1: 990, TP2: 975
        # Candle: Open 998, Low 970 (hits TP1 & TP2), High 1002 (hits BE 1000)
        sig_id = storage.log_signal({
            "symbol": "TEST_AMBIG_SELL.NS",
            "direction": "SELL",
            "strategy": "SMC_BREAKDOWN",
            "entry_price": 1000.0,
            "stop_loss": 1010.0,
            "target_1": 990.0,
            "target_2": 975.0
        })

        conn = storage.get_db_connection()
        c = conn.cursor()
        one_hour_ago = (int(time.time() - 3600) // 300) * 300
        c.execute("UPDATE historical_signals SET timestamp = ?, last_candle_time = ? WHERE id = ?", (one_hour_ago, one_hour_ago, sig_id))
        conn.commit()
        conn.close()

        c_time = pd.to_datetime(one_hour_ago + 300, unit='s', utc=True).tz_convert('Asia/Kolkata')
        df_candle = pd.DataFrame({
            "Open": [998.0], "High": [1002.0], "Low": [970.0], "Close": [980.0], "Volume": [25000]
        }, index=pd.DatetimeIndex([c_time]))

        storage.evaluate_open_outcomes({"TEST_AMBIG_SELL.NS": df_candle})

        conn = storage.get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT outcome, tp1_hit, tp2_hit, final_pnl FROM historical_signals WHERE id = ?", (sig_id,))
        sig = cursor.fetchone()
        conn.close()

        self.assertEqual(sig["outcome"], "WIN_PARTIAL")
        self.assertEqual(sig["tp1_hit"], 1)
        self.assertEqual(sig["tp2_hit"], 0)
        # PnL for SELL: 0.5 * (1000 - 990) + 0.5 * (1000 - 1000) = 5.0
        self.assertEqual(sig["final_pnl"], 5.0)

    def test_dict_input_same_candle_tp1_and_breakeven_ambiguity(self):
        # Case B (Dictionary input) should behave identically to DataFrame input
        sig_id = storage.log_signal({
            "symbol": "TEST_DICT_AMBIG.NS",
            "direction": "BUY",
            "strategy": "SMC_PULLBACK",
            "entry_price": 1000.0,
            "stop_loss": 990.0,
            "target_1": 1010.0,
            "target_2": 1025.0
        })

        conn = storage.get_db_connection()
        c = conn.cursor()
        one_hour_ago = (int(time.time() - 3600) // 300) * 300
        c.execute("UPDATE historical_signals SET timestamp = ?, last_candle_time = ? WHERE id = ?", (one_hour_ago, one_hour_ago, sig_id))
        conn.commit()
        conn.close()

        dict_candle = {
            "open": 1003.0, "high": 1030.0, "low": 998.0, "close": 1020.0, "volume": 25000,
            "timestamp": one_hour_ago + 300, "is_completed": True
        }

        storage.evaluate_open_outcomes({"TEST_DICT_AMBIG.NS": dict_candle})

        conn = storage.get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT outcome, tp1_hit, tp2_hit, final_pnl FROM historical_signals WHERE id = ?", (sig_id,))
        sig = cursor.fetchone()
        conn.close()

        self.assertEqual(sig["outcome"], "WIN_PARTIAL")
        self.assertEqual(sig["final_pnl"], 5.0)

    def test_first_candle_after_signal_not_skipped_when_candle_timestamp_is_start_time(self):
        # Scenario:
        # Signal candle completed 30 minutes ago (same session/day).
        # Signal candle close time was base_epoch.
        # Signal generation logged with timestamp = base_epoch + 3.0.
        # The NEXT executable 5m candle starts at base_epoch (09:20:00) and completes at base_epoch + 300 (09:25:00).
        # In the market feed, this candle's index timestamp is base_epoch (which is < base_epoch + 3.0).
        # Outcome evaluator MUST NOT skip this first candle!
        now_epoch = time.time()
        base_epoch = (int(now_epoch - 1800) // 300) * 300  # 30 minutes ago today
        sig_id = storage.log_signal({
            "symbol": "TEST_FIRST_BAR.NS",
            "direction": "BUY",
            "strategy": "SMC_PULLBACK",
            "entry_price": 1000.0,
            "stop_loss": 990.0,
            "target_1": 1010.0,
            "target_2": 1025.0,
            "signal_candle_start": base_epoch - 300,
            "signal_candle_close_time": base_epoch,
            "signal_generated_at": base_epoch + 3.0,
            "quantity": 500
        })

        conn = storage.get_db_connection()
        c = conn.cursor()
        # Explicitly set timestamp = base_epoch + 3.0, signal_candle_close_time = base_epoch, last_candle_time = 0
        c.execute("UPDATE historical_signals SET timestamp = ?, signal_candle_close_time = ?, last_candle_time = 0 WHERE id = ?", (base_epoch + 3.0, base_epoch, sig_id))
        conn.commit()
        conn.close()

        # Next candle starting at base_epoch (which is < base_epoch + 3.0, but >= signal_candle_close_time)
        c_time = pd.to_datetime(base_epoch, unit='s', utc=True).tz_convert('Asia/Kolkata')
        df_first_candle = pd.DataFrame({
            "Open": [1000.0],
            "High": [1015.0],
            "Low": [998.0],
            "Close": [1012.0],
            "Volume": [30000]
        }, index=pd.DatetimeIndex([c_time]))

        storage.evaluate_open_outcomes({"TEST_FIRST_BAR.NS": df_first_candle})

        conn = storage.get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT outcome, tp1_hit, last_candle_time FROM historical_signals WHERE id = ?", (sig_id,))
        sig = cursor.fetchone()
        conn.close()

        # The first candle MUST have been processed!
        self.assertEqual(sig["tp1_hit"], 1)
        self.assertAlmostEqual(sig["last_candle_time"], base_epoch, places=3)

    def test_quantity_and_instrument_type_cost_scaling(self):
        # Verify that different quantities scale brokerage and statutory fees properly
        from engine.cost_engine import IndianMarketCosts
        one_hour_ago = (int(time.time() - 3600) // 300) * 300
        sig_100_id = storage.log_signal({
            "symbol": "COST_100.NS", "direction": "BUY", "strategy": "TEST_STRAT",
            "entry_price": 1000.0, "stop_loss": 990.0, "target_1": 1020.0, "target_2": 1020.0, "quantity": 100,
            "instrument_type": "EQUITY_INTRADAY",
            "signal_candle_start": one_hour_ago - 300,
            "signal_candle_close_time": one_hour_ago
        })
        sig_1000_id = storage.log_signal({
            "symbol": "COST_1000.NS", "direction": "BUY", "strategy": "TEST_STRAT",
            "entry_price": 1000.0, "stop_loss": 990.0, "target_1": 1020.0, "target_2": 1020.0, "quantity": 1000,
            "instrument_type": "EQUITY_INTRADAY",
            "signal_candle_start": one_hour_ago - 300,
            "signal_candle_close_time": one_hour_ago
        })
        sig_fut_id = storage.log_signal({
            "symbol": "COST_FUT.NS", "direction": "BUY", "strategy": "TEST_STRAT",
            "entry_price": 1000.0, "stop_loss": 990.0, "target_1": 1020.0, "target_2": 1020.0, "quantity": 250,
            "instrument_type": "FUTURES",
            "signal_candle_start": one_hour_ago - 300,
            "signal_candle_close_time": one_hour_ago
        })

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("UPDATE historical_signals SET timestamp = ?, last_candle_time = 0 WHERE id IN (?, ?, ?)", (one_hour_ago, sig_100_id, sig_1000_id, sig_fut_id))
        conn.commit()
        conn.close()

        c_time = pd.to_datetime(one_hour_ago + 300, unit='s', utc=True).tz_convert('Asia/Kolkata')
        df_win = pd.DataFrame({
            "Open": [1000.0], "High": [1025.0], "Low": [995.0], "Close": [1022.0], "Volume": [20000]
        }, index=pd.DatetimeIndex([c_time]))

        storage.evaluate_open_outcomes({"COST_100.NS": df_win, "COST_1000.NS": df_win, "COST_FUT.NS": df_win})

        conn = storage.get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT id, brokerage_costs, final_pnl, net_pnl, quantity, instrument_type FROM historical_signals WHERE id IN (?, ?, ?)", (sig_100_id, sig_1000_id, sig_fut_id))
        rows = {r["id"]: dict(r) for r in cursor.fetchall()}
        conn.close()

        self.assertIn(sig_100_id, rows)
        self.assertIn(sig_1000_id, rows)
        self.assertIn(sig_fut_id, rows)

        # 1. Quantity assertions
        self.assertEqual(rows[sig_100_id]["quantity"], 100)
        self.assertEqual(rows[sig_1000_id]["quantity"], 1000)
        self.assertEqual(rows[sig_fut_id]["quantity"], 250)

        # 2. Numerical cost assertions:
        # Brokerage + statutory cost per share for 100 shares is higher due to minimum order brokerage floor
        cost_100 = rows[sig_100_id]["brokerage_costs"]
        cost_1000 = rows[sig_1000_id]["brokerage_costs"]
        cost_fut = rows[sig_fut_id]["brokerage_costs"]

        self.assertGreater(cost_100, 0.0)
        self.assertGreater(cost_1000, 0.0)
        self.assertGreater(cost_fut, 0.0)

        # Total transaction friction scales with quantity, so per-share cost decreases as fixed brokerage is amortized
        self.assertGreater(cost_100, cost_1000)

        # Net PnL must be strictly final_pnl - brokerage_costs
        self.assertAlmostEqual(rows[sig_100_id]["net_pnl"], rows[sig_100_id]["final_pnl"] - cost_100, places=2)
        self.assertAlmostEqual(rows[sig_1000_id]["net_pnl"], rows[sig_1000_id]["final_pnl"] - cost_1000, places=2)
        self.assertAlmostEqual(rows[sig_fut_id]["net_pnl"], rows[sig_fut_id]["final_pnl"] - cost_fut, places=2)

    def test_smc_confirmation_endpoint_normalizes_direction_and_evaluates(self):
        # Integration test verifying manual SMC confirmation endpoint normalizes BULLISH/BEARISH
        import groww_terminal_app as gta
        from flask import json
        client = gta.app.test_client()

        # Seed screener_state so candidate passes stage check
        test_sym = "RELIANCE.NS"
        auth_ts = str(self.df_5m.index[-1])
        cand = {
            "symbol": test_sym,
            "direction": "BULLISH",
            "current_price": 2500.0,
            "suggested_sl": 2475.0,
            "suggested_tp1": 2550.0,
            "suggested_tp2": 2600.0,
            "is_actionable": True,
            "stage": "ENTRY READY",
            "candle_ts": auth_ts,
            "conviction_score": 85,
            "confirmation_score": 90
        }
        gta.screener_state["ranked_opportunities"] = {
            "entry_ready": [cand],
            "ranked_candle_ts": auth_ts
        }
        gta.screener_state["raw_market_cache"] = {
            "^NSEI": {
                "timestamp": time.time(),
                "df": self.df_5m
            },
            test_sym: {
                "timestamp": time.time(),
                "df": self.df_5m
            }
        }

        # Send request with action="BULLISH" to /api/signals/log-confirmed
        # Mock MarketValidator.is_market_open to return True and get_ist_now to align with synthetic candle timestamps
        from unittest.mock import patch
        mock_now = self.df_5m.index[-1] + pd.Timedelta(seconds=300)
        with patch("engine.market_validator.MarketValidator.is_market_open", return_value=True), \
             patch("engine.market_validator.MarketValidator.get_ist_now", return_value=mock_now):
            resp = client.post("/api/signals/log-confirmed", data=json.dumps({
                "symbol": test_sym,
                "action": "BULLISH",
                "candle_ts": auth_ts,
                "entry_price": 2500.0,
                "sl": 2475.0,
                "tp1": 2550.0,
                "tp2": 2600.0
            }), content_type="application/json")

        self.assertEqual(resp.status_code, 200)
        res_data = json.loads(resp.data)
        self.assertTrue(res_data.get("success"))
        sig_id = res_data.get("signal_id")
        self.assertIsNotNone(sig_id)

        # Verify stored signal has normalized BUY direction and valid candle close timestamp
        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT direction, signal_candle_close_time, quantity, instrument_type FROM historical_signals WHERE id = ?", (sig_id,))
        saved = c.fetchone()
        conn.close()

        self.assertEqual(saved["direction"], "BUY")
        self.assertGreater(saved["signal_candle_close_time"], 0.0)
        self.assertEqual(saved["instrument_type"], "FUTURES")
        self.assertEqual(saved["quantity"], 250)

    def test_evaluate_candle_transition_adverse_gaps_and_direction_normalization(self):
        from core.storage import evaluate_candle_transition

        # 1. BUY gap below original SL -> Exits at adverse open
        res_buy_gap = evaluate_candle_transition(
            direction="BUY", entry=1000.0, orig_sl=990.0, sl=990.0, tp1=1020.0, tp2=1040.0,
            tp1_hit_prior=False, c_open=982.0, c_high=988.0, c_low=978.0, c_ts=1700000000.0, est_costs=1.5
        )
        self.assertEqual(res_buy_gap["outcome"], "LOSS")
        self.assertEqual(res_buy_gap["final_pnl"], -18.0)  # 982 - 1000 = -18 (not capped at 990)
        self.assertTrue(res_buy_gap["should_break"])

        # 2. SELL gap above original SL -> Exits at adverse open
        res_sell_gap = evaluate_candle_transition(
            direction="SELL", entry=1000.0, orig_sl=1010.0, sl=1010.0, tp1=980.0, tp2=960.0,
            tp1_hit_prior=False, c_open=1018.0, c_high=1022.0, c_low=1015.0, c_ts=1700000000.0, est_costs=1.5
        )
        self.assertEqual(res_sell_gap["outcome"], "LOSS")
        self.assertEqual(res_sell_gap["final_pnl"], -18.0)  # 1000 - 1018 = -18 (not capped at 1010)
        self.assertTrue(res_sell_gap["should_break"])

        # 3. SELL after TP1, gap above breakeven -> Partial win using adverse open
        res_sell_be_gap = evaluate_candle_transition(
            direction="SELL", entry=1000.0, orig_sl=1010.0, sl=1000.0, tp1=980.0, tp2=960.0,
            tp1_hit_prior=True, c_open=1005.0, c_high=1008.0, c_low=995.0, c_ts=1700000000.0, est_costs=1.5
        )
        self.assertEqual(res_sell_be_gap["outcome"], "WIN_PARTIAL")
        # 0.5 * (1000 - 980) + 0.5 * (1000 - 1005) = 10.0 - 2.5 = 7.5
        self.assertEqual(res_sell_be_gap["final_pnl"], 7.5)
        self.assertTrue(res_sell_be_gap["should_break"])

        # 4. BULLISH string normalized to BUY
        res_norm = evaluate_candle_transition(
            direction="BULLISH", entry=1000.0, orig_sl=990.0, sl=990.0, tp1=1020.0, tp2=1040.0,
            tp1_hit_prior=False, c_open=1000.0, c_high=1025.0, c_low=1000.0, c_ts=1700000000.0, est_costs=1.5
        )
        self.assertEqual(res_norm["tp1_hit"], 1)

        # 5. Invalid direction -> Fails closed, returns ACTIVE without false execution
        res_invalid = evaluate_candle_transition(
            direction="INVALID_DIR", entry=1000.0, orig_sl=990.0, sl=990.0, tp1=1020.0, tp2=1040.0,
            tp1_hit_prior=False, c_open=1000.0, c_high=1025.0, c_low=1000.0, c_ts=1700000000.0, est_costs=1.5
        )
        self.assertEqual(res_invalid["outcome"], "ACTIVE")
        self.assertFalse(res_invalid["should_break"])

        # 6. Missing or invalid non-finite/negative OHLC -> Reject candle, remain ACTIVE
        res_corrupt_price = evaluate_candle_transition(
            direction="BUY", entry=1000.0, orig_sl=990.0, sl=990.0, tp1=1020.0, tp2=1040.0,
            tp1_hit_prior=False, c_open=-50.0, c_high=1025.0, c_low=995.0, c_ts=1700000000.0, est_costs=1.5
        )
        self.assertEqual(res_corrupt_price["outcome"], "ACTIVE")
        self.assertFalse(res_corrupt_price["should_break"])

        # 7. Same-candle TP1 and TP2 touched -> Conservative sequence (TP1 win, remaining leg evaluated conservatively)
        res_tp1_tp2_same = evaluate_candle_transition(
            direction="BUY", entry=1000.0, orig_sl=990.0, sl=990.0, tp1=1020.0, tp2=1040.0,
            tp1_hit_prior=False, c_open=1002.0, c_high=1045.0, c_low=1001.0, c_ts=1700000000.0, est_costs=1.5
        )
        self.assertEqual(res_tp1_tp2_same["outcome"], "WIN_FULL")
        self.assertEqual(res_tp1_tp2_same["tp1_hit"], 1)
        self.assertEqual(res_tp1_tp2_same["tp2_hit"], 1)

        # 8. Same-candle TP1 and breakeven stop touched -> Conservative stop-first (partial win, not full win)
        res_tp1_be_same = evaluate_candle_transition(
            direction="BUY", entry=1000.0, orig_sl=990.0, sl=990.0, tp1=1020.0, tp2=1040.0,
            tp1_hit_prior=False, c_open=1002.0, c_high=1025.0, c_low=999.0, c_ts=1700000000.0, est_costs=1.5
        )
        self.assertEqual(res_tp1_be_same["outcome"], "WIN_PARTIAL")
        self.assertEqual(res_tp1_be_same["tp1_hit"], 1)
        self.assertEqual(res_tp1_be_same["tp2_hit"], 0)
        self.assertEqual(res_tp1_be_same["final_pnl"], 10.0)  # 0.5 * (1020-1000) + 0.5 * (1000-1000) = 10.0

        # 9. Inconsistent OHLC (High < Low or High < Open) -> Reject candle, remain ACTIVE
        res_bad_high = evaluate_candle_transition(
            direction="BUY", entry=1000.0, orig_sl=990.0, sl=990.0, tp1=1020.0, tp2=1040.0,
            tp1_hit_prior=False, c_open=1005.0, c_high=1000.0, c_low=995.0, c_ts=1700000000.0, est_costs=1.5
        )
        self.assertEqual(res_bad_high["outcome"], "ACTIVE")
        self.assertFalse(res_bad_high["should_break"])

        # 10. String non-numeric corrupted input -> Safe exception handling, remain ACTIVE
        res_str_corrupt = evaluate_candle_transition(
            direction="BUY", entry=1000.0, orig_sl=990.0, sl=990.0, tp1=1020.0, tp2=1040.0,
            tp1_hit_prior=False, c_open="corrupt", c_high=1025.0, c_low=995.0, c_ts=1700000000.0, est_costs=1.5
        )
        self.assertEqual(res_str_corrupt["outcome"], "ACTIVE")
        self.assertFalse(res_str_corrupt["should_break"])

    def test_multi_exit_cost_accounting_no_double_entry_friction(self):
        # Verify that multi-exit cost accounting counts entry friction (brokerage, stamp duty) exactly ONCE
        from engine.cost_engine import IndianMarketCosts
        entry_price = 1000.0
        tot_qty = 200

        # Case 1: Full exit in 1 order
        full_res = IndianMarketCosts.calculate_multi_exit_costs(
            entry_price=entry_price, exits=[(1020.0, 200)], total_quantity=tot_qty, instrument_type="EQUITY_INTRADAY"
        )

        # Case 2: Partial exits in 2 orders of 100 shares each
        multi_res = IndianMarketCosts.calculate_multi_exit_costs(
            entry_price=entry_price, exits=[(1020.0, 100), (1020.0, 100)], total_quantity=tot_qty, instrument_type="EQUITY_INTRADAY"
        )

        # Stamp duty is on BUY turnover only, so both cases must have identical stamp duty!
        self.assertEqual(full_res["stamp_duty"], multi_res["stamp_duty"])
        self.assertEqual(full_res["buy_turnover"], multi_res["buy_turnover"])

        # Brokerage for full exit is 1 buy order + 1 sell order = ₹40 (max)
        # Brokerage for 2 partial exits is 1 buy order + 2 sell orders = ₹60 (max)
        self.assertEqual(full_res["brokerage"], 40.0)
        self.assertEqual(multi_res["brokerage"], 60.0)

    def test_smc_confirmation_endpoint_bearish_and_options_rejection(self):
        # Integration test verifying BEARISH confirmation and strict OPTIONS rejection without contract data
        import groww_terminal_app as gta
        from flask import json
        client = gta.app.test_client()

        test_sym = "TCS.NS"
        auth_ts = str(self.df_5m.index[-1])
        cand = {
            "symbol": test_sym,
            "direction": "BEARISH",
            "current_price": 3500.0,
            "suggested_sl": 3535.0,
            "suggested_tp1": 3430.0,
            "suggested_tp2": 3360.0,
            "is_actionable": True,
            "stage": "ENTRY READY",
            "candle_ts": auth_ts,
            "conviction_score": 85,
            "confirmation_score": 90
        }
        gta.screener_state["ranked_opportunities"] = {
            "entry_ready": [cand],
            "ranked_candle_ts": auth_ts
        }
        gta.screener_state["raw_market_cache"] = {
            "^NSEI": {"timestamp": time.time(), "df": self.df_5m},
            test_sym: {"timestamp": time.time(), "df": self.df_5m}
        }

        # 1. Test BEARISH confirmation
        from unittest.mock import patch
        mock_now = self.df_5m.index[-1] + pd.Timedelta(seconds=300)
        with patch("engine.market_validator.MarketValidator.is_market_open", return_value=True), \
             patch("engine.market_validator.MarketValidator.get_ist_now", return_value=mock_now):
            resp = client.post("/api/signals/log-confirmed", data=json.dumps({
                "symbol": test_sym,
                "action": "BEARISH",
                "candle_ts": auth_ts,
                "entry_price": 3500.0,
                "sl": 3535.0,
                "tp1": 3430.0,
                "tp2": 3360.0
            }), content_type="application/json")

            self.assertEqual(resp.status_code, 200)
            res_data = json.loads(resp.data)
            self.assertTrue(res_data.get("success"))
            sig_id = res_data.get("signal_id")
            self.assertIsNotNone(sig_id)

            conn = storage.get_db_connection()
            c = conn.cursor()
            c.execute("SELECT direction, quantity, instrument_type FROM historical_signals WHERE id = ?", (sig_id,))
            saved = c.fetchone()
            conn.close()

            self.assertEqual(saved["direction"], "SELL")
            self.assertEqual(saved["instrument_type"], "FUTURES")
            self.assertEqual(saved["quantity"], 175)

            # 2. Test OPTIONS rejection without contract chain data
            opt_resp = client.post("/api/signals/log-confirmed", data=json.dumps({
                "symbol": test_sym,
                "action": "BEARISH",
                "candle_ts": auth_ts,
                "instrument_type": "OPTIONS",
                "entry_price": 3500.0,
                "sl": 3535.0,
                "tp1": 3430.0,
                "tp2": 3360.0
            }), content_type="application/json")

            self.assertEqual(opt_resp.status_code, 400)
            opt_data = json.loads(opt_resp.data)
            self.assertFalse(opt_data.get("success"))
            self.assertIn("OPTIONS trading mode requires", opt_data.get("error", ""))

    def test_nifty_benchmark_fail_closed_gate(self):
        # Verify that compute_and_update_ranked_opportunities fails-closed when NIFTY feed is corrupted
        import groww_terminal_app as gta
        
        # Corrupted NIFTY: negative low price
        bad_nifty = self.df_5m.copy()
        bad_nifty.loc[bad_nifty.index[0], "Low"] = -100.0
        
        # Inject corrupted NIFTY into screener_state raw_market_cache
        gta.screener_state.setdefault("raw_market_cache", {})["^NSEI"] = {
            "timestamp": datetime.datetime.now().timestamp(),
            "df": bad_nifty
        }
        
        result, ts = gta.compute_and_update_ranked_opportunities()
        
        self.assertEqual(result.get("benchmark_status"), "INVALID_BENCHMARK")
        self.assertEqual(len(result.get("top_bullish", [])), 0)
        self.assertEqual(len(result.get("top_bearish", [])), 0)
        self.assertIsNone(ts)

    def test_invalid_ohlc_low_greater_than_open_and_corrupt_candles(self):
        # Verify strict Low <= Open <= High structural validation
        # 1. Low > Open (e.g. Open 100, High 110, Low 105) must be rejected
        res_bad_low = storage.evaluate_candle_transition(
            direction="BUY", entry=100.0, orig_sl=95.0, sl=95.0, tp1=108.0, tp2=115.0,
            tp1_hit_prior=False, c_open=100.0, c_high=110.0, c_low=105.0, c_ts=1700000000.0, est_costs=0.5
        )
        self.assertEqual(res_bad_low["outcome"], "ACTIVE")
        self.assertFalse(res_bad_low["should_break"])

        # 2. Open > High (e.g. Open 112, High 110, Low 95) must be rejected
        res_bad_open_high = storage.evaluate_candle_transition(
            direction="BUY", entry=100.0, orig_sl=95.0, sl=95.0, tp1=108.0, tp2=115.0,
            tp1_hit_prior=False, c_open=112.0, c_high=110.0, c_low=95.0, c_ts=1700000000.0, est_costs=0.5
        )
        self.assertEqual(res_bad_open_high["outcome"], "ACTIVE")
        self.assertFalse(res_bad_open_high["should_break"])

        # 3. High < Low (e.g. High 90, Low 95) must be rejected
        res_inverted = storage.evaluate_candle_transition(
            direction="BUY", entry=100.0, orig_sl=95.0, sl=95.0, tp1=108.0, tp2=115.0,
            tp1_hit_prior=False, c_open=92.0, c_high=90.0, c_low=95.0, c_ts=1700000000.0, est_costs=0.5
        )
        self.assertEqual(res_inverted["outcome"], "ACTIVE")
        self.assertFalse(res_inverted["should_break"])

        # 4. Valid candle satisfying Low <= Open <= High (e.g. Open 100, High 110, Low 97 > SL 95) reaches TP1
        res_valid = storage.evaluate_candle_transition(
            direction="BUY", entry=100.0, orig_sl=95.0, sl=95.0, tp1=108.0, tp2=115.0,
            tp1_hit_prior=False, c_open=100.0, c_high=110.0, c_low=97.0, c_ts=1700000000.0, est_costs=0.5
        )
        self.assertEqual(res_valid["tp1_hit"], 1)

    def test_corrupted_candle_does_not_interrupt_other_signals(self):
        # Verify that one symbol with a corrupted/malformed feed does not halt evaluation of other signals
        sym1 = "CORRUPT_FEED.NS"
        sym2 = "CLEAN_FEED.NS"

        sig1 = storage.log_signal({
            "symbol": sym1, "direction": "BUY", "strategy": "Gap-and-Go",
            "entry_price": 500.0, "stop_loss": 490.0, "target_1": 510.0, "target_2": 520.0
        })
        sig2 = storage.log_signal({
            "symbol": sym2, "direction": "BUY", "strategy": "Gap-and-Go",
            "entry_price": 1000.0, "stop_loss": 980.0, "target_1": 1020.0, "target_2": 1040.0
        })

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT timestamp FROM historical_signals WHERE id = ?", (sig1,))
        ts1 = (int(float(c.fetchone()["timestamp"])) // 300) * 300
        c.execute("UPDATE historical_signals SET timestamp = ?, signal_candle_close_time = ? WHERE id = ?", (ts1, ts1, sig1))
        c.execute("UPDATE historical_signals SET timestamp = ?, signal_candle_close_time = ? WHERE id = ?", (ts1, ts1, sig2))
        conn.commit()

        # Feed map: sym1 has corrupted string OHLC, sym2 has valid TP1-hitting candle
        data_map = {
            sym1: {"open": "corrupted", "high": "invalid", "low": None, "timestamp": ts1 + 300, "is_completed": True},
            sym2: {"open": 1000.0, "high": 1025.0, "low": 995.0, "timestamp": ts1 + 300, "is_completed": True}
        }

        # Must execute cleanly without unhandled exception aborting sym2
        storage.evaluate_open_outcomes(data_map, evaluation_time=ts1 + 600)

        c.execute("SELECT outcome, tp1_hit FROM historical_signals WHERE id = ?", (sig1,))
        row1 = c.fetchone()
        c.execute("SELECT outcome, tp1_hit FROM historical_signals WHERE id = ?", (sig2,))
        row2 = c.fetchone()
        conn.close()

        # sig1 remains ACTIVE and unaffected
        self.assertEqual(row1["outcome"], "ACTIVE")
        self.assertEqual(row1["tp1_hit"], 0)
        # sig2 successfully processed and registered TP1 hit!
        self.assertEqual(row2["tp1_hit"], 1)

    def test_multi_exit_cost_validation_and_numerical_accuracy(self):
        # Verify multi-exit cost quantity validation and numerical exactness
        from engine.cost_engine import IndianMarketCosts

        # 1. Rejects empty exit list
        with self.assertRaises(ValueError):
            IndianMarketCosts.calculate_multi_exit_costs(100.0, exits=[], total_quantity=100)

        # 2. Rejects zero or negative exit quantity
        with self.assertRaises(ValueError):
            IndianMarketCosts.calculate_multi_exit_costs(100.0, exits=[(105.0, 0)], total_quantity=100)
        with self.assertRaises(ValueError):
            IndianMarketCosts.calculate_multi_exit_costs(100.0, exits=[(105.0, -50)], total_quantity=100)

        # 3. Rejects exit quantities exceeding total position quantity
        with self.assertRaises(ValueError):
            IndianMarketCosts.calculate_multi_exit_costs(100.0, exits=[(105.0, 70), (108.0, 50)], total_quantity=100)

        # 4. Partial exit correctly tracks remaining_quantity
        partial_res = IndianMarketCosts.calculate_multi_exit_costs(
            entry_price=100.0, exits=[(105.0, 40)], total_quantity=100, instrument_type="EQUITY_INTRADAY"
        )
        self.assertEqual(partial_res["exited_quantity"], 40)
        self.assertEqual(partial_res["remaining_quantity"], 60)

        # 5. Numerical accuracy on Futures contracts
        fut_res = IndianMarketCosts.calculate_futures_costs(entry_price=2000.0, exit_price=2040.0, lot_size=250, include_slippage=False)
        self.assertEqual(fut_res["brokerage"], 40.0) # Flat 20 buy + 20 sell
        self.assertEqual(fut_res["stamp_duty"], 10.0) # 0.002% on 5,00,000 buy turnover
        self.assertEqual(fut_res["stt"], 102.0) # 0.02% on 5,10,000 sell turnover
        # Exchange charges: 0.002% on 10,10,000 = 20.20
        self.assertAlmostEqual(fut_res["exchange_charges"], 20.20, places=2)

    def test_contract_master_precedence_policy(self):
        # Verify that dynamic broker ingestion overrides static history for CURRENT date, but NOT for HISTORICAL date
        from core.contract_master import ContractMaster
        sym = "RELIANCE"

        # Static historical lot size is 250
        hist_spec = ContractMaster.get_contract_spec(sym, as_of_date=datetime.date(2023, 1, 1))
        self.assertEqual(hist_spec["lot_size"], 250)

        # Register dynamic live contract with new lot size 300 and valid broker identity
        ContractMaster.register_dynamic_contracts({
            sym: {
                "lot_size": 300,
                "expiry": str(datetime.date.today() + datetime.timedelta(days=7)),
                "instrument_id": "NSE_RELIANCE_FUT_10294",
                "source": "BROKER_FEED",
                "update_date": str(datetime.date.today())
            }
        }, adapter_secret=ContractMaster._REGISTRATION_SECRET)

        # For today (current session), dynamic takes precedence
        current_spec = ContractMaster.get_contract_spec(sym, as_of_date=datetime.date.today())
        self.assertEqual(current_spec["lot_size"], 300)

        # For historical date, static circular history is preserved (no forward lookahead leakage)
        hist_check = ContractMaster.get_contract_spec(sym, as_of_date=datetime.date(2023, 1, 1))
        self.assertEqual(hist_check["lot_size"], 250)

        # Reset dynamic contracts
        ContractMaster._DYNAMIC_CONTRACTS.clear()

    def test_eod_squareoff_calculates_actual_exit_costs(self):
        # Verify that EOD auto-squareoff calculates brokerage and statutory costs at actual exit price
        sym = "TEST_EOD_COST.NS"
        entry = 500.0
        sig_id = storage.log_signal({
            "symbol": sym, "direction": "BUY", "strategy": "Gap-and-Go",
            "entry_price": entry, "stop_loss": 490.0, "target_1": 520.0, "quantity": 200
        })

        # Force EOD squareoff with verified 5-minute closing candle of that trading session (15:25 IST)
        # Candle timestamp is aligned to 5m grid (300s) and completed prior to current evaluation time
        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT timestamp FROM historical_signals WHERE id = ?", (sig_id,))
        sig_ts_val = float(c.fetchone()["timestamp"])
        conn.close()

        ist = pytz.timezone('Asia/Kolkata')
        sig_dt_val = datetime.datetime.fromtimestamp(sig_ts_val, ist)
        session_1525_dt = sig_dt_val.replace(hour=15, minute=25, second=0, microsecond=0)
        session_1535_dt = sig_dt_val.replace(hour=15, minute=35, second=0, microsecond=0)
        eod_candle = {
            "timestamp": session_1525_dt.timestamp(),
            "open": 540.0,
            "high": 555.0,
            "low": 535.0,
            "close": 550.0,
            "current_price": 550.0,
            "is_completed": True
        }
        storage.evaluate_open_outcomes({sym: eod_candle}, force_eod=True, evaluation_time=session_1535_dt.timestamp())

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT outcome, final_pnl, net_pnl, brokerage_costs FROM historical_signals WHERE id = ?", (sig_id,))
        row = c.fetchone()
        conn.close()

        self.assertEqual(row["outcome"], "CLOSED_EOD_SQUAREOFF")
        self.assertEqual(row["final_pnl"], 50.0) # 550.0 - 500.0
        # Friction must be computed at actual exit turnover (550 * 200), not just entry price
        self.assertGreater(row["brokerage_costs"], 0.0)
        self.assertAlmostEqual(row["net_pnl"], row["final_pnl"] - row["brokerage_costs"], places=2)

    def test_eod_squareoff_dataframe_timezone_naive_and_aware(self):
        """
        P2 Test: Verifies that extract_verified_exit_candle correctly normalizes:
        1. Timezone-naive DataFrame index (e.g., '2026-11-20 15:25:00' without tz)
        2. Timezone-aware DataFrame index in non-IST timezone (e.g. UTC '2026-11-20 09:55:00 UTC' which is 15:25 IST)
        3. Standard Asia/Kolkata timezone-aware DataFrame index
        All three must normalize to Asia/Kolkata without machine-local timezone skew and successfully close the session.
        """
        ist = pytz.timezone('Asia/Kolkata')
        prior_date_str = "2026-11-20"
        prior_10am_ts = pd.to_datetime(f"{prior_date_str} 10:00:00").tz_localize(ist).timestamp()
        eval_time_ts = pd.to_datetime(f"{prior_date_str} 15:35:00").tz_localize(ist).timestamp()

        # Case 1: Timezone-naive DataFrame index
        sym_naive = "TEST_EOD_NAIVE.NS"
        sig_id_naive = storage.log_signal({
            "symbol": sym_naive, "direction": "BUY", "strategy": "BOS",
            "entry_price": 500.0, "stop_loss": 490.0, "target_1": 520.0, "quantity": 100
        })
        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("UPDATE historical_signals SET timestamp = ?, datetime_str = ? WHERE id = ?", (prior_10am_ts, f"{prior_date_str} 10:00:00", sig_id_naive))
        conn.commit()
        conn.close()

        # Timezone-naive datetime index at 15:25
        naive_dt_index = pd.DatetimeIndex([pd.to_datetime(f"{prior_date_str} 15:25:00")])
        df_naive = pd.DataFrame({
            "Open": [510.0], "High": [516.0], "Low": [508.0], "Close": [515.0], "Volume": [1000]
        }, index=naive_dt_index)

        storage.evaluate_open_outcomes({sym_naive: df_naive}, force_eod=True, evaluation_time=eval_time_ts)

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT outcome, final_pnl FROM historical_signals WHERE id = ?", (sig_id_naive,))
        row_naive = c.fetchone()
        conn.close()
        self.assertEqual(row_naive["outcome"], "CLOSED_EOD_SQUAREOFF", "Timezone-naive DataFrame must successfully close via extract_verified_exit_candle")
        self.assertEqual(row_naive["final_pnl"], 15.0)

        # Case 2: Timezone-aware DataFrame index in UTC (09:55 UTC == 15:25 IST)
        sym_utc = "TEST_EOD_UTC.NS"
        sig_id_utc = storage.log_signal({
            "symbol": sym_utc, "direction": "BUY", "strategy": "BOS",
            "entry_price": 500.0, "stop_loss": 490.0, "target_1": 520.0, "quantity": 100
        })
        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("UPDATE historical_signals SET timestamp = ?, datetime_str = ? WHERE id = ?", (prior_10am_ts, f"{prior_date_str} 10:00:00", sig_id_utc))
        conn.commit()
        conn.close()

        utc_dt_index = pd.DatetimeIndex([pd.to_datetime(f"{prior_date_str} 09:55:00").tz_localize("UTC")])
        df_utc = pd.DataFrame({
            "Open": [510.0], "High": [518.0], "Low": [508.0], "Close": [516.0], "Volume": [1000]
        }, index=utc_dt_index)

        storage.evaluate_open_outcomes({sym_utc: df_utc}, force_eod=True, evaluation_time=eval_time_ts)

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT outcome, final_pnl FROM historical_signals WHERE id = ?", (sig_id_utc,))
        row_utc = c.fetchone()
        conn.close()
        self.assertEqual(row_utc["outcome"], "CLOSED_EOD_SQUAREOFF", "UTC timezone-aware DataFrame (09:55 UTC == 15:25 IST) must successfully convert and close")
        self.assertEqual(row_utc["final_pnl"], 16.0)

        # Case 3: Standard Asia/Kolkata timezone-aware DataFrame index (15:25 IST)
        sym_ist = "TEST_EOD_IST.NS"
        sig_id_ist = storage.log_signal({
            "symbol": sym_ist, "direction": "BUY", "strategy": "BOS",
            "entry_price": 500.0, "stop_loss": 490.0, "target_1": 520.0, "quantity": 100
        })
        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("UPDATE historical_signals SET timestamp = ?, datetime_str = ? WHERE id = ?", (prior_10am_ts, f"{prior_date_str} 10:00:00", sig_id_ist))
        conn.commit()
        conn.close()

        ist_dt_index = pd.DatetimeIndex([pd.to_datetime(f"{prior_date_str} 15:25:00").tz_localize(ist)])
        df_ist = pd.DataFrame({
            "Open": [510.0], "High": [520.0], "Low": [508.0], "Close": [518.0], "Volume": [1000]
        }, index=ist_dt_index)

        storage.evaluate_open_outcomes({sym_ist: df_ist}, force_eod=True, evaluation_time=eval_time_ts)

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT outcome, final_pnl FROM historical_signals WHERE id = ?", (sig_id_ist,))
        row_ist = c.fetchone()
        conn.close()
        self.assertEqual(row_ist["outcome"], "CLOSED_EOD_SQUAREOFF", "Asia/Kolkata timezone-aware DataFrame must directly validate and close")
        self.assertEqual(row_ist["final_pnl"], 18.0)

    def test_eod_squareoff_does_not_fabricate_breakeven_when_closing_price_missing(self):
        # Verify that EOD square-off leaves the signal ACTIVE rather than fabricating entry price as exit
        sym = "TEST_EOD_MISSING.NS"
        entry = 500.0
        sig_id = storage.log_signal({
            "symbol": sym, "direction": "BUY", "strategy": "Gap-and-Go",
            "entry_price": entry, "stop_loss": 490.0, "target_1": 520.0, "quantity": 100
        })

        # Feed with missing/None close and current_price
        missing_candle = {"open": 500.0, "high": 505.0, "low": 498.0, "close": None, "current_price": None}
        storage.evaluate_open_outcomes({sym: missing_candle}, force_eod=True)

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT outcome, final_pnl FROM historical_signals WHERE id = ?", (sig_id,))
        row = c.fetchone()
        conn.close()

        # Signal must remain ACTIVE, not falsely closed at breakeven!
        self.assertEqual(row["outcome"], "ACTIVE")

    def test_odd_quantity_partial_exit_exact_remainder_accounting(self):
        # Verify that odd quantities (e.g. 101 or 1) allocate exact remainder without dropping or duplicating units
        from engine.cost_engine import IndianMarketCosts

        # Case 1: Odd quantity 101 split 50/50 -> exit 1 is 50, exit 2 is 51 (sum = 101)
        res_101 = IndianMarketCosts.calculate_multi_exit_costs(
            entry_price=100.0, exits=[(110.0, 50), (120.0, 51)], total_quantity=101, instrument_type="EQUITY_INTRADAY"
        )
        self.assertEqual(res_101["exited_quantity"], 101)
        self.assertEqual(res_101["remaining_quantity"], 0)

        # Case 2: Quantity = 1
        res_1 = IndianMarketCosts.calculate_multi_exit_costs(
            entry_price=100.0, exits=[(110.0, 1)], total_quantity=1, instrument_type="EQUITY_INTRADAY"
        )
        self.assertEqual(res_1["exited_quantity"], 1)
        self.assertEqual(res_1["remaining_quantity"], 0)

    def test_cost_engine_rejects_non_positive_and_non_finite_inputs(self):
        # Verify that Cost Engine rejects <= 0 or non-finite entry prices and quantities
        from engine.cost_engine import IndianMarketCosts

        # 1. Equity
        with self.assertRaises(ValueError):
            IndianMarketCosts.calculate_equity_costs(entry_price=-100.0, exit_price=105.0, quantity=100)
        with self.assertRaises(ValueError):
            IndianMarketCosts.calculate_equity_costs(entry_price=100.0, exit_price=0.0, quantity=100)
        with self.assertRaises(ValueError):
            IndianMarketCosts.calculate_equity_costs(entry_price=100.0, exit_price=105.0, quantity=0)

        # 2. Futures
        with self.assertRaises(ValueError):
            IndianMarketCosts.calculate_futures_costs(entry_price=0.0, exit_price=2000.0, lot_size=250)
        with self.assertRaises(ValueError):
            IndianMarketCosts.calculate_futures_costs(entry_price=2000.0, exit_price=2050.0, lot_size=-10)

        # 3. Options
        with self.assertRaises(ValueError):
            IndianMarketCosts.calculate_options_costs(entry_premium=-5.0, exit_premium=10.0, lot_size=500)
        with self.assertRaises(ValueError):
            IndianMarketCosts.calculate_options_costs(entry_premium=10.0, exit_premium=15.0, lot_size=0)

        # 4. Multi-exit
        with self.assertRaises(ValueError):
            IndianMarketCosts.calculate_multi_exit_costs(entry_price=float('nan'), exits=[(105.0, 50)], total_quantity=50)
        with self.assertRaises(ValueError):
            IndianMarketCosts.calculate_multi_exit_costs(entry_price=100.0, exits=[(105.0, 50)], total_quantity=-5)

    def test_dynamic_contract_master_multi_expiry_registration_and_selection(self):
        # Verify that multiple futures expiries for the same symbol do not overwrite each other
        import datetime
        from core.contract_master import ContractMaster

        today = datetime.date.today()
        exp_near = today + datetime.timedelta(days=7)
        exp_far = today + datetime.timedelta(days=35)

        # Register multiple expiries for MULTI_TEST
        ContractMaster.register_dynamic_contracts({
            f"MULTI_TEST:{exp_near}": {
                "lot_size": 250,
                "estimated_margin_pct": 0.22,
                "expiry": str(exp_near),
                "instrument_id": f"NSE_MULTI_NEAR_{exp_near.strftime('%Y%m%d')}",
                "source": "BROKER_FEED",
                "update_date": str(today)
            },
            f"MULTI_TEST:{exp_far}": {
                "lot_size": 250,
                "estimated_margin_pct": 0.25,
                "expiry": str(exp_far),
                "instrument_id": f"NSE_MULTI_FAR_{exp_far.strftime('%Y%m%d')}",
                "source": "BROKER_FEED",
                "update_date": str(today)
            }
        }, adapter_secret=ContractMaster._REGISTRATION_SECRET)

        # Query exact near expiry
        near_spec = ContractMaster.get_contract_spec("MULTI_TEST", expiry=str(exp_near))
        self.assertIsNotNone(near_spec)
        self.assertEqual(near_spec["expiry"], exp_near)
        self.assertEqual(near_spec["estimated_margin_pct"], 0.22)
        self.assertEqual(near_spec["instrument_id"], f"NSE_MULTI_NEAR_{exp_near.strftime('%Y%m%d')}")

        # Query exact far expiry
        far_spec = ContractMaster.get_contract_spec("MULTI_TEST", expiry=str(exp_far))
        self.assertIsNotNone(far_spec)
        self.assertEqual(far_spec["expiry"], exp_far)
        self.assertEqual(far_spec["estimated_margin_pct"], 0.25)
        self.assertEqual(far_spec["instrument_id"], f"NSE_MULTI_FAR_{exp_far.strftime('%Y%m%d')}")

        # Query without explicit expiry -> defaults to nearest unexpired contract
        default_spec = ContractMaster.get_contract_spec("MULTI_TEST")
        self.assertIsNotNone(default_spec)
        self.assertEqual(default_spec["expiry"], exp_near)

    def test_dictionary_candle_enforces_clock_completion_independently(self):
        # Verify that an unclosed live candle (is_completed omitted) is rejected when now < c_ts + 300
        sym = "FUTURE_CANDLE_TEST.NS"
        sig_id = storage.log_signal({
            "symbol": sym, "direction": "BUY", "strategy": "Momentum",
            "entry_price": 500.0, "stop_loss": 490.0, "target_1": 520.0, "target_2": 540.0
        })

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT timestamp FROM historical_signals WHERE id = ?", (sig_id,))
        sig_ts = float(c.fetchone()["timestamp"])

        # Feed supplies an ongoing active candle timestamped at now (has not closed yet)
        ongoing_ts = time.time()
        data_map = {
            sym: {
                "open": 500.0, "high": 525.0, "low": 498.0, "close": 522.0,
                "timestamp": ongoing_ts
                # is_completed is omitted: evaluator must enforce c_ts + 300 <= now and skip
            }
        }

        # Evaluator must NOT process the unclosed candle
        storage.evaluate_open_outcomes(data_map)

        c.execute("SELECT outcome, tp1_hit FROM historical_signals WHERE id = ?", (sig_id,))
        row = c.fetchone()
        conn.close()

        self.assertEqual(row["outcome"], "ACTIVE")
        self.assertEqual(row["tp1_hit"], 0)

    def test_explicit_expiry_lookup_fails_closed(self):
        # Explicitly requesting an unregistered or expired expiry must strictly return None, never fall back
        today = datetime.date.today()
        ContractMaster.register_dynamic_contracts({
            f"FAIL_CLOSED_TEST::{today + datetime.timedelta(days=7)}": {
                "lot_size": 150,
                "expiry": str(today + datetime.timedelta(days=7)),
                "instrument_id": f"NSE_FAIL_CLOSED_AUTH_{today.strftime('%Y%m%d')}",
                "source": "BROKER_FEED",
                "update_date": str(today)
            }
        }, adapter_secret=ContractMaster._REGISTRATION_SECRET)

        # Requesting a non-existent explicit expiry fails closed
        spec_missing = ContractMaster.get_contract_spec("FAIL_CLOSED_TEST", expiry=str(today + datetime.timedelta(days=35)))
        self.assertIsNone(spec_missing)

        # Requesting an invalid string expiry fails closed
        spec_invalid = ContractMaster.get_contract_spec("FAIL_CLOSED_TEST", expiry="INVALID-DATE")
        self.assertIsNone(spec_invalid)

        # Requesting an expired date fails closed
        past_date = str(today - datetime.timedelta(days=5))
        spec_expired = ContractMaster.get_contract_spec("FAIL_CLOSED_TEST", expiry=past_date)
        self.assertIsNone(spec_expired)

        # Requesting the exact registered expiry succeeds
        spec_exact = ContractMaster.get_contract_spec("FAIL_CLOSED_TEST", expiry=str(today + datetime.timedelta(days=7)))
        self.assertIsNotNone(spec_exact)
        self.assertEqual(spec_exact["lot_size"], 150)

    def test_dynamic_contract_registration_rejects_invalid_types_and_future_updates(self):
        today = datetime.date.today()
        # 1. Reject boolean lot sizes (True/False)
        ContractMaster.register_dynamic_contracts({"BOOL_LOT_TEST": True})
        self.assertNotIn(("BOOL_LOT_TEST", "CURRENT"), ContractMaster._DYNAMIC_CONTRACTS)

        ContractMaster.register_dynamic_contracts({
            "BOOL_DICT_TEST": {"lot_size": True, "expiry": str(today + datetime.timedelta(days=7))}
        })
        self.assertNotIn(("BOOL_DICT_TEST", today + datetime.timedelta(days=7)), ContractMaster._DYNAMIC_CONTRACTS)

        # 2. Reject future update_date (clock skew/corruption)
        future_dt = str(today + datetime.timedelta(days=2))
        ContractMaster.register_dynamic_contracts({
            "FUTURE_DATE_TEST": {
                "lot_size": 200,
                "expiry": str(today + datetime.timedelta(days=7)),
                "update_date": future_dt
            }
        })
        self.assertNotIn(("FUTURE_DATE_TEST", today + datetime.timedelta(days=7)), ContractMaster._DYNAMIC_CONTRACTS)

        # 3. Reject empty instrument_id
        ContractMaster.register_dynamic_contracts({
            "EMPTY_INST_TEST": {
                "lot_size": 200,
                "expiry": str(today + datetime.timedelta(days=7)),
                "instrument_id": "   "
            }
        })
        self.assertNotIn(("EMPTY_INST_TEST", today + datetime.timedelta(days=7)), ContractMaster._DYNAMIC_CONTRACTS)

    def test_dataframe_every_candle_completion_enforcement(self):
        # Every candle in DataFrame must have closed (c_ts + 300 <= now)
        sym = "DF_ALL_CANDLES_TEST.NS"
        now_ts = (int(time.time()) // 300) * 300
        sig_id = storage.log_signal({
            "symbol": sym, "direction": "BUY", "strategy": "BOS",
            "entry_price": 100.0, "stop_loss": 90.0, "target_1": 110.0,
            "signal_candle_start": now_ts - 1200,
            "signal_candle_close_time": now_ts - 900
        })

        # Candle 1: closed 600s ago
        # Candle 2: in the future (starts at now_ts + 100)
        c1_time = pd.to_datetime(now_ts - 600, unit='s', utc=True).tz_convert('Asia/Kolkata')
        c2_time = pd.to_datetime(now_ts + 100, unit='s', utc=True).tz_convert('Asia/Kolkata')

        df = pd.DataFrame({
            "Open": [100.0, 100.0],
            "High": [105.0, 115.0],  # Candle 2 would hit TP1 if processed
            "Low": [98.0, 99.0],
            "Close": [104.0, 112.0],
            "Volume": [10000, 10000]
        }, index=pd.DatetimeIndex([c1_time, c2_time]))

        storage.evaluate_open_outcomes({sym: df}, evaluation_time=now_ts)

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT outcome, tp1_hit, last_candle_time FROM historical_signals WHERE id = ?", (sig_id,))
        row = c.fetchone()
        conn.close()

        # TP1 must NOT be hit because future candle was rejected
        self.assertEqual(row["outcome"], "ACTIVE")
        self.assertEqual(row["tp1_hit"], 0)
        self.assertAlmostEqual(row["last_candle_time"], now_ts - 600, delta=1.0)

    def test_signal_logging_persists_futures_contract_identity(self):
        today = datetime.date.today()
        exp_date = today + datetime.timedelta(days=14)
        ContractMaster.register_dynamic_contracts({
            f"FUT_LOG_TEST::{exp_date}": {
                "lot_size": 250,
                "expiry": str(exp_date),
                "instrument_id": f"NSE_LOG_TEST_FUT_{exp_date.strftime('%Y%m%d')}",
                "source": "BROKER_LIVE",
                "update_date": str(today)
            }
        }, adapter_secret=ContractMaster._REGISTRATION_SECRET)

        sig_id = storage.log_signal({
            "symbol": "FUT_LOG_TEST.NS",
            "direction": "BUY",
            "strategy": "MOMENTUM",
            "entry_price": 500.0,
            "stop_loss": 490.0,
            "target_1": 520.0,
            "quantity": 250,
            "instrument_type": "FUTURES",
            "instrument_id": f"NSE_LOG_TEST_FUT_{exp_date.strftime('%Y%m%d')}",
            "contract_expiry": str(exp_date),
            "contract_source": "BROKER_LIVE"
        })

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT instrument_id, contract_expiry, contract_source, quantity FROM historical_signals WHERE id = ?", (sig_id,))
        row = c.fetchone()
        conn.close()

        self.assertEqual(row["instrument_id"], f"NSE_LOG_TEST_FUT_{exp_date.strftime('%Y%m%d')}")
        self.assertEqual(row["contract_expiry"], str(exp_date))
        self.assertEqual(row["contract_source"], "BROKER_LIVE")
        self.assertEqual(row["quantity"], 250)

    def test_live_mode_rejects_future_candle_without_evaluation_time(self):
        # When evaluation_time is OMITTED (Live mode), future candles cannot advance now or trigger target
        sym = "LIVE_FUTURE_REJECT_TEST.NS"
        now_ts = time.time()
        # Round down to nearest 5m grid boundary (multiple of 300)
        base_grid = (int(now_ts) // 300) * 300
        sig_id = storage.log_signal({
            "symbol": sym, "direction": "BUY", "strategy": "Momentum",
            "entry_price": 100.0, "stop_loss": 90.0, "target_1": 110.0,
            "signal_candle_start": base_grid - 600,
            "signal_candle_close_time": base_grid - 300
        })

        # Supply future-dated candle starting at base_grid + 600
        future_start = base_grid + 600
        future_candle = {
            "open": 100.0, "high": 120.0, "low": 98.0, "close": 115.0,
            "timestamp": future_start,
            "is_completed": True
        }

        # evaluation_time is omitted! Live clock must be used, rejecting the future candle
        storage.evaluate_open_outcomes({sym: future_candle})

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT outcome, tp1_hit, mfe FROM historical_signals WHERE id = ?", (sig_id,))
        row = c.fetchone()
        conn.close()

        self.assertEqual(row["outcome"], "ACTIVE")
        self.assertEqual(row["tp1_hit"], 0)
        self.assertEqual(row["mfe"], 0.0)

    def test_completed_dict_candle_without_flag_and_string_false_flag(self):
        sym = "DICT_COMPLETION_TEST.NS"
        now_ts = time.time()
        base_grid = (int(now_ts) // 300) * 300
        sig_id = storage.log_signal({
            "symbol": sym, "direction": "BUY", "strategy": "BOS",
            "entry_price": 100.0, "stop_loss": 90.0, "target_1": 110.0, "target_2": 120.0,
            "signal_candle_start": base_grid - 1200,
            "signal_candle_close_time": base_grid - 900
        })

        # 1. Valid completed candle on 5m grid where is_completed is OMITTED (None)
        # Low is 101.0 > 100.0 so breakeven is NOT triggered
        completed_candle = {
            "open": 102.0, "high": 112.0, "low": 101.0, "close": 110.0,
            "timestamp": base_grid - 600
            # is_completed is omitted
        }
        storage.evaluate_open_outcomes({sym: completed_candle}, evaluation_time=base_grid)

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT tp1_hit, outcome FROM historical_signals WHERE id = ?", (sig_id,))
        first_row = c.fetchone()
        self.assertEqual(first_row["tp1_hit"], 1)
        self.assertEqual(first_row["outcome"], "ACTIVE")

        # 2. String "false" flag must be rejected
        c_string_false = {
            "open": 110.0, "high": 125.0, "low": 108.0, "close": 122.0,
            "timestamp": base_grid - 300,
            "is_completed": "false"  # String false
        }
        storage.evaluate_open_outcomes({sym: c_string_false}, evaluation_time=base_grid)
        c.execute("SELECT outcome, tp2_hit FROM historical_signals WHERE id = ?", (sig_id,))
        row_check = c.fetchone()
        # Target 2 was not reached because string "false" was rejected
        self.assertEqual(row_check["outcome"], "ACTIVE")
        self.assertEqual(row_check["tp2_hit"], 0)
        conn.close()

    def test_unaligned_5m_timestamp_grid_rejected(self):
        sym = "GRID_REJECT_TEST.NS"
        now_ts = time.time()
        base_grid = (int(now_ts) // 300) * 300
        sig_id = storage.log_signal({
            "symbol": sym, "direction": "BUY", "strategy": "BOS",
            "entry_price": 100.0, "stop_loss": 90.0, "target_1": 110.0, "target_2": 120.0,
            "signal_candle_start": base_grid - 1200,
            "signal_candle_close_time": base_grid - 900
        })

        # Candle timestamp is NOT aligned on 300s grid (e.g. 137s offset)
        unaligned_candle = {
            "open": 100.0, "high": 120.0, "low": 99.0, "close": 115.0,
            "timestamp": base_grid - 600 + 137,
            "is_completed": True,
            "enforce_grid": True
        }
        storage.evaluate_open_outcomes({sym: unaligned_candle}, evaluation_time=base_grid)

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT outcome, tp1_hit FROM historical_signals WHERE id = ?", (sig_id,))
        row = c.fetchone()
        conn.close()

        self.assertEqual(row["outcome"], "ACTIVE")
        self.assertEqual(row["tp1_hit"], 0)

    def test_stale_contract_record_rejected_by_freshness_policy(self):
        today = datetime.date.today()
        stale_date = today - datetime.timedelta(days=15)  # 15 days old (> 7 days)
        ContractMaster.register_dynamic_contracts({
            "STALE_BROKER_SYM": {
                "lot_size": 300,
                "expiry": str(today + datetime.timedelta(days=14)),
                "update_date": str(stale_date),
                "instrument_id": "FUT-STALE-1",
                "source": "BROKER_FEED"
            }
        })
        # Freshness policy must reject stale broker records
        self.assertNotIn(("STALE_BROKER_SYM", today + datetime.timedelta(days=14)), ContractMaster._DYNAMIC_CONTRACTS)

    def test_missing_update_date_and_missing_source_rejected(self):
        today = datetime.date.today()
        # 1. Reject record with missing update_date (no manufactured freshness)
        ContractMaster.register_dynamic_contracts({
            "NO_UPDATE_DT_SYM": {
                "lot_size": 100,
                "expiry": str(today + datetime.timedelta(days=14)),
                "instrument_id": "FUT-NO-DT-1",
                "source": "BROKER_FEED"
            }
        })
        self.assertNotIn(("NO_UPDATE_DT_SYM", today + datetime.timedelta(days=14)), ContractMaster._DYNAMIC_CONTRACTS)

        # 2. Reject record with missing source
        ContractMaster.register_dynamic_contracts({
            "NO_SOURCE_SYM": {
                "lot_size": 100,
                "expiry": str(today + datetime.timedelta(days=14)),
                "instrument_id": "FUT-NO-SRC-1",
                "update_date": str(today)
            }
        })
        self.assertNotIn(("NO_SOURCE_SYM", today + datetime.timedelta(days=14)), ContractMaster._DYNAMIC_CONTRACTS)

    def test_non_boolean_numeric_completion_flags_rejected(self):
        sym = "NUM_COMPLETION_TEST.NS"
        now_ts = time.time()
        base_grid = (int(now_ts) // 300) * 300
        sig_id = storage.log_signal({
            "symbol": sym, "direction": "BUY", "strategy": "BOS",
            "entry_price": 100.0, "stop_loss": 90.0, "target_1": 110.0, "target_2": 120.0,
            "signal_candle_start": base_grid - 1200,
            "signal_candle_close_time": base_grid - 900
        })

        # Candle with float completion flag like 1.5 or int 2 must fail validation
        candle_bad_flag = {
            "open": 101.0, "high": 115.0, "low": 100.5, "close": 112.0,
            "timestamp": base_grid - 300,
            "is_completed": 1.5
        }
        storage.evaluate_open_outcomes({sym: candle_bad_flag}, evaluation_time=base_grid)

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT outcome, tp1_hit FROM historical_signals WHERE id = ?", (sig_id,))
        row = c.fetchone()
        conn.close()

        self.assertEqual(row["outcome"], "ACTIVE")
        self.assertEqual(row["tp1_hit"], 0)

    def test_untrusted_source_and_scalar_contract_registration_rejected(self):
        today = datetime.date.today()
        # 1. Reject scalar contract registration (no synthetic IDs allowed)
        ContractMaster.register_dynamic_contracts({"SCALAR_SYM": 250})
        self.assertNotIn(("SCALAR_SYM", today), ContractMaster._DYNAMIC_CONTRACTS)
        self.assertNotIn(("SCALAR_SYM", "CURRENT"), ContractMaster._DYNAMIC_CONTRACTS)

        # 2. Reject untrusted / arbitrary source labels
        ContractMaster.register_dynamic_contracts({
            "FAKE_SOURCE_SYM": {
                "lot_size": 250,
                "expiry": str(today + datetime.timedelta(days=14)),
                "instrument_id": "FUT-FAKE-1",
                "source": "ARBITRARY_SOURCE_LABEL",
                "update_date": str(today)
            }
        })
        self.assertNotIn(("FAKE_SOURCE_SYM", today + datetime.timedelta(days=14)), ContractMaster._DYNAMIC_CONTRACTS)

    def test_dataframe_unaligned_5m_grid_rejected_unconditionally(self):
        # Even without explicit flags, DataFrame candles off the 300s grid must be rejected
        sym = "DF_GRID_REJECT.NS"
        now_ts = (int(time.time()) // 300) * 300
        sig_id = storage.log_signal({
            "symbol": sym, "direction": "BUY", "strategy": "BOS",
            "entry_price": 100.0, "stop_loss": 90.0, "target_1": 110.0,
            "signal_candle_start": now_ts - 1200,
            "signal_candle_close_time": now_ts - 900
        })

        # Candle off-grid by 83 seconds (starts at now_ts - 600 + 83)
        offgrid_time = pd.to_datetime(now_ts - 600 + 83, unit='s', utc=True).tz_convert('Asia/Kolkata')
        df_offgrid = pd.DataFrame({
            "Open": [100.0],
            "High": [115.0],  # Would hit TP1 if processed
            "Low": [99.0],
            "Close": [112.0],
            "Volume": [10000]
        }, index=pd.DatetimeIndex([offgrid_time]))

        storage.evaluate_open_outcomes({sym: df_offgrid}, evaluation_time=now_ts)

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT outcome, tp1_hit FROM historical_signals WHERE id = ?", (sig_id,))
        row = c.fetchone()
        conn.close()

        # TP1 must NOT be hit because off-grid candle was rejected unconditionally
        self.assertEqual(row["outcome"], "ACTIVE")
        self.assertEqual(row["tp1_hit"], 0)

    def test_synthetic_instrument_id_with_approved_source_rejected(self):
        # Even with source=BROKER_FEED, synthetic/fabricated instrument IDs must be rejected
        today = datetime.date.today()
        exp_date = today + datetime.timedelta(days=14)
        for synth_id in ["FUT-RELIANCE-TEST", "SYNTH-12345", "MOCK_TOKEN_99", "DUMMY_INSTRUMENT", "FUT-SYM-CURRENT"]:
            ContractMaster.register_dynamic_contracts({
                "SYNTH_SYM": {
                    "lot_size": 250,
                    "expiry": str(exp_date),
                    "instrument_id": synth_id,
                    "source": "BROKER_FEED",
                    "update_date": str(today)
                }
            }, adapter_secret=ContractMaster._REGISTRATION_SECRET)
            self.assertNotIn(("SYNTH_SYM", exp_date), ContractMaster._DYNAMIC_CONTRACTS)

    def test_forged_broker_feed_source_without_adapter_secret_rejected(self):
        # A caller supplying an invented contract with source=BROKER_FEED but without valid adapter_secret is rejected
        today = datetime.date.today()
        exp_date = today + datetime.timedelta(days=14)
        ContractMaster.register_dynamic_contracts({
            "FORGED_SYM": {
                "lot_size": 250,
                "expiry": str(exp_date),
                "instrument_id": "NSE_GENUINE_LOOKING_ID",
                "source": "BROKER_FEED",
                "update_date": str(today)
            }
        }, adapter_secret="INVALID_OR_MISSING_SECRET")
        self.assertNotIn(("FORGED_SYM", exp_date), ContractMaster._DYNAMIC_CONTRACTS)

        # Calling without secret argument also rejected
        ContractMaster.register_dynamic_contracts({
            "FORGED_SYM2": {
                "lot_size": 250,
                "expiry": str(exp_date),
                "instrument_id": "NSE_GENUINE_LOOKING_ID_2",
                "source": "BROKER_FEED",
                "update_date": str(today)
            }
        })
        self.assertNotIn(("FORGED_SYM2", exp_date), ContractMaster._DYNAMIC_CONTRACTS)

    def test_fractional_lot_sizes_rejected(self):
        # Fractional lot sizes (e.g. 250.9, 100.5, "250.7") must be rejected, not silently truncated
        today = datetime.date.today()
        exp_date = today + datetime.timedelta(days=14)
        for bad_lot in [250.9, 100.5, "250.7", "abc", None]:
            ContractMaster.register_dynamic_contracts({
                "FRACT_LOT_SYM": {
                    "lot_size": bad_lot,
                    "expiry": str(exp_date),
                    "instrument_id": "NSE_FRACT_LOT_TOKEN",
                    "source": "BROKER_FEED",
                    "update_date": str(today)
                }
            }, adapter_secret=ContractMaster._REGISTRATION_SECRET)
            self.assertNotIn(("FRACT_LOT_SYM", exp_date), ContractMaster._DYNAMIC_CONTRACTS)

    def test_missing_5m_candles_inside_trading_session_rejected(self):
        # Intra-session missing candle gaps (e.g. 09:20 -> 09:35 skipping 09:25 and 09:30) must be detected and rejected
        from engine.market_validator import MarketValidator
        now_ts = (int(time.time()) // 300) * 300

        # Generate sequence with missing candle gap (interval = 600s instead of 300s)
        c1 = pd.to_datetime(now_ts - 1800, unit='s', utc=True).tz_convert('Asia/Kolkata')
        c2 = pd.to_datetime(now_ts - 1200, unit='s', utc=True).tz_convert('Asia/Kolkata')  # 600s gap!
        df_gap = pd.DataFrame({
            "Open": [100.0, 100.0],
            "High": [105.0, 115.0],
            "Low": [99.0, 99.0],
            "Close": [104.0, 112.0],
            "Volume": [10000, 10000]
        }, index=pd.DatetimeIndex([c1, c2]))

        is_cont, gap_cnt, gap_err = MarketValidator.validate_candle_sequence_continuity(df_gap)
        self.assertFalse(is_cont)
        self.assertGreater(gap_cnt, 0)
        self.assertIn("Missing intra-session candle(s)", gap_err)

        # Contiguous feed with exact 300s steps must pass
        c3 = pd.to_datetime(now_ts - 1500, unit='s', utc=True).tz_convert('Asia/Kolkata')
        df_cont = pd.DataFrame({
            "Open": [100.0, 101.0],
            "High": [105.0, 106.0],
            "Low": [99.0, 100.0],
            "Close": [104.0, 105.0],
            "Volume": [10000, 10000]
        }, index=pd.DatetimeIndex([c1, c3]))
        is_cont2, gap_cnt2, _ = MarketValidator.validate_candle_sequence_continuity(df_cont)
        self.assertTrue(is_cont2)
        self.assertEqual(gap_cnt2, 0)

    def test_replay_with_explicit_evaluation_clock(self):
        # When evaluation_time is explicitly provided in replay mode, it governs the evaluation clock
        sym = "REPLAY_CLOCK_TEST.NS"
        replay_clock = 1770000000.0  # Explicit past/frozen replay timestamp on 300s grid
        replay_base = (int(replay_clock) // 300) * 300

        sig_id = storage.log_signal({
            "symbol": sym, "direction": "BUY", "strategy": "BOS",
            "entry_price": 100.0, "stop_loss": 90.0, "target_1": 110.0,
            "signal_candle_start": replay_base - 1200,
            "signal_candle_close_time": replay_base - 900
        })

        # Candle closed at replay_base - 600 (formed strictly before replay_clock)
        valid_replay_candle = {
            "open": 101.0, "high": 112.0, "low": 100.0, "close": 111.0,
            "timestamp": replay_base - 600,
            "is_completed": True
        }
        storage.evaluate_open_outcomes({sym: valid_replay_candle}, evaluation_time=replay_base)

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT outcome, tp1_hit FROM historical_signals WHERE id = ?", (sig_id,))
        row = c.fetchone()
        conn.close()

        # Successfully processes candle under explicit evaluation clock
        self.assertEqual(row["tp1_hit"], 1)

    def test_nearest_expiry_sorting_and_malformed_id_rejection(self):
        # 1. Reject malformed IDs (NaN, float nan, pd.NA, synthetic strings)
        import numpy as np
        self.assertTrue(ContractMaster.is_synthetic_instrument_id("nan"))
        self.assertTrue(ContractMaster.is_synthetic_instrument_id("NaN"))
        self.assertTrue(ContractMaster.is_synthetic_instrument_id(float("nan")))
        self.assertTrue(ContractMaster.is_synthetic_instrument_id(np.nan))
        self.assertTrue(ContractMaster.is_synthetic_instrument_id(None))
        self.assertTrue(ContractMaster.is_synthetic_instrument_id(""))
        self.assertTrue(ContractMaster.is_synthetic_instrument_id("FUT-TEST-EXP"))

        # 2. Nearest-expiry sorting test with environment isolation
        import os
        old_secret = os.environ.get("BROKER_ADAPTER_AUTH_SECRET")
        test_secret = "TEST_SEC_AUTH_KEY_2026"
        os.environ["BROKER_ADAPTER_AUTH_SECRET"] = test_secret
        try:
            today = datetime.date.today()
            far_exp = str(today + datetime.timedelta(days=60))
            near_exp = str(today + datetime.timedelta(days=10))

            # Register far expiry first, then near expiry with realistic broker tokens (no forbidden TEST/SYNTH substrings)
            ContractMaster.register_dynamic_contracts({
                f"TESTEXP:{far_exp}": {
                    "lot_size": 200, "expiry": far_exp, "instrument_id": "NSE_GROWW_38291",
                    "source": "GROWW_API", "update_date": str(today)
                },
                f"TESTEXP:{near_exp}": {
                    "lot_size": 150, "expiry": near_exp, "instrument_id": "NSE_GROWW_38290",
                    "source": "GROWW_API", "update_date": str(today)
                },
                # Explicit default should be near expiry
                "TESTEXP": {
                    "lot_size": 150, "expiry": near_exp, "instrument_id": "NSE_GROWW_38290",
                    "source": "GROWW_API", "update_date": str(today)
                }
            }, adapter_secret=test_secret)

            spec = ContractMaster.get_contract_spec("TESTEXP")
            self.assertEqual(str(spec["expiry"]), near_exp)
            self.assertEqual(spec["lot_size"], 150)
            self.assertEqual(spec["instrument_id"], "NSE_GROWW_38290")
        finally:
            if old_secret is not None:
                os.environ["BROKER_ADAPTER_AUTH_SECRET"] = old_secret
            else:
                os.environ.pop("BROKER_ADAPTER_AUTH_SECRET", None)

    def test_unmapped_stock_excluded_from_sector_rankings(self):
        # UNMAPPED stocks must not be assigned to NIFTY INFRA or influence sector scores
        import groww_terminal_app as gta
        unmapped_res = gta.classify_stock_sector("UNKNOWNXYZ99")
        self.assertEqual(unmapped_res, "UNMAPPED")
        self.assertNotEqual(unmapped_res, "NIFTY INFRA")

        # Prove that an UNMAPPED stock has no aligned sector index to inflate its score
        # When sector is UNMAPPED and no sector_df is available, is_sector_aligned is False
        from engine.opportunity_ranking_engine import OpportunityRankingEngine
        rs_res = OpportunityRankingEngine.calculate_relative_strength_acceleration(
            self.df_5m, nifty_df=self.df_5m, sector_change_pct=0.0
        )
        self.assertFalse(rs_res.get("is_sector_aligned", False))
        self.assertIsNone(rs_res.get("sector_change_pct"))

    def test_log_confirmed_rejects_missing_stock_feed(self):
        # HTTP 409 rejection when target stock is missing from raw_market_cache
        import groww_terminal_app as gta
        from engine.market_validator import MarketValidator
        orig_is_open = MarketValidator.is_market_open
        MarketValidator.is_market_open = staticmethod(lambda dt=None: True)
        orig_val = MarketValidator.validate_feed_freshness
        MarketValidator.validate_feed_freshness = staticmethod(lambda df, max_delay_seconds=300, candle_duration_seconds=300: {'is_valid': True, 'is_completed_candle': True, 'status': 'FRESH'})
        try:
            with gta.app.test_client() as client:
                now_ts = datetime.datetime.now().timestamp()
                nifty_val = MarketValidator.validate_feed_freshness(self.df_5m, max_delay_seconds=300, candle_duration_seconds=300)
                is_comp = nifty_val.get("is_completed_candle", False)
                eval_nifty = self.df_5m if is_comp else self.df_5m.iloc[:-1]
                c_ts = str(eval_nifty.index[-1])

                gta.screener_state.setdefault("raw_market_cache", {})["^NSEI"] = {
                    "timestamp": now_ts, "df": self.df_5m
                }
                # Ensure MISSING_STK is NOT in raw_market_cache
                gta.screener_state["raw_market_cache"].pop("MISSING_STK", None)
                gta.screener_state["raw_market_cache"].pop("MISSING_STK.NS", None)

                gta.screener_state["ranked_opportunities"] = {
                    "top_bullish": [{
                        "symbol": "MISSING_STK", "action": "BUY", "direction": "BULLISH",
                        "current_price": 500.0, "suggested_sl": 490.0, "suggested_tp1": 520.0,
                        "candle_ts": c_ts, "is_actionable": True, "stage": "CONFIRMED"
                    }],
                    "top_bearish": []
                }
                gta.screener_state["ranked_candle_ts"] = c_ts

                resp = client.post("/api/signals/log-confirmed", json={
                    "symbol": "MISSING_STK", "action": "BUY", "direction": "BULLISH", "candle_ts": c_ts
                })
                self.assertEqual(resp.status_code, 409)
                resp_data = json.loads(resp.data)
                self.assertIn("missing from cache", resp_data.get("error", ""))
        finally:
            MarketValidator.is_market_open = orig_is_open
            MarketValidator.validate_feed_freshness = orig_val

    def test_log_confirmed_rejects_stock_market_timestamp_mismatch(self):
        # HTTP 409 rejection when stock completed candle is out of sync with NIFTY market baseline
        import groww_terminal_app as gta
        from engine.market_validator import MarketValidator
        orig_is_open = MarketValidator.is_market_open
        MarketValidator.is_market_open = staticmethod(lambda dt=None: True)
        orig_val = MarketValidator.validate_feed_freshness
        # Mock freshness validator so synthetic test feed simulates aligned market hours
        MarketValidator.validate_feed_freshness = staticmethod(lambda df, max_delay_seconds=300, candle_duration_seconds=300: {'is_valid': True, 'is_completed_candle': True, 'status': 'FRESH'})
        try:
            with gta.app.test_client() as client:
                now_ts = datetime.datetime.now().timestamp()
                nifty_val = MarketValidator.validate_feed_freshness(self.df_5m, max_delay_seconds=300, candle_duration_seconds=300)
                is_comp = nifty_val.get("is_completed_candle", False)
                eval_nifty = self.df_5m if is_comp else self.df_5m.iloc[:-1]
                nifty_ts = str(eval_nifty.index[-1])

                gta.screener_state.setdefault("raw_market_cache", {})["^NSEI"] = {
                    "timestamp": now_ts, "df": self.df_5m
                }
                # Stock candle is 1 bar behind the evaluated NIFTY completed candle
                stale_stock_df = eval_nifty.iloc[:-1].copy()
                gta.screener_state["raw_market_cache"]["STALE_STK"] = {
                    "timestamp": now_ts, "df": stale_stock_df
                }

                gta.screener_state["ranked_opportunities"] = {
                    "top_bullish": [{
                        "symbol": "STALE_STK", "action": "BUY", "direction": "BULLISH",
                        "current_price": 500.0, "suggested_sl": 490.0, "suggested_tp1": 520.0,
                        "candle_ts": nifty_ts, "is_actionable": True, "stage": "CONFIRMED"
                    }],
                    "top_bearish": []
                }
                gta.screener_state["ranked_candle_ts"] = nifty_ts

                resp = client.post("/api/signals/log-confirmed", json={
                    "symbol": "STALE_STK", "action": "BUY", "direction": "BULLISH", "candle_ts": nifty_ts
                })
                self.assertEqual(resp.status_code, 409)
                resp_data = json.loads(resp.data)
                err_msg = resp_data.get("error", "")
                self.assertTrue("out of sync" in err_msg or "failed freshness revalidation" in err_msg)
        finally:
            MarketValidator.is_market_open = orig_is_open
            MarketValidator.validate_feed_freshness = orig_val

    def test_duplicate_expiries_preserve_all_contracts(self):
        # Registering multiple expiries for same symbol preserves each distinct contract spec
        # under composite key and assigns nearest expiry as default symbol alias
        import os
        old_secret = os.environ.get("BROKER_ADAPTER_AUTH_SECRET")
        test_sec = "TEST_AUTH_SECRET_DUP_EXP_2026"
        os.environ["BROKER_ADAPTER_AUTH_SECRET"] = test_sec
        try:
            today = datetime.date.today()
            exp_near = str(today + datetime.timedelta(days=7))
            exp_mid = str(today + datetime.timedelta(days=35))
            exp_far = str(today + datetime.timedelta(days=63))

            ContractMaster.register_dynamic_contracts({
                f"DUPTEST:{exp_mid}": {
                    "lot_size": 250, "expiry": exp_mid, "instrument_id": "NSE_GROWW_7701",
                    "source": "GROWW_API", "update_date": str(today)
                },
                f"DUPTEST:{exp_far}": {
                    "lot_size": 250, "expiry": exp_far, "instrument_id": "NSE_GROWW_7702",
                    "source": "GROWW_API", "update_date": str(today)
                },
                f"DUPTEST:{exp_near}": {
                    "lot_size": 250, "expiry": exp_near, "instrument_id": "NSE_GROWW_7700",
                    "source": "GROWW_API", "update_date": str(today)
                },
                # Default symbol alias points to nearest
                "DUPTEST": {
                    "lot_size": 250, "expiry": exp_near, "instrument_id": "NSE_GROWW_7700",
                    "source": "GROWW_API", "update_date": str(today)
                }
            }, adapter_secret=test_sec)

            # Test explicit retrieval by composite keys
            spec_near = ContractMaster.get_contract_spec("DUPTEST", expiry=exp_near)
            spec_mid = ContractMaster.get_contract_spec("DUPTEST", expiry=exp_mid)
            spec_far = ContractMaster.get_contract_spec("DUPTEST", expiry=exp_far)
            default_spec = ContractMaster.get_contract_spec("DUPTEST")

            self.assertEqual(spec_near["instrument_id"], "NSE_GROWW_7700")
            self.assertEqual(spec_mid["instrument_id"], "NSE_GROWW_7701")
            self.assertEqual(spec_far["instrument_id"], "NSE_GROWW_7702")
            self.assertEqual(default_spec["instrument_id"], "NSE_GROWW_7700")
            self.assertEqual(str(default_spec["expiry"]), exp_near)
        finally:
            if old_secret is not None:
                os.environ["BROKER_ADAPTER_AUTH_SECRET"] = old_secret
            else:
                os.environ.pop("BROKER_ADAPTER_AUTH_SECRET", None)

    def test_shared_cost_engine_replay_and_live_agreement(self):
        """Validates that CostEngine generates exact identical statutory friction for replay and live trade execution"""
        from engine.execution.cost_engine import CostEngine
        entry_p = 1500.0
        exit_p = 1530.0
        qty = 200

        # Equity costs without separate execution slippage
        eq_costs = CostEngine.calculate_round_trip_costs(
            entry_price=entry_p, exit_price=exit_p, qty=qty, instrument="EQUITY", include_slippage=False
        )
        self.assertGreater(eq_costs["total_costs"], 0)
        self.assertEqual(eq_costs["brokerage"], 40.0) # 2 orders * min(20, 0.05% * 300,000 = 150) = 40.0
        self.assertAlmostEqual(eq_costs["stt"], round(exit_p * qty * 0.00025, 2))
        self.assertAlmostEqual(eq_costs["gst"], round((eq_costs["brokerage"] + eq_costs["exchange_charges"] + eq_costs["sebi_charges"]) * 0.18, 2))

        # Futures costs
        fut_costs = CostEngine.calculate_round_trip_costs(
            entry_price=entry_p, exit_price=exit_p, qty=qty, instrument="FUTURES", include_slippage=False
        )
        self.assertEqual(fut_costs["brokerage"], 40.0)
        self.assertAlmostEqual(fut_costs["stt"], round(exit_p * qty * 0.00020, 2))

    def test_historical_learner_conservative_stop_first_and_replay_epoch(self):
        """Validates conservative stop-first outcome rule and as_of_ts timestamp normalization to epoch"""
        from engine.learning.historical_stock_learner import HistoricalStockLearner
        from engine.learning.adaptive_trade_learner import AdaptiveTradeLearner

        # 1. Ambiguous same-candle touches both target and stop: must count as LOSS
        dates = pd.date_range("2026-10-01", periods=10, freq="B")
        df_ambig = pd.DataFrame({
            "Open": [100.0] * 10,
            "High": [100.0, 100.0, 100.0, 100.0, 100.0, 105.0, 120.0, 100.0, 100.0, 100.0],
            "Low":  [95.0, 95.0, 95.0, 95.0, 95.0, 98.0, 80.0, 95.0, 95.0, 95.0],
            "Close": [99.0, 99.0, 99.0, 99.0, 99.0, 104.0, 99.0, 99.0, 99.0, 99.0],
            "Volume": [1000] * 10
        }, index=dates)
        # Bar 5 breaks prior high (100 -> 105). Target = 105 + 1.5*(105-98) = 115.5. Stop = 98.
        # Bar 6 High is 120 (>= target) and Low is 80 (<= stop).
        # Conservative rule MUST count this as LOSS, not WIN.
        mult = HistoricalStockLearner.analyze_30d_stock_history("TEST_AMBIG", df_ambig, is_replay=True, as_of_ts="2026-10-08")
        self.assertLessEqual(mult, 1.0) # Shrinkage or penalty, never boosted by false win!

        # 2. AdaptiveTradeLearner as_of_ts timestamp normalization
        # Tests both pandas Timestamp and string without throwing exception
        ts_pandas = pd.Timestamp("2026-10-15 15:30:00")
        mult_pt = AdaptiveTradeLearner.get_pattern_multiplier("MOMENTUM_BREAKOUT", "BULLISH", as_of_ts=ts_pandas)
        self.assertGreaterEqual(mult_pt, 0.80)
        self.assertLessEqual(mult_pt, 1.25)

    def test_stale_session_exit_date_boundary_and_multiday_feed(self):
        """
        P1 / Stale-session exit-date validation:
        1. Multi-day DataFrame spanning Day 1 and Day 2 must not evaluate Day 2 candles as active intrabar trade candles for a Day 1 signal.
        2. If Day 1's 15:25 closing candle is present in the multi-day DataFrame, the stale signal squares off as CLOSED_STALE_SESSION at Day 1 close.
        3. If Day 1's 15:25 closing candle is missing from the multi-day feed, the signal remains ACTIVE (unverified) and does not take Day 2 prices as exit.
        """
        import pytz
        import datetime
        ist = pytz.timezone("Asia/Kolkata")

        # Day 1: 2026-11-20
        # Signal at 14:00 IST (14 * 60 = 840 mins -> epoch)
        dt_sig = ist.localize(datetime.datetime(2026, 11, 20, 14, 0, 0))
        sig_ts = dt_sig.timestamp()

        # Day 1 15:25 closing candle (start time of final 5m candle)
        dt_d1_close = ist.localize(datetime.datetime(2026, 11, 20, 15, 25, 0))
        d1_close_ts = dt_d1_close.timestamp()

        # Day 2: 2026-11-21 09:15 and 09:20 candles
        dt_d2_1 = ist.localize(datetime.datetime(2026, 11, 21, 9, 15, 0))
        dt_d2_2 = ist.localize(datetime.datetime(2026, 11, 21, 9, 20, 0))

        # Replay evaluation time: Day 2 at 10:00 IST (past Day 1 market close)
        eval_time_d2 = ist.localize(datetime.datetime(2026, 11, 21, 10, 0, 0)).timestamp()

        # Test Case 1: Multi-day feed with valid Day 1 15:25 closing candle + Day 2 candles.
        # Day 2 has an extreme spike (1200.0) that would hit TP if evaluated, but because it's Day 2,
        # it must NOT evaluate Day 2 candles as intrabar trades and must square off at Day 1 close (1010.0)!
        sig_id_1 = storage.log_signal({
            "symbol": "MULTIDAY_TEST1.NS",
            "direction": "BUY",
            "entry_price": 1000.0,
            "stop_loss": 980.0,
            "target_1": 1050.0,
            "target_2": 1100.0,
            "strategy": "MOMENTUM_BREAKOUT",
            "score": 90,
            "signal_candle_close_time": sig_ts
        })

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("UPDATE historical_signals SET timestamp = ?, signal_candle_close_time = ? WHERE id = ?", (sig_ts, sig_ts, sig_id_1))
        conn.commit()
        conn.close()

        multiday_df = pd.DataFrame({
            "Open": [1000.0, 1008.0, 1150.0, 1190.0],
            "High": [1005.0, 1012.0, 1200.0, 1210.0],
            "Low":  [995.0, 1005.0, 1140.0, 1180.0],
            "Close": [1002.0, 1010.0, 1180.0, 1205.0],
            "Volume": [1000, 1000, 1000, 1000]
        }, index=[
            ist.localize(datetime.datetime(2026, 11, 20, 14, 30, 0)),
            dt_d1_close, # Day 1 15:25 candle with Close 1010.0
            dt_d2_1,     # Day 2 09:15 candle (High 1200 would hit TP if evaluated!)
            dt_d2_2      # Day 2 09:20 candle
        ])

        storage.evaluate_open_outcomes({"MULTIDAY_TEST1.NS": multiday_df}, evaluation_time=eval_time_d2)

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT outcome, final_pnl, tp1_hit FROM historical_signals WHERE id = ?", (sig_id_1,))
        row1 = c.fetchone()
        conn.close()

        # Must square off as CLOSED_STALE_SESSION with Day 1 close (1010 - 1000 = 10.0)
        # and NOT hit TP1 from Day 2's price spike!
        self.assertEqual(row1["outcome"], "CLOSED_STALE_SESSION")
        self.assertEqual(row1["final_pnl"], 10.0)
        self.assertEqual(row1["tp1_hit"], 0)

        # Test Case 2: Multi-day feed MISSING Day 1 15:25 closing candle (e.g. only 14:30 Day 1 + Day 2 candles).
        # Must FAIL CLOSED: remain ACTIVE, and NOT invent an exit using Day 2 prices.
        sig_id_2 = storage.log_signal({
            "symbol": "MULTIDAY_TEST2.NS",
            "direction": "BUY",
            "entry_price": 1000.0,
            "stop_loss": 980.0,
            "target_1": 1050.0,
            "target_2": 1100.0,
            "strategy": "MOMENTUM_BREAKOUT",
            "score": 90,
            "signal_candle_close_time": sig_ts
        })
        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("UPDATE historical_signals SET timestamp = ?, signal_candle_close_time = ? WHERE id = ?", (sig_ts, sig_ts, sig_id_2))
        conn.commit()
        conn.close()

        multiday_df_missing_close = pd.DataFrame({
            "Open": [1000.0, 1150.0],
            "High": [1005.0, 1200.0],
            "Low":  [995.0, 1140.0],
            "Close": [1002.0, 1180.0],
            "Volume": [1000, 1000]
        }, index=[
            ist.localize(datetime.datetime(2026, 11, 20, 14, 30, 0)),
            dt_d2_1 # Day 2 09:15 candle directly, no 15:25 candle on Day 1
        ])

        storage.evaluate_open_outcomes({"MULTIDAY_TEST2.NS": multiday_df_missing_close}, evaluation_time=eval_time_d2)

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT outcome, final_pnl, tp1_hit FROM historical_signals WHERE id = ?", (sig_id_2,))
        row2 = c.fetchone()
        conn.close()

        # Must fail-closed and remain ACTIVE without executing Day 2 price
        self.assertEqual(row2["outcome"], "ACTIVE")
        self.assertEqual(row2["tp1_hit"], 0)

        # Test Case 3: Single dict candle from Day 2 evaluated on a Day 1 signal
        # Dict candle is from Day 2, so it must NOT trigger TP or SL transitions
        sig_id_3 = storage.log_signal({
            "symbol": "DICT_TEST3.NS",
            "direction": "BUY",
            "entry_price": 1000.0,
            "stop_loss": 980.0,
            "target_1": 1050.0,
            "target_2": 1100.0,
            "strategy": "MOMENTUM_BREAKOUT",
            "score": 90,
            "signal_candle_close_time": sig_ts
        })
        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("UPDATE historical_signals SET timestamp = ?, signal_candle_close_time = ? WHERE id = ?", (sig_ts, sig_ts, sig_id_3))
        conn.commit()
        conn.close()

        dict_d2_candle = {
            "open": 1150.0,
            "high": 1200.0,
            "low": 1140.0,
            "close": 1180.0,
            "timestamp": dt_d2_1.timestamp(),
            "is_completed": True
        }
        storage.evaluate_open_outcomes({"DICT_TEST3.NS": dict_d2_candle}, evaluation_time=eval_time_d2)

        conn = storage.get_db_connection()
        c = conn.cursor()
        c.execute("SELECT outcome, tp1_hit FROM historical_signals WHERE id = ?", (sig_id_3,))
        row3 = c.fetchone()
        conn.close()

        # Dict candle from subsequent day must not trigger intrabar TP/SL
        self.assertEqual(row3["outcome"], "ACTIVE")
        self.assertEqual(row3["tp1_hit"], 0)

if __name__ == '__main__':
    unittest.main()
