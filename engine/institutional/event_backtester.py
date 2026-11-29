from typing import Dict, Any, Optional
import pandas as pd


class EventBacktester:
    """
    Evaluates subsequent 1-, 3-, and 5-session returns after an institutional event
    using strictly forward-indexed daily OHLCV bars (no look-ahead bias).
    """

    @staticmethod
    def evaluate_forward_returns(daily_df: Optional[pd.DataFrame], event_idx: int) -> Dict[str, Any]:
        if daily_df is None or daily_df.empty or event_idx < 0 or event_idx >= len(daily_df):
            return {"ret_1d": None, "ret_3d": None, "ret_5d": None}

        close_col = "Close" if "Close" in daily_df.columns else "close"
        closes = daily_df[close_col].squeeze()
        base_price = float(closes.iloc[event_idx])
        if base_price <= 0:
            return {"ret_1d": None, "ret_3d": None, "ret_5d": None}

        def _ret(offset: int) -> Optional[float]:
            target_idx = event_idx + offset
            if target_idx < len(closes):
                fwd = float(closes.iloc[target_idx])
                return round(((fwd - base_price) / base_price) * 100.0, 2)
            return None

        return {
            "ret_1d": _ret(1),
            "ret_3d": _ret(3),
            "ret_5d": _ret(5),
        }

    @classmethod
    def evaluate_event_by_date(cls, daily_df: Optional[pd.DataFrame], deal_date: str) -> Dict[str, Any]:
        """Matches deal_date to the corresponding daily candle index and computes 1/3/5-session forward returns."""
        if daily_df is None or daily_df.empty or not deal_date:
            return {"ret_1d": None, "ret_3d": None, "ret_5d": None}
        try:
            target_dt = pd.to_datetime(deal_date).date()
            idx_dates = pd.to_datetime(daily_df.index).date
            matches = [i for i, d in enumerate(idx_dates) if d == target_dt]
            if not matches:
                return {"ret_1d": None, "ret_3d": None, "ret_5d": None}
            return cls.evaluate_forward_returns(daily_df, matches[0])
        except Exception:
            return {"ret_1d": None, "ret_3d": None, "ret_5d": None}
