import time
from typing import Dict, Any, Optional
import pandas as pd


class EODDataCollector:
    """
    Extracts EOD turnover, price change, and delivery proxy metrics from daily OHLCV DataFrames.
    Never fabricates missing delivery data; marks unavailable fields as None / UNKNOWN.
    """

    @staticmethod
    def extract_eod_metrics(daily_df: Optional[pd.DataFrame], delivery_pct: Optional[float] = None, avg_delivery_pct: Optional[float] = None) -> Dict[str, Any]:
        if daily_df is None or daily_df.empty or len(daily_df) < 2:
            return {
                "status": "UNKNOWN",
                "close": None,
                "prev_close": None,
                "eod_return_pct": None,
                "avg_turnover": None,
                "delivery_pct": delivery_pct,
                "delivery_change_pct": None,
            }

        close_col = "Close" if "Close" in daily_df.columns else ("close" if "close" in daily_df.columns else None)
        vol_col = "Volume" if "Volume" in daily_df.columns else ("volume" if "volume" in daily_df.columns else None)
        if not close_col or not vol_col:
            return {
                "status": "UNKNOWN",
                "close": None,
                "prev_close": None,
                "eod_return_pct": None,
                "avg_turnover": None,
                "delivery_pct": delivery_pct,
                "delivery_change_pct": None,
            }

        import numpy as np
        aligned = pd.DataFrame({
            "close": pd.to_numeric(daily_df[close_col].squeeze(), errors="coerce"),
            "volume": pd.to_numeric(daily_df[vol_col].squeeze(), errors="coerce"),
        }).replace([np.inf, -np.inf], np.nan)

        # Latest two consecutive trading sessions must both be valid; never compare against an older session
        if (
            len(aligned) < 2
            or aligned.iloc[-1].isna().any()
            or aligned.iloc[-2].isna().any()
            or aligned.iloc[-1]["close"] <= 0
            or aligned.iloc[-1]["volume"] <= 0
            or aligned.iloc[-2]["close"] <= 0
            or aligned.iloc[-2]["volume"] <= 0
        ):
            return {
                "status": "UNKNOWN",
                "close": None,
                "prev_close": None,
                "eod_return_pct": None,
                "avg_turnover": None,
                "delivery_pct": delivery_pct,
                "delivery_change_pct": None,
            }

        aligned = aligned.dropna()
        aligned = aligned[(aligned["close"] > 0) & (aligned["volume"] > 0)]
        if len(aligned) < 2:
            return {
                "status": "UNKNOWN",
                "close": None,
                "prev_close": None,
                "eod_return_pct": None,
                "avg_turnover": None,
                "delivery_pct": delivery_pct,
                "delivery_change_pct": None,
            }

        closes = aligned["close"]
        vols = aligned["volume"]
        curr_c = float(closes.iloc[-1])
        prev_c = float(closes.iloc[-2])
        eod_ret = round(((curr_c - prev_c) / prev_c) * 100.0, 2) if prev_c > 0 else None

        tail_n = min(20, len(daily_df))
        turnovers = closes.iloc[-tail_n:] * vols.iloc[-tail_n:]
        avg_turnover = round(float(turnovers.mean()), 2) if not turnovers.empty else None

        deliv_chg = None
        if delivery_pct is not None and avg_delivery_pct is not None and avg_delivery_pct > 0:
            deliv_chg = round(delivery_pct - avg_delivery_pct, 2)

        return {
            "status": "OK",
            "close": round(curr_c, 2),
            "prev_close": round(prev_c, 2),
            "eod_return_pct": eod_ret,
            "avg_turnover": avg_turnover,
            "delivery_pct": delivery_pct,
            "delivery_change_pct": deliv_chg,
            "retrieved_at": time.time(),
        }
