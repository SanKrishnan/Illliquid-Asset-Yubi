from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS: list[str] = [
    "time_to_maturity_yrs",
    "coupon_rate_pct",
    "credit_spread_bps",
    "benchmark_yield_pct",
    "days_since_last_trade",
    "bid_ask_spread_bps",
    "issue_size_cr",
    "liquidity_score",
    "implied_ytm_pct",
    "spread_to_coupon_ratio",
    "illiquidity_duration_proxy",
    "log_issue_size",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    required = {
        "time_to_maturity_yrs",
        "coupon_rate_pct",
        "credit_spread_bps",
        "benchmark_yield_pct",
        "days_since_last_trade",
        "bid_ask_spread_bps",
        "issue_size_cr",
        "liquidity_score",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required input columns: {sorted(missing)}")

    out = pd.DataFrame(index=df.index)
    for col in required:
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        if not np.all(np.isfinite(vals)):
            raise ValueError(f"Column '{col}' contains NaN or infinite values")
        out[col] = vals

    out["implied_ytm_pct"] = out["benchmark_yield_pct"] + (out["credit_spread_bps"] / 100.0)
    out["spread_to_coupon_ratio"] = out["credit_spread_bps"] / np.maximum(
        out["coupon_rate_pct"] * 100.0, 1.0
    )
    out["illiquidity_duration_proxy"] = (1.0 - out["liquidity_score"]) * np.sqrt(
        np.maximum(out["time_to_maturity_yrs"], 0.0)
    )
    out["log_issue_size"] = np.log1p(np.maximum(out["issue_size_cr"], 0.0))

    return out[FEATURE_COLUMNS]