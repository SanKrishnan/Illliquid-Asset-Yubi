from __future__ import annotations

import numpy as np
import pandas as pd


def generate_illiquid_bond_dataset(n_samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    if n_samples < 10:
        raise ValueError("n_samples must be at least 10")

    rng = np.random.default_rng(seed)

    time_to_maturity_yrs = rng.uniform(0.5, 15.0, size=n_samples)
    coupon_rate_pct = rng.uniform(4.5, 12.5, size=n_samples)
    credit_spread_bps = rng.lognormal(mean=5.1, sigma=0.55, size=n_samples)
    benchmark_yield_pct = rng.uniform(5.2, 8.2, size=n_samples)
    days_since_last_trade = rng.integers(1, 180, size=n_samples)
    bid_ask_spread_bps = np.clip(
        15.0 + 0.65 * days_since_last_trade + rng.normal(0.0, 12.0, size=n_samples),
        8.0,
        250.0,
    )
    issue_size_cr = rng.uniform(25.0, 1500.0, size=n_samples)
    liquidity_score = np.clip(
        1.0 / (1.0 + 0.025 * days_since_last_trade + 0.004 * bid_ask_spread_bps),
        0.01,
        0.99,
    )

    ytm_pct = benchmark_yield_pct + (credit_spread_bps / 100.0)
    annual_coupon = coupon_rate_pct
    periods = np.maximum(1, np.round(time_to_maturity_yrs * 2).astype(int))
    half_rate = (ytm_pct / 100.0) / 2.0
    half_coupon = (annual_coupon / 100.0) / 2.0 * 100.0

    discount_factors = (1.0 + half_rate) ** (-periods)
    pv_coupons = half_coupon * np.where(
        np.abs(half_rate) > 1e-9,
        (1.0 - discount_factors) / np.maximum(half_rate, 1e-9),
        periods,
    )
    pv_principal = 100.0 * discount_factors
    fair_clean_price = pv_coupons + pv_principal

    illiquidity_discount = -0.018 * (1.0 - liquidity_score) * time_to_maturity_yrs * 100.0
    noise_std = 0.25 + 2.4 * (1.0 - liquidity_score) + 0.008 * bid_ask_spread_bps
    observed_trade_price = fair_clean_price + illiquidity_discount + rng.normal(0.0, noise_std)
    observed_trade_price = np.clip(observed_trade_price, 25.0, 160.0)

    return pd.DataFrame(
        {
            "time_to_maturity_yrs": time_to_maturity_yrs,
            "coupon_rate_pct": coupon_rate_pct,
            "credit_spread_bps": credit_spread_bps,
            "benchmark_yield_pct": benchmark_yield_pct,
            "days_since_last_trade": days_since_last_trade.astype(float),
            "bid_ask_spread_bps": bid_ask_spread_bps,
            "issue_size_cr": issue_size_cr,
            "liquidity_score": liquidity_score,
            "fair_clean_price": fair_clean_price,
            "target_price": observed_trade_price,
        }
    )