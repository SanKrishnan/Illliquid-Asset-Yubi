from __future__ import annotations

import numpy as np
import pytest

from src.data_generator import generate_illiquid_bond_dataset
from src.valuation_engine import IlliquidValuationEngine


def test_interval_ordering_and_non_negativity_invariant() -> None:
    df = generate_illiquid_bond_dataset(n_samples=600, seed=101)
    engine = IlliquidValuationEngine(alpha=0.10, random_state=101)
    engine.fit(df)

    features_only = df.drop(columns=["target_price", "fair_clean_price"])
    points, lower, upper, width = engine.predict_with_uncertainty(features_only)

    assert np.all(np.isfinite(points))
    assert np.all(lower >= 0.0)
    assert np.all(upper >= lower)
    assert np.all(points >= lower - 1e-6)
    assert np.all(points <= upper + 1e-6)
    assert np.allclose(width, upper - lower, atol=1e-7)


def test_determinism_across_repeated_runs() -> None:
    df = generate_illiquid_bond_dataset(n_samples=400, seed=7)
    e1 = IlliquidValuationEngine(alpha=0.10, random_state=7)
    e2 = IlliquidValuationEngine(alpha=0.10, random_state=7)

    r1 = e1.fit(df)
    r2 = e2.fit(df)

    assert r1.mae == pytest.approx(r2.mae)
    assert r1.empirical_coverage == pytest.approx(r2.empirical_coverage)

    test_df = df.iloc[:20].drop(columns=["target_price", "fair_clean_price"])
    p1, l1, u1, _ = e1.predict_with_uncertainty(test_df)
    p2, l2, u2, _ = e2.predict_with_uncertainty(test_df)

    assert np.allclose(p1, p2)
    assert np.allclose(l1, l2)
    assert np.allclose(u1, u2)


def test_illiquidity_widens_uncertainty_on_stressed_quotes() -> None:
    df = generate_illiquid_bond_dataset(n_samples=800, seed=21)
    engine = IlliquidValuationEngine(alpha=0.10, random_state=21)
    engine.fit(df)

    base = df.iloc[:10].drop(columns=["target_price", "fair_clean_price"]).copy()
    liquid_case = base.copy()
    liquid_case["days_since_last_trade"] = 1.0
    liquid_case["bid_ask_spread_bps"] = 12.0
    liquid_case["liquidity_score"] = 0.92

    illiquid_case = base.copy()
    illiquid_case["days_since_last_trade"] = 175.0
    illiquid_case["bid_ask_spread_bps"] = 220.0
    illiquid_case["liquidity_score"] = 0.05

    _, _, _, w_liquid = engine.predict_with_uncertainty(liquid_case)
    _, _, _, w_illiquid = engine.predict_with_uncertainty(illiquid_case)

    assert np.mean(w_illiquid) > np.mean(w_liquid)


def test_rejects_invalid_and_non_finite_inputs() -> None:
    df = generate_illiquid_bond_dataset(n_samples=200, seed=5)
    engine = IlliquidValuationEngine(alpha=0.10, random_state=5)
    engine.fit(df)

    bad = df.iloc[:3].drop(columns=["target_price", "fair_clean_price"]).copy()
    bad.loc[bad.index[0], "credit_spread_bps"] = np.nan

    with pytest.raises(ValueError):
        engine.predict_with_uncertainty(bad)