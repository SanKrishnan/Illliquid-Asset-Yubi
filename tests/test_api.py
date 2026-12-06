from __future__ import annotations

from fastapi.testclient import TestClient

from src.api import app


def test_api_lifecycle_and_endpoints() -> None:
    with TestClient(app) as client:
        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json() == {"status": "ok"}

        metrics_res = client.get("/calibration-metrics")
        assert metrics_res.status_code == 200
        metrics = metrics_res.json()
        assert 0.80 <= metrics["empirical_coverage"] <= 1.0
        assert metrics["calibrated_q_hat"] > 0.0

        quote_payload = {
            "time_to_maturity_yrs": 5.5,
            "coupon_rate_pct": 8.25,
            "credit_spread_bps": 185.0,
            "benchmark_yield_pct": 6.80,
            "days_since_last_trade": 42.0,
            "bid_ask_spread_bps": 55.0,
            "issue_size_cr": 450.0,
            "liquidity_score": 0.41,
        }
        val_res = client.post("/value-instrument", json=quote_payload)
        assert val_res.status_code == 200
        body = val_res.json()
        assert 0.0 <= body["lower_bound"] <= body["fair_price_estimate"] <= body["upper_bound"]
        assert body["interval_width"] >= 0.0


def test_api_rejects_out_of_bounds_payload() -> None:
    with TestClient(app) as client:
        bad_payload = {
            "time_to_maturity_yrs": -2.0,
            "coupon_rate_pct": 8.25,
            "credit_spread_bps": 185.0,
            "benchmark_yield_pct": 6.80,
            "days_since_last_trade": 42.0,
            "bid_ask_spread_bps": 55.0,
            "issue_size_cr": 450.0,
            "liquidity_score": 1.5,
        }
        res = client.post("/value-instrument", json=bad_payload)
        assert res.status_code == 422
