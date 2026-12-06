from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
import pandas as pd
from pydantic import BaseModel, Field

from src.data_generator import generate_illiquid_bond_dataset
from src.valuation_engine import IlliquidValuationEngine, ValuationReport


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    engine = IlliquidValuationEngine(alpha=0.10, random_state=42)
    train_df = generate_illiquid_bond_dataset(n_samples=1200, seed=42)
    report = engine.fit(train_df)
    app.state.engine = engine
    app.state.report = report
    yield


app = FastAPI(
    title="Illiquid Fixed-Income Valuation & Calibration API",
    version="0.1.0",
    lifespan=lifespan,
)


class InstrumentQuoteRequest(BaseModel):
    time_to_maturity_yrs: float = Field(..., gt=0.0, le=50.0)
    coupon_rate_pct: float = Field(..., ge=0.0, le=30.0)
    credit_spread_bps: float = Field(..., ge=0.0, le=5000.0)
    benchmark_yield_pct: float = Field(..., ge=-2.0, le=25.0)
    days_since_last_trade: float = Field(..., ge=0.0, le=3650.0)
    bid_ask_spread_bps: float = Field(..., ge=0.0, le=2000.0)
    issue_size_cr: float = Field(..., gt=0.0, le=100000.0)
    liquidity_score: float = Field(..., gt=0.0, lt=1.0)


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    is_ready = hasattr(request.app.state, "engine") and request.app.state.engine.is_fitted
    return {"status": "ok" if is_ready else "initializing"}


@app.get("/calibration-metrics")
def calibration_metrics(request: Request) -> dict[str, float]:
    report: ValuationReport = request.app.state.report
    return {
        "mae": report.mae,
        "rmse": report.rmse,
        "empirical_coverage": report.empirical_coverage,
        "nominal_coverage": report.nominal_coverage,
        "mean_interval_width": report.mean_interval_width,
        "calibrated_q_hat": report.calibrated_q_hat,
    }


@app.post("/value-instrument")
def value_instrument(payload: InstrumentQuoteRequest, request: Request) -> dict[str, float]:
    engine: IlliquidValuationEngine = request.app.state.engine
    try:
        frame = pd.DataFrame([payload.model_dump()])
        point, lower, upper, width = engine.predict_with_uncertainty(frame)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "fair_price_estimate": float(point[0]),
        "lower_bound": float(lower[0]),
        "upper_bound": float(upper[0]),
        "interval_width": float(width[0]),
        "nominal_coverage": float(engine.nominal_coverage),
    }
