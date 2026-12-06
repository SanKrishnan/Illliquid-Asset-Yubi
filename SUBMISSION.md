Submission Header: Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration
Candidate Name: Sanjana Krishnan
Institution & Roll Identifier: Vellore Institute of Technology | 23BCE10594
GitHub Repository Link: https://github.com/<your-username>/yubi-challenge-2
Target Commit Hash: <REPLACE_WITH_EXACT_COMMIT_SHA_BEFORE_5PM_IST>

## 1. Problem Definition
Corporate bonds and structured fixed-income instruments in emerging debt markets frequently trade sporadically, leaving multi-week gaps between observable prints. Standard discounted cash-flow (DCF) models assume continuous yield curves and tight bid-ask liquidity, systematically mispricing stale instruments and failing to quantify valuation risk. The core engineering challenge is building a deterministic valuation engine that estimates fair clean price from sparse instrument metadata while outputting mathematically calibrated prediction intervals whose empirical coverage matches nominal guarantees across varying liquidity regimes.

## 2. Solution Approach with Use Case
From a fixed-income risk desk perspective, the workflow operates in four steps:
1. **Validation & Feature Derivation:** Raw instrument attributes (maturity, coupon, credit spread, benchmark yield, staleness in days, bid-ask width, issue size, liquidity score) are validated for finiteness and transformed into domain proxies such as implied yield-to-maturity and illiquidity-weighted duration.
2. **Point Estimation:** A regularized histogram gradient-boosted regressor estimates fair clean price without relying on static lookup tables.
3. **Heteroscedastic Uncertainty Modeling:** A secondary quantile gradient-boosted model predicts conditional residual scale from instrument features so stale or wide-spread bonds receive wider uncertainty bands than liquid issues.
4. **Split-Conformal Calibration:** Using a held-out calibration partition, nonconformity scores $s_i = \vert{}y_i - \hat{y}_i\vert{} / \hat{\sigma}_i$ are computed to extract the finite-sample conformal quantile $\hat{q}$, producing intervals $[\max(0, \hat{y} - \hat{q}\hat{\sigma}), \hat{y} + \hat{q}\hat{\sigma}]$.

**Decision Trade-Off:** Split conformal calibration over a heteroscedastic residual estimator was selected instead of Bayesian neural ensembles or raw quantile regression. Uncalibrated quantile trees routinely under-cover on out-of-sample tail spreads, whereas split conformal provides distribution-free finite-sample coverage guarantees with sub-millisecond inference latency.

## 3. User Interface Design
The system exposes two interfaces suited for automated evaluation and risk-desk integration:
- **CLI Runner (`python -m src.cli`):** Executes end-to-end training, calibration, and inference (supporting both synthetic stress datasets and external `--input` CSV files), emitting structured JSON metrics and sample interval bounds.
- **REST API (`src/api.py`):** Provides `/health`, `/calibration-metrics`, and `/value-instrument` endpoints backed by Pydantic schema validation and OpenAPI documentation at `/docs`.

## 4. System Architecture & Technical Approach
Let $x \in \mathbb{R}^{12}$ denote the engineered feature vector combining raw bond parameters with `implied_ytm_pct`, `spread_to_coupon_ratio`, `illiquidity_duration_proxy` $(1 - L)\sqrt{T}$, and `log_issue_size`. Data is partitioned into disjoint training (65%), calibration (20%), and test (15%) splits to prevent calibration leakage. `HistGradientBoostingRegressor` (`max_depth=5`, `min_samples_leaf=20`) captures non-linear yield-spread interactions efficiently in $O(N \log N)$ histogram binning time, while `GradientBoostingRegressor(loss="quantile")` models conditional residual dispersion. Calibration computes $\hat{q}$ at level $\lceil (n_{\text{cal}} + 1)(1 - \alpha) \rceil / n_{\text{cal}}$ using `numpy.quantile(..., method="higher")`.

## 5. Invariants, Concurrency & Edge Conditions
- **Interval Ordering & Non-Negativity:** Every prediction guarantees $0 \le \text{lower} \le \text{point} \le \text{upper}$ and $\text{width} = \text{upper} - \text{lower}$.
- **Deterministic Reproducibility:** Fixed seeds (`random_state=42`) yield bitwise-identical point estimates, conformal quantiles, and coverage metrics across runs.
- **Liquidity Monotonicity Under Stress:** Stressed quotes (`days_since_last_trade=175`, `bid_ask_spread_bps=220`, `liquidity_score=0.05`) produce strictly wider mean uncertainty intervals than liquid quotes.
- **Input Hygiene & Concurrency:** FastAPI initializes the fitted engine once via `lifespan` startup state rather than import-time side effects, while `build_features` and Pydantic validators reject `NaN`, `Inf`, missing columns, and out-of-range spreads with deterministic `ValueError`/`422` responses.

## 6. Empirical Benchmarks & Performance Metrics
Evaluated on $N = 1,200$ instruments ($\alpha = 0.10$, nominal coverage $90.0\%$, seed $42$, Python 3.11):
- **End-to-End Runtime:** `905.19 ms` (full train, calibration, and inference)
- **Out-of-Sample MAE / RMSE:** `2.5263` / `3.2977` price points (par = 100)
- **Empirical Coverage vs. Nominal:** `0.9000` (`90.0%` achieved vs. `90.0%` target)
- **Calibrated Conformal Multiplier ($\hat{q}$):** `1.7541` (mean interval width: `11.0079`)

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Off:** Splitting 20% of data for conformal calibration reduces point-model training sample size in exchange for rigorous finite-sample coverage guarantees without distributional assumptions.
- **10x Scale Bottleneck & Remediation:** At 10x throughput or multi-million instrument universes, single-node in-memory DataFrame feature construction and synchronous HTTP inference become bottlenecks. Remediation involves pre-serializing fitted artifacts (`joblib`), vectorizing batch inference endpoints (`/value-batch`), and introducing periodic rolling conformal recalibration without full model retraining.

## 8. AI Assistance Audit Log
- **Tools Used:** Gemini (code scaffolding, test design, and documentation review).
- **Flawed AI Output & Fix:** Initial AI-generated FastAPI code executed `_engine.fit(...)` at module import time inside `src/api.py`, causing test imports to trigger heavy training side effects and complicating error handling. I diagnosed the lifecycle coupling and refactored initialization into an explicit FastAPI `@asynccontextmanager` `lifespan` handler backed by `app.state`.