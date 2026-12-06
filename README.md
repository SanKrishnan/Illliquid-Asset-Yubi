# Illiquid Fixed-Income Asset Valuation & Uncertainty Calibration

Deterministic fair-price estimation and split-conformal uncertainty calibration engine for sporadically traded fixed-income instruments (Yubi Engineering Campus Challenge — Problem 2).

## Architecture Flow

```text
Raw Quote / CSV ─► Feature & Hygiene Validator ─► HistGradientBoosting Point Estimator
                                                             │
Calibrated Interval [lower, upper] ◄─ Split-Conformal q̂ ◄─ Quantile Residual Scale Model