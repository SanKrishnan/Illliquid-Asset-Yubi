from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.features import FEATURE_COLUMNS, build_features


@dataclass
class ValuationReport:
    mae: float
    rmse: float
    empirical_coverage: float
    nominal_coverage: float
    mean_interval_width: float
    calibrated_q_hat: float


class IlliquidValuationEngine:
    def __init__(self, alpha: float = 0.10, random_state: int = 42) -> None:
        if not (0.0 < alpha < 0.5):
            raise ValueError("alpha must be strictly between 0 and 0.5")
        self.alpha = alpha
        self.nominal_coverage = 1.0 - alpha
        self.random_state = random_state

        self.point_model = HistGradientBoostingRegressor(
            max_iter=180,
            learning_rate=0.05,
            max_depth=5,
            min_samples_leaf=20,
            random_state=random_state,
        )
        self.spread_model = GradientBoostingRegressor(
            loss="quantile",
            alpha=1.0 - (alpha / 2.0),
            n_estimators=120,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=20,
            random_state=random_state,
        )
        self.conformal_q_hat: float = 1.0
        self.is_fitted: bool = False

    def fit(self, df: pd.DataFrame, target_col: str = "target_price") -> ValuationReport:
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in DataFrame")

        n_rows = len(df)
        if n_rows < 60:
            raise ValueError("At least 60 rows are required to train and calibrate")

        X = build_features(df)
        y = pd.to_numeric(df[target_col], errors="coerce").to_numpy(dtype=float)
        if not np.all(np.isfinite(y)):
            raise ValueError("Target column contains NaN or infinite values")

        split_train = int(n_rows * 0.65)
        split_cal = int(n_rows * 0.85)

        X_train, y_train = X.iloc[:split_train], y[:split_train]
        X_cal, y_cal = X.iloc[split_train:split_cal], y[split_train:split_cal]
        X_test, y_test = X.iloc[split_cal:], y[split_cal:]

        self.point_model.fit(X_train, y_train)
        train_pred = self.point_model.predict(X_train)
        train_abs_err = np.maximum(np.abs(y_train - train_pred), 1e-3)

        self.spread_model.fit(X_train, train_abs_err)

        cal_pred = self.point_model.predict(X_cal)
        cal_scale = np.maximum(self.spread_model.predict(X_cal), 0.1)
        nonconformity_scores = np.abs(y_cal - cal_pred) / cal_scale

        n_cal = len(nonconformity_scores)
        q_level = min(1.0, max(0.0, np.ceil((n_cal + 1) * (1.0 - self.alpha)) / n_cal))
        self.conformal_q_hat = float(np.quantile(nonconformity_scores, q_level, method="higher"))
        self.is_fitted = True

        test_pred, lower, upper, _ = self.predict_with_uncertainty(X_test)
        mae = float(mean_absolute_error(y_test, test_pred))
        rmse = float(root_mean_squared_error(y_test, test_pred))
        covered = (y_test >= lower) & (y_test <= upper)
        empirical_coverage = float(np.mean(covered))
        mean_width = float(np.mean(upper - lower))

        return ValuationReport(
            mae=mae,
            rmse=rmse,
            empirical_coverage=empirical_coverage,
            nominal_coverage=self.nominal_coverage,
            mean_interval_width=mean_width,
            calibrated_q_hat=self.conformal_q_hat,
        )

    def predict_with_uncertainty(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before calling predict_with_uncertainty")

        X = build_features(df)[FEATURE_COLUMNS]
        point_est = self.point_model.predict(X)
        scale = np.maximum(self.spread_model.predict(X), 0.1)
        half_width = self.conformal_q_hat * scale

        lower = np.maximum(0.0, point_est - half_width)
        upper = np.maximum(lower, point_est + half_width)
        uncertainty_score = upper - lower

        return point_est, lower, upper, uncertainty_score