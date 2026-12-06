from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import pandas as pd

from src.data_generator import generate_illiquid_bond_dataset
from src.valuation_engine import IlliquidValuationEngine


def main() -> int:
    parser = argparse.ArgumentParser(description="Run illiquid asset valuation benchmark.")
    parser.add_argument("--samples", type=int, default=1200)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input", type=str, default=None, help="Optional CSV file path to score.")
    parser.add_argument("--run-all", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    train_df = generate_illiquid_bond_dataset(n_samples=args.samples, seed=args.seed)
    engine = IlliquidValuationEngine(alpha=args.alpha, random_state=args.seed)
    report = engine.fit(train_df)

    if args.input:
        input_path = Path(args.input)
        if not input_path.exists():
            raise FileNotFoundError(f"Input CSV not found: {input_path}")
        eval_df = pd.read_csv(input_path)
        sample_slice = eval_df.drop(columns=["target_price", "fair_clean_price"], errors="ignore")
    else:
        sample_slice = train_df.iloc[-5:].drop(
            columns=["target_price", "fair_clean_price"], errors="ignore"
        )

    points, lowers, uppers, widths = engine.predict_with_uncertainty(sample_slice)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    summary = {
        "elapsed_ms": round(elapsed_ms, 2),
        "metrics": {
            "mae": round(report.mae, 4),
            "rmse": round(report.rmse, 4),
            "empirical_coverage": round(report.empirical_coverage, 4),
            "nominal_coverage": round(report.nominal_coverage, 4),
            "mean_interval_width": round(report.mean_interval_width, 4),
            "calibrated_q_hat": round(report.calibrated_q_hat, 4),
        },
        "sample_predictions": [
            {
                "index": int(idx),
                "point": round(float(p), 4),
                "lower": round(float(lo), 4),
                "upper": round(float(hi), 4),
                "width": round(float(w), 4),
            }
            for idx, (p, lo, hi, w) in enumerate(zip(points, lowers, uppers, widths))
        ],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
