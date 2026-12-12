"""Combine the three Kaggle Days Paris forecasts by ID using the published weights."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def blend(first, second, standalone):
    series = []
    for frame in (first, second, standalone):
        if frame.empty or frame.ID.isna().any() or frame.ID.duplicated().any():
            raise ValueError("Every submission must have non-empty, unique IDs")
        values = pd.to_numeric(frame.set_index("ID")["target"])
        if not np.isfinite(values).all():
            raise ValueError("Predictions must be finite")
        if series and not series[0].index.sort_values().equals(values.index.sort_values()):
            raise ValueError("Submission ID sets differ")
        series.append(values)
    target = (0.25 * series[0] + 0.50 * series[1] + 0.25 * series[2]) * 0.93
    return target.reindex(series[0].index).rename("target").reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forecasts", nargs=3, type=Path, help="nb1, nb2, nb2 without nb1 features")
    parser.add_argument("-o", "--output", type=Path, default=Path("ensemble.csv"))
    args = parser.parse_args()
    try:
        combined = blend(*(pd.read_csv(p, dtype={"ID": str}) for p in args.forecasts))
        combined.to_csv(args.output, index=False, mode="x")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
