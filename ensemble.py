"""Combine the three Kaggle Days Paris forecasts by ID using the published weights."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


def check_ids(frame):
    if "ID" not in frame or frame.empty:
        raise ValueError("A non-empty ID column is required")
    if (frame.ID.isna().any() or frame.ID.astype(str).str.strip().eq("").any()
            or frame.ID.duplicated().any()):
        raise ValueError("Every row must have a non-empty, unique ID")


def read_rows(path, expected=None):
    # Keep literal identifiers such as NA and 001. Other fields, including
    # missing numeric values, still use the standard pandas parser.
    frame = pd.read_csv(path, converters={"ID": str, "sku_hash": str})
    check_ids(frame)
    if expected is not None and set(frame.ID) != set(expected):
        raise ValueError(f"{path} does not contain the expected IDs")
    return frame


def blend(first, second, standalone):
    series = []
    for frame in (first, second, standalone):
        check_ids(frame)
        if "target" not in frame:
            raise ValueError("A target column is required")
        values = pd.to_numeric(frame.set_index("ID")["target"])
        if values.isna().any() or not np.isfinite(values).all():
            raise ValueError("Predictions must be finite")
        if series and not series[0].index.sort_values().equals(values.index.sort_values()):
            raise ValueError("Submission ID sets differ")
        series.append(values)
    target = (0.25 * series[0] + 0.50 * series[1] + 0.25 * series[2]) * 0.93
    return target.reindex(series[0].index).rename("target").reset_index()


def save_new(frame, path):
    # Publishing via a hard link preserves the CLI's exclusive-create contract
    # even if another run reaches the same destination during serialization.
    with TemporaryDirectory(dir=path.parent) as temp:
        # Preserve pandas' compression inference from the requested suffix.
        staging = Path(temp) / path.name
        frame.to_csv(staging, index=False)
        os.link(staging, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forecasts", nargs=3, type=Path, help="nb1, nb2, nb2 without nb1 features")
    parser.add_argument("-o", "--output", type=Path, default=Path("ensemble.csv"))
    args = parser.parse_args()
    try:
        combined = blend(*(read_rows(p) for p in args.forecasts))
        save_new(combined, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
