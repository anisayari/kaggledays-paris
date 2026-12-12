"""Fold-safe monthly stacking for the first sales forecast notebook."""

from functools import cache

import numpy as np
import pandas as pd

from features import product_counts
from folds import ProductSales, fit_forecast


def forecast_chain(train, test, features, params, folds=5):
    """Predict log sales without reintroducing held-out SKUs through past months.

    The training feature for a product in group B, when evaluating group A,
    must come from an earlier model that excluded *both* A and B. Reuse an
    earlier model's predictions for every request with the same exclusions.
    """
    months = (1, 2, 3)
    if not 4 <= folds <= train.sku_hash.nunique():
        raise ValueError("Three-month stacking needs at least four product folds")
    for data in (train, test):
        if (set(data.month) != set(months) or data.sku_hash.isna().any()
                or data.sku_hash.astype(str).str.strip().eq("").any()
                or data.duplicated(["sku_hash", "month"]).any()):
            raise ValueError("Expected distinct product rows for months 1 to 3")
    if set(features).intersection({"target", "y", "mean_target"}):
        raise ValueError("Pass only label-independent feature columns")

    groups = pd.Categorical(train.sku_hash).codes % folds
    training = {}
    testing = {}
    encoders = {}
    for month in months:
        rows = train.month == month
        training[month] = train.loc[rows].assign(fold=groups[rows]).reset_index(drop=True)
        if training[month].fold.nunique() != folds:
            raise ValueError("Each month must cover every product fold")
        testing[month] = test.loc[test.month == month].reset_index(drop=True)
        encoders[month] = ProductSales(training[month], testing[month])

    @cache
    def forecast(month, excluded):
        current = training[month].copy()
        future = testing[month].copy()
        hidden = current.fold.isin(excluded)
        fit = np.flatnonzero(~hidden)
        valid = np.flatnonzero(hidden)
        columns = list(features)
        for earlier in range(1, month):
            name = f"oof_m{earlier}"
            columns.append(name)
            withheld, projected = forecast(earlier, excluded)
            current[name] = current.sku_hash.map(withheld)
            for group in range(folds):
                if group in excluded:
                    continue
                nested, _ = forecast(earlier, excluded | {group})
                mask = current.fold == group
                current.loc[mask, name] = current.loc[mask, "sku_hash"].map(nested)
            if projected is not None:
                future[name] = future.sku_hash.map(projected)

        def build(rows, other, predict):
            parts = [current.iloc[rows], current.iloc[other]]
            if predict:
                parts.append(future)
            averages = encoders[month].encode(rows, other)
            counts = product_counts(parts)
            matrices = [np.column_stack((part[columns].to_numpy(dtype=float), counts[i], averages[i]))
                        for i, part in enumerate(parts)]
            return matrices[0], matrices[1], matrices[2] if predict else None

        _, held, predictions, _ = fit_forecast(
            params, fit, valid, np.log1p(encoders[month].targets), build, predict=len(excluded) == 1
        )
        observed = pd.Series(held, index=current.loc[hidden, "sku_hash"])
        projected = pd.Series(predictions, index=future.sku_hash) if predictions is not None else None
        return observed, projected

    oof = np.empty(len(train))
    predictions = np.empty(len(test))
    for month in months:
        results = [forecast(month, frozenset([group])) for group in range(folds)]
        held = pd.concat([part for part, _ in results], verify_integrity=True)
        projected = pd.concat([part for _, part in results], axis=1).mean(axis=1)
        oof[train.month == month] = train.loc[train.month == month, "sku_hash"].map(held)
        predictions[test.month == month] = test.loc[test.month == month, "sku_hash"].map(projected)
    forecast.cache_clear()
    if not np.isfinite(oof).all() or not np.isfinite(predictions).all():
        raise ValueError("Missing or non-finite monthly forecast")
    return oof, predictions
