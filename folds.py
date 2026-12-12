"""Repeated cross-validation for the monthly XGBoost forecasts.

Adapted from the mlcrate approach in nb2. Each row contributes one
out-of-fold estimate per repeat, irrespective of its position in the file.
"""

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    RepeatedKFold,
    RepeatedStratifiedKFold,
    train_test_split,
)

PRODUCT_COLUMNS = [
    "product_type", "product_gender", "macro_function", "function", "sub_function",
    "model", "aesthetic_sub_line", "macro_material", "month",
]


class ProductSales:
    """Encode product-level sales within each split, on the original sales scale."""

    def __init__(self, train, test):
        # Assign integer keys once. Only descriptors, never targets, are shared
        # across the partitions. Positions correspond to the notebook matrices.
        products = pd.concat([train[PRODUCT_COLUMNS], test[PRODUCT_COLUMNS]], ignore_index=True)
        codes = products.groupby(PRODUCT_COLUMNS, sort=False, dropna=False).ngroup().to_numpy()
        self.train = codes[:len(train)]
        self.test = codes[len(train):]
        self.size = int(codes.max()) + 1
        self.train_index = train.index.copy()
        self.test_index = test.index.copy()
        self.targets = train["target"].to_numpy(dtype=float, copy=True)
        if not np.isfinite(self.targets).all() or (self.targets < 0).any():
            raise ValueError("Sales targets must be finite and non-negative")

    def encode(self, fit, valid):
        groups = self.train[fit]
        labels = self.targets[fit]
        count = np.bincount(groups, minlength=self.size)
        total = np.bincount(groups, weights=labels, minlength=self.size)
        # Unknown groups and singletons have no peer observation. XGBoost
        # accepts missing values, so no unrelated labels are needed as a prior.
        means = np.divide(total, count, out=np.full(self.size, np.nan), where=count > 0)
        peers = count[groups] - 1
        leave_one_out = np.divide(total[groups] - labels, peers,
                                  out=np.full(len(groups), np.nan), where=peers > 0)
        return leave_one_out, means[self.train[valid]], means[self.test]


def _select_rounds(config, budget, patience, verbose, rows, y, build):
    """Select an iteration count without exposing the evaluation split."""
    import xgboost as xgb

    if not patience or len(rows) < 2:
        return budget
    fit, stopping = train_test_split(rows, test_size=0.2, random_state=4242)
    fit_data, stopping_data, _ = build(fit, stopping, False)
    inner = xgb.DMatrix(fit_data, label=y[fit])
    monitor = xgb.DMatrix(stopping_data, label=y[stopping])
    tuned = xgb.train(config, inner, budget, evals=[(monitor, "stopping")],
                      early_stopping_rounds=patience, verbose_eval=verbose)
    return tuned.best_iteration + 1


def fit_forecast(params, rows, valid, y, build, *, predict=True):
    """Fit on all training rows after tuning. Score on untouched rows last.

    build(fit, other, predict) must fit any encoders using only fit, then
    transform those rows, other and optionally the competition test rows.
    """
    import xgboost as xgb

    config = dict(params)
    budget = config.pop("nrounds", 100000)
    patience = config.pop("early_stopping_rounds", 50)
    verbose = config.pop("verbose_eval", False)
    rounds = _select_rounds(config, budget, patience, verbose, rows, y, build)
    fit_data, valid_data, test_data = build(rows, valid, predict)
    model = xgb.train(config, xgb.DMatrix(fit_data, label=y[rows]), rounds)
    evaluation = xgb.DMatrix(valid_data, label=y[valid])
    forecasts = model.predict(evaluation)
    # Keep the caller's metric, including the last metric in a list.
    score = float(model.eval(evaluation).rsplit(":", 1)[-1])
    predicted = model.predict(xgb.DMatrix(test_data)) if test_data is not None else None
    return model, forecasts, predicted, score


def train_kfold(params, x_train, y_train, x_test=None, folds=5, stratify=None,
                random_state=4242, repeats=10, product_sales=None, retain_models=True,
                transform=None):
    """Average forecasts over folds and rows over repeats, in the supplied order."""
    for column in (y_train, stratify):
        if (isinstance(column, pd.Series) and isinstance(x_train, pd.DataFrame)
                and not column.index.equals(x_train.index)):
            raise ValueError("Training labels and strata must use the feature index")
    y = np.asarray(y_train, dtype=float)
    if y.shape != (len(x_train),) or not np.isfinite(y).all():
        raise ValueError("Expected one finite label per training row")
    if isinstance(x_train, pd.DataFrame) and isinstance(x_test, pd.DataFrame):
        x_test = x_test[x_train.columns]
    if product_sales is not None:
        if (len(product_sales.train) != len(x_train)
                or x_test is None or len(product_sales.test) != len(x_test)):
            raise ValueError("Product rows must match training and prediction matrices")
        for frame, expected in ((x_train, product_sales.train_index), (x_test, product_sales.test_index)):
            if isinstance(frame, pd.DataFrame) and not frame.index.equals(expected):
                raise ValueError("Product rows must use the feature index")

    def build(fit, valid, predict):
        test = x_test if predict else None
        if transform is None:
            x = np.asarray(x_train)
            first, second = x[fit], x[valid]
            if test is not None:
                test = np.asarray(test)
        else:
            first, second, test = transform(x_train.iloc[fit], x_train.iloc[valid], test)
        if product_sales is not None:
            fit_mean, valid_mean, test_mean = product_sales.encode(fit, valid)
            first = np.column_stack((first, fit_mean))
            second = np.column_stack((second, valid_mean))
            if test is not None:
                test = np.column_stack((test, test_mean))
        return first, second, test

    splitter = RepeatedKFold if stratify is None else RepeatedStratifiedKFold
    cv = splitter(n_splits=folds, n_repeats=repeats, random_state=random_state)
    estimates = np.zeros(len(y))
    models, scores = [], []
    predictions = np.zeros(len(x_test)) if x_test is not None else None
    importance = Counter()
    for train_idx, valid_idx in cv.split(x_train, stratify):
        model, valid_pred, test_pred, score = fit_forecast(
            params, train_idx, valid_idx, y, build, predict=x_test is not None
        )
        estimates[valid_idx] += valid_pred
        if predictions is not None:
            predictions += test_pred
        scores.append(score)
        importance.update(model.get_score())
        if retain_models:
            models.append(model)
    average = predictions / len(scores) if predictions is not None else None
    return models, estimates / repeats, average, dict(importance), np.mean(scores)
