"""Repeated cross-validation for the monthly XGBoost forecasts.

Adapted from the mlcrate approach in nb2. Each row contributes one
out-of-fold estimate per repeat, irrespective of its position in the file.
"""

from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold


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
        self.targets = train["target"].to_numpy(dtype=float)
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


def train_kfold(params, x_train, y_train, x_test=None, folds=5, stratify=None,
                random_state=4242, repeats=10, product_sales=None, retain_models=True):
    import xgboost as xgb

    config = dict(params)
    rounds = config.pop("nrounds", 100000)
    early_stop = config.pop("early_stopping_rounds", 50)
    verbose = config.pop("verbose_eval", False)
    if hasattr(x_train, "columns") and x_test is not None:
        x_test = x_test[x_train.columns]
    x = np.asarray(x_train)
    y = np.asarray(y_train)
    if product_sales is not None:
        if (len(product_sales.train) != len(x)
                or x_test is None or len(product_sales.test) != len(x_test)):
            raise ValueError("Product rows must match training and prediction matrices")
    test = None if x_test is None or product_sales is not None else xgb.DMatrix(np.asarray(x_test))
    splitter = RepeatedKFold if stratify is None else RepeatedStratifiedKFold
    cv = splitter(n_splits=folds, n_repeats=repeats, random_state=random_state)
    estimates = np.zeros(len(y))
    models, scores = [], []
    predictions = np.zeros(len(x_test)) if x_test is not None else None
    importance = Counter()
    for train_idx, valid_idx in cv.split(x, stratify):
        fit_data, valid_data = x[train_idx], x[valid_idx]
        if product_sales is not None:
            fit_mean, valid_mean, test_mean = product_sales.encode(train_idx, valid_idx)
            fit_data = np.column_stack((fit_data, fit_mean))
            valid_data = np.column_stack((valid_data, valid_mean))
            test = xgb.DMatrix(np.column_stack((x_test, test_mean)))
        train = xgb.DMatrix(fit_data, label=y[train_idx])
        valid = xgb.DMatrix(valid_data, label=y[valid_idx])
        model = xgb.train(config, train, rounds, evals=[(valid, "valid")],
                          early_stopping_rounds=early_stop, verbose_eval=verbose)
        limit = (0, model.best_iteration + 1)
        estimates[valid_idx] += model.predict(valid, iteration_range=limit) / repeats
        if test is not None:
            predictions += model.predict(test, iteration_range=limit)
        scores.append(model.best_score)
        importance.update(model.get_score())
        if retain_models:
            models.append(model)
    average = predictions / len(scores) if predictions is not None else None
    return models, estimates, average, dict(importance), np.mean(scores)
