"""Repeated cross-validation for the monthly XGBoost forecasts.

Adapted from the mlcrate approach in nb2. Each row contributes one
out-of-fold estimate per repeat, irrespective of its position in the file.
"""

from collections import Counter

import numpy as np
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold


def train_kfold(params, x_train, y_train, x_test=None, folds=5, stratify=None,
                random_state=4242, repeats=10):
    import xgboost as xgb

    config = dict(params)
    rounds = config.pop("nrounds", 100000)
    early_stop = config.pop("early_stopping_rounds", 50)
    verbose = config.pop("verbose_eval", False)
    if hasattr(x_train, "columns") and x_test is not None:
        x_test = x_test[x_train.columns]
    x = np.asarray(x_train)
    y = np.asarray(y_train)
    test = None if x_test is None else xgb.DMatrix(np.asarray(x_test))
    splitter = RepeatedKFold if stratify is None else RepeatedStratifiedKFold
    cv = splitter(n_splits=folds, n_repeats=repeats, random_state=random_state)
    estimates = np.zeros(len(y))
    models, predictions, scores = [], [], []
    importance = Counter()
    for train_idx, valid_idx in cv.split(x, stratify):
        train = xgb.DMatrix(x[train_idx], label=y[train_idx])
        valid = xgb.DMatrix(x[valid_idx], label=y[valid_idx])
        model = xgb.train(config, train, rounds, evals=[(valid, "valid")],
                          early_stopping_rounds=early_stop, verbose_eval=verbose)
        limit = (0, model.best_iteration + 1)
        estimates[valid_idx] += model.predict(valid, iteration_range=limit) / repeats
        if test is not None:
            predictions.append(model.predict(test, iteration_range=limit))
        scores.append(model.best_score)
        importance.update(model.get_score())
        models.append(model)
    average = np.mean(predictions, axis=0) if predictions else None
    return models, estimates, average, dict(importance), np.mean(scores)
