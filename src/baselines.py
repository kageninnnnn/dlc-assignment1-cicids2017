"""Classical baselines: Logistic Regression and HistGradientBoosting, tuned on VALIDATION
PR-AUC, trained on the identical train split / preprocessing as the MLP."""
from __future__ import annotations

import itertools
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

# Hyper-parameter grids (Part B). C = inverse L2-regularisation strength of Logistic Regression.
LR_GRID = {"C": [1e-3, 1e-2, 1e-1, 1.0, 10.0]}
# Gradient boosting: step size x tree depth x minimum samples per leaf (leaf size regularises the trees).
HGB_GRID = {"learning_rate": [0.05, 0.1], "max_depth": [6, 12], "min_samples_leaf": [20, 200]}


def make_lr(C: float, seed: int = 42) -> LogisticRegression:
    """Linear baseline: L2-regularised Logistic Regression with balanced class weights.

    lbfgs is a deterministic solver, so the result does not depend on the seed."""
    # class_weight='balanced' -> each class contributes equally to the log-loss
    return LogisticRegression(C=C, class_weight="balanced", solver="lbfgs", max_iter=2000, random_state=seed)


def make_hgb(learning_rate: float, max_depth: int, min_samples_leaf: int, seed: int = 42,
             max_iter: int = 300) -> HistGradientBoostingClassifier:
    """Tree-ensemble baseline: histogram-based gradient boosting.

    max_iter trees are added one after another, each correcting the errors of the previous ones;
    l2_regularization=1 shrinks leaf values; class_weight='balanced' handles the class imbalance;
    early stopping is off so that the number of trees is fixed and comparable across settings."""
    return HistGradientBoostingClassifier(learning_rate=learning_rate, max_depth=max_depth,
                                          min_samples_leaf=min_samples_leaf, max_iter=max_iter,
                                          l2_regularization=1.0, class_weight="balanced",
                                          early_stopping=False, random_state=seed)


def tune(kind: str, Xtr, ytr, Xva, yva, verbose: bool = True) -> pd.DataFrame:
    """Grid search: fit every setting on TRAIN, score it by PR-AUC on VALIDATION.

    kind is "lr" or "hgb". Returns one row per setting, best first. The test set is never used here."""
    grid = LR_GRID if kind == "lr" else HGB_GRID
    rows = []
    for values in itertools.product(*grid.values()):           # every combination of the grid values
        params = dict(zip(grid.keys(), values))
        model = make_lr(**params) if kind == "lr" else make_hgb(**params)
        t0 = time.perf_counter()
        model.fit(Xtr, ytr)                                    # train on TRAIN only
        fit_s = time.perf_counter() - t0                       # wall-clock training time in seconds
        ap = average_precision_score(yva, model.predict_proba(Xva)[:, 1])  # PR-AUC on VALIDATION
        rows.append({**params, "val_PR-AUC": ap, "fit_s": fit_s})
        if verbose:
            print(f"  {kind} {params} -> val PR-AUC {ap:.5f} ({fit_s:.1f}s)")
    # best validation PR-AUC first; the notebook takes row 0 as the selected setting
    return pd.DataFrame(rows).sort_values("val_PR-AUC", ascending=False).reset_index(drop=True)
