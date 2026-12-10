"""Metrics, validation-calibrated threshold selection and timing helpers."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)


def threshold_sweep(y: np.ndarray, score: np.ndarray, n: int = 2000) -> pd.DataFrame:
    """Precision / Recall / F1 / FPR for every candidate threshold on a quantile grid of the
    scores (covers the full range without evaluating millions of unique scores)."""
    qs = np.unique(np.quantile(score, np.linspace(0, 1, n)))
    pos, neg = y.sum(), (1 - y).sum()
    order = np.argsort(score)
    s_sorted, y_sorted = score[order], y[order]
    cum_pos = np.cumsum(y_sorted[::-1])[::-1]  # positives with score >= s_sorted[i]
    cum_all = np.arange(len(y), 0, -1)
    idx = np.searchsorted(s_sorted, qs, side="left")
    tp = np.where(idx < len(y), cum_pos[np.minimum(idx, len(y) - 1)], 0)
    pred_pos = np.where(idx < len(y), cum_all[np.minimum(idx, len(y) - 1)], 0)
    fp = pred_pos - tp
    prec = np.divide(tp, pred_pos, out=np.ones_like(tp, dtype=float), where=pred_pos > 0)
    rec = tp / max(pos, 1)
    fpr = fp / max(neg, 1)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) > 0)
    return pd.DataFrame({"threshold": qs, "precision": prec, "recall": rec, "f1": f1, "fpr": fpr})


def select_threshold(y_val: np.ndarray, s_val: np.ndarray, max_fpr: float | None = None) -> tuple[float, pd.DataFrame]:
    """Operating rule (identical for every model): maximise F1 on VALIDATION — the balance
    point between Recall (detection) and Precision (false-alarm cost). Optional FPR budget.
    The returned threshold is then LOCKED and reused unchanged on Test and on the shift slice."""
    sw = threshold_sweep(y_val, s_val)
    cand = sw if max_fpr is None else sw[sw["fpr"] <= max_fpr]
    best = cand.loc[cand["f1"].idxmax()]
    return float(best["threshold"]), sw


def binary_metrics(y: np.ndarray, score: np.ndarray, thr: float) -> dict:
    pred = (score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    has_both = 0 < y.sum() < len(y)
    return {
        "PR-AUC": average_precision_score(y, score) if has_both else np.nan,
        "ROC-AUC": roc_auc_score(y, score) if has_both else np.nan,
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "Macro F1": f1_score(y, pred, average="macro", zero_division=0),
        "Weighted F1": f1_score(y, pred, average="weighted", zero_division=0),
        "FPR": fp / max(fp + tn, 1),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def per_class_detection(labels: pd.Series, score: np.ndarray, thr: float) -> pd.DataFrame:
    """Share of each original label flagged as ATTACK (= recall for attacks, FPR for BENIGN)."""
    pred = score >= thr
    d = pd.DataFrame({"Label": labels.to_numpy(), "flagged": pred})
    out = d.groupby("Label")["flagged"].agg(["size", "sum", "mean"])
    out.columns = ["n", "flagged_as_attack", "detection_rate"]
    return out.sort_values("n", ascending=False)


def time_inference(predict_fn, X, repeats: int = 3) -> float:
    """Median wall-clock milliseconds per 1,000 flows for bulk scoring of X."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        predict_fn(X)
        times.append(time.perf_counter() - t0)
    return float(np.median(times) / (len(X) / 1000.0) * 1000.0)


def mean_std_table(rows: list[dict], by: str, cols: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    g = df.groupby(by, sort=False)[cols]
    m, s = g.mean(), g.std(ddof=1).fillna(0.0)
    out = pd.DataFrame(index=m.index)
    for c in cols:
        out[c] = [f"{a:.4f} ± {b:.4f}" if abs(a) < 10 else f"{a:.1f} ± {b:.1f}" for a, b in zip(m[c], s[c])]
    return out
