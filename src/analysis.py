"""Regime-shift perturbations and error-analysis helpers (Part D.2 and D.3)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

# Every CICFlowMeter feature measured in microseconds (durations, inter-arrival times, active/idle times).
TIME_COLS = ["Flow Duration", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
             "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
             "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
             "Active Mean", "Active Std", "Active Max", "Active Min",
             "Idle Mean", "Idle Std", "Idle Max", "Idle Min"]
# Every per-second rate feature; a rate is "amount / time", so it scales with 1/k when time scales with k.
RATE_COLS = ["Flow Bytes/s", "Flow Packets/s", "Fwd Packets/s", "Bwd Packets/s"]


def time_dilate(df: pd.DataFrame, k: float) -> pd.DataFrame:
    """Physically consistent 'same traffic on a faster/slower link' perturbation:
    every duration / inter-arrival / active / idle time is multiplied by k and every
    per-second rate is divided by k. Packet counts and sizes are unchanged.
    k = 0.5 -> high-rate regime (2x faster), k = 2 -> slow regime."""
    out = df.copy()                  # never modify the caller's DataFrame
    for c in TIME_COLS:
        out[c] = out[c] * k          # durations stretch (k > 1) or shrink (k < 1)
    for c in RATE_COLS:
        out[c] = out[c] / k          # rates change in the opposite direction
    return out


def nn_geometry(X_query: np.ndarray, X_ref: np.ndarray, ref_labels: np.ndarray, k: int = 10) -> pd.DataFrame:
    """For each query point: label composition of its k nearest TRAIN neighbours in the
    model's (scaled) input space and the distance to the nearest neighbour of each class."""
    # exact (brute-force) Euclidean kNN in the 73-dimensional scaled input space
    nn = NearestNeighbors(n_neighbors=k, algorithm="brute").fit(X_ref)
    dist, idx = nn.kneighbors(X_query)   # dist/idx: (n_query, k), sorted from nearest to farthest
    lab = ref_labels[idx]                # original label of every neighbour
    return pd.DataFrame({
        "nn1_label": lab[:, 0],                               # label of the single nearest training flow
        "nn1_dist": dist[:, 0],                               # distance to it
        "share_benign_in_kNN": (lab == "BENIGN").mean(axis=1),  # fraction of the k neighbours that are benign
    })


def out_of_range_share(X: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Fraction of features of each row that lie outside the [min, max] seen on train.

    A high value means the model has to extrapolate for that flow; ~0 means the flow lies inside
    the training range and an error is caused by the decision boundary, not by extrapolation."""
    return ((X < lo) | (X > hi)).mean(axis=1)
