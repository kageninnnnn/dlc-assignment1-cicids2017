"""Train-only feature pipeline + leakage audit helpers.

Every statistic used to transform data (which columns are constant / duplicated, imputation
medians, scaler centre/scale) is learned on the TRAIN split only and then applied unchanged
to validation, test and the Friday shift slice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

# Features that are non-negative by definition; negative values are clock/measurement errors.
NON_NEGATIVE = [
    "Flow Duration", "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Min", "Fwd Header Length", "Bwd Header Length", "Fwd Header Length.1", "min_seg_size_forward",
]

# TCP initial window sizes are set by the host OS / TCP stack, not by the attack behaviour.
# In CIC-IDS2017 all attacks come from a handful of attacker machines, so these columns act
# as a host fingerprint ("which machine sent it") -> shortcut / session leakage. Dropped.
FINGERPRINT = ["Init_Win_bytes_forward", "Init_Win_bytes_backward"]

NEAR_CONSTANT_SHARE = 0.9999  # dominant value covers >= 99.99 % of train rows


class FlowPreprocessor:
    """inf/negatives -> NaN -> median impute (+missing indicators) -> signed log1p ->
    RobustScaler -> clip. Fit on train only."""

    def __init__(self, drop_fingerprint: bool = True, clip: float = 10.0):
        """drop_fingerprint: drop the Init_Win_bytes_* host-fingerprint columns (True in the final
        pipeline, False only for the ablation); clip: scaled values are clipped to [-clip, clip]."""
        self.drop_fingerprint = drop_fingerprint
        self.clip = clip

    # -- helpers ------------------------------------------------------------------------
    @staticmethod
    def _sanitize(X: pd.DataFrame) -> pd.DataFrame:
        """Turn impossible values into missing values: +-Inf (division by a zero duration) and
        negatives in features that cannot be negative (CICFlowMeter measurement errors)."""
        X = X.replace([np.inf, -np.inf], np.nan)
        for c in NON_NEGATIVE:
            if c in X:
                X.loc[X[c] < 0, c] = np.nan
        return X

    @staticmethod
    def _protocol_onehot(p: pd.Series) -> np.ndarray:
        """IP protocol number -> 3 one-hot columns: TCP (6), UDP (17), other. Stateless, so no leakage."""
        return np.stack([(p == 6), (p == 17), ~p.isin([6, 17])], axis=1).astype(np.float32)

    # -- API ----------------------------------------------------------------------------
    def fit(self, train: pd.DataFrame, feats: list[str]):
        """Learn every preprocessing decision and statistic from the TRAIN split only:
        which columns to drop, which get a missing indicator, imputation medians and scaler parameters."""
        X = self._sanitize(train[feats].astype(np.float64).copy())
        num = [c for c in feats if c != "Protocol"]   # Protocol is categorical -> one-hot, not scaled
        report = []
        # 1) constant / near-constant on TRAIN
        # share of the most frequent value and number of distinct values of each column
        dominant = {c: X[c].value_counts(dropna=False, normalize=True).iloc[0] for c in num}
        nunique = {c: X[c].nunique(dropna=False) for c in num}
        const = [c for c in num if nunique[c] == 1]
        near = [c for c in num if nunique[c] > 1 and dominant[c] >= NEAR_CONSTANT_SHARE]
        # 2) exact duplicate columns on TRAIN (keep the first)
        kept, dups = [], {}
        for c in num:                       # compare each column with the columns kept so far
            if c in const:
                continue
            twin = next((k for k in kept if X[c].equals(X[k])), None)
            if twin is None:
                kept.append(c)
            else:
                dups[c] = twin
        # 3) collect every drop decision with a human-readable reason (exported as table A3)
        self.dropped_ = {}
        for c in const:
            self.dropped_[c] = "constant on train (zero variance)"
        for c in near:
            self.dropped_[c] = f"near-constant on train (dominant value {dominant[c]*100:.3f}% of rows)"
        for c, twin in dups.items():
            self.dropped_.setdefault(c, f"identical to '{twin}' on train (redundant)")
        if self.drop_fingerprint:
            for c in FINGERPRINT:
                self.dropped_[c] = "TCP-stack/host fingerprint -> shortcut/session leakage (see audit)"
        # 4) the remaining numeric features are the model inputs
        self.numeric_ = [c for c in num if c not in self.dropped_]
        Xn = X[self.numeric_]
        # columns that have missing values on train get an extra 0/1 "was missing" indicator
        self.missing_cols_ = [c for c in self.numeric_ if Xn[c].isna().any()]
        # 5) median imputation, signed log, robust scaling - all fitted on TRAIN only
        self.imputer_ = SimpleImputer(strategy="median").fit(Xn)
        Z = self._signed_log(self.imputer_.transform(Xn))
        self.scaler_ = RobustScaler(quantile_range=(25.0, 75.0)).fit(Z)
        # guard: features whose IQR is 0 on train get scale 1 (RobustScaler already does that)
        # final column order of the model input: scaled features, missing indicators, protocol one-hot
        self.feature_names_ = (self.numeric_ + [f"{c}__was_missing" for c in self.missing_cols_]
                               + ["proto_tcp", "proto_udp", "proto_other"])
        self.feats_in_ = feats
        return self

    @staticmethod
    def _signed_log(a: np.ndarray) -> np.ndarray:
        """sign(a) * log(1 + |a|): compresses heavy tails (rates reach 1e8) and keeps the sign. No fitted parameters."""
        return np.sign(a) * np.log1p(np.abs(a))

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Apply the frozen TRAIN statistics to any split -> float32 matrix of shape (n_rows, 73)."""
        X = self._sanitize(df[self.feats_in_].astype(np.float64).copy())
        Xn = X[self.numeric_]
        # missing indicators are computed BEFORE imputation
        miss = Xn[self.missing_cols_].isna().to_numpy().astype(np.float32)
        # impute with train medians -> signed log -> scale with train median/IQR
        Z = self.scaler_.transform(self._signed_log(self.imputer_.transform(Xn)))
        # clip extreme values so that a few outliers cannot dominate the MLP's activations
        Z = np.clip(Z, -self.clip, self.clip).astype(np.float32)
        return np.hstack([Z, miss, self._protocol_onehot(df["Protocol"])])

    def feature_table(self, feats: list[str], id_cols: list[str]) -> pd.DataFrame:
        """One row per raw column with its DROPPED / RETAINED status and the reason (table A3)."""
        rows = [{"feature": c, "status": "DROPPED", "reason": "identifier / ordering field (never a model input)"}
                for c in id_cols]
        for c in feats:
            if c == "Protocol":
                rows.append({"feature": c, "status": "RETAINED", "reason": "one-hot (TCP/UDP/other)"})
            elif c in self.dropped_:
                rows.append({"feature": c, "status": "DROPPED", "reason": self.dropped_[c]})
            else:
                extra = " + missing indicator" if c in self.missing_cols_ else ""
                rows.append({"feature": c, "status": "RETAINED", "reason": "flow statistic; signed-log1p + RobustScaler" + extra})
        return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Leakage audit
# --------------------------------------------------------------------------------------
def univariate_auc(train: pd.DataFrame, feats: list[str], max_rows: int = 400_000, seed: int = 0) -> pd.DataFrame:
    """ROC-AUC of each raw feature used alone as an attack score (train only).
    |AUC-0.5| close to 0.5 => the feature alone almost separates the classes (shortcut suspect)."""
    s = train.sample(min(max_rows, len(train)), random_state=seed)  # fixed random subsample for speed
    y = s["y"].to_numpy()
    out = []
    for c in feats:
        v = s[c].replace([np.inf, -np.inf], np.nan).astype(float)
        v = v.fillna(v.median()).to_numpy()
        # constant columns cannot rank anything -> AUC 0.5 (no information)
        auc = roc_auc_score(y, v) if np.nanstd(v) > 0 else 0.5
        out.append({"feature": c, "auc": auc, "separation": abs(auc - 0.5) * 2})
    return pd.DataFrame(out).sort_values("separation", ascending=False).reset_index(drop=True)


def burst_eta2(train: pd.DataFrame, feats: list[str], min_groups: int = 3) -> pd.DataFrame:
    """Correlation ratio eta^2 between a feature's rank and the capture burst (5-min group),
    computed *within each attack class* and averaged. High value = the feature's value is
    mostly decided by WHICH burst a flow came from (capture artefact), not by the class."""
    res = {c: [] for c in feats}
    for lab, d in train[train["y"] == 1].groupby("Label"):   # one attack class at a time
        if d["group"].nunique() < min_groups:                 # need several bursts to compare
            continue
        for c in feats:
            v = d[c].replace([np.inf, -np.inf], np.nan)
            if v.nunique() < 2:  # constant within this class -> eta^2 undefined
                continue
            r = v.rank(pct=True).fillna(0.5)          # ranks make eta^2 robust to heavy tails
            tot = ((r - r.mean()) ** 2).sum()
            if tot <= 1e-12:
                continue
            # eta^2 = between-burst sum of squares / total sum of squares
            between = r.groupby(d["group"]).agg(["mean", "size"])
            ss_b = (between["size"] * (between["mean"] - r.mean()) ** 2).sum()
            res[c].append(ss_b / tot)
    rows = [{"feature": c, "burst_eta2_mean": float(np.mean(v)) if v else np.nan,
             "burst_eta2_max": float(np.max(v)) if v else np.nan} for c, v in res.items()]
    return pd.DataFrame(rows).sort_values("burst_eta2_mean", ascending=False).reset_index(drop=True)


def fingerprint_profile(train: pd.DataFrame, col: str) -> dict:
    """How concentrated a column is on attack vs benign rows (host-fingerprint check)."""
    out = {}
    # number of distinct values and share of the 5 most common values, separately per class
    for name, d in [("attack", train[train["y"] == 1]), ("benign", train[train["y"] == 0])]:
        vc = d[col].value_counts(normalize=True)
        out[f"{name}_unique_values"] = int(len(vc))
        out[f"{name}_top5_share"] = float(vc.iloc[:5].sum())
    # share of attack rows whose value never occurs in benign traffic
    ben_vals = set(train.loc[train["y"] == 0, col].unique())
    att = train.loc[train["y"] == 1, col]
    out["attack_rows_with_value_unseen_in_benign"] = float((~att.isin(ben_vals)).mean())
    return out
