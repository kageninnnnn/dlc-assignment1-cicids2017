"""Loading, cleaning, auditing and leak-free splitting of CIC-IDS2017.

Source: CIC-IDS2017 "GeneratedLabelledFlows" (TrafficLabelling) CSVs, Canadian Institute
for Cybersecurity, University of New Brunswick (Sharafaldin et al., ICISSP 2018).
These files keep Flow ID / IPs / ports / Timestamp, which we need for the leakage audit
and for group-aware splitting; all of them are dropped before modelling.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Capture metadata
# --------------------------------------------------------------------------------------
# file-name prefix -> (capture id, weekday, calendar date)
CAPTURES = {
    "Monday-WorkingHours": ("Mon", "Monday", "2017-07-03"),
    "Tuesday-WorkingHours": ("Tue", "Tuesday", "2017-07-04"),
    "Wednesday-workingHours": ("Wed", "Wednesday", "2017-07-05"),
    "Thursday-WorkingHours-Morning-WebAttacks": ("Thu-AM", "Thursday", "2017-07-06"),
    "Thursday-WorkingHours-Afternoon-Infilteration": ("Thu-PM", "Thursday", "2017-07-06"),
    "Friday-WorkingHours-Morning": ("Fri-AM", "Friday", "2017-07-07"),
    "Friday-WorkingHours-Afternoon-PortScan": ("Fri-PM-PortScan", "Friday", "2017-07-07"),
    "Friday-WorkingHours-Afternoon-DDos": ("Fri-PM-DDoS", "Friday", "2017-07-07"),
}
IN_DISTRIBUTION_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday"]
SHIFT_DAYS = ["Friday"]  # held out entirely: unseen day + unseen attack families

# Identifier / ordering columns: never used as model input.
ID_COLUMNS = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Destination Port", "Timestamp"]
META_COLUMNS = ["capture", "day", "ts", "Label", "y", "session_id", "group", "split", "row_id"]


def _clean_label(s: pd.Series) -> pd.Series:
    """Normalise label strings so that the same attack always has exactly the same name."""
    # Thursday web-attack labels contain a cp1252 en-dash (0x96) -> normalise to "-"
    return s.astype(str).str.replace("\x96", "-", regex=False).str.replace("  ", " ").str.strip()


def _parse_timestamp(ts: pd.Series, date: str) -> pd.Series:
    """CIC-IDS2017 timestamps are d/m/yyyy h:mm[:ss] on a 12-hour clock *without* AM/PM.
    Captures run ~08:40-17:10, so hours 1..7 are afternoon (13..19)."""
    time_part = ts.astype(str).str.split(" ").str[1]      # "d/m/yyyy h:mm:ss" -> "h:mm:ss"
    parts = time_part.str.split(":", expand=True)
    h = parts[0].astype(int)
    m = parts[1].astype(int)
    s = parts[2].fillna("0").astype(float).astype(int) if parts.shape[1] > 2 else 0
    h = np.where(h < 8, h + 12, h)                         # 1..7 o'clock = afternoon -> 13..19
    base = pd.Timestamp(date)
    return base + pd.to_timedelta(h, unit="h") + pd.to_timedelta(m, unit="m") + pd.to_timedelta(s, unit="s")


def load_raw(raw_dir: str, cache_path: str | None = None) -> pd.DataFrame:
    """Read the 8 daily CSVs, strip column names, normalise labels, parse timestamps."""
    if cache_path and os.path.exists(cache_path):     # fast path: Parquet cache from an earlier run
        return pd.read_parquet(cache_path)
    frames = []
    for path in sorted(glob.glob(os.path.join(raw_dir, "*.csv"))):
        prefix = os.path.basename(path).split(".pcap")[0]   # e.g. "Monday-WorkingHours"
        cap, day, date = CAPTURES[prefix]
        df = pd.read_csv(path, encoding="latin-1", low_memory=False)
        df.columns = [c.strip() for c in df.columns]        # headers have leading spaces
        n_raw = len(df)
        df = df.dropna(subset=["Label"])  # Thu-AM file has 288,602 fully empty trailer rows
        df["n_empty_rows_dropped"] = n_raw - len(df)
        df["Label"] = _clean_label(df["Label"])
        df["capture"] = cap
        df["day"] = day
        df["ts"] = _parse_timestamp(df["Timestamp"], date)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)               # one table with all 5 days
    # pandas mangles the duplicated header "Fwd Header Length" into "Fwd Header Length.1"
    for c in ["Source Port", "Destination Port", "Protocol"]:
        df[c] = df[c].astype(np.int64)
    df["row_id"] = np.arange(len(df), dtype=np.int64)       # stable original row order (tie-breaker)
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        df.to_parquet(cache_path, index=False)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Names of the raw CICFlowMeter flow-statistic columns (everything except identifiers and metadata)."""
    drop = set(ID_COLUMNS) | set(META_COLUMNS) | {"n_empty_rows_dropped"}
    return [c for c in df.columns if c not in drop]


# --------------------------------------------------------------------------------------
# Audit helpers
# --------------------------------------------------------------------------------------
def audit_table(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Per-feature NaN / +Inf / -Inf / unique-value / dominant-value-share counts."""
    X = df[feats]
    rows = []
    for c in feats:
        v = X[c].to_numpy(dtype=np.float64)
        # count missing and infinite values exactly (Part A.1 asks for exact counts)
        n_nan = int(np.isnan(v).sum())
        n_pinf = int(np.isposinf(v).sum())
        n_ninf = int(np.isneginf(v).sum())
        vc = X[c].value_counts(dropna=False)   # frequency of every value -> unique count, dominant share
        rows.append({
            "feature": c, "n_nan": n_nan, "n_pos_inf": n_pinf, "n_neg_inf": n_ninf,
            "n_unique": int(len(vc)), "top_value_share": float(vc.iloc[0] / len(v)),
            "n_negative": int((v < 0).sum()),
        })
    return pd.DataFrame(rows)


def identical_columns(X: pd.DataFrame) -> list[tuple[str, str]]:
    """Pairs (kept, duplicate) of columns whose values are identical row-by-row."""
    pairs, seen = [], {}
    for c in X.columns:
        # cheap hash of the whole column first; exact equality is only checked when hashes match
        key = pd.util.hash_pandas_object(X[c], index=False).sum()
        if key in seen and X[c].equals(X[seen[key]]):
            pairs.append((seen[key], c))
        else:
            seen.setdefault(key, c)
    return pairs


# --------------------------------------------------------------------------------------
# Sessions, groups and the leak-free split
# --------------------------------------------------------------------------------------
def assign_sessions(df: pd.DataFrame) -> pd.Series:
    """Session key = Flow ID (5-tuple src-dst-sport-dport-proto).

    CICFlowMeter cuts long connections into several records that share one Flow ID
    (120 s activity timeout, FIN/RST handling), and CIC-IDS2017's time-window labelling can
    give the trailing records of an attack connection a different label. Keeping *every*
    record of a Flow ID together (across the whole in-distribution pool) is the strictest
    possible session definition: it makes the Flow-ID overlap across splits exactly zero."""
    return pd.Series(pd.factorize(df["Flow ID"])[0], index=df.index, name="session_id")


def assign_groups(df: pd.DataFrame, block_minutes: int) -> pd.Series:
    """Group = capture + time block in which the session *starts*. A session is never cut
    across two groups, so session keys cannot leak across splits."""
    order = df.sort_values("ts")
    # the first (earliest) record of every session decides its capture and start time
    first_rows = order.drop_duplicates("session_id", keep="first").set_index("session_id")
    start_cap = df["session_id"].map(first_rows["capture"])
    start_ts = df["session_id"].map(first_rows["ts"])
    # round the session start down to its 5-minute block, e.g. 10:07 -> "10:05"
    block = start_ts.dt.floor(f"{block_minutes}min").dt.strftime("%H:%M")
    return start_cap + "|" + block


def stratified_group_split(df: pd.DataFrame, targets=(0.70, 0.15, 0.15), seed: int = 42) -> pd.Series:
    """Greedy stratified *group* split with unequal targets (70/15/15).

    Every group goes wholly to one split. Groups are processed from the one holding the
    largest share of any single class (hardest to place) down to small benign-only groups;
    each group goes to the split whose per-class deficit it fills best (classes weighted
    equally, so rare attacks count as much as BENIGN). Deterministic given `seed`
    (seed only breaks ties in the processing order)."""
    names = np.array(["train", "val", "test"])
    t = np.asarray(targets, dtype=float)
    ct = pd.crosstab(df["group"], df["Label"])   # rows = groups, columns = classes, values = flow counts
    G = ct.to_numpy(dtype=float)
    tot = G.sum(axis=0)                          # total flows per class
    share = G / tot  # fraction of each class carried by each group
    rng = np.random.default_rng(seed)
    tie = rng.random(len(G))
    # hardest groups first: those carrying the largest share of some class
    order = np.lexsort((tie, -share.max(axis=1)))
    fill = np.zeros((3, G.shape[1]))             # flows of each class already placed in each split
    assign = np.empty(len(G), dtype=object)
    for g in order:
        gain = np.empty(3)
        for s in range(3):
            # how many flows of each class split s still needs to reach its 70/15/15 target
            deficit = np.maximum(t[s] * tot - fill[s], 0.0)
            useful = np.minimum(G[g], deficit) / tot      # part of the group that fills the deficit
            overflow = np.maximum(G[g] - deficit, 0.0) / tot
            # each class is normalised by its own total, so rare attacks count as much as BENIGN
            gain[s] = useful.sum() - overflow.sum()
        best = int(np.argmax(gain + 1e-12 * t))  # ties -> larger split
        fill[best] += G[g]                        # the whole group goes to the chosen split
        assign[g] = names[best]
    # map every row to the split of its group
    return df["group"].map(dict(zip(ct.index, assign)))


@dataclass
class SplitAudit:
    """Result of audit_split: overlap counts per split pair (all must be 0) and the class table."""
    group_overlap: dict
    session_overlap: dict
    flowid_overlap: dict
    class_table: pd.DataFrame


def audit_split(df: pd.DataFrame) -> SplitAudit:
    """Prove the split is leak-free: count shared group / session / Flow-ID keys between every pair
    of splits, and tabulate how the class distribution differs between Train, Validation and Test."""
    sets = {s: df.loc[df["split"] == s] for s in ["train", "val", "test"]}
    # size of the intersection of key sets for every pair of splits
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    g = {f"{a}&{b}": len(set(sets[a]["group"]) & set(sets[b]["group"])) for a, b in pairs}
    se = {f"{a}&{b}": len(set(sets[a]["session_id"]) & set(sets[b]["session_id"])) for a, b in pairs}
    fi = {f"{a}&{b}": len(set(sets[a]["Flow ID"]) & set(sets[b]["Flow ID"])) for a, b in pairs}
    # per-class counts per split, row percentages, and each class's train/val/test share
    ct = pd.crosstab(df["Label"], df["split"]).reindex(columns=["train", "val", "test"]).fillna(0).astype(int)
    pct = ct / ct.sum(axis=0) * 100
    out = ct.copy()
    for s in ["train", "val", "test"]:
        out[f"{s} %"] = pct[s].round(4)
    out["share in train/val/test (%)"] = (ct.div(ct.sum(axis=1), axis=0) * 100).round(1).astype(str).agg("/".join, axis=1)
    return SplitAudit(g, se, fi, out.sort_values("train", ascending=False))


# --------------------------------------------------------------------------------------
# End-to-end dataset preparation
# --------------------------------------------------------------------------------------
def prepare_dataset(raw_dir: str, interim_dir: str, block_minutes: int = 5, seed: int = 42):
    """raw CSVs -> (pool with train/val/test split, Friday shift slice, cleaning log).

    Order of operations (all deterministic):
      1. sort chronologically (Mon -> Fri)
      2. drop every row whose feature vector appears with >1 label (label noise)
      3. drop exact duplicates of (features + label), keeping the first occurrence in time
         -> no identical row can sit in two splits, nor in train and the Friday slice
      4. Mon-Thu = in-distribution pool; Friday = held-out shift slice
      5. sessions (Flow ID) -> 5-min groups -> stratified group split 70/15/15
    """
    os.makedirs(interim_dir, exist_ok=True)
    pool_p = os.path.join(interim_dir, f"pool_b{block_minutes}_s{seed}.parquet")
    shift_p = os.path.join(interim_dir, f"shift_b{block_minutes}_s{seed}.parquet")
    log_p = os.path.join(interim_dir, f"cleaning_log_b{block_minutes}_s{seed}_v2.json")
    if all(os.path.exists(p) for p in (pool_p, shift_p, log_p)):   # cached result from an earlier run
        import json
        return pd.read_parquet(pool_p), pd.read_parquet(shift_p), json.load(open(log_p))

    df = load_raw(raw_dir, os.path.join(interim_dir, "flows_raw.parquet"))
    feats = feature_columns(df)
    log = {"raw_rows": int(len(df)), "raw_columns": int(df.shape[1] - 5),
           "empty_rows_dropped_ThuAM": int(df["n_empty_rows_dropped"].max())}
    # 1) chronological order, so "keep first" below keeps the earliest copy of a duplicate
    df = df.drop(columns=["n_empty_rows_dropped"]).sort_values(["ts", "row_id"]).reset_index(drop=True)

    # 2) one hash per feature vector; a vector seen with more than one label is a label conflict
    h = pd.util.hash_pandas_object(df[feats], index=False).to_numpy()
    conflict = df.groupby(h)["Label"].transform("nunique").to_numpy() > 1
    log["conflicting_label_rows_dropped"] = int(conflict.sum())
    log["conflicting_label_rows_by_label"] = df.loc[conflict, "Label"].value_counts().to_dict()
    df = df.loc[~conflict]

    # 3) exact duplicates of (features + label): keep the earliest occurrence
    dup = df.duplicated(subset=feats + ["Label"], keep="first")
    log["duplicate_rows_dropped"] = int(dup.sum())
    log["duplicate_rows_by_label"] = df.loc[dup, "Label"].value_counts().to_dict()
    df = df.loc[~dup].reset_index(drop=True)
    log["rows_after_cleaning"] = int(len(df))

    df["y"] = (df["Label"] != "BENIGN").astype(np.int8)     # binary target: 1 = any attack
    # 4) Monday-Thursday = in-distribution pool, Friday = held-out shift slice
    pool = df[df["day"].isin(IN_DISTRIBUTION_DAYS)].copy()
    shift = df[df["day"].isin(SHIFT_DAYS)].copy()
    # 5) sessions -> 5-minute groups -> 70/15/15 stratified group split
    pool["session_id"] = assign_sessions(pool)
    pool["group"] = assign_groups(pool, block_minutes)
    pool["split"] = stratified_group_split(pool, seed=seed)
    # Friday is never split; it only gets group keys for the burst-level error analysis
    shift["session_id"] = -1
    shift["group"] = shift["capture"] + "|" + shift["ts"].dt.floor(f"{block_minutes}min").dt.strftime("%H:%M")
    shift["split"] = "shift"
    log.update({"pool_rows": int(len(pool)), "shift_rows": int(len(shift)),
                "block_minutes": block_minutes, "split_seed": seed})
    # cache the result so later runs skip the cleaning and splitting
    pool.to_parquet(pool_p, index=False)
    shift.to_parquet(shift_p, index=False)
    import json
    json.dump(log, open(log_p, "w"), indent=2)
    return pool, shift, log
