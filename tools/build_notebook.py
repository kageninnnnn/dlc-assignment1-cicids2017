"""Generates notebooks/Assignment1_CICIDS2017.ipynb (code lives in ../src)."""
import os
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# DLC Assignment 1: Leakage-Free Intrusion Detection on CIC-IDS2017
**Course:** Deep Learning in Cybersecurity (DLC), Astana IT University, 2026–2027
**Team:** Rustam Mukanov · Sundet Nurymzhan

**Task.** Binary flow classification **BENIGN vs ATTACK** on CIC-IDS2017 network flows. We compare
Logistic Regression, HistGradientBoosting and a PyTorch residual MLP on identical, leak-free splits.

**Pipeline at a glance**

| Part | What we do |
|---|---|
| A | EDA and data-quality audit (NaN / ±Inf / duplicates / constant columns). Leakage audit (identifiers, host-fingerprint features, burst-specific features). **Session-aware stratified group split 70/15/15** with zero group, session and Flow-ID overlap. Train-only preprocessing. |
| B | Logistic Regression (C tuned, `class_weight='balanced'`) and HistGradientBoosting (lr / depth / leaf size tuned), both tuned on validation PR-AUC and timed. |
| C | Custom `nn.Module` residual MLP (LayerNorm, GELU, Dropout, bottleneck head), AdamW + cosine annealing, weighted-BCE vs focal loss, early stopping on validation PR-AUC with checkpoint restore, validation-calibrated threshold. |
| D | 3 seeds (42 / 1024 / 2026), mean ± std on Test. Regime shift: unseen **Friday** capture (Bot, PortScan, DDoS never seen in training) plus a time-dilation perturbation. Confusion matrices and concrete error cases. |

**Data.** Official CIC-IDS2017 `GeneratedLabelledFlows.zip` (TrafficLabelling CSVs, Sharafaldin et al., 2018),
from the public Hugging Face mirror `bencorn/CICIDS2017`, file `csvs/GeneratedLabelledFlows.zip`, SHA-256
`7bdbef286f8893f31c6db12105fa097fa5c2dcc6733179037a08129d150ea27a`. We use the full dataset with no subsampling.
""")

code(r"""
# ---- Setup: imports, paths, plotting style, run mode and hardware report ----
import os, sys, time, json, platform, warnings
warnings.filterwarnings("ignore")               # keep the outputs readable (library deprecation notices)
ROOT = os.path.abspath("..")                    # repository root (the notebook lives in notebooks/)
sys.path.insert(0, os.path.join(ROOT, "src"))   # make our own modules in src/ importable
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, torch, sklearn
from IPython.display import display

torch.set_num_threads(4)                        # same thread count for every timing measurement
# display settings for tables and figures
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")
sns.set_theme(style="whitegrid", context="notebook")

FAST = os.environ.get("DLC_FAST") == "1"   # smoke-test mode (tiny grids / subsample); final run: FAST=False
import glob
# the official zip unpacks to "TrafficLabelling " (trailing space); Windows/macOS may drop the space
_raw = sorted(glob.glob(os.path.join(ROOT, "data", "raw", "TrafficLabelling*")))
RAW = next((d for d in _raw if os.path.isdir(d)), os.path.join(ROOT, "data", "raw"))
assert glob.glob(os.path.join(RAW, "*.csv")), f"No CSV files in {RAW}: see data/README.md"
INTERIM = os.path.join(ROOT, "data", "interim")
# a FAST smoke run writes to results_fast/ so it never overwrites the final results/
RES = os.path.join(ROOT, "results_fast" if FAST else "results")
FIG, TAB, CKPT = (os.path.join(RES, d) for d in ("figures", "tables", "checkpoints"))
for d in (FIG, TAB, CKPT): os.makedirs(d, exist_ok=True)
SEEDS = [42, 1024, 2026]                        # random seeds for the multi-seed evaluation (Part D)

def savefig(name):  # save the current matplotlib figure into the figures folder
    plt.savefig(os.path.join(FIG, name), dpi=130, bbox_inches="tight")

try:  # total RAM, cross-platform
    import psutil; mem_gb = psutil.virtual_memory().total / 1024**3
except ImportError:
    mem_gb = int(open("/proc/meminfo").read().split()[1]) / 1024**2 if os.path.exists("/proc/meminfo") else float("nan")
# hardware / software versions, printed so that all timings can be interpreted
HW = {"python": platform.python_version(), "torch": torch.__version__, "sklearn": sklearn.__version__,
      "pandas": pd.__version__, "numpy": np.__version__, "cpu": platform.processor() or platform.machine(),
      "logical_cpus": os.cpu_count(), "torch_threads": torch.get_num_threads(), "ram_gb": round(mem_gb, 1),
      "gpu": torch.cuda.is_available(), "FAST_mode": FAST}
print(json.dumps(HW, indent=1))
""")

# ------------------------------------------------------------------ PART A
md(r"""
---
## Part A — Leakage-Free Data Engineering & Split Audit
### A.1 Raw dataset: shape, classes, NaN / ±Inf, constant columns, duplicates
""")
code(r"""
# ---- A.1 Load the 8 daily CSV files and report shape and class counts ----
from data import load_raw, feature_columns, audit_table, identical_columns, ID_COLUMNS
raw = load_raw(RAW, os.path.join(INTERIM, "flows_raw.parquet"))
FEATS = feature_columns(raw)            # all flow-statistic columns (identifiers excluded)
print(f"Raw flows: {len(raw):,} rows x 85 original columns "
      f"(= 6 identifier columns + Protocol + 77 flow statistics + Label)")
print(f"Fully-empty trailer rows removed while reading Thursday-Morning CSV: {raw['n_empty_rows_dropped'].max():,}")
print(f"Candidate model inputs (all non-identifier columns): {len(FEATS)}")

# class counts and shares (class imbalance)
cc = raw["Label"].value_counts().to_frame("flows")
cc["share %"] = cc["flows"] / len(raw) * 100
display(cc)
print(f"Attack share overall: {100*(raw['Label']!='BENIGN').mean():.2f}%  |  imbalance BENIGN:ATTACK = "
      f"{(raw['Label']=='BENIGN').sum()/(raw['Label']!='BENIGN').sum():.1f}:1")
display(pd.crosstab(raw["Label"], raw["capture"]).loc[cc.index])   # which day contains which attack

# Figure A1: class counts on a log scale (benign in blue, attacks in red)
fig, ax = plt.subplots(figsize=(9, 4.5))
cc["flows"].plot.barh(ax=ax, logx=True, color=["#4C72B0" if i == "BENIGN" else "#C44E52" for i in cc.index])
ax.invert_yaxis(); ax.set_xlabel("flows (log scale)"); ax.set_title("CIC-IDS2017 class counts (raw)")
savefig("A1_class_counts.png"); plt.show()
""")
code(r"""
# ---- A.1 Data-quality audit: NaN / +-Inf, constant columns, negatives, identical columns, duplicates ----
aud = audit_table(raw, FEATS)                   # one row of counts per feature
print("Columns containing NaN / +Inf / -Inf:")
display(aud[(aud.n_nan + aud.n_pos_inf + aud.n_neg_inf) > 0][["feature", "n_nan", "n_pos_inf", "n_neg_inf"]])
print(f"TOTAL  NaN = {aud.n_nan.sum():,}   +Inf = {aud.n_pos_inf.sum():,}   -Inf = {aud.n_neg_inf.sum():,}")
print("\nConstant columns (1 unique value):", aud[aud.n_unique == 1].feature.tolist())
print("Near-constant columns (dominant value >= 99.99% of rows):")
display(aud[(aud.n_unique > 1) & (aud.top_value_share >= 0.9999)][["feature", "n_unique", "top_value_share"]])
print("Columns with negative values (impossible for durations/rates -> measurement errors; Init_Win = -1 sentinel):")
display(aud[aud.n_negative > 0][["feature", "n_negative"]])
pairs = identical_columns(raw[FEATS].fillna(-999))   # NaN filled only so that equal columns compare equal
print("Identical column pairs (kept, duplicate):", pairs)

# duplicate records at three levels of strictness, plus feature vectors that carry conflicting labels
full_dup = raw.duplicated(subset=ID_COLUMNS + FEATS + ["Label"]).sum()
feat_label_dup = raw.duplicated(subset=FEATS + ["Label"]).sum()
feat_dup = raw.duplicated(subset=FEATS).sum()
h = pd.util.hash_pandas_object(raw[FEATS], index=False).to_numpy()   # one hash per feature vector
n_conf_vec = int((raw.groupby(h)["Label"].nunique() > 1).sum())
dq = pd.Series({"exact duplicate records (incl. Flow ID / IPs / ports / timestamp)": full_dup,
                "duplicate flow-feature vectors with same label": feat_label_dup,
                "duplicate flow-feature vectors (any label)": feat_dup,
                "distinct feature vectors that carry >1 label (label conflict)": n_conf_vec}).to_frame("count")
display(dq)
aud.to_csv(os.path.join(TAB, "A1_feature_quality_audit.csv"), index=False)   # table A1
""")

md(r"""
**Observations.**
* **Imbalance.** BENIGN dominates. Several attack classes are tiny: Heartbleed 11, Infiltration 36, SQL Injection 21 flows.
* **NaN and ±Inf.** They appear only in `Flow Bytes/s` and `Flow Packets/s`. Both are computed as bytes or packets divided by
  `Flow Duration`, so a duration of 0 gives 0/0 = NaN or x/0 = +Inf. Negative durations and rates are clock errors.
* **Zero-variance columns.** Eight columns are always 0: the bulk-rate features and `Bwd PSH/URG Flags`. Several columns duplicate
  each other: the second `Fwd Header Length`, the `Subflow *` copies, and `SYN Flag Count` equals `Fwd PSH Flags`.
* **Duplicates and conflicts.** About 20% of flows are exact duplicates once the identifier columns are removed (PortScan, DoS Hulk, benign DNS/NTP).
  Some feature vectors carry *two* labels: PortScan probes are 1–2 packet flows identical to benign ones. These are label conflicts.

### A.2 Cleaning, session-aware grouping and the 70/15/15 split
Design decisions:
1. **Clean before splitting.** Rows whose feature vector carries conflicting labels are removed. Exact
   *(features + label)* duplicates are removed globally, keeping the first occurrence in time. After this, no identical row can
   end up in both train and test.
2. **In-distribution pool = Monday–Thursday.** **Friday is held out completely** as the regime-shift slice (Part D):
   it is a different capture day, and its attack families (Bot, PortScan, DDoS LOIC) never appear in training.
3. **Session key = `Flow ID`** (src-dst-sport-dport-proto). CICFlowMeter cuts one long connection into several records with
   the same Flow ID, so these records must never be separated.
4. **Group key = capture + 5-minute block in which the session starts.** Every record of a session inherits its
   session's group, so contiguous traffic stays together.
5. **Stratified group split 70/15/15.** Whole groups are assigned greedily, from the hardest to place (groups holding
   large shares of rare attacks) to the easiest, so that every attack class is as close as possible to 70/15/15.
   We **do not** shuffle individual rows.

*Why not a purely chronological split?* In CIC-IDS2017 every attack was executed once, as a single burst; for example, DoS Hulk ran
10:43–11:00 on Wednesday. A chronological cut would put each attack type entirely into one split. Validation would then contain
attacks train never saw, threshold calibration would be meaningless, and test would measure something else. The "unseen time
period / unseen attack" question is answered separately and explicitly by the Friday stress test.
""")
code(r"""
# ---- A.2 Clean, build sessions / 5-minute groups, split 70/15/15 and prove zero overlap ----
from data import prepare_dataset, audit_split, IN_DISTRIBUTION_DAYS
# pool = Monday-Thursday with a train/val/test column; shift = Friday; clog = cleaning log (counts)
pool, shift, clog = prepare_dataset(RAW, INTERIM, block_minutes=5, seed=42)
print(json.dumps(clog, indent=1))
au = audit_split(pool)                          # overlap counts + class table
# size, groups, sessions and attack share of every split
sizes = pool["split"].value_counts().reindex(["train", "val", "test"])
display(pd.DataFrame({"rows": sizes, "share %": sizes / sizes.sum() * 100,
                      "groups": pool.groupby("split")["group"].nunique().reindex(sizes.index),
                      "sessions": pool.groupby("split")["session_id"].nunique().reindex(sizes.index),
                      "attack %": pool.groupby("split")["y"].mean().reindex(sizes.index) * 100}))
print("Group-key overlap  :", au.group_overlap)
print("Session-key overlap:", au.session_overlap)
print("Flow-ID overlap    :", au.flowid_overlap)
# the notebook stops here if any key were shared between two splits
assert all(v == 0 for d in (au.group_overlap, au.session_overlap, au.flowid_overlap) for v in d.values())
print("PROVEN: zero overlap of group, session and Flow-ID keys between Train / Validation / Test.")
""")
code(r"""
# ---- A.2 Class distribution per split, shift between splits, and the split figure ----
ct = au.class_table                             # per-class counts and percentages in train / val / test
display(ct)
ct.to_csv(os.path.join(TAB, "A2_class_distribution_by_split.csv"))

# distribution shift between splits: total-variation distance of the class mix + attack prevalence
p = pd.crosstab(pool["Label"], pool["split"], normalize="columns")    # class mix of each split
# total-variation distance: 0 = identical class mix, 1 = completely different
tvd = lambda a, b: 0.5 * np.abs(p[a] - p[b]).sum()
pa = pd.crosstab(pool.loc[pool.y == 1, "Label"], pool.loc[pool.y == 1, "split"], normalize="columns")
tvd_a = lambda a, b: 0.5 * np.abs(pa[a] - pa[b]).sum()
display(pd.DataFrame({"TVD all classes": [tvd("train", "val"), tvd("train", "test"), tvd("val", "test")],
                      "TVD attack mix only": [tvd_a("train", "val"), tvd_a("train", "test"), tvd_a("val", "test")]},
                     index=["train vs val", "train vs test", "val vs test"]))
print("Friday shift slice (never used for training, tuning or threshold selection):")
display(shift["Label"].value_counts().to_frame("flows"))

# Figure A2 (left): where each attack class landed; (right): every 5-minute group coloured by its split
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
share = ct[["train", "val", "test"]].div(ct[["train", "val", "test"]].sum(axis=1), axis=0) * 100
share.drop(index="BENIGN").plot.barh(stacked=True, ax=axes[0], color=["#4C72B0", "#DD8452", "#55A868"])
axes[0].axvline(70, ls="--", c="k", lw=.8); axes[0].axvline(85, ls="--", c="k", lw=.8)
axes[0].set_xlabel("% of the class's flows"); axes[0].set_title("Where each attack class landed (target 70/15/15)")
# one row per group: capture, split, number of flows and number of attack flows
g = pool.groupby("group").agg(capture=("capture", "first"), split=("split", "first"), n=("y", "size"), att=("y", "sum"))
g["t"] = pd.to_datetime(g.index.str.split("|").str[1], format="%H:%M")
caps = ["Mon", "Tue", "Wed", "Thu-AM", "Thu-PM"]
col = {"train": "#4C72B0", "val": "#DD8452", "test": "#55A868"}
for i, cpt in enumerate(caps):                  # one horizontal lane per capture
    d = g[g.capture == cpt]
    axes[1].scatter(d.t, np.full(len(d), i), c=d.split.map(col), marker="s", s=28)
    a = d[d.att > 0]                            # red markers: groups that contain attacks
    axes[1].scatter(a.t, np.full(len(a), i + .28), c="crimson", marker="v", s=np.clip(a.att / 60, 6, 60))
axes[1].set_yticks(range(len(caps)), caps); axes[1].xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%H:%M"))
axes[1].set_title("5-min groups: colour = split (blue train / orange val / green test), red = attack volume")
savefig("A2_split_audit.png"); plt.show()
""")

md(r"""
### A.3 Feature leakage audit (computed on **Train only**)
1. **Identifiers.** `Flow ID`, `Source/Destination IP`, `Source/Destination Port` and `Timestamp` are dropped. They identify
   hosts and capture time, not behaviour. For example, all attacks come from a handful of attacker IPs and target port 80 or 21/22.
   A model trained on them learns *who* and *when*, which is classic leakage.
2. **Shortcut check.** We compute the univariate ROC-AUC of every feature used alone as an attack score.
3. **Burst / session leakage check** (the "duration / packet counters correlated with capture bursts" risk). For every attack class
   we measure η², the correlation ratio between the feature's rank and the 5-minute burst the flow came from. A high η² *within* a class
   means the feature encodes *which burst* produced the flow (a capture artefact), not the attack behaviour.
4. **Host-fingerprint check** for the TCP initial-window features.
""")
code(r"""
from features import FlowPreprocessor, univariate_auc, burst_eta2, fingerprint_profile, FINGERPRINT
from sklearn.ensemble import HistGradientBoostingClassifier
from metrics import select_threshold, binary_metrics
# ---- A.3 Leakage audit on TRAIN: single-feature AUC, burst eta^2, TCP-window fingerprint, ablation ----
tr_df, va_df, te_df = (pool[pool.split == s] for s in ("train", "val", "test"))
leak = univariate_auc(tr_df, FEATS).merge(burst_eta2(tr_df, FEATS), on="feature")
print("Top-15 single-feature separators (train):"); display(leak.head(15))
print("Top-10 burst-specific features (mean within-class eta^2 over attack classes with >= 3 bursts):")
display(leak.sort_values("burst_eta2_mean", ascending=False).head(10))
# how many distinct Init_Win values attacks vs benign traffic use
fp = pd.DataFrame({c: fingerprint_profile(tr_df, c) for c in FINGERPRINT}).T
print("TCP initial-window fingerprint profile (train):"); display(fp)
leak.to_csv(os.path.join(TAB, "A3_leakage_audit.csv"), index=False)

# ablation on VALIDATION: does the model need the fingerprint columns?
abl = {}
for drop_fp in (False, True):
    pp_ = FlowPreprocessor(drop_fingerprint=drop_fp).fit(tr_df, FEATS)   # fitted on TRAIN only
    A, B = pp_.transform(tr_df), pp_.transform(va_df)
    m = HistGradientBoostingClassifier(max_iter=100 if FAST else 200, early_stopping=False, random_state=0).fit(A, tr_df.y)
    # validation scores and the F1-optimal validation threshold
    s = m.predict_proba(B)[:, 1]; thr, _ = select_threshold(va_df.y.values, s)
    abl["without Init_Win_bytes_*" if drop_fp else "with Init_Win_bytes_*"] = binary_metrics(va_df.y.values, s, thr)
display(pd.DataFrame(abl).T[["PR-AUC", "Precision", "Recall", "FPR"]])
""")
md(r"""
**Audit conclusions.**
* No single flow statistic separates the classes perfectly: the best univariate ROC-AUC is about 0.92. So there is no trivial target leak among the
  flow statistics.
* Within each attack class the mean burst-η² of every retained feature is low (≤ 0.13). Flow duration and packet
  counters describe the attack tool's behaviour, not a particular capture burst, so they are **retained**.
* `Init_Win_bytes_forward/backward` are **dropped**. Attack traffic uses only about 37 distinct initial-window values (top 5 cover ~98% of attack flows)
  against roughly 8,500 for benign traffic, and within some classes their burst-η² reaches about 0.5–0.6. They fingerprint the *attacker / victim TCP stack*, not the
  attack, so they would not transfer to another network. Dropping them does **not** reduce validation PR-AUC (see the ablation above).
* Constant, near-constant and duplicate columns are removed using **train** statistics.

### A.4 Preprocessing fitted on Train only
`±Inf` and impossible negatives become NaN → median imputation (+ missing-indicators) → signed `log1p` (stateless; tames
heavy tails, since rates reach 10⁸) → `RobustScaler` (median / IQR) → clip to ±10. Imputer and scaler are `fit` on **Train only** and only
`transform` Validation, Test and Friday.
""")
code(r"""
# ---- A.4 Final preprocessing: fit on TRAIN only, then transform every split ----
pp = FlowPreprocessor(drop_fingerprint=True).fit(tr_df, FEATS)
ftab = pp.feature_table(FEATS, ID_COLUMNS)
display(ftab.groupby("status").size().to_frame("n"))
display(ftab)
ftab.to_csv(os.path.join(TAB, "A3_feature_decisions.csv"), index=False)   # every dropped / retained feature
# model inputs X, binary targets y and original labels for every split (validation/test/Friday only transformed)
X = {s: pp.transform(d) for s, d in (("train", tr_df), ("val", va_df), ("test", te_df), ("shift", shift))}
y = {"train": tr_df.y.to_numpy(), "val": va_df.y.to_numpy(), "test": te_df.y.to_numpy(), "shift": shift.y.to_numpy()}
labels = {"train": tr_df.Label, "val": va_df.Label, "test": te_df.Label, "shift": shift.Label}
FEATURE_NAMES = pp.feature_names_               # names of the 73 model-input columns
print("Model input dimension:", X["train"].shape[1], "| shapes:", {k: v.shape for k, v in X.items()})
# evidence of train-only fitting: scaled TRAIN medians are exactly 0, other splits are not forced to 0
med = pd.DataFrame({s: np.median(X[s][:, :len(pp.numeric_)], axis=0) for s in X}, index=pp.numeric_)
print("Median of |scaled-feature median| per split (0 only where the scaler was fitted):")
display(med.abs().mean().to_frame("mean |median|"))
if FAST:  # smoke-test: 5% of train
    keep = np.random.default_rng(0).random(len(X["train"])) < 0.05
    X["train"], y["train"], labels["train"] = X["train"][keep], y["train"][keep], labels["train"][keep]
""")

# ------------------------------------------------------------------ PART B
md(r"""
---
## Part B — Classical baselines (same splits, same preprocessing)
Hyper-parameters are chosen by **validation PR-AUC**. The test set is not touched until Part D.
* **Logistic Regression:** `C ∈ {1e-3 … 10}`, `class_weight='balanced'`, lbfgs.
* **HistGradientBoostingClassifier:** `learning_rate ∈ {0.05, 0.1}` × `max_depth ∈ {6, 12}` × `min_samples_leaf ∈ {20, 200}`,
  300 boosting iterations, `l2_regularization=1`, `class_weight='balanced'`.
""")
code(r"""
# ---- Part B: tune Logistic Regression and HistGradientBoosting on VALIDATION PR-AUC ----
from baselines import tune, make_lr, make_hgb, LR_GRID, HGB_GRID
if FAST:                                        # smoke test only: smaller grids
    LR_GRID["C"] = [1e-2, 1.0]; HGB_GRID.update(learning_rate=[0.1], max_depth=[6], min_samples_leaf=[20, 200])
# every grid setting is fitted on TRAIN and scored on VALIDATION (fit time is measured inside)
lr_tab = tune("lr", X["train"], y["train"], X["val"], y["val"])
hgb_tab = tune("hgb", X["train"], y["train"], X["val"], y["val"])
display(lr_tab); display(hgb_tab)
lr_tab.to_csv(os.path.join(TAB, "B_lr_tuning.csv"), index=False); hgb_tab.to_csv(os.path.join(TAB, "B_hgb_tuning.csv"), index=False)
# row 0 = highest validation PR-AUC -> selected hyper-parameters
BEST_LR = {"C": float(lr_tab.iloc[0]["C"])}
BEST_HGB = {k: (float(hgb_tab.iloc[0][k]) if k == "learning_rate" else int(hgb_tab.iloc[0][k])) for k in HGB_GRID}
print("Selected LR :", BEST_LR); print("Selected HGB:", BEST_HGB)
""")

# ------------------------------------------------------------------ PART C
md(r"""
---
## Part C — PyTorch residual MLP
**Architecture** (`src/models.py`):
`BatchNorm1d(input) → Linear(d→128) → GELU → [ResidualBlock ×2] → LayerNorm → Linear(128→32) → GELU → Dropout → Linear(32→1)`,
with `ResidualBlock(x) = x + Dropout(Linear(256→128)(GELU(Linear(128→256)(LayerNorm(x)))))`.

**Explicit architectural choices and why:**
1. **Pre-norm residual connections.** The identity path gives gradients a direct route, so the deeper net is never harder to optimise than a
   shallow one (a block can learn ≈ 0). This lets us use 6 hidden linear layers without degradation.
2. **LayerNorm inside the blocks.** It normalises each flow independently, so inference does not depend on batch composition or
   running statistics. That matters under distribution shift. BatchNorm1d is used only once, on the input stem.
3. **Bottleneck head (128→32).** It compresses the representation before the logit and acts as a regulariser.
4. **Cosine-annealing LR** (per step, down to 1% of the base LR). Large early steps, then fine convergence.

**Imbalance.** `BCEWithLogitsLoss(pos_weight = N_benign / N_attack)` versus **focal loss** (γ = 2, α = 0.75), selected on validation.
**Optimiser.** AdamW; `lr` and `weight_decay` are tuned on validation.
**Early stopping.** On validation PR-AUC (patience 5); the best checkpoint is restored and saved.
""")
code(r"""
# ---- Part C: MLP architecture, class weight, and hyper-parameter search on VALIDATION ----
from models import ResidualMLP, count_trainable
from train_mlp import MLPConfig, train_mlp, predict_proba
import itertools
print(ResidualMLP(X["train"].shape[1]))
print("Trainable parameters:", f"{count_trainable(ResidualMLP(X['train'].shape[1])):,}")
pos_w = (y["train"] == 0).sum() / (y["train"] == 1).sum()   # weight of the attack class for weighted BCE
print(f"pos_weight = N_benign / N_attack = {pos_w:.2f}")

# 3 learning rates x 2 weight decays x 2 imbalance losses = 12 configurations (seed 42, up to 15 epochs)
grid = dict(lr=[3e-4, 1e-3, 3e-3], weight_decay=[1e-4, 1e-2], loss=["wbce", "focal"])
if FAST: grid = dict(lr=[1e-3], weight_decay=[1e-4], loss=["wbce", "focal"])
tune_rows = []
for lr_, wd_, loss_ in itertools.product(*grid.values()):
    cfg = MLPConfig(lr=lr_, weight_decay=wd_, loss=loss_, max_epochs=3 if FAST else 15, patience=4)
    print(f"[tune] lr={lr_:g} wd={wd_:g} loss={loss_}")
    # trains on TRAIN with early stopping on VALIDATION PR-AUC; returns the restored best model
    r = train_mlp(X["train"], y["train"], X["val"], y["val"], cfg, seed=42, verbose=False)
    tune_rows.append({"lr": lr_, "weight_decay": wd_, "loss": loss_, "best_epoch": r.best_epoch,
                      "val_PR-AUC": r.best_val_pr_auc, "train_s": r.train_time_s})
    print(f"       -> best epoch {r.best_epoch}, val PR-AUC {r.best_val_pr_auc:.5f}, {r.train_time_s:.0f}s")
# best validation PR-AUC first -> selected configuration
mlp_tab = pd.DataFrame(tune_rows).sort_values("val_PR-AUC", ascending=False).reset_index(drop=True)
display(mlp_tab); mlp_tab.to_csv(os.path.join(TAB, "C_mlp_tuning.csv"), index=False)
BEST_MLP = mlp_tab.iloc[0][["lr", "weight_decay", "loss"]].to_dict()
print("Selected MLP config:", BEST_MLP)
""")

# ------------------------------------------------------------------ PART D (runs all seeds; C uses seed 42 run)
md(r"""
### C.2 Final training (3 seeds), learning curves, validation-calibrated threshold
Each model and seed is trained on Train. Its **operating threshold is chosen on Validation** by maximising F1,
the balance point between Recall (detection) and Precision (false-alarm cost). That threshold is then **locked** and reused unchanged on
Test, on the perturbed Test and on Friday. The same rule is applied to LR and HGB, so the comparison is fair. We do not use 0.5.
""")
code(r"""
# ---- Part C.2 / D: final training of all models x 3 seeds, locked thresholds, evaluation on every slice ----
from metrics import binary_metrics, per_class_detection, time_inference, threshold_sweep
from analysis import time_dilate

# shifted / perturbed slices (raw features perturbed BEFORE the train-fitted preprocessing)
X["test_fast_x2"] = pp.transform(time_dilate(te_df, 0.5))   # same flows on a 2x faster link
X["test_slow_x2"] = pp.transform(time_dilate(te_df, 2.0))   # same flows on a 2x slower link
y["test_fast_x2"] = y["test_slow_x2"] = y["test"]   # labels do not change, only the features
EVAL_SLICES = ["test", "test_fast_x2", "test_slow_x2", "shift"]

# containers filled by evaluate(): metric rows, learning curves, scores, locked thresholds, threshold sweeps
results, histories, scores, thresholds, sweeps = [], {}, {}, {}, {}

# evaluate(): pick and LOCK the threshold on validation, time inference, then score every evaluation slice
def evaluate(name, seed, score_fn, train_s, n_params, model_obj=None):
    s_val = score_fn(X["val"])
    thr, sw = select_threshold(y["val"], s_val)
    thresholds[(name, seed)] = thr; sweeps[(name, seed)] = sw
    ms = time_inference(score_fn, X["test"], repeats=3)   # ms per 1,000 flows, median of 3 runs
    for sl in EVAL_SLICES:                      # same locked threshold on Test, perturbed Test and Friday
        s = score_fn(X[sl]); scores[(name, seed, sl)] = s
        results.append({"model": name, "seed": seed, "slice": sl, "threshold": thr,
                        **binary_metrics(y[sl], s, thr), "train_time_s": train_s,
                        "infer_ms_per_1k": ms, "trainable_params": n_params})
    scores[(name, seed, "val")] = s_val
    r = [x for x in results if x["model"] == name and x["seed"] == seed and x["slice"] == "test"][0]
    print(f"{name:5s} seed {seed}: thr={thr:.4f} | TEST PR-AUC {r['PR-AUC']:.5f} P {r['Precision']:.4f} "
          f"R {r['Recall']:.4f} FPR {r['FPR']:.5f} | train {train_s:.1f}s | {ms:.2f} ms/1k flows")

# final MLP: selected lr / weight decay / loss, up to 30 epochs, early-stopping patience 5
mlp_cfg = MLPConfig(lr=float(BEST_MLP["lr"]), weight_decay=float(BEST_MLP["weight_decay"]), loss=BEST_MLP["loss"],
                    max_epochs=4 if FAST else 30, patience=5)
mlp_models = {}
for seed in SEEDS:
    print(f"=== MLP seed {seed} ===")
    r = train_mlp(X["train"], y["train"], X["val"], y["val"], mlp_cfg, seed=seed,
                  ckpt_path=os.path.join(CKPT, f"mlp_seed{seed}.pt"))
    histories[seed] = pd.DataFrame(r.history); mlp_models[seed] = r.model
    print(f"best epoch {r.best_epoch} restored (val PR-AUC {r.best_val_pr_auc:.5f})")
    evaluate("MLP", seed, lambda A, m=r.model: predict_proba(m, A), r.train_time_s, r.n_params)

# baselines with the selected hyper-parameters, one model per seed, training time measured
hgb_models, lr_models = {}, {}
for seed in SEEDS:
    m = make_hgb(**BEST_HGB, seed=seed, max_iter=100 if FAST else 300)
    t0 = time.perf_counter(); m.fit(X["train"], y["train"]); t = time.perf_counter() - t0
    hgb_models[seed] = m; evaluate("HGB", seed, lambda A, m=m: m.predict_proba(A)[:, 1], t, np.nan)
for seed in SEEDS:
    m = make_lr(**BEST_LR, seed=seed)
    t0 = time.perf_counter(); m.fit(X["train"], y["train"]); t = time.perf_counter() - t0
    lr_models[seed] = m; evaluate("LR", seed, lambda A, m=m: m.predict_proba(A)[:, 1], t, X["train"].shape[1] + 1)
res = pd.DataFrame(results); res.to_csv(os.path.join(TAB, "D_all_runs.csv"), index=False)   # every model x seed x slice
""")
code(r"""
# learning curves (all seeds)
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for seed, h in histories.items():
    axes[0].plot(h.epoch, h.train_loss, label=f"seed {seed}"); axes[1].plot(h.epoch, h.val_loss, label=f"seed {seed}")
    axes[2].plot(h.epoch, h.val_pr_auc, label=f"seed {seed}")
    # star = epoch whose weights were restored (best validation PR-AUC)
    best = h.loc[h.val_pr_auc.idxmax()]; axes[2].scatter(best.epoch, best.val_pr_auc, marker="*", s=150, zorder=5)
axes[0].set_title("Train loss"); axes[1].set_title("Validation loss (same criterion)"); axes[2].set_title("Validation PR-AUC (★ restored checkpoint)")
for a in axes: a.set_xlabel("epoch"); a.legend()
axes[0].set_yscale("log"); axes[1].set_yscale("log")
savefig("C_learning_curves.png"); plt.show()
display(histories[42])

# validation threshold sweep (seed 42), all three models
fig, axes = plt.subplots(1, 3, figsize=(17, 4.2), sharey=True)
for ax, name in zip(axes, ["MLP", "HGB", "LR"]):
    sw = sweeps[(name, 42)]; thr = thresholds[(name, 42)]
    for c in ["precision", "recall", "f1"]: ax.plot(sw.threshold, sw[c], label=c)
    ax.plot(sw.threshold, sw.fpr * 100, label="FPR × 100", ls="--")
    # solid line = locked threshold chosen on validation, dotted line = naive 0.5 cut-off
    ax.axvline(thr, c="k", lw=1); ax.axvline(0.5, c="grey", lw=1, ls=":")
    ax.set_title(f"{name}: locked threshold = {thr:.3f} (dotted = 0.5)"); ax.set_xlabel("threshold on P(attack)"); ax.set_ylim(0, 1.02)
axes[0].legend(); savefig("C_threshold_sweep_val.png"); plt.show()
# locked threshold of every model and seed
thr_tab = pd.DataFrame([{"model": n, "seed": s, "locked_threshold": t} for (n, s), t in thresholds.items()])
display(thr_tab.pivot(index="seed", columns="model", values="locked_threshold"))
""")

md(r"""
---
## Part D — Multi-seed benchmark, regime shift, error analysis
### D.1 Held-out **Test** (mean ± std over seeds 42 / 1024 / 2026)
""")
code(r"""
# ---- D.1 Main multi-seed table on TEST: mean ± std over the 3 seeds ----
from metrics import mean_std_table
cols = ["PR-AUC", "Precision", "Recall", "Macro F1", "Weighted F1", "FPR", "train_time_s", "infer_ms_per_1k"]
main = mean_std_table(res[res.slice == "test"].to_dict("records"), "model", cols)
# parameter count: MLP from PyTorch, LR = weights + bias, HGB has trees instead of parameters
main["trainable params"] = res[res.slice == "test"].groupby("model")["trainable_params"].first().map(
    lambda v: "n/a (300 trees)" if pd.isna(v) else f"{int(v):,}")
main = main.loc[["MLP", "HGB", "LR"]]
display(main); main.to_csv(os.path.join(TAB, "D1_test_mean_std.csv"))
print(main.to_markdown())
print(f"\nHardware for all timings: {HW['logical_cpus']} logical CPUs, {HW['torch_threads']} torch threads, "
      f"{HW['ram_gb']} GB RAM, GPU={HW['gpu']}. Inference = bulk scoring of the {len(X['test']):,}-flow test set, median of 3 runs.")
print("LR (lbfgs) is deterministic, so its std is 0 by construction; HGB varies through the random sub-sample used for binning.")
""")
code(r"""
# per-attack-class detection rate on TEST (seed 42)
pcd = pd.concat({n: per_class_detection(labels["test"], scores[(n, 42, "test")], thresholds[(n, 42)])["detection_rate"]
                 for n in ["MLP", "HGB", "LR"]}, axis=1)
pcd.insert(0, "n_test", labels["test"].value_counts())
display(pcd.sort_values("n_test", ascending=False)); pcd.to_csv(os.path.join(TAB, "D1_per_class_detection_test.csv"))
print("(row BENIGN = false-positive rate; attack rows = recall per attack type)")
""")

md(r"""
### D.2 Distribution / regime-shift stress test
* **Friday (unseen day + unseen attack families).** Bot, PortScan and DDoS LOIC were never seen in training, and the benign traffic comes from a new day.
  Thresholds stay **locked** from validation.
* **Time-dilation perturbation of Test.** The same flows as if on a 2× faster link (all durations / IATs × 0.5, all rates × 2) and on a 2× slower link.
""")
code(r"""
# ---- D.2 Regime shift: time-dilated Test and the unseen Friday, thresholds locked on validation ----
slice_name = {"test": "Test (in-dist.)", "test_fast_x2": "Test, 2x faster link", "test_slow_x2": "Test, 2x slower link",
              "shift": "Friday (unseen day)"}
# mean ± std over seeds for every model and slice
sh = res.groupby(["model", "slice"])[["PR-AUC", "Recall", "Precision", "FPR", "Macro F1"]].agg(["mean", "std"])
sh_fmt = pd.DataFrame({m: [f"{a:.4f} ± {b:.4f}" for a, b in zip(sh[(m, "mean")], sh[(m, "std")].fillna(0))]
                       for m in ["PR-AUC", "Recall", "Precision", "FPR", "Macro F1"]}, index=sh.index)
sh_fmt = sh_fmt.reindex([(m, s) for m in ["MLP", "HGB", "LR"] for s in EVAL_SLICES])
sh_fmt.index = [f"{m} | {slice_name[s]}" for m, s in sh_fmt.index]
display(sh_fmt); sh_fmt.to_csv(os.path.join(TAB, "D2_shift_mean_std.csv"))

# degradation = metric on the shifted slice minus metric on in-distribution Test
base = res[res.slice == "test"].groupby("model")[["PR-AUC", "Recall", "Macro F1"]].mean()
deg = (res.groupby(["model", "slice"])[["PR-AUC", "Recall", "Macro F1"]].mean() - base).reset_index()
deg = deg[deg.slice != "test"]
print("Degradation relative to in-distribution Test (negative = worse):")
display(deg.pivot(index="slice", columns="model", values=["PR-AUC", "Recall", "Macro F1"]))

# Figure D2: PR-AUC and recall per slice and model
fig, axes = plt.subplots(1, 2, figsize=(15, 4.2))
pm = res.groupby(["slice", "model"])[["PR-AUC", "Recall"]].mean().reset_index()
pm["slice"] = pm["slice"].map(slice_name)
for ax, met in zip(axes, ["PR-AUC", "Recall"]):
    sns.barplot(data=pm, x="slice", y=met, hue="model", hue_order=["MLP", "HGB", "LR"], ax=ax,
                order=[slice_name[s] for s in EVAL_SLICES])
    ax.set_title(f"{met} (mean of 3 seeds, threshold locked on validation)"); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=12)
savefig("D2_shift.png"); plt.show()

# Friday detection rate per attack family (seed 42)
fri = pd.concat({n: per_class_detection(labels["shift"], scores[(n, 42, "shift")], thresholds[(n, 42)])["detection_rate"]
                 for n in ["MLP", "HGB", "LR"]}, axis=1)
fri.insert(0, "n_friday", labels["shift"].value_counts())
print("Friday per-family detection rate (seed 42; BENIGN row = FPR):"); display(fri)
fri.to_csv(os.path.join(TAB, "D2_friday_per_family.csv"))
""")

md(r"""
### D.3 Confusion matrices and error analysis (seed 42, locked thresholds)
""")
code(r"""
# ---- D.3 Confusion matrices (seed 42, locked thresholds) for Test and Friday ----
from sklearn.metrics import confusion_matrix
fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
for j, n in enumerate(["MLP", "HGB", "LR"]):
    for i, sl in enumerate(["test", "shift"]):
        cm = confusion_matrix(y[sl], (scores[(n, 42, sl)] >= thresholds[(n, 42)]).astype(int))
        sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=axes[i, j],
                    xticklabels=["pred BENIGN", "pred ATTACK"], yticklabels=["BENIGN", "ATTACK"])
        axes[i, j].set_title(f"{n} — {'Test' if sl == 'test' else 'Friday shift'}")
savefig("D3_confusion_matrices.png"); plt.show()

# label x prediction (which attack types are missed), Test + Friday, MLP vs HGB
for sl in ["test", "shift"]:
    t = pd.DataFrame({"Label": labels[sl].to_numpy()})
    for n in ["MLP", "HGB", "LR"]:
        t[n] = np.where(scores[(n, 42, sl)] >= thresholds[(n, 42)], "ATTACK", "BENIGN")
    print(f"--- {sl}: flows predicted as BENIGN (missed) per true label ---")
    display(pd.DataFrame({n: t[t[n] == "BENIGN"].Label.value_counts() for n in ["MLP", "HGB", "LR"]}).fillna(0).astype(int))
""")
code(r"""
# ---- D.3 Error analysis, Case 1: attacks missed as BENIGN ----
from analysis import nn_geometry, out_of_range_share
rng = np.random.default_rng(0)
lab_tr = labels["train"].to_numpy()
# kNN reference set: all training attacks + a fixed random sample of 150k training benign flows
ref_idx = np.r_[np.where(y["train"] == 1)[0], rng.choice(np.where(y["train"] == 0)[0], min(150_000, int((y["train"] == 0).sum())), replace=False)]
X_ref, L_ref = X["train"][ref_idx], lab_tr[ref_idx]
# seed-42 thresholds and test scores of the MLP (m) and HGB (h)
thr_m, thr_h = thresholds[("MLP", 42)], thresholds[("HGB", 42)]
s_m, s_h = scores[("MLP", 42, "test")], scores[("HGB", 42, "test")]
lab_te = labels["test"].to_numpy()
# a few interpretable raw features used to describe error cases
KEY = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Total Length of Fwd Packets",
       "Fwd Packet Length Max", "Bwd Packet Length Max", "Flow Packets/s", "Flow IAT Mean", "PSH Flag Count", "ACK Flag Count"]

# ---------- Case 1: rare / low-support attacks missed as BENIGN ----------
miss_by_cls = pd.Series(lab_te[(y["test"] == 1) & (s_m < thr_m)]).value_counts()
rate = (miss_by_cls / pd.Series(lab_te[y["test"] == 1]).value_counts()).dropna().sort_values(ascending=False)
print("MLP miss-rate per attack class on Test:"); display(rate.to_frame("miss rate"))
support = pd.Series(lab_te[y["test"] == 1]).value_counts()
# Case 1 class = highest miss rate among classes with at least 20 test flows
eligible = rate[support[rate.index] >= 20]
case1_cls = eligible.index[0] if len(eligible) else (rate.index[0] if len(rate) else support.index[-1])
q_miss = np.where((lab_te == case1_cls) & (s_m < thr_m))[0]
q_hit = np.where((lab_te == case1_cls) & (s_m >= thr_m))[0]
print(f"CASE 1 class = {case1_cls}: missed {len(q_miss)}, detected {len(q_hit)}")
# compare the neighbourhood of missed vs detected flows of that class
g1 = pd.DataFrame({"missed": nn_geometry(X["test"][q_miss], X_ref, L_ref).mean(numeric_only=True) if len(q_miss) else np.nan,
                   "detected": nn_geometry(X["test"][q_hit], X_ref, L_ref).mean(numeric_only=True) if len(q_hit) else np.nan})
print("10-NN geometry in the model's input space (train reference):"); display(g1)
nn1 = nn_geometry(X["test"][q_miss], X_ref, L_ref)["nn1_label"].value_counts() if len(q_miss) else pd.Series(dtype=int)
print("Nearest train neighbour label of the MISSED flows:"); display(nn1.to_frame("count"))
# median raw feature values: missed vs detected vs typical benign vs typical training flows of the class
cmp = pd.DataFrame({f"{case1_cls} missed": te_df.iloc[q_miss][KEY].median(),
                    f"{case1_cls} detected": te_df.iloc[q_hit][KEY].median() if len(q_hit) else np.nan,
                    "BENIGN train": tr_df[tr_df.y == 0][KEY].median(),
                    f"{case1_cls} train": tr_df[tr_df.Label == case1_cls][KEY].median()})
print("Median raw feature values:"); display(cmp)
print("Infiltration on Test (extreme low support):",
      pd.Series(s_m[lab_te == "Infiltration"]).round(4).tolist(), "threshold", round(thr_m, 4))
""")
code(r"""
# ---------- Case 2: benign flows that raise false alarms ----------
fp_idx = np.where((y["test"] == 0) & (s_m >= thr_m))[0]   # benign test flows flagged as attack
top = fp_idx[np.argsort(-s_m[fp_idx])][:2000]
print(f"CASE 2: MLP false positives on Test: {len(fp_idx)} of {(y['test'] == 0).sum():,} benign flows")
fp_rows = te_df.iloc[top]
print("Destination port / protocol of the false alarms (top-2000 by score):")
display(fp_rows.groupby(["Destination Port", "Protocol"]).size().sort_values(ascending=False).head(10).to_frame("n"))
# which training class surrounds the false alarms?
g2 = nn_geometry(X["test"][top], X_ref, L_ref)
print("Nearest train neighbour label of benign false alarms:"); display(g2.nn1_label.value_counts().head(8).to_frame("count"))
print("mean share of BENIGN among 10 nearest train neighbours:", round(g2.share_benign_in_kNN.mean(), 3))
# are the false alarms concentrated in a few 5-minute groups (bursts)?
burst = te_df.iloc[fp_idx].groupby("group").size().sort_values(ascending=False)
print("False alarms per 5-min test group (are they bursty?):"); display(burst.head(8).to_frame("false alarms"))
display(pd.DataFrame({"benign FP (median)": fp_rows[KEY].median(), "BENIGN train (median)": tr_df[tr_df.y == 0][KEY].median(),
                      "nearest attack class train (median)": tr_df[tr_df.Label == next((l for l in g2.nn1_label.value_counts().index if l != "BENIGN"), "DoS Hulk")][KEY].median()}))
""")
code(r"""
# ---------- Case 3: MLP and tree ensemble disagree ----------
pm_, ph_ = s_m >= thr_m, s_h >= thr_h             # predictions of MLP and HGB
dis_mlp_only, dis_hgb_only = np.where(pm_ & ~ph_)[0], np.where(~pm_ & ph_)[0]
agree = np.where(pm_ == ph_)[0]
print(f"CASE 3: Test disagreements: MLP=ATTACK & HGB=BENIGN: {len(dis_mlp_only)} | MLP=BENIGN & HGB=ATTACK: {len(dis_hgb_only)}")
d = pd.DataFrame({"MLP says attack, HGB benign": pd.Series(lab_te[dis_mlp_only]).value_counts(),
                  "HGB says attack, MLP benign": pd.Series(lab_te[dis_hgb_only]).value_counts()}).fillna(0).astype(int)
display(d)
# extrapolation check: share of features outside the training range
lo, hi = X["train"].min(axis=0), X["train"].max(axis=0)
oor = pd.Series({"agreement rows": out_of_range_share(X["test"][agree], lo, hi).mean(),
                 "MLP-only alarms": out_of_range_share(X["test"][dis_mlp_only], lo, hi).mean() if len(dis_mlp_only) else np.nan,
                 "HGB-only alarms": out_of_range_share(X["test"][dis_hgb_only], lo, hi).mean() if len(dis_hgb_only) else np.nan})
print("Mean share of features outside the TRAIN [min, max] range (extrapolation):"); display(oor.to_frame("share"))
for nm, idx in [("MLP-only", dis_mlp_only), ("HGB-only", dis_hgb_only)]:
    if len(idx):
        gg = nn_geometry(X["test"][idx], X_ref, L_ref)
        print(f"{nm}: mean 10-NN benign share {gg.share_benign_in_kNN.mean():.3f}; nn1 labels:",
              gg.nn1_label.value_counts().head(4).to_dict())
# one concrete example each way (largest probability gap between the two models)
ex = []
for nm, idx in [("MLP-only alarm", dis_mlp_only), ("HGB-only alarm", dis_hgb_only)]:
    if len(idx):
        i = idx[np.argmax(np.abs(s_m[idx] - s_h[idx]))]
        ex.append({"case": nm, "true label": lab_te[i], "P_MLP": s_m[i], "P_HGB": s_h[i],
                   **te_df.iloc[i][["Destination Port", "Protocol"] + KEY].to_dict()})
display(pd.DataFrame(ex).T)

# Case 4 - shift case: unseen families on Friday; neighbourhood of the missed flows
s_mf, s_hf = scores[("MLP", 42, "shift")], scores[("HGB", 42, "shift")]
lab_f = labels["shift"].to_numpy()
for fam in ["Bot", "PortScan", "DDoS"]:
    msk = lab_f == fam
    q = np.where(msk & (s_mf < thr_m))[0][:3000]
    if len(q):
        gf = nn_geometry(X["shift"][q], X_ref, L_ref)
        print(f"Friday {fam}: MLP missed {int((msk & (s_mf < thr_m)).sum())}/{msk.sum()} | HGB missed {int((msk & (s_hf < thr_h)).sum())}/{msk.sum()}"
              f" | missed flows: 10-NN benign share {gf.share_benign_in_kNN.mean():.3f}, nn1 = {gf.nn1_label.value_counts().head(3).to_dict()}")
    else:
        print(f"Friday {fam}: MLP missed 0/{msk.sum()} | HGB missed {int((msk & (s_hf < thr_h)).sum())}/{msk.sum()}")
""")
code(r"""
# 2-D view of the feature geometry (PCA fitted on train reference sample)
from sklearn.decomposition import PCA
pca = PCA(2, random_state=0).fit(X_ref)          # 2-D projection learned on the training reference set
P_ref = pca.transform(X_ref)
fig, ax = plt.subplots(1, 2, figsize=(16, 6))
b = L_ref == "BENIGN"
ax[0].scatter(P_ref[b, 0], P_ref[b, 1], s=1, alpha=.15, c="#4C72B0", label="BENIGN (train)")
ax[0].scatter(P_ref[~b, 0], P_ref[~b, 1], s=1, alpha=.15, c="#C44E52", label="ATTACK (train)")
# project the error cases into the same 2-D space
Pm = pca.transform(X["test"][q_miss]) if len(q_miss) else np.empty((0, 2))
Pf = pca.transform(X["test"][top[:500]]) if len(top) else np.empty((0, 2))
ax[0].scatter(Pm[:, 0], Pm[:, 1], s=25, marker="x", c="k", label=f"missed {case1_cls} (test)")
ax[0].scatter(Pf[:, 0], Pf[:, 1], s=18, marker="^", c="orange", label="benign false alarms (test)")
ax[0].legend(markerscale=4); ax[0].set_title("PCA of model inputs: errors sit in the other class's region")
Pd1 = pca.transform(X["test"][dis_mlp_only]) if len(dis_mlp_only) else np.empty((0, 2))
Pd2 = pca.transform(X["test"][dis_hgb_only]) if len(dis_hgb_only) else np.empty((0, 2))
ax[1].scatter(P_ref[b, 0], P_ref[b, 1], s=1, alpha=.1, c="#4C72B0"); ax[1].scatter(P_ref[~b, 0], P_ref[~b, 1], s=1, alpha=.1, c="#C44E52")
ax[1].scatter(Pd1[:, 0], Pd1[:, 1], s=14, c="purple", label="MLP=attack, HGB=benign")
ax[1].scatter(Pd2[:, 0], Pd2[:, 1], s=14, c="green", label="HGB=attack, MLP=benign")
ax[1].legend(markerscale=2); ax[1].set_title("Where MLP and HGB disagree")
savefig("D3_error_geometry_pca.png"); plt.show()
""")
code(r"""
# ---- Save a machine-readable summary of the run (hardware, cleaning log, selected settings, mean metrics) ----
summary = {"hardware": HW, "cleaning_log": clog, "best_lr": BEST_LR, "best_hgb": BEST_HGB,
           "best_mlp": {k: (float(v) if not isinstance(v, str) else v) for k, v in BEST_MLP.items()},
           "test_mean": res[res.slice == "test"].groupby("model")[cols].mean().round(6).to_dict("index"),
           "slices_mean": {f"{m}|{s}": v for (m, s), v in res.groupby(["model", "slice"])[["PR-AUC", "Recall", "FPR"]].mean().round(6).to_dict("index").items()}}
json.dump(summary, open(os.path.join(RES, "summary.json"), "w"), indent=1, default=str)
print("saved results/summary.json")
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = os.path.join(os.path.dirname(__file__), "..", "notebooks", "Assignment1_CICIDS2017.ipynb")
nbf.write(nb, out)
print("written", out, len(cells), "cells")
