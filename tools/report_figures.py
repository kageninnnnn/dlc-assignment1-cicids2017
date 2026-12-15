"""Re-draws the notebook figures in an A4-friendly layout for the PDF report (report/figures/).

The notebook figures are wide (15-17 inches) and become unreadable when shrunk to the 6.3-inch
text width of an A4 page. This script recomputes exactly the same quantities from the cached,
already-cleaned split (data/interim) and the saved MLP checkpoints, checks that they match the
numbers stored in results/tables, and draws each figure at its final printed size (6.3 in wide,
fonts >= 8 pt), so nothing has to be scaled down in the report.

Run from the repository root after the notebook has been executed once:
    python tools/report_figures.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")                       # render to files only, no window
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))   # our own modules
from data import prepare_dataset, feature_columns, audit_split          # noqa: E402
from features import FlowPreprocessor                                   # noqa: E402
from baselines import make_lr, make_hgb                                 # noqa: E402
from metrics import select_threshold, binary_metrics                    # noqa: E402
from models import ResidualMLP                                          # noqa: E402
from train_mlp import MLPConfig, train_mlp, predict_proba               # noqa: E402
from analysis import nn_geometry                                        # noqa: E402

torch.set_num_threads(4)                     # same thread count as the notebook run
OUT = os.path.join(ROOT, "report", "figures")
TAB = os.path.join(ROOT, "results", "tables")
CKPT = os.path.join(ROOT, "results", "checkpoints")
os.makedirs(OUT, exist_ok=True)
W = 6.3                                      # printed width in inches = A4 text width
SEEDS = [42, 1024, 2026]
COL = {"MLP": "#4C72B0", "HGB": "#DD8452", "LR": "#55A868"}   # one colour per model in every figure

# small, consistent fonts that stay readable at 100 % print size
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 7.5, "figure.dpi": 100, "savefig.dpi": 220,
                     "axes.grid": True, "grid.alpha": .3})


def save(fig, name):
    """Save a figure into report/figures with tight margins and close it."""
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------------- data (cached by the notebook run)
pool, shift, clog = prepare_dataset(os.path.join(ROOT, "data", "raw"), os.path.join(ROOT, "data", "interim"),
                                    block_minutes=5, seed=42)
FEATS = feature_columns(pool)
tr_df, va_df, te_df = (pool[pool.split == s] for s in ("train", "val", "test"))
pp = FlowPreprocessor(drop_fingerprint=True).fit(tr_df, FEATS)          # fitted on TRAIN only, as in the notebook
X = {s: pp.transform(d) for s, d in (("train", tr_df), ("val", va_df), ("test", te_df), ("shift", shift))}
y = {s: d.y.to_numpy() for s, d in (("train", tr_df), ("val", va_df), ("test", te_df), ("shift", shift))}
lab = {s: d.Label.to_numpy() for s, d in (("train", tr_df), ("val", va_df), ("test", te_df), ("shift", shift))}
runs = pd.read_csv(os.path.join(TAB, "D_all_runs.csv"))                  # numbers reported in the notebook


def check(model, seed, score_test, thr):
    """Assert that the recomputed test PR-AUC and threshold equal the stored notebook results."""
    row = runs[(runs.model == model) & (runs.seed == seed) & (runs.slice == "test")].iloc[0]
    m = binary_metrics(y["test"], score_test, thr)
    assert abs(m["PR-AUC"] - row["PR-AUC"]) < 1e-6 and abs(thr - row["threshold"]) < 1e-6, (model, seed, m["PR-AUC"], row["PR-AUC"])
    print(f"  {model} seed {seed}: PR-AUC {m['PR-AUC']:.6f} and threshold {thr:.4f} match results/tables")


# ---------------------------------------------------------------- scores of the seed-42 models
scores, thr = {}, {}
mlp = ResidualMLP(X["train"].shape[1])
mlp.load_state_dict(torch.load(os.path.join(CKPT, "mlp_seed42.pt")))   # restored best checkpoint
fns = {"MLP": lambda A: predict_proba(mlp, A)}
hgb = make_hgb(learning_rate=0.1, max_depth=6, min_samples_leaf=20, seed=42).fit(X["train"], y["train"])
lr = make_lr(C=1.0, seed=42).fit(X["train"], y["train"])
fns["HGB"] = lambda A: hgb.predict_proba(A)[:, 1]
fns["LR"] = lambda A: lr.predict_proba(A)[:, 1]
sweeps = {}
for n, f in fns.items():
    scores[n] = {s: f(X[s]) for s in ("val", "test", "shift")}
    thr[n], sweeps[n] = select_threshold(y["val"], scores[n]["val"])      # locked on validation
    check(n, 42, scores[n]["test"], thr[n])

# ---------------------------------------------------------------- learning curves: same runs, re-trained deterministically
cfg = MLPConfig(lr=1e-3, weight_decay=1e-2, loss="focal", max_epochs=30, patience=5)
hist = {}
for seed in SEEDS:
    r = train_mlp(X["train"], y["train"], X["val"], y["val"], cfg, seed=seed, verbose=False)
    hist[seed] = pd.DataFrame(r.history)
    t = predict_proba(r.model, X["val"])
    check("MLP", seed, predict_proba(r.model, X["test"]), select_threshold(y["val"], t)[0])

# ================================================================ Figure: class counts
raw_labels = pd.read_parquet(os.path.join(ROOT, "data", "interim", "flows_raw.parquet"), columns=["Label"]).Label
cc = raw_labels.value_counts()
fig, ax = plt.subplots(figsize=(W, 3.4))
cc.plot.barh(ax=ax, logx=True, color=["#4C72B0" if i == "BENIGN" else "#C44E52" for i in cc.index], width=.75)
for i, v in enumerate(cc.values):                                       # print the count next to each bar
    ax.text(v * 1.15, i, f"{v:,}", va="center", fontsize=7)
ax.invert_yaxis(); ax.set_xlabel("flows (log scale)"); ax.set_ylabel(""); ax.set_xlim(5, cc.max() * 12)
ax.set_title("CIC-IDS2017 class counts before cleaning (all five days)")
save(fig, "A1_class_counts.png")

# ================================================================ Figure: split audit (two figures)
ct = audit_split(pool).class_table
share = ct[["train", "val", "test"]].div(ct[["train", "val", "test"]].sum(axis=1), axis=0) * 100
fig, ax = plt.subplots(figsize=(W, 3.0))
share.plot.barh(stacked=True, ax=ax, color=["#4C72B0", "#DD8452", "#55A868"], width=.75)
ax.axvline(70, ls="--", c="k", lw=.8); ax.axvline(85, ls="--", c="k", lw=.8)
ax.invert_yaxis(); ax.set_xlabel("% of the class's flows in each split (dashed lines = 70 % and 85 %)"); ax.set_ylabel("")
# legend from the bar containers only (not the dashed reference lines), placed below the axes
ax.legend(ax.containers, ["train", "validation", "test"], loc="upper center", bbox_to_anchor=(.5, -.2), ncol=3, frameon=False)
ax.set_title("Where each class landed (target 70 / 15 / 15)")
save(fig, "A2a_split_by_class.png")

g = pool.groupby("group").agg(capture=("capture", "first"), split=("split", "first"), att=("y", "sum"))
g["t"] = pd.to_datetime(g.index.str.split("|").str[1], format="%H:%M")   # start time of each 5-minute block
caps = ["Mon", "Tue", "Wed", "Thu-AM", "Thu-PM"]
scol = {"train": "#4C72B0", "val": "#DD8452", "test": "#55A868"}
fig, ax = plt.subplots(figsize=(W, 2.5))
for i, cpt in enumerate(caps):                                          # one lane per capture
    d = g[g.capture == cpt]
    ax.scatter(d.t, np.full(len(d), i), c=d.split.map(scol), marker="s", s=10, linewidths=0)
    a = d[d.att > 0]                                                    # groups containing attacks
    ax.scatter(a.t, np.full(len(a), i + .32), c="crimson", marker="v", s=np.clip(a.att / 120, 3, 30), linewidths=0)
ax.set_yticks(range(len(caps)), caps); ax.set_ylim(-.6, len(caps) - .2)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M")); ax.set_xlabel("time of day (start of the 5-minute group)")
for nm, c in scol.items():
    ax.scatter([], [], c=c, marker="s", s=14, label=nm)
ax.scatter([], [], c="crimson", marker="v", s=14, label="attack flows (size = volume)")
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, -.28), frameon=False)
ax.set_title("Every 5-minute group goes wholly to one split")
save(fig, "A2b_groups_timeline.png")

# ================================================================ Figure: learning curves
fig, axes = plt.subplots(1, 2, figsize=(W, 2.6))
for (seed, h), c in zip(hist.items(), ["#4C72B0", "#DD8452", "#55A868"]):
    axes[0].plot(h.epoch, h.train_loss, c=c, label=f"train, seed {seed}")
    axes[0].plot(h.epoch, h.val_loss, c=c, ls="--", label=f"validation, seed {seed}")
    axes[1].plot(h.epoch, h.val_pr_auc, c=c, label=f"seed {seed}")
    b = h.loc[h.val_pr_auc.idxmax()]
    axes[1].scatter(b.epoch, b.val_pr_auc, marker="*", s=90, c=c, zorder=5, edgecolors="k", linewidths=.4)
axes[0].set_yscale("log"); axes[0].set_title("Focal loss (solid = train, dashed = validation)")
axes[1].set_title("Validation PR-AUC (star = restored checkpoint)")
for a in axes:
    a.set_xlabel("epoch")
axes[0].legend(fontsize=6.5, ncol=1); axes[1].legend(loc="lower right")
fig.tight_layout()
save(fig, "C_learning_curves.png")

# ================================================================ Figure: validation threshold sweep
fig, axes = plt.subplots(1, 3, figsize=(W, 2.5), sharey=True)
for ax, n in zip(axes, ["MLP", "HGB", "LR"]):
    sw = sweeps[n]
    for c in ["precision", "recall", "f1"]:
        ax.plot(sw.threshold, sw[c], label=c, lw=1.2)
    ax.plot(sw.threshold, sw.fpr * 100, label="FPR × 100", ls="--", lw=1)
    ax.axvline(thr[n], c="k", lw=1); ax.axvline(0.5, c="grey", lw=1, ls=":")
    ax.set_title(f"{n}: locked threshold {thr[n]:.3f}"); ax.set_xlabel("threshold on P(attack)"); ax.set_ylim(0, 1.02)
axes[0].legend(loc="lower left", fontsize=6.5)
fig.tight_layout()
save(fig, "C_threshold_sweep_val.png")

# ================================================================ Figure: shift (from the stored 3-seed results)
names = {"test": "Test\n(in-distribution)", "test_fast_x2": "Test,\n2x faster link", "test_slow_x2": "Test,\n2x slower link",
         "shift": "Friday\n(unseen day)"}
pm = runs.groupby(["slice", "model"])[["PR-AUC", "Recall"]].agg(["mean", "std"])
fig, axes = plt.subplots(2, 1, figsize=(W, 4.4), sharex=True)
xs = np.arange(len(names))
for ax, met in zip(axes, ["PR-AUC", "Recall"]):
    for k, n in enumerate(["MLP", "HGB", "LR"]):
        m = [pm.loc[(s, n), (met, "mean")] for s in names]
        e = [pm.loc[(s, n), (met, "std")] for s in names]
        ax.bar(xs + (k - 1) * .26, m, .26, yerr=e, capsize=2, color=COL[n], label=n, error_kw={"lw": .8})
        for xx, v in zip(xs + (k - 1) * .26, m):                        # value above every bar
            ax.text(xx, v + .02, f"{v:.2f}", ha="center", fontsize=6.5)
    ax.set_ylim(0, 1.12); ax.set_ylabel(met + " (mean ± std)")
axes[1].set_xticks(xs, list(names.values()))
# one shared legend above both panels so it never covers the bar labels
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.0), frameon=False)
fig.tight_layout(rect=(0, 0, 1, .95))
save(fig, "D2_shift.png")

# ================================================================ Figure: confusion matrices
from sklearn.metrics import confusion_matrix                           # noqa: E402
fig, axes = plt.subplots(2, 3, figsize=(W, 3.9))
for j, n in enumerate(["MLP", "HGB", "LR"]):
    for i, sl in enumerate(["test", "shift"]):
        cm = confusion_matrix(y[sl], (scores[n][sl] >= thr[n]).astype(int))
        sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=axes[i, j], annot_kws={"fontsize": 8},
                    xticklabels=["pred. benign", "pred. attack"], yticklabels=["benign", "attack"])
        axes[i, j].set_title(f"{n}, {'Test' if sl == 'test' else 'Friday'}")
fig.tight_layout()
save(fig, "D3_confusion_matrices.png")

# ================================================================ Figure: error geometry (PCA), same samples as the notebook
rng = np.random.default_rng(0)
ref_idx = np.r_[np.where(y["train"] == 1)[0],
                rng.choice(np.where(y["train"] == 0)[0], min(150_000, int((y["train"] == 0).sum())), replace=False)]
X_ref, L_ref = X["train"][ref_idx], lab["train"][ref_idx]
s_m, s_h = scores["MLP"]["test"], scores["HGB"]["test"]
q_miss = np.where((lab["test"] == "Web Attack - Brute Force") & (s_m < thr["MLP"]))[0]   # Case 1
fp_idx = np.where((y["test"] == 0) & (s_m >= thr["MLP"]))[0]                               # Case 2
top = fp_idx[np.argsort(-s_m[fp_idx])][:2000]
pm_, ph_ = s_m >= thr["MLP"], s_h >= thr["HGB"]                                            # Case 3
d1, d2 = np.where(pm_ & ~ph_)[0], np.where(~pm_ & ph_)[0]
print(f"  Case 1 missed {len(q_miss)}, Case 2 false alarms {len(fp_idx)}, Case 3 disagreements {len(d1)} + {len(d2)}")
from sklearn.decomposition import PCA                                    # noqa: E402
pca = PCA(2, random_state=0).fit(X_ref)
P = pca.transform(X_ref)
b = L_ref == "BENIGN"
fig, ax = plt.subplots(1, 2, figsize=(W, 3.1), sharex=True, sharey=True)
for a in ax:
    a.scatter(P[b, 0], P[b, 1], s=.5, alpha=.12, c="#4C72B0", rasterized=True)
    a.scatter(P[~b, 0], P[~b, 1], s=.5, alpha=.12, c="#C44E52", rasterized=True)
    a.set_xlabel("PC 1")
Pm, Pf = pca.transform(X["test"][q_miss]), pca.transform(X["test"][top[:500]])
ax[0].scatter(Pm[:, 0], Pm[:, 1], s=22, marker="x", c="k", label="missed Web Brute Force")
ax[0].scatter(Pf[:, 0], Pf[:, 1], s=12, marker="^", c="orange", edgecolors="k", linewidths=.2, label="benign false alarms")
ax[0].scatter([], [], s=12, c="#4C72B0", label="benign (train)"); ax[0].scatter([], [], s=12, c="#C44E52", label="attack (train)")
ax[0].legend(loc="lower left", fontsize=6.5); ax[0].set_title("MLP errors lie in the other class's region"); ax[0].set_ylabel("PC 2")
P1, P2 = pca.transform(X["test"][d1]), pca.transform(X["test"][d2])
ax[1].scatter(P1[:, 0], P1[:, 1], s=9, c="purple", label="MLP attack, HGB benign")
ax[1].scatter(P2[:, 0], P2[:, 1], s=9, c="green", label="HGB attack, MLP benign")
ax[1].legend(loc="lower left", fontsize=6.5); ax[1].set_title("Test flows where MLP and HGB disagree")
fig.tight_layout()
save(fig, "D3_error_geometry_pca.png")
print("all report figures written to", OUT)
