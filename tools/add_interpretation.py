"""Adds interpretation markdown (written after reading the executed outputs) and one extra
precision-table cell to the executed notebook. Code cells / outputs of the run are untouched."""
import os
import sys

import nbformat
from nbclient import NotebookClient

NB = os.path.join(os.path.dirname(__file__), "..", "notebooks", "Assignment1_CICIDS2017.ipynb")
nb = nbformat.read(open(NB), 4)
assert len(nb.cells) == 31, f"expected the freshly executed 31-cell notebook, got {len(nb.cells)}"

md = nbformat.v4.new_markdown_cell

PRECISION_CODE = r'''# Same Test table with more decimals: the std of PR-AUC is ~1e-5 and shows as 0.0000 above.
runs = pd.read_csv(os.path.join(TAB, "D_all_runs.csv"))
prec = (runs[runs.slice == "test"].groupby("model")[["PR-AUC", "Precision", "Recall", "Macro F1", "Weighted F1", "FPR"]]
        .agg(["mean", "std"]).loc[["MLP", "HGB", "LR"]])
display(prec.style.format("{:.5f}"))
print("Per-seed Test PR-AUC:"); display(runs[runs.slice == "test"].pivot(index="seed", columns="model", values="PR-AUC").style.format("{:.5f}"))'''

# execute the precision cell standalone (it only reads the saved CSV of this run)
setup = nb.cells[1].source.split("mem_gb =")[0]
mini = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(setup), nbformat.v4.new_code_cell(PRECISION_CODE)])
NotebookClient(mini, timeout=600, kernel_name="python3",
               resources={"metadata": {"path": os.path.dirname(NB)}}).execute()
prec_cell = mini.cells[1]
prec_cell.execution_count = None

AUDIT_FIX_OLD = "Dropping them does **not** reduce validation PR-AUC (see the ablation above)."
AUDIT_FIX_NEW = ("In the ablation above, dropping them *raises* validation PR-AUC from 0.9925 to 0.9979 and halves FPR "
                 "(0.13% to 0.06%). Recall at the F1-optimal threshold falls from 0.9966 to 0.9843, so the extra recall was coming from "
                 "recognising the attacker host rather than the attack, and we accept losing it.")
assert AUDIT_FIX_OLD in nb.cells[10].source
nb.cells[10].source = nb.cells[10].source.replace(AUDIT_FIX_OLD, AUDIT_FIX_NEW)

after = {
    13: md(r"""
**Baseline tuning, read-out.**
* **LR:** validation PR-AUC rises from 0.924 (C = 1e-3) to 0.947 (C = 1) and then flattens (C = 10 gives 0.946). Weaker regularisation helps
  only up to a point, and a linear boundary saturates around 0.95.
* **HGB:** all 8 configurations lie between 0.9974 and 0.9980. Shallower trees (`max_depth=6`) and smaller leaves (20) are slightly better; deeper trees
  overfit the dense DoS clusters. Selected: `learning_rate=0.1, max_depth=6, min_samples_leaf=20`.
* **Cost:** each HGB fit takes about 24 s on 4 CPU cores. LR with lbfgs needs 20–150 s because it runs more iterations as `C` grows.
"""),
    15: md(r"""
**MLP tuning, read-out.**
All 12 configurations reach 0.9984–0.9989 validation PR-AUC.
* **Learning rate** has the largest effect. 1e-3 is best; 3e-3 converges in 5–8 epochs but to a slightly worse optimum; 3e-4 is still improving after 12–13 epochs.
* **Loss.** Focal loss beats weighted BCE at the two best learning rates: it down-weights the ~1M easy benign flows and focuses the gradient on the hard ones.
* **Weight decay.** At lr = 1e-3 the gap between 1e-2 and 1e-4 is negligible (0.99892 vs 0.99887).

Selected: **AdamW lr = 1e-3, weight_decay = 1e-2, focal loss**.
"""),
    18: md(r"""
**Learning curves and thresholds, read-out.**
* **Convergence.** Train loss falls steadily for every seed. Validation loss and validation PR-AUC plateau after about 7–9 epochs and then fluctuate.
  Early stopping (patience 5) ends training at epochs 12–14 and restores the best checkpoint (★; epochs 7–9), before the model starts to overfit.
* **Thresholds.** The validation-calibrated thresholds are far above 0.5:
  * MLP 0.60–0.71
  * HGB 0.84–0.86
  * LR 0.885

  The models were trained with class re-weighting (`class_weight='balanced'`, focal α = 0.75), so their raw probabilities over-estimate the attack class.
  In the sweep plots, the FPR at the 0.5 cut (dotted line) is clearly higher than at the locked threshold for every model. A blind 0.5 would trade a
  negligible recall gain for many more false alarms.
"""),
    20: prec_cell,
    21: md(r"""
**D.1 read-out: in-distribution Test.**
* **HGB is the best model on every Test metric:**

  | | HGB | MLP | LR |
  |---|---|---|---|
  | PR-AUC | **0.99902** | 0.99848 | 0.94734 |
  | Recall | **0.9915** | 0.9861 | 0.8766 |
  | FPR | **0.108%** | 0.144% | 1.11% |

  The MLP–HGB gap is small, but it is much larger than the seed-to-seed std (≈ 5e-5 for PR-AUC), so it is real.
  During tuning the MLP had the *higher* validation PR-AUC (0.99892 vs 0.99802). Differences in the 4th decimal are within split-to-split noise
  and should not be over-interpreted.
* **LR** fails on attacks that need non-linear feature interactions:
  * SSH-Patator recall 0.2%
  * Web Brute Force and XSS 0%

  Its FPR is 10× higher than the non-linear models'.
* **Rare classes.** MLP and HGB keep recall ≥ 0.92 for every attack class with ≥ 79 Test flows. The weakest is Web Brute Force at 0.926 / 0.930. Infiltration (2 Test flows) is missed by all models (Case 1).
* **Compute** (same 4-core CPU):

  | | Training | Inference (bulk) |
  |---|---|---|
  | HGB | 23 s | 7.6 ms / 1,000 flows |
  | MLP | 112 s (≈ 5× slower) | 0.86 ms / 1,000 flows (≈ 9× faster) |
  | LR | — | 0.04 ms / 1,000 flows |

  MLP scoring is a few dense matrix products, while HGB has to traverse 300 trees. The MLP has 146,387 trainable parameters.
"""),
    23: md(r"""
**D.2 read-out: how gracefully do the models degrade?**
* **Time-dilation (same flows, 2× faster or 2× slower link).**
  * The **MLP is the most robust**: recall drops by only 0.6 / 1.3 percentage points, PR-AUC by ≤ 0.002.
  * **HGB loses 6 points of recall in both directions.** Its decisions are axis-aligned hard thresholds on time and rate features, so rescaling every
    duration pushes many flows across a split point.
  * The MLP sees log-scaled inputs: ×2 becomes a small additive shift that its smooth function absorbs.
  * LR barely moves, but it starts from a much lower level.
* **Friday (unseen day, unseen attack families) is the real stress test.** Every model loses a lot:

  | | Friday PR-AUC | Friday recall |
  |---|---|---|
  | HGB | 0.900 ± 0.021 | 0.599 |
  | LR | 0.870 | 0.630 |
  | MLP | 0.755 ± 0.186 | 0.355 ± 0.175 |

  Precision stays ≥ 0.96, and FPR on Friday's benign traffic stays ≤ 0.07% for MLP and HGB. The new day's *benign* traffic is handled fine.
  The failures are **missed unseen attack families** (false negatives), not false alarms.
* **The MLP degrades least gracefully and least predictably.** Its three seeds score identical Test PR-AUC (0.9985) but Friday PR-AUC of
  0.902 / 0.546 / 0.817. Different random initialisations find equally good in-distribution solutions that extrapolate very differently to new attack
  types (*under-specification*). HGB (±0.02) and the deterministic LR are far more stable.
* **Per family** (seed 42), detection transfers only where a new family resembles a known one:

  | Family | MLP | HGB | LR | Why |
  |---|---|---|---|---|
  | DDoS LOIC | 53% | 61% | 64% | HTTP flood similar to DoS Hulk |
  | PortScan | 18% | 15% | 37% | |
  | Bot | 0% | 0% | 0% | see Case 4 |
"""),
    26: md(r"""
**Case 1: rare / low-support attacks missed as BENIGN.**
* **Web Attack Brute Force: 17 of 230 Test flows missed by the MLP** (HGB 16, LR all 230).
  * The missed flows are tiny TCP control fragments: median duration 53 µs, 1 forward and 1 backward packet, **0 payload bytes**, ACK flag. The detected ones
    look like the actual login attempts: about 5.6 s, 3 forward packets with PSH, the HTTP POST.
  * The missed fragments carry the attack label only because they fall inside the attack time window. This is the CIC-IDS2017 labelling artefact
    described by Engelen et al. (2021).
  * *Feature geometry:* 16 of 17 missed flows have a BENIGN nearest training neighbour, and 72% of their 10 nearest neighbours are benign. For the detected
    flows that share is 0%. They sit *inside* the benign cloud (black ✕ in the PCA plot).
  * *Decision boundary and imbalance:* with about 1,000 training Brute Force flows against about 1.09 M benign ones, any boundary places such ambiguous points on
    the benign side. Without payload, no flow-level model can do better.
* **Infiltration: 2 Test flows, missed by all models** (MLP scores 0.015 and 0.010 against a threshold of 0.71). Only 27 training flows exist, and they mix
  heterogeneous behaviours (file download, internal scan). That is too little support to carve a region of feature space, and class weighting rescales
  the loss but cannot create examples.
"""),
    27: md(r"""
**Case 2: benign flows that raise false alarms.**
* **Volume.** The MLP raises 310 false alarms on 232,710 benign Test flows (FPR 0.13%). Most go to TCP/443 (232), 80 (24) and 465 (22).
* **Signature.** Median duration 63 s, 7 forward packets, **0 backward packets, 0 payload bytes**, about one packet every 10 s, PSH flag.
  This is exactly the signature of *slow-rate DoS* (slowloris / slowhttptest keep connections open with sparse, payload-less packets). Benign idle
  HTTPS / TCP keep-alive connections produce the same flow statistics.
* **Geometry.** Only 29% of their 10 nearest training neighbours are benign. The most common attack neighbours are DoS Slowhttptest (106) and DoS Hulk (71),
  so these benign flows lie on the attack side of the boundary for a geometric reason, not a random one.
* **Bursts?** These false alarms are **not** bursty: at most 13 in any 5-minute Test group. In this dataset the false-positive source is a steady trickle of
  low-and-slow benign connections that mimic slow DoS, not high-volume benign bursts.
"""),
    28: md(r"""
**Case 3: the MLP and the tree ensemble disagree** (490 of 258,568 Test flows, 0.19%).
* **HGB-only alarms (312)** are mostly correct: 190 DoS Hulk and 5 GoldenEye, plus 108 benign false positives. Only 7% of their 10 nearest neighbours are benign,
  and the nearest neighbour is usually DoS Hulk. HGB carves small axis-aligned boxes around dense Hulk sub-clusters and catches flows in narrow pockets.
  The MLP's smooth, regularised function (weight decay 1e-2, dropout 0.2) averages over those pockets.
* **MLP-only alarms (178)** are mostly MLP false positives (151 benign), plus 27 correct detections (23 slowloris, 4 DoS Hulk). They lie in a mixed region (53% benign neighbours): the
  MLP extends the attack region smoothly into neighbouring benign space, while the tree's prediction stays flat beyond its last split.
* **Not extrapolation.** The share of features outside the train min–max range is ≈ 0 for all disagreement rows. The disagreement comes from how each model
  *interpolates* between nearby classes:
  * piecewise-constant boxes for trees;
  * a smooth surface for the MLP.

  Example: a benign SMTPS (port 465) flow with 15 / 21 packets scores 0.98 with the MLP and 0.0006 with HGB.

**Case 4 (shift): unseen attack families on Friday.**
* **Bot (Ares) is missed by every model.** All 1,417 Bot flows have *only* BENIGN among their 10 nearest training neighbours. Low-rate HTTP command-and-control beaconing
  is ordinary web traffic at the flow level, and no training family resembles it.
* **PortScan probes** (84% benign neighbours) look like benign failed connections.
* **DDoS LOIC** is partly caught because its nearest attack neighbours are DoS Hulk.

A supervised detector only recognises what is geometrically close to something it has seen.
"""),
    29: md(r"""
**PCA read-out.** The left panel confirms the kNN analysis in 2-D:
* missed Brute Force fragments (✕) sit in the dense benign strand;
* benign false alarms (▲) sit on the edges of the slow-DoS (red) regions.

In the right panel, MLP-only and HGB-only alarms overlap the same class-boundary zones. The two models agree almost everywhere and differ only where the classes touch.
"""),
}

final = md(r"""
---
## Conclusions
1. **Leakage control changes the story.** Splitting by sessions and groups (zero group, session and Flow-ID overlap) and removing host fingerprints still
   gives ≈ 0.999 Test PR-AUC for the non-linear models. On an **unseen day with unseen attack families** the scores drop to 0.75–0.90 PR-AUC and
   0.35–0.63 recall. That gap, not the fourth decimal on Test, is the real open problem.
2. **HistGradientBoosting is the strongest and most reliable model on tabular flow features.** It has the best Test PR-AUC, Recall and FPR, trains about 5× faster than the MLP,
   has the best Friday PR-AUC, and shows low variance across seeds.
3. **The residual MLP is competitive in-distribution** (PR-AUC 0.9985, FPR 0.14%). It is about 9× faster than HGB at inference and the most robust to time-scale
   perturbations. It is also the **least stable under an unseen-attack shift**: Friday PR-AUC ranges from 0.55 to 0.90 across seeds.
4. **Logistic Regression** is the cheapest model and degrades the least in relative terms. It cannot detect brute-force or web attacks at all, and its
   FPR is 10× higher.
5. **Validation-calibrated thresholds** (0.60–0.89, never 0.5) are what keep the FPR at about 0.1% for the non-linear models.
6. **Residual errors are geometric.**
   * Missed attacks are payload-less fragments or new families that sit inside the benign cloud.
   * False alarms are benign low-and-slow connections that sit inside the slow-DoS cloud.

   Better models alone will not fix this. It needs richer features (payload or sequence context), cleaner labels, or open-set / novelty detection for unseen families.

## Limitations
* **Labels.** CIC-IDS2017 has known labelling artefacts (Engelen et al., 2021). We remove label conflicts (82,865 rows) and duplicates (513,951) but do not relabel flows.
* **Untestable classes.** Heartbleed (11 flows) and SQL Injection (21) occur as single bursts and fall entirely into Train, so they cannot be scored on Test.
  Infiltration has only 2 Test flows, so its per-class metrics are anecdotal.
* **Optimistic in-distribution Test.** Neighbouring 5-minute blocks of the same attack burst may fall into different splits. Sessions never cross, but the blocks are
  correlated. Friday is the honest estimate.
* **Single tuning seed.** MLP hyper-parameters were selected with seed 42 and 15 epochs. Final models use 30 epochs with early stopping, and LR / HGB grids are small.
* **Timing.** Timings are bulk CPU throughput on a shared 4-vCPU cloud VM with 15.7 GB RAM and no GPU. They are comparable *between* models, but they are not streaming latency.

## References
* Sharafaldin, Lashkari, Ghorbani. *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization.* ICISSP 2018.
* Engelen, Rimmer, Joosen. *Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study.* IEEE S&P Workshops 2021.
* Arp et al. *Dos and Don'ts of Machine Learning in Computer Security.* USENIX Security 2022.
* Lin et al. *Focal Loss for Dense Object Detection.* ICCV 2017.
* He et al. *Deep Residual Learning.* CVPR 2016.
* Ba, Kiros, Hinton. *Layer Normalization.* 2016.
* Loshchilov & Hutter. *Decoupled Weight Decay Regularization.* ICLR 2019; *SGDR.* ICLR 2017.
* Libraries: PyTorch, scikit-learn, pandas, NumPy, matplotlib, seaborn.

## Generative-AI disclosure
Generative AI (Claude, Anthropic) was used as an assistant for writing and debugging code, drafting text and formatting the report. All reported results come from the executed notebook in this repository.
""")

for idx in sorted(after, reverse=True):
    nb.cells.insert(idx + 1, after[idx])
nb.cells.append(final)
nbformat.write(nb, NB)
print("cells now:", len(nb.cells))
