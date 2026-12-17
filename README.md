# DLC Assignment 1: Leakage-Free Intrusion Detection on CIC-IDS2017

**Course:** Deep Learning in Cybersecurity (DLC), Astana IT University, 2026–2027 · 1st Attestation, 25 pts
**Team:** Rustam Mukanov · Sundet Nurymzhan

Binary flow classification **BENIGN vs ATTACK** on the full CIC-IDS2017 flow dataset.
We compare Logistic Regression, HistGradientBoosting and a PyTorch residual MLP on identical splits that
leave no session or group overlap, then stress-test all three on an unseen capture day.

> **Main deliverable:** [`notebooks/Assignment1_CICIDS2017.ipynb`](notebooks/Assignment1_CICIDS2017.ipynb). It is executed, and all
> outputs, tables and figures are inside. The code lives in [`src/`](src).

## Key results

All models use the same leak-free split and the same train-fitted preprocessing. Each model's threshold is chosen on Validation (max F1) and then locked.
Values are mean ± std over seeds 42 / 1024 / 2026, measured on a 4-vCPU CPU with no GPU.

### Held-out Test (Monday–Thursday, 258,568 flows)
| Model | PR-AUC | Precision | Recall | Macro F1 | Weighted F1 | FPR | Train (s) | Inference (ms / 1k flows) | Params |
|---|---|---|---|---|---|---|---|---|---|
| **Residual MLP** | 0.99848 ± 0.00005 | 0.9870 ± 0.0009 | 0.9861 ± 0.0019 | 0.9925 ± 0.0003 | 0.9973 ± 0.0001 | 0.144% ± 0.010% | 112 ± 8 | 0.86 ± 0.08 | 146,387 |
| **HistGradientBoosting** | **0.99902 ± 0.00000** | **0.9903 ± 0.0006** | **0.9915 ± 0.0004** | **0.9949 ± 0.0003** | **0.9982 ± 0.0001** | **0.108% ± 0.006%** | 23.5 ± 0.4 | 7.56 ± 0.74 | 300 trees |
| Logistic Regression | 0.94734 ± 0 | 0.8975 ± 0 | 0.8766 ± 0 | 0.9373 ± 0 | 0.9775 ± 0 | 1.112% ± 0 | 105 ± 3 | 0.04 ± 0.00 | 74 |

### Regime-shift stress test (thresholds locked from Validation)
| Model | Test PR-AUC | 2× faster link: Recall | 2× slower link: Recall | **Friday PR-AUC** | **Friday Recall** | Friday FPR |
|---|---|---|---|---|---|---|
| Residual MLP | 0.9985 | 0.980 (−0.6 pp) | 0.973 (−1.3 pp) | 0.755 ± 0.186 | 0.355 ± 0.175 | 0.07% |
| HistGradientBoosting | 0.9990 | 0.932 (−6.0 pp) | 0.931 (−6.0 pp) | **0.900 ± 0.021** | 0.599 ± 0.001 | 0.06% |
| Logistic Regression | 0.9473 | 0.871 (−0.6 pp) | 0.883 (+0.7 pp) | 0.870 | **0.630** | 0.93% |

Friday detection rate per unseen family (seed 42, MLP / HGB / LR):
* DDoS LOIC: 53% / 61% / 64%
* PortScan: 18% / 15% / 37%
* Bot: 0% / 0% / 0%

### Findings
* **HGB is the strongest and most stable model.** It has the best Test metrics, trains about 5× faster than the MLP, has the best Friday PR-AUC and low seed variance.
* **The MLP is competitive in-distribution.** It is about 9× faster than HGB at inference and the most robust to time-scale perturbation. It is also the least stable under an
  unseen-attack shift: Friday PR-AUC 0.90 / 0.55 / 0.82 across seeds with identical Test scores, which is under-specification.
* **LR misses all brute-force and web attacks** and has a 10× higher FPR.
* **Every model fails by *missing unseen families*, not by false alarms.**
  * Missed Bot flows have only benign training neighbours.
  * Missed Brute Force flows are payload-less TCP fragments inside the benign cloud.
  * Benign false alarms are idle keep-alive connections that look like slow DoS.

| | |
|---|---|
| ![split](results/figures/A2_split_audit.png) | ![curves](results/figures/C_learning_curves.png) |
| ![thr](results/figures/C_threshold_sweep_val.png) | ![shift](results/figures/D2_shift.png) |
| ![cm](results/figures/D3_confusion_matrices.png) | ![pca](results/figures/D3_error_geometry_pca.png) |


## Repository layout

```
notebooks/Assignment1_CICIDS2017.ipynb   executed notebook (Parts A–D)
src/data.py        loading, timestamp repair, cleaning, sessions, 5-min groups, stratified group split, split audit
src/features.py    train-only preprocessing (impute, signed log1p, RobustScaler) + leakage-audit helpers
src/baselines.py   Logistic Regression / HistGradientBoosting + validation grid search
src/models.py      ResidualMLP (nn.Module), focal loss
src/train_mlp.py   AdamW + cosine LR + early stopping on val PR-AUC + checkpoint restore
src/metrics.py     PR-AUC / P / R / F1 / FPR, validation threshold sweep, timing
src/analysis.py    time-dilation perturbation, kNN feature-geometry probes
results/tables/    every table of the report as CSV
results/figures/   every figure of the report as PNG
results/checkpoints/mlp_seed{42,1024,2026}.pt   restored best MLP checkpoints
tools/build_notebook.py   regenerates the notebook from source
```

## How to reproduce

**Requirements:** Python 3.10+, about 5 GB free disk (data 1.5 GB, Parquet cache 0.7 GB, Python packages), 16 GB RAM (both run modes load the full dataset; peak memory use is about 11.5 GB). No GPU is needed.

**1. Get the code and install the packages**

macOS / Linux:
```bash
git clone https://github.com/kageninnnnn/dlc-assignment1-cicids2017.git
cd dlc-assignment1-cicids2017
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):
```powershell
git clone https://github.com/kageninnnnn/dlc-assignment1-cicids2017.git
cd dlc-assignment1-cicids2017
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**2. Get the data** (1.4 GB unpacked; see [`data/README.md`](data/README.md)). Create the folder `data/raw/` (`mkdir -p data/raw`; git does not
store empty folders) and unzip `GeneratedLabelledFlows.zip` into
`data/raw/`, so that the eight CSV files end up in `data/raw/TrafficLabelling/` (the archive's folder name ends with a space;
the notebook accepts either spelling).

**3. Run**

* **Just look at the results:** open the notebook. It is stored executed, so every output, table and figure is visible
  without running anything (also on GitHub). Tables are in `results/tables/`, figures in `results/figures/`.
* **Quick smoke run (`DLC_FAST=1`, about 5–6 min):** full data pipeline, 5% of Train for model fitting, tiny grids, few epochs.
  It writes to `results_fast/`, so the final `results/` are never overwritten.
* **Full run (about 1.5 h on 4 CPU cores):** reproduces every number in the report.

```bash
cd notebooks
DLC_FAST=1 jupyter nbconvert --to notebook --execute Assignment1_CICIDS2017.ipynb --output fast_run.ipynb --ExecutePreprocessor.timeout=-1   # smoke run
jupyter nbconvert --to notebook --execute --inplace Assignment1_CICIDS2017.ipynb --ExecutePreprocessor.timeout=-1                       # full run
```
On Windows PowerShell set the variable with `$env:DLC_FAST="1"` first. To run interactively, start `jupyter notebook`
in the repository and open the notebook (set `DLC_FAST` before starting Jupyter for the smoke mode).

The first run converts the CSVs into Parquet caches in `data/interim/`; later runs start faster.
All randomness is seeded: the split uses seed 42, models use 42 / 1024 / 2026.

## Method summary

### Part A — data engineering and split audit
* **Data quality:** 2,830,743 raw flows. NaN and ±Inf appear only in `Flow Bytes/s` and `Flow Packets/s` (division by `Flow Duration = 0`).
  There are 8 zero-variance columns and 5 duplicated columns. 82,865 rows have feature vectors that carry *conflicting* labels and are removed.
  513,951 exact *(features + label)* duplicates are removed, keeping the first occurrence in time, so an identical row can never be in two splits.
* **Leakage audit (Train only):**
  * Identifiers are dropped: Flow ID, IPs, ports, Timestamp.
  * TCP initial-window features `Init_Win_bytes_*` are dropped as a host / TCP-stack fingerprint. Attack traffic uses about 37 distinct values against about 8,500 for benign traffic, and within-class burst η² reaches 0.59.
  * No retained flow statistic is burst-specific (within-class burst η² ≤ 0.13), and none is a single-feature shortcut (best univariate ROC-AUC ≈ 0.92).
  * Dropping `Init_Win_bytes_*` raises validation PR-AUC from 0.9925 to 0.9979.
  * Every dropped or retained feature, with its reason, is listed in `results/tables/A3_feature_decisions.csv`.
* **Split:**
  * Monday–Thursday is the in-distribution pool. **Friday is held out entirely** for the shift test: it contains Bot, PortScan and DDoS, which are never seen in training.
  * Session = `Flow ID`. Group = capture + 5-minute block in which the session starts.
  * A greedy stratified *group* split produces 70/15/15, with zero overlap of group keys, session keys and Flow IDs. This is asserted in the notebook.
* **Preprocessing:** ±Inf and impossible negatives become NaN, then median imputation with missing indicators, signed `log1p`, `RobustScaler` and clipping. Everything is fitted on Train only.

### Part B — baselines
* **Logistic Regression:** `C` tuned on validation PR-AUC, `class_weight='balanced'`.
* **HistGradientBoosting:** `learning_rate × max_depth × min_samples_leaf` tuned on validation PR-AUC, `class_weight='balanced'`.
* Both are timed for training (s) and inference (ms per 1,000 flows) on the same CPU.

### Part C — MLP
* **Architecture:** `BatchNorm1d → Linear(d→128) → GELU → 2 × pre-norm residual blocks (LayerNorm, 128→256→128, GELU, Dropout) → LayerNorm → bottleneck 128→32 → GELU → Dropout → 1 logit`.
* **Training:** AdamW with cosine annealing. The loss (weighted BCE with `pos_weight = N_benign/N_attack`, or focal loss), `lr` and `weight_decay` are tuned on validation.
* **Early stopping:** on validation PR-AUC, with the best checkpoint restored.
* **Operating threshold:** for every model it is chosen on Validation (max F1) and then locked for Test and the shift slices.

### Part D — benchmark, shift, error analysis
* **Benchmark:** 3 seeds, mean ± std on Test of PR-AUC, Precision, Recall, Macro/Weighted F1, FPR, train time, inference time and parameter count.
* **Shift:**
  * the unseen Friday capture;
  * a physically consistent time-dilation of Test (2× faster or 2× slower link: durations × k, rates ÷ k).
* **Error analysis:**
  * confusion matrices;
  * case 1: rare attacks missed as BENIGN;
  * case 2: benign bursts that raise false alarms;
  * case 3: MLP vs HGB disagreements.

  Each case is explained with kNN geometry in the model's input space, extrapolation outside the train range, and class imbalance.

## Limitations
* CIC-IDS2017 has known labelling artefacts (Engelen et al., 2021). We remove label conflicts and duplicates but do not relabel flows.
* Some attacks were executed as a single burst: Heartbleed has 11 flows and SQL Injection 21. With session-aware grouping they fall entirely into Train, so they cannot be scored on Test. Infiltration has only about 5 flows in Test.
* Adjacent 5-minute blocks of the same attack burst can fall into different splits. Sessions never cross splits, but neighbouring blocks are correlated, so in-distribution Test is optimistic. The Friday test is the honest estimate for a new day or new attack families.
* Flow-level features carry no payload, so payload-defined attacks (XSS, SQLi) can look like normal HTTP traffic.
* Timings are bulk CPU throughput on a shared 4-vCPU cloud VM, not streaming latency.

## References
* I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani. *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization.* ICISSP 2018. (CIC-IDS2017)
* G. Engelen, V. Rimmer, W. Joosen. *Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study.* IEEE S&P Workshops (WTMC) 2021.
* D. Arp et al. *Dos and Don'ts of Machine Learning in Computer Security.* USENIX Security 2022.
* T.-Y. Lin et al. *Focal Loss for Dense Object Detection.* ICCV 2017.
* K. He et al. *Deep Residual Learning for Image Recognition.* CVPR 2016; J. L. Ba et al. *Layer Normalization.* 2016.
* I. Loshchilov, F. Hutter. *Decoupled Weight Decay Regularization (AdamW).* ICLR 2019; *SGDR: Stochastic Gradient Descent with Warm Restarts.* ICLR 2017.
* Libraries: PyTorch, scikit-learn, pandas, NumPy, matplotlib, seaborn.

## Generative-AI disclosure
Generative AI (Claude, Anthropic) was used as an assistant for writing and debugging code, drafting text and formatting the report. All reported results come from the executed notebook in this repository.

## Team contribution
| Member | Contribution |
|---|---|
| Rustam Mukanov (241289) | Part A (data audit, cleaning, leakage audit, session/time-block split, preprocessing) and Part B (Logistic Regression and HistGradientBoosting baselines, tuning) |
| Sundet Nurymzhan (240847) | Part C (residual MLP design, loss comparison, training, threshold selection) and Part D (multi-seed evaluation, Friday and time-dilation shift, error analysis) |

Both: conclusions, limitations and the report.
