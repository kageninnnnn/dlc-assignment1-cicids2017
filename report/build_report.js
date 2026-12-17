// Builds report/Assignment1_Report.docx in the AITU "Deep Learning Reporting" template layout.
// Usage: node report/build_report.js   (run from the repo root)
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell,
  AlignmentType, WidthType, BorderStyle, ShadingType, LevelFormat, PageBreak,
  Footer, PageNumber, HeadingLevel, ExternalHyperlink, TabStopType,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
// A4-sized versions of the notebook figures, drawn by tools/report_figures.py
const FIG = (f) => path.join(ROOT, "report", "figures", f);
const FONT = "Times New Roman";
const CONTENT_W = 9026; // A4 width 11906 - 2 x 1440 margins

// Placeholders the students fill in before submission
const STUDENTS = [
  ["Rustam Mukanov", "241289"],
  ["Sundet Nurymzhan", "240847"],
];
const DATE = "17 of December 2026";
const REPO = "https://github.com/kageninnnnn/dlc-assignment1-cicids2017";

// ---------- helpers ----------
const t = (text, o = {}) => new TextRun({ text, font: FONT, ...o });
const P = (children, o = {}) =>
  new Paragraph({
    children: typeof children === "string" ? [t(children)] : children,
    alignment: AlignmentType.JUSTIFIED,
    spacing: { after: 120, line: 300 },
    ...o,
  });
// rich text: **bold** segments
const R = (s) =>
  s.split(/(\*\*[^*]+\*\*)/).filter(Boolean).map((seg) =>
    seg.startsWith("**") ? t(seg.slice(2, -2), { bold: true }) : t(seg));
const PR = (s, o = {}) => P(R(s), o);
const H1 = (s) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [t(s)] });
const H2 = (s) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [t(s)] });
const H3 = (s) => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [t(s)] });
const B = (s, level = 0) =>
  new Paragraph({ numbering: { reference: "bullets", level }, children: R(s),
    alignment: AlignmentType.JUSTIFIED, spacing: { after: 60, line: 288 } });
const N = (s) =>
  new Paragraph({ numbering: { reference: "numbers", level: 0 }, children: R(s),
    alignment: AlignmentType.JUSTIFIED, spacing: { after: 60, line: 288 } });
const center = (children, o = {}) =>
  new Paragraph({ alignment: AlignmentType.CENTER, children, ...o });

let figNo = 0, tabNo = 0;
function figure(file, caption, widthPx = 602) {  // 602 px = 6.27 in = full A4 text width
  const buf = fs.readFileSync(FIG(file));
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20); // PNG IHDR
  figNo += 1;
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 },
      children: [new ImageRun({ type: "png", data: buf,
        transformation: { width: widthPx, height: Math.round((widthPx * h) / w) },
        altText: { title: caption, description: caption, name: file } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: [t(`Figure ${figNo}. `, { bold: true, size: 20 }), t(caption, { italics: true, size: 20 })] }),
  ];
}

// numbered display equation: formula centred, "(n)" right-aligned on the same line
let eqNo = 0;
function eq(parts) {
  eqNo += 1;
  const runs = parts.map((x) => (typeof x === "string" ? t(x, { italics: true }) : x));
  return new Paragraph({
    tabStops: [{ type: TabStopType.CENTER, position: Math.round(CONTENT_W / 2) }, { type: TabStopType.RIGHT, position: CONTENT_W }],
    spacing: { before: 80, after: 120 }, keepLines: true,
    children: [t("\t"), ...runs, t(`\t(${eqNo})`)],
  });
}
const sub = (x) => t(x, { italics: true, subScript: true });
const sup = (x) => t(x, { italics: true, superScript: true });

const border = { style: BorderStyle.SINGLE, size: 4, color: "808080" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(caption, header, rows, widths, o = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const scale = CONTENT_W / total;
  const ws = widths.map((w) => Math.floor(w * scale));
  ws[ws.length - 1] += CONTENT_W - ws.reduce((a, b) => a + b, 0);
  const size = o.size || 19;
  const cell = (text, i, isHead, bold) =>
    new TableCell({
      borders, width: { size: ws[i], type: WidthType.DXA },
      shading: isHead ? { fill: "D9E2F3", type: ShadingType.CLEAR, color: "auto" } : undefined,
      margins: { top: 50, bottom: 50, left: 90, right: 90 },
      children: [new Paragraph({
        alignment: i === 0 || (o.leftCols || []).includes(i) ? AlignmentType.LEFT : AlignmentType.CENTER,
        children: [t(String(text), { bold: isHead || bold, size })] })],
    });
  tabNo += 1;
  return [
    new Paragraph({ keepNext: true, spacing: { before: 160, after: 80 },
      children: [t(`Table ${tabNo}. `, { bold: true, size: 20 }), t(caption, { italics: true, size: 20 })] }),
    new Table({
      width: { size: CONTENT_W, type: WidthType.DXA }, columnWidths: ws,
      rows: [
        new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, i, true)) }),
        ...rows.map((r) => new TableRow({ cantSplit: true,
          children: r.map((c, i) => cell(c, i, false, o.boldFirst && i === 0)) })),
      ],
    }),
    new Paragraph({ spacing: { after: 120 }, children: [] }),
  ];
}

// every dropped / retained column, grouped by decision (read from the notebook's output CSV)
function featureTable() {
  const rows = fs.readFileSync(path.join(ROOT, "results", "tables", "A3_feature_decisions.csv"), "utf8")
    .trim().split("\n").slice(1).map((l) => l.match(/^([^,]*),([^,]*),(.*)$/).slice(1));
  const pick = (f) => rows.filter(f).map((r) => r[0]);
  const dupOf = rows.filter((r) => r[2].startsWith("identical")).map((r) => `${r[0]} (= ${r[2].split("'")[1]})`);
  const groups = [
    ["DROPPED: identifier / ordering field", pick((r) => r[2].startsWith("identifier"))],
    ["DROPPED: constant on train", pick((r) => r[2].startsWith("constant"))],
    ["DROPPED: near-constant on train (99.998% one value)", pick((r) => r[2].startsWith("near-constant"))],
    ["DROPPED: identical to another column on train", dupOf],
    ["DROPPED: TCP-stack / host fingerprint (shortcut)", pick((r) => r[2].startsWith("TCP-stack"))],
    ["RETAINED: one-hot (TCP / UDP / other)", pick((r) => r[2].startsWith("one-hot"))],
    ["RETAINED: signed log1p + RobustScaler + missing indicator", pick((r) => r[1] === "RETAINED" && r[2].includes("missing indicator"))],
    ["RETAINED: signed log1p + RobustScaler", pick((r) => r[1] === "RETAINED" && r[2].startsWith("flow statistic") && !r[2].includes("missing indicator"))],
  ];
  const n = groups.reduce((a, g) => a + g[1].length, 0);
  if (n !== rows.length) throw new Error(`feature table covers ${n} of ${rows.length} columns`);
  return table("Decision for every one of the 84 non-label columns (fitted on train only).",
    ["Decision", "n", "Columns"], groups.map(([d, c]) => [d, String(c.length), c.join(", ")]), [30, 5, 65], { size: 17, leftCols: [2] });
}

// ---------- title page (mirrors the template) ----------
const logo = fs.readFileSync(path.join(__dirname, "aitu_logo.png"));
const titlePage = [
  center([new ImageRun({ type: "png", data: logo, transformation: { width: 200, height: 200 },
    altText: { title: "AITU logo", description: "Astana IT University logo", name: "logo" } })],
    { spacing: { before: 600, after: 360 } }),
  center([t("DLC - Deep Learning in Cybersecurity Report", { bold: true, size: 32 })], { spacing: { after: 200 } }),
  center([t("School of Cybersecurity", { bold: true, size: 28 })], { spacing: { after: 200 } }),
  center([t("Fall, 2026", { size: 28 })], { spacing: { after: 200 } }),
  center([t("Assignment #1", { size: 28 })], { spacing: { after: 1500 } }),
  ...STUDENTS.map(([n, bc]) => center([t(`${n}, ${bc}`, { bold: true, size: 28 })], { spacing: { after: 160 } })),
  center([t("Team of 2", { size: 24, italics: true })], { spacing: { before: 120, after: 2600 } }),
  center([t(`Date (${DATE})`, { bold: true, size: 28 })]),
  new Paragraph({ children: [new PageBreak()] }),
];

// ---------- body ----------
const body = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 300 },
    children: [t("Assignment Report 1: Data preparation and MLP-based intrusion detection", { bold: true, size: 30 })] }),

  H1("Introduction"),
  P("Network intrusion detection systems (IDS) decide, flow by flow, whether traffic is normal or part of an attack. " +
    "Learning-based IDS are attractive because they can generalise beyond hand-written signatures, but published results on " +
    "benchmark datasets are often far too optimistic: identifiers, timestamps and host fingerprints leak the label, near-duplicate " +
    "flows from the same attack session end up on both sides of the split, and the decision threshold is tuned on the test set. " +
    "A model evaluated this way can score 99.9% and still fail the first time it sees a new day of traffic."),
  P("This report documents Assignment 1 of the DLC course. We take the CIC-IDS2017 dataset (Canadian Institute for Cybersecurity, " +
    "2,830,743 labelled flows captured over five working days), build a leakage-controlled data pipeline, and train a deep " +
    "multilayer perceptron (MLP) for binary detection (BENIGN vs ATTACK). The MLP is compared against two classical baselines " +
    "(Logistic Regression and Histogram Gradient Boosting) on an in-distribution test split and on a held-out day (Friday) that " +
    "simulates deployment shift. All numbers in this report are reproduced by the executed notebook in the project repository."),

  H1("Objectives"),
  N("**Prepare the data honestly:** audit the raw flows, remove identifiers and shortcut features, and build a session/time-aware " +
    "train/validation/test split with zero overlap of sessions or time blocks (Part A)."),
  N("**Build fair baselines:** tune Logistic Regression and Histogram Gradient Boosting on the validation split only (Part B)."),
  N("**Design and train a deep MLP:** a residual MLP with normalisation, dropout, a class-imbalance-aware loss, early stopping and " +
    "a validation-locked decision threshold (Part C)."),
  N("**Evaluate like a security engineer:** report mean ± std over three seeds, per-attack-family detection, behaviour under " +
    "distribution shift and an error analysis of concrete failure cases (Part D)."),

  H1("Libraries and frameworks:"),
  B("**Python 3.13.18** - main language; code is split into reusable modules in src/ and one executed Jupyter notebook."),
  B("**PyTorch 2.15.0** - residual MLP, focal loss, AdamW optimiser, cosine learning-rate schedule, early stopping."),
  B("**scikit-learn 1.10.0** - LogisticRegression, HistGradientBoostingClassifier, RobustScaler, SimpleImputer, PR-AUC and F1 metrics."),
  B("**pandas 3.1.2 / NumPy 2.5.5 / PyArrow** - loading eight CSV files, cleaning, grouping and caching the split as Parquet."),
  B("**matplotlib and seaborn** - all figures in this report."),
  B("**Jupyter, Git and GitHub** - executed notebook and version control."),
  PR("**Hardware:** 4 vCPU (x86_64), 15.7 GB RAM, no GPU. Full dataset was used (no subsampling). " +
    `Code, notebook, tables, figures and checkpoints: ${REPO}`, { alignment: AlignmentType.LEFT }),

  H1("Main part"),

  // ----- Part A -----
  H2("Part A. Data understanding, cleaning and leakage-safe split"),
  H3("A1. Dataset and quality audit"),
  P("We used the GeneratedLabelledFlows version of CIC-IDS2017 (eight CSV files, Monday-Friday, 85 columns: 6 identifier/ordering " +
    "columns, 78 CICFlowMeter features and the label). The archive was downloaded from a Hugging Face mirror and its SHA-256 " +
    "checksum is recorded in data/README.md. Timestamps are stored in a 12-hour format without AM/PM; hours below 08 were shifted " +
    "by +12 h so that flows sort correctly inside each working day."),
  ...table("Data quality audit of the raw CSV files.",
    ["Issue", "Count", "Action"],
    [
      ["Raw flows / columns", "2,830,743 / 85", "Full dataset used"],
      ["Empty rows (Thursday-morning file)", "288,602", "Dropped at load time"],
      ["NaN values (Flow Bytes/s)", "1,358", "Imputed with train median + missing flag"],
      ["+Inf values (Flow Bytes/s 1,509; Flow Packets/s 2,867)", "4,376", "-> NaN, imputed + missing flag"],
      ["-Inf values", "0", "-"],
      ["Negative values in non-negative features (11 columns, e.g. Flow IAT Min 2,891)", "3,580", "-> NaN, imputed + missing flag"],
      ["Init_Win_bytes_forward / backward = -1 (sentinel)", "1,001,189 / 1,441,552", "Columns dropped (shortcut, A3)"],
      ["Constant columns (one value)", "8", "Dropped"],
      ["Near-constant columns (one value in 99.998% of train rows)", "2", "Dropped"],
      ["Identical column pairs", "12", "4 redundant copies dropped (+1 more identical on train); other 8 pairs involve constant or near-constant columns"],
      ["Exact duplicate records incl. identifiers", "203", "Removed by the step below"],
      ["Feature vectors with conflicting labels", "270 vectors (82,865 rows)", "All rows dropped"],
      ["Feature+label duplicates (after conflict removal)", "513,951 rows", "Kept earliest copy"],
      ["Rows after cleaning", "2,233,927", "Mon-Thu pool 1,756,167; Friday 477,760"],
    ], [34, 22, 44]),
  P("Duplicates matter because they make the test set easier than reality: an identical copy of a training flow is effectively " +
    "memorised. Conflicting labels (the same feature vector labelled both BENIGN and ATTACK, mostly PortScan) cannot be learned and " +
    "were removed. The class distribution is strongly imbalanced: BENIGN is about 88% of the Mon-Thu pool, DoS Hulk about 10%, and " +
    "several families have fewer than 100 flows (Figure 1)."),
  ...figure("A1_class_counts.png", "Class counts of the raw dataset before cleaning (log scale, all five days). Friday families (DDoS, PortScan, Bot) are later held out as the shift slice."),

  H3("A2. Session- and time-aware split"),
  P("Random row-level splitting is invalid for flow data: consecutive flows of the same attack session are nearly identical, so a " +
    "random split puts siblings of every test flow into training. We therefore defined a session as one Flow ID (the 5-tuple plus " +
    "protocol) and a group as capture day + 5-minute block of the session start. Whole groups were assigned to train/validation/test " +
    "with a greedy stratified group split targeting 70/15/15 while keeping every attack family present where possible. Friday " +
    "(DDoS, PortScan, Bot) was held out completely as an unseen-day shift slice."),
  ...table("Split sizes and overlap audit.",
    ["Split", "Flows", "Share", "Attack share", "Overlap with other splits"],
    [
      ["Train", "1,236,553", "70.41%", "12.19%", "0 groups, 0 sessions, 0 Flow IDs"],
      ["Validation", "261,046", "14.86%", "10.87%", "0 groups, 0 sessions, 0 Flow IDs"],
      ["Test", "258,568", "14.72%", "10.00%", "0 groups, 0 sessions, 0 Flow IDs"],
      ["Friday (shift)", "477,760", "-", "27.48%", "different day, never used for fitting"],
    ], [18, 16, 12, 16, 38]),
  P("Zero overlap is enforced by assertions in the code. Two families (SQL Injection with 21 flows and Heartbleed with 11 flows) live " +
    "in so few time blocks that they could only be placed in training; Infiltration has only 2 test flows. These limitations are " +
    "reported rather than hidden (Figures 2 and 3)."),
  ...table("Class counts per split (Monday-Thursday pool) and the share of each class in train/validation/test.",
    ["Class", "Train", "Validation", "Test", "Train / Val / Test, %"],
    [
      ["BENIGN", "1,085,844", "232,659", "232,710", "70.0 / 15.0 / 15.0"],
      ["DoS Hulk", "127,922", "23,294", "21,499", "74.1 / 13.5 / 12.4"],
      ["DoS GoldenEye", "8,143", "1,392", "751", "79.2 / 13.5 / 7.3"],
      ["FTP-Patator", "4,079", "928", "926", "68.8 / 15.6 / 15.6"],
      ["DoS slowloris", "3,757", "801", "825", "69.8 / 14.9 / 15.3"],
      ["DoS Slowhttptest", "2,908", "1,256", "1,064", "55.6 / 24.0 / 20.4"],
      ["SSH-Patator", "2,261", "476", "482", "70.2 / 14.8 / 15.0"],
      ["Web Attack - Brute Force", "1,090", "150", "230", "74.1 / 10.2 / 15.6"],
      ["Web Attack - XSS", "490", "83", "79", "75.2 / 12.7 / 12.1"],
      ["Infiltration", "27", "7", "2", "75.0 / 19.4 / 5.6"],
      ["Web Attack - Sql Injection", "21", "0", "0", "100 / 0 / 0"],
      ["Heartbleed", "11", "0", "0", "100 / 0 / 0"],
    ], [34, 15, 15, 13, 23], { size: 18 }),
  P("Shift between the splits is small for frequent classes and large for rare ones. The total-variation distance of the class " +
    "mix is 0.016 (train vs validation), 0.024 (train vs test) and 0.009 (validation vs test); for the attack families alone it is " +
    "0.036, 0.043 and 0.023. Because whole 5-minute blocks move together, rare families are lumpy: DoS Slowhttptest is " +
    "over-represented in validation/test (24% / 20% of its flows), DoS GoldenEye under-represented in test (7.3%), and " +
    "Infiltration has 7 validation and 2 test flows (Table 3)."),
  ...figure("A2a_split_by_class.png", "Share of every class's flows that landed in train, validation and test."),
  ...figure("A2b_groups_timeline.png", "Assignment of every 5-minute group (Monday-Thursday) to a split; red markers show groups that contain attacks."),

  H3("A3. Feature engineering and leakage control"),
  PR("**Dropped (23 of 84 non-label columns):** 6 identifiers, 8 constant and 2 near-constant columns, 5 columns identical to " +
    "another column on train, and the two TCP initial-window features Init_Win_bytes_forward/backward. " +
    "**Retained: 61 flow-behaviour features** (packet sizes, inter-arrival times, flag counts, rates, active/idle times). " +
    "Table 4 lists every column and its decision (also saved as results/tables/A3_feature_decisions.csv)."),
  ...featureTable(),
  P("The two Init_Win features were removed as a shortcut. They describe the operating system of the attacking host rather than " +
    "the attack: attack flows use only about 37 distinct window values (the top five cover 97.6% of attack flows) compared with " +
    "about 8,545 for benign traffic, and their within-class burst eta-squared reached 0.59, meaning their value is mostly explained " +
    "by which 5-minute burst a flow belongs to. A validation ablation with HGB supports the decision: dropping them raises PR-AUC " +
    "from 0.9925 to 0.9979 and halves the false-positive rate (0.13% to 0.06%), while recall at the F1-optimal threshold falls " +
    "from 0.9966 to 0.9843. That extra recall came from recognising the attacker host rather than the attack, so we accept losing it."),
  P("Two further audits were run on the training split only: a univariate AUC audit (no single kept feature separates the classes " +
    "alone; the best is Fwd IAT Max with AUC 0.916) and the burst eta-squared audit (maximum mean eta-squared among kept features is " +
    "0.132, so no kept feature mostly encodes the session). Eta-squared is computed inside each attack class c on the percentile " +
    "ranks r of a feature, with the 5-minute groups g as the grouping variable (Eq. 1); 0 means the value does not depend on the " +
    "burst, 1 means it is fully determined by it:"),
  eq(["η", sup("2"), "(c)  =  Σ", sub("g"), " n", sub("g"), " (r̄", sub("g"), " − r̄)", sup("2"), "  /  Σ", sub("i"), " (r", sub("i"), " − r̄)", sup("2")]),
  PR("**Preprocessing (fit on train only, then frozen):** inf and negative values -> NaN; median imputation with missing-value " +
    "indicator columns; signed log1p to compress heavy tails; RobustScaler (median/IQR); clipping to [-10, 10]. Final model input: " +
    "**73 dimensions** (60 numeric features + 10 missing indicators + 3-way one-hot Protocol). Validation, test and Friday are only transformed, never fitted. " +
    "For every numeric feature x the transformation is (Eq. 2-3), where the median and the interquartile range IQR are computed on train only:"),
  eq(["x′  =  sign(x) · ln(1 + |x|)"]),
  eq(["z  =  clip( (x′ − median", sub("train"), ") / IQR", sub("train"), ",  −10,  10 )"]),

  // ----- Part B -----
  H2("Part B. Baselines"),
  P("Both baselines use the same 73-dimensional input and the same rules: hyper-parameters are chosen by validation PR-AUC, the " +
    "decision threshold is the value that maximises F1 on validation and is then locked, and the test set is touched once."),
  ...table("Baseline tuning on the validation split.",
    ["Model", "Search space", "Best setting", "Val PR-AUC"],
    [
      ["Logistic Regression", "C in {0.001, 0.01, 0.1, 1, 10}; lbfgs; class_weight=balanced", "C = 1", "0.9471"],
      ["HistGradientBoosting", "lr {0.05, 0.1} x max_depth {6, 12} x min_samples_leaf {20, 200}; 300 iterations; l2 = 1; balanced", "lr = 0.1, depth = 6, leaf = 20", "0.9980"],
    ], [22, 46, 18, 14]),
  P("Logistic Regression is a linear reference point: it shows how much of the problem is linearly separable after scaling. " +
    "Gradient boosting is the strongest classical model for tabular data and is the real competitor of the MLP."),

  // ----- Part C -----
  H2("Part C. Deep MLP"),
  H3("C1. Architecture"),
  P("ResidualMLP (146,387 trainable parameters): BatchNorm1d input stem -> Linear(73, 128) -> GELU -> two pre-norm residual blocks " +
    "[LayerNorm -> Linear(128, 256) -> GELU -> Dropout(0.2) -> Linear(256, 128), added to the input of the block] -> LayerNorm -> " +
    "Linear(128, 32) bottleneck -> GELU -> Linear(32, 1) logit. Each residual block computes (Eq. 4), where LN is LayerNorm, " +
    "W1 and W2 are the two linear layers, and the output probability is the sigmoid of the final logit:"),
  eq(["h", sub("l+1"), "  =  h", sub("l"), "  +  Dropout( W", sub("2"), " · GELU( W", sub("1"), " · LN(h", sub("l"), ") ) ),      p  =  σ(logit)"]),
  B("**Residual connections** keep gradients stable and let each block learn a correction rather than a full mapping."),
  B("**BatchNorm stem + LayerNorm in the blocks** handle features with very different scales even after robust scaling."),
  B("**Dropout 0.2 and AdamW weight decay** regularise a model that sees 1.24 million training flows."),
  B("**32-unit bottleneck** compresses the representation before the output logit and limits the capacity of the head."),
  H3("C2. Training procedure"),
  B("Optimiser AdamW, batch size 4,096, cosine annealing of the learning rate, up to 30 epochs."),
  B("Loss: focal loss (Eq. 6, gamma = 2, alpha = 0.75) compared against weighted binary cross-entropy (Eq. 5, w = pos_weight = 7.14 = benign/attack ratio in train)."),
  B("Early stopping on validation PR-AUC with patience 5; the best checkpoint is restored."),
  B("Grid: learning rate {3e-4, 1e-3, 3e-3} x weight decay {1e-4, 1e-2} x loss {focal, weighted BCE} = 12 runs (seed 42, up to 15 epochs)."),
  P("With y = 1 for an attack, p the predicted attack probability and p_t the probability given to the true class, the two losses are:"),
  eq(["L", sub("wBCE"), "  =  − [ w · y · ln p  +  (1 − y) · ln(1 − p) ],      w  =  N", sub("benign"), " / N", sub("attack")]),
  eq(["L", sub("focal"), "  =  − α", sub("t"), " · (1 − p", sub("t"), ")", sup("γ"), " · ln p", sub("t"), ",      p", sub("t"), " = p if y = 1, else 1 − p"]),
  P("The factor (1 − p_t)^γ is close to zero for easy, confidently correct flows (the bulk of benign traffic), so training concentrates on hard and rare examples."),
  ...table("MLP tuning (top 6 of 12 configurations, sorted by validation PR-AUC).",
    ["Learning rate", "Weight decay", "Loss", "Best epoch", "Val PR-AUC", "Train time, s"],
    [
      ["1e-3", "1e-2", "focal", "8", "0.99892", "99"],
      ["1e-3", "1e-4", "focal", "10", "0.99887", "116"],
      ["1e-3", "1e-4", "weighted BCE", "13", "0.99881", "122"],
      ["1e-3", "1e-2", "weighted BCE", "9", "0.99870", "109"],
      ["3e-4", "1e-4", "focal", "13", "0.99867", "125"],
      ["3e-4", "1e-2", "focal", "13", "0.99867", "122"],
    ], [16, 16, 18, 14, 18, 18]),
  P("All twelve configurations lie within 0.0005 PR-AUC of each other, so the architecture is not fragile. Focal loss was slightly " +
    "better than weighted BCE at every learning rate except 3e-3, and lr = 1e-3 converged fastest. In the three final runs of the " +
    "selected configuration the best validation PR-AUC was reached at epochs 7-9 and early stopping ended training 5 epochs later; " +
    "validation loss flattens after about epoch 6 while training loss keeps falling slowly, so early stopping ends training before " +
    "overfitting becomes visible (Figure 4)."),
  ...figure("C_learning_curves.png", "MLP learning curves of the selected configuration for the three seeds: focal loss on train and validation (left) and validation PR-AUC (right)."),
  P("The decision threshold was selected on validation by maximising F1 and then locked (0.60-0.71 across seeds for the MLP, " +
    "0.84-0.86 for HGB, 0.885 for LR). The rule is identical for every model (Eq. 7, with precision and recall from Eq. 8). Figure 5 shows " +
    "that precision and recall stay high over a wide threshold range, so the choice is not knife-edge."),
  eq(["t*  =  argmax", sub("t"), "  F1", sub("val"), "(t),      F1  =  2 · Precision · Recall / (Precision + Recall)"]),
  ...figure("C_threshold_sweep_val.png", "Validation threshold sweep (seed 42): precision, recall, F1 and FPR x 100 against the threshold; solid line = locked threshold, dotted line = 0.5."),

  // ----- Part D -----
  H2("Part D. Evaluation, robustness and error analysis"),
  H3("D1. In-distribution test results"),
  P("Every model was trained with three seeds (42, 1024, 2026). Table 7 reports mean ± std on the test split at the locked " +
    "thresholds. PR-AUC is the primary metric because it ignores the large number of easy true negatives; FPR is reported because " +
    "false alarms are what an analyst actually pays for. With TP, FP, FN and TN taken from the confusion matrix (attack = positive):"),
  eq(["Precision = TP / (TP + FP),     Recall = TP / (TP + FN),     FPR = FP / (FP + TN)"]),
  eq(["PR-AUC  =  Σ", sub("n"), " (R", sub("n"), " − R", sub("n−1"), ") · P", sub("n")]),
  P("PR-AUC (Eq. 9, average precision) sums precision P over the recall steps R of all thresholds, so it does not depend on the " +
    "locked threshold. Macro F1 averages the F1 of the two classes equally; weighted F1 weights them by their number of flows."),
  ...table("Test results, mean ± std over 3 seeds (attack = positive class).",
    ["Model", "PR-AUC", "Precision", "Recall", "Macro F1", "Weighted F1", "FPR", "Train, s", "Infer., ms/1k", "Params"],
    [
      ["MLP", "0.9985 ± 0.0000", "0.9870 ± 0.0009", "0.9861 ± 0.0019", "0.9925", "0.9973", "0.14%", "112 ± 8", "0.86", "146,387"],
      ["HGB", "0.9990 ± 0.0000", "0.9903 ± 0.0006", "0.9915 ± 0.0004", "0.9949", "0.9982", "0.11%", "23.5", "7.56", "300 trees"],
      ["LR", "0.9473 ± 0.0000", "0.8975", "0.8766", "0.9373", "0.9775", "1.11%", "105", "0.04", "74"],
    ], [8, 12.5, 12.5, 12.5, 9, 11, 7, 9, 9, 10], { size: 16, boldFirst: true }),
  ...table("Per-family detection rate on the test split, seed 42 (BENIGN row = false-positive rate).",
    ["Family", "Test flows", "MLP", "HGB", "LR"],
    [
      ["BENIGN (FPR)", "232,710", "0.13%", "0.11%", "1.11%"],
      ["DoS Hulk", "21,499", "98.4%", "99.3%", "93.8%"],
      ["DoS Slowhttptest", "1,064", "98.9%", "99.2%", "77.5%"],
      ["FTP-Patator", "926", "99.8%", "100.0%", "65.4%"],
      ["DoS slowloris", "825", "98.8%", "96.1%", "68.7%"],
      ["DoS GoldenEye", "751", "99.1%", "99.7%", "67.6%"],
      ["SSH-Patator", "482", "96.9%", "97.1%", "0.2%"],
      ["Web Attack - Brute Force", "230", "92.6%", "93.0%", "0.0%"],
      ["Web Attack - XSS", "79", "97.5%", "97.5%", "0.0%"],
      ["Infiltration", "2", "0.0%", "0.0%", "0.0%"],
    ], [34, 18, 16, 16, 16]),
  P("The MLP and HGB are statistically close (difference about 0.0005 PR-AUC, larger than the seed std, so HGB is genuinely " +
    "slightly better in-distribution). Both detect every frequent family above 92%; Logistic Regression completely misses " +
    "SSH-Patator and web attacks, which confirms that these families need non-linear decision boundaries. The MLP is about 9 times " +
    "faster at inference than HGB on CPU (0.86 vs 7.56 ms per 1,000 flows), which matters for an inline IDS."),
  ...figure("D3_confusion_matrices.png", "Confusion matrices of the seed-42 models at their locked validation thresholds: Test (top) and Friday (bottom)."),

  H3("D2. Robustness under distribution shift"),
  P("Two shifts were tested without any retraining or threshold change: (1) the unseen Friday capture, which contains different " +
    "attack families (DDoS, PortScan, Bot), and (2) a synthetic time-dilation perturbation where all duration and rate features of " +
    "the test split are rescaled as if the link were 2x faster or 2x slower."),
  ...table("Shift results, mean ± std over 3 seeds.",
    ["Model | slice", "PR-AUC", "Recall", "Precision", "FPR"],
    [
      ["MLP | test (in-distribution)", "0.9985 ± 0.0000", "0.986 ± 0.002", "0.987", "0.14%"],
      ["MLP | test, 2x faster link", "0.9981 ± 0.0003", "0.980 ± 0.004", "0.987", "0.15%"],
      ["MLP | test, 2x slower link", "0.9965 ± 0.0006", "0.973 ± 0.006", "0.985", "0.17%"],
      ["MLP | Friday (unseen day)", "0.755 ± 0.186", "0.355 ± 0.175", "0.994", "0.07%"],
      ["HGB | test, 2x faster / slower", "0.9965 / 0.9882", "0.932 / 0.931", "0.991 / 0.990", "0.09% / 0.10%"],
      ["HGB | Friday (unseen day)", "0.900 ± 0.021", "0.599 ± 0.001", "0.998", "0.06%"],
      ["LR | Friday (unseen day)", "0.870", "0.630", "0.963", "0.93%"],
    ], [34, 18, 18, 15, 15]),
  P("Time dilation: the MLP loses only 0.6-1.3 recall points, while HGB loses 6.0 points in both directions. Tree splits are hard " +
    "thresholds on raw durations, so moving a flow across a split value flips the decision; the MLP sees log-scaled, normalised " +
    "inputs and degrades smoothly."),
  P("Unseen day: all models lose most of their recall, but precision stays above 0.96 and FPR stays below 0.1%, so the failure is " +
    "silent (missed attacks) rather than noisy (false alarms). Per family (seed 42), DDoS is detected at 53% (MLP), 61% (HGB) and 64% (LR); " +
    "PortScan at 18%, 15% and 37%; Bot at 0% for every model. The MLP also has a large seed variance on Friday (PR-AUC 0.902, 0.546 " +
    "and 0.817 for the three seeds): models that are identical in-distribution extrapolate very differently. This is the key " +
    "security finding: an in-distribution score of 0.998 says almost nothing about unseen attack families."),
  ...figure("D2_shift.png", "PR-AUC (top) and recall (bottom) on the in-distribution test split, the time-dilated test split and the unseen Friday; mean ± std over 3 seeds."),

  H3("D3. Error analysis"),
  P("Errors were studied geometrically: for each error we looked up its 10 nearest training flows in the scaled 73-dimensional " +
    "input space (brute-force kNN) and checked whether its feature values fall outside the training range."),
  PR("**Case 1 - missed Web Brute Force.** The MLP missed 17 of 230 brute-force flows. They are short, payload-less TCP fragments " +
    "(handshake or teardown only) and 16 of the 17 have a BENIGN nearest neighbour: at flow level they are indistinguishable from " +
    "normal web traffic, so the error is a property of the representation, not of the model."),
  PR("**Case 2 - benign false positives.** About 310 benign test flows were flagged (0.13% of 232,710). They are mostly ports 443/80/465, long " +
    "low-and-slow connections with idle gaps, at most 13 per time group (not bursts). Their nearest training neighbours are " +
    "Slowhttptest and DoS Hulk flows, i.e. legitimate keep-alive connections look like slow-DoS by construction."),
  PR("**Case 3 - MLP vs HGB disagreement.** The models disagree on 490 test flows (178 flagged only by the MLP, 312 only by HGB). " +
    "Almost none have out-of-range feature values, so the disagreement is caused by different decision boundaries inside the " +
    "training range, which motivates an ensemble or a review queue for disagreements."),
  PR("**Case 4 - Friday Bot.** All 1,417 Bot flows are missed by every model; their nearest training neighbours are exclusively " +
    "benign. Bot command-and-control traffic is periodic and low-volume and no similar family exists in Mon-Thu training data."),
  ...figure("D3_error_geometry_pca.png", "PCA of the 73-dimensional model input (seed-42 models): missed Web Brute Force flows and benign false alarms lie inside the other class's region (left); test flows where MLP and HGB disagree (right)."),

  H1("Conclusion"),
  P("We built a leakage-controlled pipeline for CIC-IDS2017: the full dataset was cleaned (2.83 M -> 2.23 M flows), identifiers and a " +
    "host-fingerprint shortcut (Init_Win) were removed, and the data were split by session and 5-minute time block with zero overlap " +
    "and a held-out unseen day. On this honest split a 146k-parameter residual MLP reaches test PR-AUC 0.9985 ± 0.0000 with 0.14% " +
    "false-positive rate, essentially matching gradient boosting (0.9990) and far above Logistic Regression (0.947)."),
  P("The robustness experiments change the picture more than the headline metric does. The MLP is clearly more stable than gradient " +
    "boosting under rate/time rescaling, but on an unseen day with new attack families every model misses most attacks (MLP recall " +
    "0.35, HGB 0.60) and Bot traffic is missed completely, while precision remains high. For a real deployment this means: (1) the " +
    "in-distribution score must not be read as field performance, (2) seed variance on shifted data must be reported, and (3) a " +
    "flow-level model should be combined with drift monitoring, periodic retraining on new families and session- or host-level " +
    "context. Main limitations: binary labels only, CICFlowMeter labelling artefacts in the original dataset, very small " +
    "families (Infiltration, SQL Injection, Heartbleed) that cannot be evaluated reliably, and CPU-only training that limited the " +
    "size of the hyper-parameter grid."),

  H1("Reference List:"),
  ...[
    "Sharafaldin, I., Habibi Lashkari, A., & Ghorbani, A. A. (2018). Toward generating a new intrusion detection dataset and intrusion traffic characterization. Proc. ICISSP, 108-116.",
    "Engelen, G., Rimmer, V., & Joosen, W. (2021). Troubleshooting an intrusion detection dataset: the CICIDS2017 case study. IEEE Security and Privacy Workshops, 7-12.",
    "Arp, D., Quiring, E., Pendlebury, F., et al. (2022). Dos and don'ts of machine learning in computer security. USENIX Security Symposium.",
    "Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollar, P. (2017). Focal loss for dense object detection. Proc. ICCV.",
    "He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. Proc. CVPR.",
    "Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). Layer normalization. arXiv:1607.06450.",
    "Ioffe, S., & Szegedy, C. (2015). Batch normalization: accelerating deep network training by reducing internal covariate shift. Proc. ICML.",
    "Loshchilov, I., & Hutter, F. (2017). SGDR: stochastic gradient descent with warm restarts. Proc. ICLR.",
    "Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. Proc. ICLR.",
    "Pedregosa, F., et al. (2011). Scikit-learn: machine learning in Python. JMLR, 12, 2825-2830.",
    "Paszke, A., et al. (2019). PyTorch: an imperative style, high-performance deep learning library. NeurIPS.",
    "Canadian Institute for Cybersecurity. CIC-IDS2017 dataset. https://www.unb.ca/cic/datasets/ids-2017.html (accessed via the Hugging Face mirror bencorn/CICIDS2017).",
  ].map((s, i) => new Paragraph({ spacing: { after: 80, line: 276 }, indent: { left: 440, hanging: 440 },
    alignment: AlignmentType.LEFT, children: [t(`[${i + 1}]  ${s}`)] })),

  H2("Appendix. Repository, team contribution and use of generative AI"),
  new Paragraph({ spacing: { after: 120 }, children: [t("Repository: "),
    new ExternalHyperlink({ link: REPO, children: [t(REPO, { style: "Hyperlink", color: "0563C1", underline: {} })] })] }),
  P("Reproduce: pip install -r requirements.txt, place GeneratedLabelledFlows.zip in data/raw (see data/README.md), then run " +
    "notebooks/Assignment1_CICIDS2017.ipynb top to bottom (about 1.5 hours on 4 CPU cores). The figures in this report are the " +
    "notebook figures redrawn at A4 size by tools/report_figures.py, which recomputes them from the saved split and checkpoints and " +
    "checks that every recomputed score and threshold equals the notebook results."),
  ...table("Team contribution.",
    ["Member", "Contribution"],
    [
      ["Rustam Mukanov", "Part A (data audit, cleaning, leakage audit, session/time-block split, preprocessing) and Part B (Logistic Regression and HistGradientBoosting baselines, tuning)"],
      ["Sundet Nurymzhan", "Part C (residual MLP design, loss comparison, training, threshold selection) and Part D (multi-seed evaluation, Friday and time-dilation shift, error analysis)"],
      ["Both", "Conclusions, limitations and this report"],
    ], [30, 70]),
  PR("**Generative-AI disclosure.** Generative AI (Claude, Anthropic) was used as an assistant for writing and debugging code, drafting text and formatting the report. All reported results come from the executed notebook in this repository."),
];

// ---------- document ----------
const doc = new Document({
  creator: "Rustam Mukanov, Sundet Nurymzhan",
  title: "DLC Assignment 1 Report",
  styles: {
    default: { document: { run: { font: FONT, size: 24 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true, color: "000000" },
        paragraph: { spacing: { before: 280, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true, color: "000000" },
        paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true, italics: true, color: "000000" },
        paragraph: { spacing: { before: 180, after: 100 }, keepNext: true, outlineLevel: 2 } },
    ],
  },
  numbering: {
    config: [
      { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
      { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] },
    ],
  },
  sections: [
    { properties: { page: { margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
      children: titlePage.slice(0, -1) },
    { properties: { page: { margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
        children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] }) },
      children: body },
  ],
});

const out = path.join(__dirname, "Assignment1_Report.docx");
Packer.toBuffer(doc).then((buf) => { fs.writeFileSync(out, buf); console.log("wrote", out); });
