// build_report.js - generates report/Phase1_Report.docx from results/report_numbers.json
// Usage (from code/):  node build_report.js
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell,
  WidthType, ShadingType, ImageRun, AlignmentType, PageBreak, Header, Footer, PageNumber,
} = require("docx");

const ROOT = path.join(__dirname, "..");
const R = JSON.parse(fs.readFileSync(path.join(ROOT, "results", "report_numbers.json"), "utf8"));
const M = R.datasets.mhealth;
const W = R.datasets.wharf;

// ---------- number helpers ----------
const pc = (x, d = 2) => (x * 100).toFixed(d);
const uj = (x) => Math.round(x).toLocaleString("en-US");
const FREQ = new Set(["fftmean", "fftstd", "fftnpeaks", "fftenergy", "spectralmean", "skewness", "kurtosis", "growthfactor"]);
const nFreq = (list) => list.filter((f) => FREQ.has(f.split("_").slice(1).join("_"))).length;

// ---------- docx helpers ----------
const FIG = (f) => path.join(ROOT, "figures", f);
function H1(text) { return new Paragraph({ text, heading: HeadingLevel.HEADING_1 }); }
function H2(text) { return new Paragraph({ text, heading: HeadingLevel.HEADING_2 }); }
function P(text, opts = {}) {
  return new Paragraph({ children: [new TextRun({ text, ...opts })], spacing: { after: 140 } });
}
function Bullet(text) { return new Paragraph({ text, bullet: { level: 0 }, spacing: { after: 70 } }); }
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function img(fname, widthPx = 620) {
  const { w, h } = pngSize(FIG(fname));
  return new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { after: 100, before: 100 }, keepNext: true,
    children: [new ImageRun({ type: "png", data: fs.readFileSync(FIG(fname)), transformation: { width: widthPx, height: Math.round(widthPx * h / w) } })],
  });
}
function caption(text) {
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 220 },
    children: [new TextRun({ text, italics: true, size: 19 })] });
}
function cell(text, opts = {}) {
  return new TableCell({
    width: { size: opts.width || 2000, type: WidthType.DXA },
    shading: opts.header ? { type: ShadingType.CLEAR, fill: "D9E8F5" } : (opts.fill ? { type: ShadingType.CLEAR, fill: opts.fill } : undefined),
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    children: [new Paragraph({ children: [new TextRun({ text: String(text), bold: !!opts.header, size: opts.size || 19 })] })],
  });
}
function table(headers, rows, colWidths, size) {
  const total = colWidths.reduce((a, b) => a + b, 0);
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: colWidths,
    rows: [
      new TableRow({ tableHeader: true, children: headers.map((h, i) => cell(h, { header: true, width: colWidths[i], size })) }),
      ...rows.map((r) => new TableRow({ cantSplit: true, children: r.map((c, i) => {
        const o = { width: colWidths[i], size };
        if (typeof c === "object" && c !== null) { o.fill = c.fill; return cell(c.t, o); }
        return cell(c, o);
      }) })),
    ],
  });
}
const sp = () => new Paragraph({ spacing: { after: 120 }, children: [] });

// ---------- data-driven tables ----------
function key(r) { return `${r.method}|${r.fraction}`; }
function sweepTable(D) {
  const A = Object.fromEntries(D.A.table.map((r) => [key(r), r]));
  const B = Object.fromEntries(D.B.table.map((r) => [key(r), r]));
  const rows = [];
  for (const frac of [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]) {
    for (const m of ["LR-RFE", "SFM-RidgeCV"]) {
      const k = `${m}|${frac}`;
      const a = A[k], b = B[k];
      rows.push([m, `${a.n_features} (${Math.round(frac * 100)}%)`,
        `${pc(a.acc_mean)} ± ${pc(a.acc_std)}`, `${pc(b.acc_mean)} ± ${pc(b.acc_std)}`,
        pc(b.f1_mean), uj(a.energy_mean), uj(b.energy_mean)]);
    }
  }
  return table(["Method", "N feats", "Acc. A [%]", "Acc. B [%]", "Macro-F1 B [%]", "Energy A [µJ]", "Energy B [µJ]"],
    rows, [1500, 1150, 1500, 1500, 1260, 1225, 1225], 18);
}
function pickRow(name, prot, rule, p, D) {
  const e = D[prot];
  return [name, prot, rule, `${p.method}`, `${p.n_features} (${Math.round(p.fraction * 100)}%)`,
    `${pc(p.acc_mean)} ± ${pc(p.acc_std)}`, pc(p.f1_mean), uj(p.energy_mean),
    `${(100 * (1 - p.energy_mean / e.full.energy_mean)).toFixed(1)}%`];
}
function tradeoffTable() {
  const rows = [];
  for (const [nm, D] of [["MHEALTH", M], ["WHARF", W]]) {
    for (const prot of ["A", "B"]) {
      rows.push(pickRow(nm, prot, "Knee", D[prot].knee, D));
      rows.push(pickRow(nm, prot, "1-point", D[prot].onept, D));
      rows.push(pickRow(nm, prot, "All feats", D[prot].full, D));
    }
  }
  return table(["Dataset", "Prot.", "Rule", "Method", "N feats", "Acc. [%]", "F1 [%]", "Energy [µJ]", "Saved"],
    rows, [1000, 600, 1000, 1300, 1050, 1500, 760, 1150, 1000], 17);
}
function gapTable() {
  const rows = [];
  for (const [nm, D] of [["MHEALTH", M], ["WHARF", W]]) {
    rows.push([nm, "All features (LR-RFE)", pc(D.A.full.acc_mean), pc(D.B.full.acc_mean),
      (100 * (D.A.full.acc_mean - D.B.full.acc_mean)).toFixed(2)]);
    rows.push([nm, "Best trade-off (knee)", pc(D.A.knee.acc_mean), pc(D.B.knee.acc_mean),
      (100 * (D.A.knee.acc_mean - D.B.knee.acc_mean)).toFixed(2)]);
  }
  return table(["Dataset", "Configuration", "Protocol A acc. [%]", "Protocol B acc. [%]", "Gap [pts]"],
    rows, [1500, 2800, 1800, 1800, 1460], 19);
}
function sensTable() {
  const rows = [];
  for (const [nm, D] of [["MHEALTH", M], ["WHARF", W]]) {
    for (const s of D.sensitivity) {
      rows.push([nm, s.protocol, s.scenario, `${s.method}, ${s.n_features}`, pc(s.acc_pct / 100), uj(s.energy_uj)]);
    }
  }
  return table(["Dataset", "Prot.", "Cost assumed for the 4 extra FFT features", "Chosen point", "Acc. [%]", "Energy [µJ]"],
    rows, [1200, 700, 3400, 1700, 1100, 1260], 18);
}
function comparisonTable() {
  const csv = fs.readFileSync(path.join(ROOT, "results", "comparison_with_paper.csv"), "utf8").trim().split("\n");
  const parse = (l) => { const out = []; let cur = "", q = false; for (const ch of l) { if (ch === '"') q = !q; else if (ch === "," && !q) { out.push(cur); cur = ""; } else cur += ch; } out.push(cur); return out; };
  const rows = csv.slice(1).map(parse);
  const head = ["Metric", "Base paper (reported)", "MHEALTH A", "MHEALTH B", "WHARF A", "WHARF B"];
  return table(head, rows, [1900, 1700, 1440, 1440, 1440, 1440], 16);
}

// ---------- energy table (Table 1 + flagged assumptions) ----------
const energyRows = [
  ["Mean", "0.21", "Table 1"], ["Min", "0.19", "Table 1"], ["Max", "0.19", "Table 1"],
  ["Median", "152.66", "Table 1"], ["Standard deviation", "409.81", "Table 1"], ["Number of peaks", "0.15", "Table 1"],
  ["Peak-to-peak", "0.17", "Table 1"], ["Interquartile range", "119.32", "Table 1"], ["Autocorrelation", "0.17", "Table 1"],
  ["Energy", "0.15", "Table 1"], ["Autoregressive coefficient", "0.15", "Table 1"], ["Signal magnitude area", "0.15", "Table 1"],
  ["Root mean square", "385.47", "Table 1"], ["FFT (once per channel, shared)", "1399.61", "Table 1"],
  ["Spectral mean", "0.15", "Table 1"], ["Skewness", "189.11", "Table 1"], ["Kurtosis", "186.98", "Table 1"],
  ["Growth factor", "10.32", "Table 1"],
  [{ t: "FFT mean (spectrum mean)", fill: "FFF2CC" }, { t: "0.21", fill: "FFF2CC" }, { t: "ASSUMED (cost of “mean”)", fill: "FFF2CC" }],
  [{ t: "FFT std (spectrum std)", fill: "FFF2CC" }, { t: "409.81", fill: "FFF2CC" }, { t: "ASSUMED (cost of “std”)", fill: "FFF2CC" }],
  [{ t: "FFT number of peaks", fill: "FFF2CC" }, { t: "0.15", fill: "FFF2CC" }, { t: "ASSUMED (cost of “peaks”)", fill: "FFF2CC" }],
  [{ t: "FFT energy (spectral energy)", fill: "FFF2CC" }, { t: "0.15", fill: "FFF2CC" }, { t: "ASSUMED (cost of “energy”)", fill: "FFF2CC" }],
];

// ---------- derived statements ----------
const mA = M.A, mB = M.B, wA = W.A, wB = W.B;
const fftChMin = Math.min(mA.knee_composition.mean_fft_channels, mB.knee_composition.mean_fft_channels, wA.knee_composition.mean_fft_channels, wB.knee_composition.mean_fft_channels);
const fftChMax = Math.max(mA.knee_composition.mean_fft_channels, mB.knee_composition.mean_fft_channels, wA.knee_composition.mean_fft_channels, wB.knee_composition.mean_fft_channels);
const fftShareMin = Math.min(...[mA, mB, wA, wB].map((d) => d.knee_composition.fft_energy_share));
const fftShareMax = Math.max(...[mA, mB, wA, wB].map((d) => d.knee_composition.fft_energy_share));
const savMin = Math.min(...[mA, mB, wA, wB].map((d) => d.energy_saving_pct));
const savMax = Math.max(...[mA, mB, wA, wB].map((d) => d.energy_saving_pct));
const subjMax = Math.max(...Object.values(W.info.subject_counts));
const gapM = [mA.full.acc_mean - mB.full.acc_mean, mA.knee.acc_mean - mB.knee.acc_mean].map((x) => x * 100);
const gapW = [wA.full.acc_mean - wB.full.acc_mean, wA.knee.acc_mean - wB.knee.acc_mean].map((x) => x * 100);
const rng = (a) => `${Math.round(Math.min(...a))}–${Math.round(Math.max(...a))}`;
const f1Share = (subjMax / W.info.n_windows * 100).toFixed(0);

// ---------- document ----------
const children = [];
const add = (...x) => children.push(...x);

// COVER
add(
  new Paragraph({ spacing: { before: 1500 }, alignment: AlignmentType.CENTER, children: [new TextRun({ text: "An Experimental Study on the Energy Efficiency of", bold: true, size: 36, color: "1A365D" })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Feature Selection for Human Activity Recognition", bold: true, size: 36, color: "1A365D" })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 400 }, children: [new TextRun({ text: "with Wrist-worn Devices", bold: true, size: 36, color: "1A365D" })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 100 }, children: [new TextRun({ text: "Phase 1 — Base Paper Implementation Report", size: 26, italics: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 500 }, children: [new TextRun({ text: "Semester Project: Research Paper Implementation and Research Contribution", size: 20, color: "666666" })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 300, after: 60 }, children: [new TextRun({ text: "Selected base paper:", bold: true, size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 400 }, children: [new TextRun({ text: "“An Experimental Study on the Energy Efficiency of Feature Selection for Human Activity Recognition with Wrist-worn Devices” — S. Peretti, C. Contoli, E. Lattanzi. In: Proceedings of the International Workshop on Sensor-Based Activity Recognition and Artificial Intelligence (iWOAR), Springer, 2025. DOI 10.1007/978-3-031-80856-2_3", italics: true, size: 20 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 400, after: 60 }, children: [new TextRun({ text: "Group Number: ______", size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 }, children: [new TextRun({ text: "Group Members (Name — Roll Number):", bold: true, size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 20 }, children: [new TextRun({ text: "Mohid Abbas", size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 400 }, children: [new TextRun({ text: "Arsal Butt", size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 40 }, children: [new TextRun({ text: "Course: Machine Learning (AI-3002)", size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 400 }, children: [new TextRun({ text: "Instructor: Ahmad Raza", size: 22 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "Submission Date: November 2026", size: 22 })] }),
  new Paragraph({ children: [new PageBreak()] }),
);

// 1 INTRODUCTION
add(
  H1("1. Introduction and Problem Understanding"),
  P("Wearable, wrist-worn sensing devices (smartwatches, fitness trackers) are now a common platform for Human Activity Recognition (HAR): continuously inferring what a person is doing from on-body motion sensors. HAR supports health monitoring, fitness tracking and smart-living applications."),
  P("Running the recognition model directly on the wearable (on-device inference) removes cloud-communication latency and keeps personal data local, but wearables are tightly battery-constrained, so every joule spent on computation must be justified. Shallow pipelines (hand-crafted features + a classical classifier such as a Random Forest) are far cheaper than deep networks on such hardware. In such a pipeline the feature-engineering stage decides which statistics of the raw signal the classifier sees, and the base paper’s central observation is that this decision is not energy-neutral: different features cost very different amounts of energy on real embedded hardware (a mean costs a fraction of a microjoule; an FFT costs well over a thousand), yet feature selection in the HAR literature is normally optimised for accuracy alone."),
  P("Research objective of the base paper: study how the feature-selection decision affects the energy consumption of an ESP32 wearable device and find the best trade-off between classification performance and energy expenditure. According to its abstract, the best trade-off is reached by selecting 20 to 25 features, with accuracy between 73.56% and 87.44% and energy between 2340.945 µJ and 3759.270 µJ."),
  P("Task implemented in this Phase 1: (1) extract a pool of time- and frequency-domain features from wrist-worn accelerometer and gyroscope signals; (2) apply two feature-selection strategies (LR-RFE and SFM-RidgeCV) while sweeping the number of retained features; (3) train a Random Forest at each point; (4) attach the paper’s per-feature energy costs to every selected subset; and (5) identify the accuracy/energy trade-off on the Pareto front. All of this is run on two real, public wrist-worn datasets (MHEALTH and WHARF) under both the paper-style evaluation and a stricter subject-independent evaluation."),
);

// 2 BASE PAPER SUMMARY
add(
  H1("2. Base Paper Summary"),
  P("The authors study the HAR pipeline’s feature-engineering stage end to end, with energy consumption as a first-class metric alongside accuracy."),
  H2("2.1 Proposed approach"),
  Bullet("Extract 122 features per 2.56 s / 256-sample window (100 Hz) from a triaxial accelerometer and a triaxial gyroscope: time-domain features (mean, min, max, median, standard deviation, number of peaks, peak-to-peak amplitude, interquartile range, autocorrelation, energy, autoregressive coefficients, root mean square, and Signal Magnitude Area once per sensor) and frequency-domain features computed from the FFT magnitude spectrum (e.g. spectral mean, skewness, kurtosis, growth factor)."),
  Bullet("Measure the real energy cost of each feature type by running the feature code on a physical ESP32 microcontroller with an MPU6050 IMU, recording the current draw and converting it to microjoules per feature (the paper’s Table 1)."),
  Bullet("Apply two feature-selection strategies while sweeping the number of retained features: LR-RFE (Recursive Feature Elimination around Logistic Regression) and SFM-RidgeCV (SelectFromModel around a cross-validated Ridge model)."),
  Bullet("Train and test a Random Forest on every selected subset (average of 5 runs with different random seeds) and plot accuracy against the fraction of features kept."),
  Bullet("Build a Pareto plot of misclassification rate (MCR) against estimated energy and pick the point that jointly minimises both."),
  H2("2.2 Key findings reported by the authors"),
  Bullet("Accuracy saturates well before all features are used; high accuracy is reachable with a modest fraction of the feature pool."),
  Bullet("The FFT is by far the most expensive building block (≈1399.6 µJ per channel versus ≈0.15–0.2 µJ for simple statistics), yet frequency-domain features still appear in the best subsets because they carry information that time-domain statistics cannot."),
  Bullet("The best accuracy/energy trade-off is reached with 20–25 selected features, giving accuracy between 73.56% and 87.44% and energy between 2340.945 µJ and 3759.270 µJ (abstract)."),
  Bullet("Accelerometer-derived features dominate the Pareto-optimal subsets."),
);

// 3 DATASET
add(
  H1("3. Dataset Description"),
  H2("3.1 Datasets used by the base paper"),
  P("The base paper evaluates on three wrist-worn datasets: Watch_HAR (13 subjects, 16 daily-living activities, smartwatch IMU), an in-house Ad-hoc DB (4 subjects, hand-washing / hand-rubbing activities) and RealWorld2016 (15 subjects, 8 locomotion and posture activities, filtered to the wrist sensor)."),
  H2("3.2 Datasets used in this implementation and why"),
  P("None of the paper’s three datasets could be downloaded from the environment in which our experiments were run, which could reach only GitHub and package registries (Zenodo, the UCI repository and other academic hosts were blocked). We therefore searched for public, freely downloadable wrist-worn datasets that are as close as possible to the paper’s setting, and used two of them:"),
  Bullet("MHEALTH (primary dataset). Banos et al., UCI Machine Learning Repository, licence CC BY 4.0. Of its three body-worn sensor units we use only the right-wrist (right lower arm) unit, with its triaxial accelerometer and triaxial gyroscope — exactly the six channels the paper uses. The file set is the original, unmodified MHEALTHDATASET.zip, obtained from a public GitHub mirror (its 1,215,745 samples match the official count)."),
  Bullet("WHARF (secondary dataset, generalisation check). Bruno et al., public GitHub repository of the CENTAUR research group. A wrist-worn triaxial accelerometer only (no gyroscope), 17 volunteers, 14 activities of daily living (brushing teeth, combing hair, drinking, climbing stairs, walking, etc.)."),
  P("Neither dataset is identical to the paper’s data (different devices, sampling rates, activities and, for WHARF, no gyroscope), so absolute numbers cannot be expected to match the paper; what can be tested is whether the paper’s methodology and qualitative conclusions hold on real wrist data."),
  H2("3.3 Dataset characteristics"),
  table(["Property", "MHEALTH (primary)", "WHARF (secondary)"], [
    ["Source", "UCI ML Repository (archive.ics.uci.edu/dataset/319); copy from GitHub mirror colebryant/mhealth-classification", "github.com/centaurresearchgroup/WHARF"],
    ["Licence / terms", "CC BY 4.0", "Research use allowed; redistribution to be agreed with the authors"],
    ["Subjects", `${M.info.n_subjects}`, `${W.info.n_subjects} (f1–f6, m1–m11)`],
    ["Activities (target classes)", `${M.info.n_classes}: standing, sitting, lying, walking, stairs, waist bends, arm elevation, crouching, cycling, jogging, running, jumping`, `${W.info.n_classes}: brush teeth, climb stairs, comb hair, descend stairs, drink, eat meat, eat soup, get up (bed), lie down (bed), pour water, sit down, stand up, use telephone, walk`],
    ["Sensor / placement", "Right lower arm (wrist): accelerometer + gyroscope", "Right wrist: accelerometer only (6-bit, ±1.5 g)"],
    ["Sampling rate", "50 Hz", "32 Hz"],
    ["Raw samples used", "1,215,745 (wrist columns only)", "452,381 (892 recordings; 39 shorter than one window skipped)"],
    ["Window / overlap", "256 samples (5.12 s) / 50%", "128 samples (4 s) / 50%"],
    ["Windows after segmentation", `${M.info.n_windows}`, `${W.info.n_windows}`],
    ["Features per window", `${M.info.n_features}`, `${W.info.n_features}`],
    ["Class balance", "Near balanced (208–230 windows per class, except jumping: 70)", `Imbalanced (walk ${W.info.class_counts.Walk} … eat soup ${W.info.class_counts.Eat_soup} windows)`],
    ["Subject balance", "Balanced (239–264 windows each)", `Very imbalanced: volunteer f1 contributes ${f1Share}% of the windows`],
  ], [1800, 3780, 3780], 17),
  sp(),
);

// 4 PREPROCESSING
add(
  H1("4. Preprocessing"),
  Bullet("Channel selection (MHEALTH): from the 24 columns of each log file only the six right-wrist inertial columns (accelerometer x/y/z, gyroscope x/y/z) and the label are kept; chest, ankle, magnetometer and ECG columns are discarded."),
  Bullet("Windowing: the signal is cut into fixed-length windows with 50% overlap, only inside a continuous single-label segment, so every window has exactly one activity label. MHEALTH uses 256-sample windows — the same number of samples for which the paper’s Table 1 energy costs were measured (at 50 Hz this is 5.12 s rather than the paper’s 2.56 s at 100 Hz). WHARF recordings are short single-activity trials, so 128-sample windows are used and the 39 recordings shorter than one window are skipped."),
  Bullet("Unlabelled data: MHEALTH’s ‘null’ class (label 0, unlabelled transitions) is removed."),
  Bullet("Unit conversion (WHARF): the 6-bit samples (0–63) are mapped to acceleration in g with the dataset manual’s rule 0→−1.5 g, 63→+1.5 g."),
  Bullet("Missing values / outliers: none of the retained signal columns contains missing values; no outliers were removed, so that the features reflect the real signal."),
  Bullet("Feature extraction: described in Section 5.2 (122 features for MHEALTH, 61 for WHARF); the final tables contain no NaN values."),
  Bullet("Scaling: features are standardised (StandardScaler) using statistics of the training split only; feature selection and classification see only the scaled training data."),
  Bullet("Label encoding: activity names are integer-encoded with LabelEncoder."),
  Bullet("Train/test protocols: two protocols are used on both datasets (Section 5.7): Protocol A — 5 repetitions of a stratified random 70/30 window split (as in the paper); Protocol B — 5-fold subject-independent GroupKFold."),
);

// 5 METHODOLOGY
add(
  H1("5. Methodology and Implementation"),
  H2("5.1 Workflow"),
  img("fig0_workflow_diagram.png", 620),
  caption("Figure 1. End-to-end pipeline implemented for Phase 1."),
  H2("5.2 Feature extraction"),
  P("For every window and every sensor channel we compute 12 time-domain features (mean, min, max, median, standard deviation, number of peaks, peak-to-peak, interquartile range, lag-1 autocorrelation, mean energy, AR(1) coefficient, RMS) and 8 frequency-domain features (mean, standard deviation, number of peaks and energy of the FFT magnitude spectrum; spectral mean frequency; spectral skewness; spectral kurtosis; and a growth factor = peak-to-RMS ratio of the spectrum). Signal Magnitude Area is computed once per sensor over its three axes. With six channels this gives 6 × 20 + 2 = 122 features, the paper’s count; with WHARF’s three channels it gives 3 × 20 + 1 = 61. Peaks are strict local maxima; the AR coefficient is restricted to order 1 because the paper does not state the order used."),
  H2("5.3 Feature selection"),
  Bullet("LR-RFE: Recursive Feature Elimination around multinomial Logistic Regression. Each step removes the 5 features with the smallest summed absolute coefficients. One elimination path is run per split and the subsets for the 13 target sizes are snapshots along that path (nested subsets; equivalent to running RFE with step 5 and stopping at each target size)."),
  Bullet("SFM-RidgeCV: features are ranked by the maximum absolute coefficient of a cross-validated Ridge classifier (RidgeClassifierCV, 10 log-spaced regularisation strengths) and the top N are kept (SelectFromModel with a fixed maximum number of features)."),
  P("Both methods are run for 13 target sizes (5%, 10%, 15%, 20%, 25%, 30%, 40%, …, 100% of the feature pool, the x-axis of the paper’s Fig. 2). Selection uses the training split only."),
  H2("5.4 Classification"),
  P("A Random Forest (scikit-learn, 100 trees, default hyper-parameters) is trained on the selected, scaled features and evaluated on the held-out data, for every (method, size, split) combination. Accuracy, macro-F1 and misclassification rate (MCR = 1 − accuracy) are recorded. Selected column indices are sorted before training so that identical subsets always give identical forests."),
  H2("5.5 Energy model"),
  P("No ESP32 was available, so energy is estimated, not measured. The per-feature energy of the paper’s Table 1 (measured by the authors, 256-sample window) is applied to the feature subsets selected by our own runs. The energy of a subset is the sum of the costs of its features plus the FFT cost (1399.61 µJ) charged once for every channel that has at least one frequency-domain feature selected, because the FFT of a channel is computed once and shared. Energy is computed separately for every split and then averaged. Four of our spectrum features (FFT mean, std, peaks, energy) do not appear in Table 1; their costs are our assumptions (highlighted below) and Section 7.6 tests how sensitive the results are to them."),
  table(["Feature", "Energy [µJ]", "Origin"], energyRows, [4200, 1600, 3560], 18),
  sp(),
  P("WHARF windows have 128 samples, whereas Table 1 was measured for 256; the same per-feature costs are applied unchanged, so WHARF energy values are only indicative."),
  H2("5.6 Choosing the best trade-off"),
  P("The paper does not give a formula for its “best trade-off”, so we state two explicit rules, both applied to the non-dominated (Pareto) front of mean MCR versus mean energy over all (method, size) points. Knee rule (headline): min-max normalise MCR and energy over the front and take the point closest to the ideal (0, 0). 1-point rule: the cheapest point whose accuracy is within one percentage point of the best accuracy in the sweep."),
  H2("5.7 Evaluation protocols"),
  Bullet("Protocol A (paper-style): 5 repetitions of a stratified random 70/30 split of windows (seeds 0–4). Windows of the same person, and overlapping neighbouring windows, can fall in both training and test sets, which is optimistic."),
  Bullet("Protocol B (subject-independent): 5-fold GroupKFold grouped by subject, so test subjects are never seen in training. For MHEALTH each fold holds out 2 of the 10 subjects; for WHARF each fold holds out between 1 and 6 of the 17 volunteers (one fold holds out only the dominant volunteer f1, 2,807 test windows)."),
);

// 6 SETUP
add(
  H1("6. Experimental Setup"),
  table(["Item", "Setting"], [
    ["Language / libraries", "Python 3.12; NumPy 2.5, pandas 3.0, SciPy 1.18, scikit-learn 1.9, Matplotlib 3.11, WordCloud 1.9"],
    ["Hardware used", "Standard cloud container, 1 CPU core, 3 GB RAM (no ESP32; energy is a model)"],
    ["Classifier", "RandomForestClassifier, 100 trees, random_state = split id"],
    ["Feature selectors", "LR-RFE (LogisticRegression, step 5); SFM-RidgeCV (RidgeClassifierCV, top-N by |coef|)"],
    ["Feature-count sweep", "13 sizes: 5%, 10%, 15%, 20%, 25%, 30%, 40%, 50%, 60%, 70%, 80%, 90%, 100%"],
    ["Evaluation", "Protocol A: stratified random 70/30 × 5 seeds (0–4). Protocol B: 5-fold GroupKFold by subject"],
    ["Metrics", "Accuracy (primary, as in the paper), macro-F1, MCR, estimated energy [µJ]; mean ± std over the 5 splits"],
    ["Scaling", "StandardScaler fitted on the training split only"],
    ["Energy model", "Paper’s Table 1 per-feature costs + FFT shared per channel; 4 assumed costs flagged (Section 5.5)"],
    ["Reproducibility", "Fixed seeds; one command (run_all.py) regenerates all tables and figures; the sweep takes about 15–25 minutes on one core"],
  ], [2400, 6960], 18),
  sp(),
);

// 7 RESULTS
const mk = mA.knee, mk2 = mB.knee, wk = wA.knee, wk2 = wB.knee;
add(
  H1("7. Results and Evaluation"),
  P("All numbers below were produced by the submitted code; per-split values are in results/<dataset>/sweep_per_split.csv. “A” is the paper-style random split and “B” the subject-independent protocol. Values are mean ± standard deviation over 5 splits."),
  H2("7.1 MHEALTH: accuracy versus number of selected features"),
  img("mhealth_fig2_accuracy_vs_fraction.png", 620),
  caption("Figure 2. MHEALTH: accuracy (mean ± std over 5 splits) vs. fraction of features kept, for both protocols."),
  P(`Under protocol A, LR-RFE already reaches ${pc(M.A.table.find((r) => r.method === "LR-RFE" && r.fraction === 0.05).acc_mean, 1)}% with 6 features and ${pc(M.A.table.find((r) => r.method === "LR-RFE" && r.fraction === 0.1).acc_mean, 1)}% with 12, and then plateaus at about 99% — the same fast-rise-then-plateau shape as the paper’s Fig. 2. SFM-RidgeCV needs far more features (${pc(M.A.table.find((r) => r.method === "SFM-RidgeCV" && r.fraction === 0.2).acc_mean, 1)}% at 24 features) and approaches it only when roughly 40–50% of the features are kept. Under protocol B accuracy is much lower and much more variable, and LR-RFE with 12–37 features (${pc(mB.knee.acc_mean, 1)}% at the knee) is on average above the all-feature accuracy (${pc(mB.full.acc_mean, 1)}%); the difference lies within one standard deviation of the fold-to-fold spread, so it suggests, but does not prove, that fewer features generalise better across people.`),
  sweepTable(M),
  caption("Table 2. MHEALTH, selected sweep points. Energy = estimated µJ per window."),
  H2("7.2 MHEALTH: energy-aware Pareto analysis"),
  img("mhealth_fig3_pareto_plot.png", 620),
  caption("Figure 3. MHEALTH: MCR vs. estimated energy (log scale); dashed line = non-dominated front, red star = knee-rule best trade-off."),
  P(`The Pareto front is formed entirely by LR-RFE points. The knee rule selects LR-RFE with ${mk.n_features} features under protocol A (${pc(mk.acc_mean)}% accuracy, ${uj(mk.energy_mean)} µJ) and ${mk2.n_features} features under protocol B (${pc(mk2.acc_mean)}% accuracy, ${uj(mk2.energy_mean)} µJ), compared with ${uj(mA.full.energy_mean)} µJ for all 122 features — an estimated energy saving of ${mA.energy_saving_pct.toFixed(1)}% and ${mB.energy_saving_pct.toFixed(1)}% respectively, at an accuracy cost of ${(mA.acc_drop_pts).toFixed(2)} and ${(mB.acc_drop_pts).toFixed(2)} points (negative = the subset is more accurate than all features).`),
  H2("7.3 MHEALTH: selected features and errors"),
  img("mhealth_fig4_wordcloud_best_tradeoff.png", 560),
  caption("Figure 4. MHEALTH: feature types selected at the best trade-off (counted over the 5 splits)."),
  P(`Cheap time-domain statistics of the accelerometer (mean, median, min/max, interquartile range, number of peaks, energy) dominate; about ${pc(mA.knee_composition.accelerometer_feature_share, 0)}% (A) and ${pc(mB.knee_composition.accelerometer_feature_share, 0)}% (B) of the selected features are accelerometer features, in line with the paper’s observation that the accelerometer is the more informative sensor. Each stable subset also contains ${nFreq(mA.stable_features_knee)} (A) and ${nFreq(mB.stable_features_knee)} (B) frequency-domain features (e.g. accz_fftmean, accy_spectralmean), i.e. the spectral information is kept even though it requires the FFT.`),
  img("mhealth_fig5_confusion_matrix.png", 620),
  caption("Figure 5. MHEALTH: row-normalised confusion matrices at the best trade-off, pooled over the 5 splits."),
  P("Under protocol A almost every class is recognised above 96%. Under protocol B the errors concentrate on physically similar activities: jogging is confused with running and jumping, crouching with waist bends and stairs, and walking with stairs."),
  H2("7.4 WHARF: generalisation check"),
  img("wharf_fig2_accuracy_vs_fraction.png", 620),
  caption("Figure 6. WHARF: accuracy vs. fraction of features kept, for both protocols."),
  img("wharf_fig3_pareto_plot.png", 620),
  caption("Figure 7. WHARF: MCR vs. estimated energy; dashed line = Pareto front, red star = knee-rule best trade-off."),
  sweepTable(W),
  caption("Table 3. WHARF, selected sweep points (61 features in total)."),
  P(`WHARF is a much harder, imbalanced problem: accelerometer only, short event-like activities (sit down, stand up, drinking, pouring), and one volunteer (f1) supplying ${f1Share}% of the windows. All-feature accuracy is ${pc(wA.full.acc_mean, 1)}% (A) and ${pc(wB.full.acc_mean, 1)}% (B), with a macro-F1 of only ${pc(wB.full.f1_mean, 1)}% under B, so accuracy alone overstates performance. The accuracy curve again saturates before 100%: LR-RFE with 30 features (50%) is within one point of all features (${pc(wA.onept.acc_mean, 1)}% vs ${pc(wA.full.acc_mean, 1)}%). The knee rule, however, picks an aggressive 9-feature subset that loses about ${wA.acc_drop_pts.toFixed(1)} points, so on this dataset the 1-point rule is the more sensible operating point (${wA.onept.n_features} features, ${uj(wA.onept.energy_mean)} µJ, ${(100 * (1 - wA.onept.energy_mean / wA.full.energy_mean)).toFixed(0)}% saving).`),
  H2("7.5 Trade-off summary, and the cost of the random split"),
  tradeoffTable(),
  caption("Table 4. Best trade-off points (knee rule and 1-point rule) versus using all features. “Saved” = estimated energy saving versus all features."),
  gapTable(),
  caption("Table 5. Accuracy under the paper-style random split (A) versus the subject-independent split (B)."),
  P(`The random split overestimates accuracy by roughly ${rng(gapM)} points on MHEALTH and about ${rng(gapW)} points on WHARF. This is expected: with 50% overlapping windows and no subject separation, neighbouring windows of the same recording appear in both training and test data. Protocol A is kept because it is what the paper describes and is needed for the comparison in Section 8, but protocol B is the realistic estimate for a device that will be worn by new people.`),
  H2("7.6 Sensitivity to the assumed energy costs"),
  sensTable(),
  caption("Table 6. Best trade-off (knee rule) re-computed with the four assumed FFT-feature costs set to the cheapest (0.15 µJ) or most expensive (409.81 µJ) Table 1 value."),
  P("The chosen method, feature count and accuracy are the same in every scenario; only the energy estimate moves, by at most about 1,000 µJ (WHARF) and about 400 µJ (MHEALTH). The conclusions therefore do not depend on the four assumed costs, but the absolute energy figures carry that uncertainty."),
);

// 8 COMPARISON
add(
  H1("8. Comparison with the Original Paper"),
  P("The paper’s figures in the table below are quoted from its abstract; they were not re-measured. Our energy figures are estimates from the paper’s own Table 1, not ESP32 measurements."),
  comparisonTable(),
  caption("Table 7. Base paper (reported) versus this implementation."),
  P("Where our results agree with the paper:"),
  Bullet(`Few features suffice. The paper’s best trade-off uses 20–25 of 122 features (16–20%). On MHEALTH, which has the same 122-feature pool, our knee points use ${mA.knee.n_features} (A) and ${mB.knee.n_features} (B) features, and the 1-point rule gives ${mA.onept.n_features} and ${mB.onept.n_features}: the same order of magnitude, and accuracy is flat beyond 20–30% of the features.`),
  Bullet(`Large energy savings at little or no accuracy cost on MHEALTH (${mA.energy_saving_pct.toFixed(0)}% and ${mB.energy_saving_pct.toFixed(0)}% estimated saving) and a clear saving on WHARF (${wA.energy_saving_pct.toFixed(0)}–${wB.energy_saving_pct.toFixed(0)}%, with an accuracy cost under the knee rule).`),
  Bullet(`The FFT dominates the energy bill: at the best trade-off ${pc(fftShareMin, 0)}–${pc(fftShareMax, 0)}% of the estimated energy is the FFT (${fftChMin.toFixed(1)}–${fftChMax.toFixed(1)} channels with an FFT on average), yet frequency-domain features are still selected (about four in every stable subset), as the paper reports.`),
  Bullet("Accelerometer features dominate the selected subsets, as in the paper."),
  Bullet("LR-RFE gives better accuracy than SFM-RidgeCV at small feature counts and forms the whole Pareto front; the two converge when most features are kept."),
  P("Where our results differ, and why:"),
  Bullet(`Accuracy. The paper’s 73.56–87.44% belongs to its three datasets. Our MHEALTH accuracy is above that range under protocol A (${pc(mA.knee.acc_mean, 1)}%), inside it under protocol B (${pc(mB.knee.acc_mean, 1)}%), and on WHARF it is below the lower end of that range (${pc(wA.knee.acc_mean, 1)}% A, ${pc(wB.knee.acc_mean, 1)}% B). The datasets differ in activities, number of classes (12 and 14), sampling rate (50 / 32 Hz), sensors (WHARF has no gyroscope), window length and evaluation protocol, so the accuracies are not directly comparable.`),
  Bullet(`Absolute energy. Our best-trade-off energy (${uj(Math.min(mA.knee.energy_mean, mB.knee.energy_mean, wA.knee.energy_mean, wB.knee.energy_mean))}–${uj(Math.max(mA.knee.energy_mean, mB.knee.energy_mean, wA.knee.energy_mean, wB.knee.energy_mean))} µJ) is above the paper’s 2,341–3,759 µJ. The paper’s upper value is about 2.7 times the cost of one FFT, which implies at most two FFTs; our subsets use ${fftChMin.toFixed(1)}–${fftChMax.toFixed(1)} FFT channels on average. Our selectors are energy-blind (they rank by accuracy and the energy is attached afterwards), so they spread frequency-domain features over more channels. We do not know the paper’s exact selection procedure, so this is a plausible explanation, not a verified one.`),
  Bullet("Hardware. The paper’s energy values are current-draw measurements on an ESP32; ours are a lookup model. The FFT-sharing rule, the four assumed costs (Section 7.6) and the unchanged use of 256-sample costs for 128-sample WHARF windows are approximations."),
  Bullet("Evaluation. The paper describes random-seed repetitions (our protocol A). Our protocol B, added by us, shows that such a protocol is optimistic for MHEALTH and WHARF; the paper’s datasets were not available to check whether the same holds there."),
);

// 9 DISCUSSION
add(
  H1("9. Discussion and Conclusion"),
  H2("9.1 What worked"),
  Bullet("The complete base-paper pipeline — 122-feature extraction, LR-RFE and SFM-RidgeCV sweeps, Random Forest classification, Table-1 energy accounting and Pareto analysis — runs end to end on real public wrist data and regenerates every table and figure with one command."),
  Bullet("The paper’s main qualitative conclusion is supported on a second, independent dataset: a small subset of features recovers most of the accuracy at a fraction of the estimated energy, and the FFT is what makes frequency-domain features expensive."),
  Bullet("Adding a subject-independent protocol and macro-F1 exposed how optimistic a random split can be, and the sensitivity analysis showed that the conclusions are robust to the assumed costs."),
  H2("9.2 What did not work, and limitations"),
  Bullet("The paper’s original datasets (Watch_HAR, Ad-hoc DB, RealWorld2016) were not reachable, so this is a reproduction of the methodology and its qualitative findings, not of the paper’s numbers."),
  Bullet("Energy is estimated from a lookup table, not measured; four feature costs are assumptions, and WHARF uses 128-sample windows against 256-sample measurements."),
  Bullet("Small number of subjects (10 for MHEALTH, 17 for WHARF), so protocol B has large fold-to-fold variance (± 6–10 points); WHARF is strongly imbalanced across both subjects and classes (macro-F1 is far below accuracy), and its knee point sacrifices noticeable accuracy."),
  Bullet("50%-overlapping windows make protocol A optimistic; MHEALTH’s ‘jumping’ class has only 70 windows."),
  Bullet("MHEALTH’s wrist unit is a research IMU at 50 Hz, not a smartwatch at 100 Hz; the AR coefficient is limited to order 1; RFE ranks features with a logistic-regression model whose exact settings in the paper are unknown."),
  H2("9.3 Possible Phase 2 directions"),
  Bullet("Energy-aware selection: the selectors here ignore energy. A cost-sensitive selector (e.g. importance divided by cost, or forward selection with an FFT-sharing-aware marginal cost) should reach the same accuracy with fewer FFT channels — a direct response to the gap seen in Section 8."),
  Bullet("Generalisation and robustness: evaluate on the paper’s own datasets (e.g. Watch_HAR, downloaded manually) and study robustness to sensor noise, missing channels and class imbalance."),
  Bullet("Explainability / error analysis: relate the selected features to the activity confusions of Figure 5."),
  H2("9.4 Conclusion"),
  P(`We re-implemented the feature-selection-for-energy pipeline of Peretti et al. and evaluated it on two real public wrist-worn datasets. With a paper-style random split, LR-RFE reaches ${pc(mA.knee.acc_mean, 1)}% on MHEALTH with ${mA.knee.n_features} of 122 features at an estimated ${mA.energy_saving_pct.toFixed(0)}% lower energy than using all features; with a subject-independent split the same pipeline reaches ${pc(mB.knee.acc_mean, 1)}% with ${mB.knee.n_features} features (${mB.energy_saving_pct.toFixed(0)}% lower energy). On the harder, accelerometer-only WHARF dataset 30 of 61 features are within one point of the full set at about ${(100 * (1 - wA.onept.energy_mean / wA.full.energy_mean)).toFixed(0)}% lower energy. These results support the paper’s message that careful feature selection saves much energy, that the FFT dominates the cost, and that LR-RFE is the stronger selector; they do not reproduce its numbers, because datasets, evaluation protocol and energy measurement differ. The main gap that Phase 2 can address is that accuracy-driven selection ignores energy.`),
);

// 10 REFERENCES
const ref = (t) => P(t, { size: 19 });
add(
  H1("10. References"),
  ref("[1] S. Peretti, C. Contoli, E. Lattanzi, “An Experimental Study on the Energy Efficiency of Feature Selection for Human Activity Recognition with Wrist-worn Devices,” in Proceedings of the International Workshop on Sensor-Based Activity Recognition and Artificial Intelligence (iWOAR), Springer, 2025, pp. 1–15. DOI: 10.1007/978-3-031-80856-2_3. https://ora.uniurb.it/handle/11576/2746891"),
  ref("[2] O. Banos, R. Garcia, A. Saez, “MHEALTH Dataset,” UCI Machine Learning Repository, 2014. https://doi.org/10.24432/C5TW22 (CC BY 4.0). Original file set obtained via the GitHub mirror https://github.com/colebryant/mhealth-classification."),
  ref("[3] O. Banos, R. Garcia, J. A. Holgado, M. Damas, H. Pomares, I. Rojas, A. Saez, C. Villalonga, “mHealthDroid: a novel framework for agile development of mobile health applications,” in Ambient Assisted Living and Daily Activities (IWAAL), 2014."),
  ref("[4] B. Bruno, F. Mastrogiovanni, A. Sgorbissa, “A Public Domain Dataset for ADL Recognition Using Wrist-placed Accelerometers,” in IEEE International Symposium on Robot and Human Interactive Communication (RO-MAN), 2014. Data: https://github.com/centaurresearchgroup/WHARF"),
  ref("[5] F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” Journal of Machine Learning Research, 12, 2011."),
  ref("[6] C. R. Harris et al., “Array programming with NumPy,” Nature, 585, 2020."),
  ref("[7] P. Virtanen et al., “SciPy 1.0: fundamental algorithms for scientific computing in Python,” Nature Methods, 17, 2020."),
  ref("[8] J. D. Hunter, “Matplotlib: A 2D graphics environment,” Computing in Science & Engineering, 9(3), 2007."),
  ref("[9] The pandas development team, “pandas” (software), https://pandas.pydata.org; A. Mueller, “wordcloud” (software), https://github.com/amueller/word_cloud."),
  P("Note: the base paper’s own datasets (Watch_HAR, Ad-hoc DB, RealWorld2016) were not accessed in this implementation (Section 3.2). All code in this project was written by the group; no code from the base paper’s authors or other repositories was used. The public GitHub mirrors above were used only to download data.", { size: 19, italics: true }),
);

const doc = new Document({
  styles: {
    default: {
      document: { run: { font: "Calibri", size: 22 } },
      title: { run: { font: "Calibri", size: 48, bold: true, color: "1A365D" }, paragraph: { spacing: { after: 240 } } },
      heading1: { run: { font: "Calibri", size: 30, bold: true, color: "1A365D" }, paragraph: { spacing: { before: 360, after: 160 }, keepNext: true } },
      heading2: { run: { font: "Calibri", size: 24, bold: true, color: "2B6CB0" }, paragraph: { spacing: { before: 220, after: 110 }, keepNext: true } },
    },
  },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1300, left: 1440, right: 1440 } } },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT, children: [new TextRun({ text: "Phase 1 Report — Energy-Efficient Feature Selection for HAR", size: 16, color: "888888" })] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], size: 18 })] })] }) },
    children,
  }],
});

Packer.toBuffer(doc).then((buffer) => {
  const outDir = path.join(ROOT, "report");
  fs.mkdirSync(outDir, { recursive: true });
  const out = path.join(outDir, "Phase1_Report.docx");
  fs.writeFileSync(out, buffer);
  console.log("Saved", out);
});
