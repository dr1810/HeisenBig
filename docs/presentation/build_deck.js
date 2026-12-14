// Builds docs/presentation/HeisenBig_final_presentation.pptx (12 slides, ~10 min, speaker notes).
// Run: NODE_PATH=<dir with pptxgenjs> SKILL_DIR=<pptx skill dir, for apply_theme.js> node build_deck.js
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");
const { applyTheme } = require(process.env.SKILL_DIR + "/scripts/apply_theme.js");

const REPO = "/Users/dharunr/Desktop/HeisenBig";
const FIG = (f) => path.join(REPO, "docs/figures", f);
const OUT = path.join(REPO, "docs/presentation/HeisenBig_final_presentation.pptx");
const NOTES = [];

const THEME = {
  name: "HeisenBig Plasma",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B1F2A", lt1: "FFFFFF", dk2: "14213D", lt2: "EEF1F6",
    accent1: "E8890C", accent2: "0F766E", accent3: "5B6B8C", accent4: "B4432F",
    accent5: "8FA6C9", accent6: "2F855A", hlink: "0F766E", folHlink: "5B6B8C",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "HeisenBig: Big Data UQ and a physics-informed heat-transport surrogate";
pres.author = "Dharun Ramesh, Seho Kim";
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "DARK",
  background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.0, w: 11.7, h: 1.9, fontSize: 40, bold: true,
      color: C.background1, valign: "bottom", fontFace: THEME.headFontFace }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.1, w: 11.7, h: 2.2, fontSize: 18,
      color: C.accent5, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 28, bold: true, align: "left",
      color: C.text2, valign: "middle", fontFace: THEME.headFontFace }, text: "" } },
  ],
  slideNumber: { x: 12.3, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: HEX.accent3 },
});

function fit(slide, file, x, y, maxW, maxH, alt) {
  const dims = require("child_process").execSync(`sips -g pixelWidth -g pixelHeight "${file}"`).toString();
  const w = +dims.match(/pixelWidth: (\d+)/)[1], h = +dims.match(/pixelHeight: (\d+)/)[1];
  let W = maxW, H = (maxW * h) / w;
  if (H > maxH) { H = maxH; W = (maxH * w) / h; }
  slide.addImage({ path: file, x: x + (maxW - W) / 2, y, w: W, h: H, altText: alt });
  return { W, H };
}
function stat(slide, x, y, w, big, small, color) {
  slide.addText(big, { x, y, w, h: 0.75, fontSize: 30, bold: true, color: color || C.accent1, margin: 0, isTextBox: true,
    fontFace: THEME.headFontFace });
  slide.addText(small, { x, y: y + 0.75, w, h: 0.75, fontSize: 13, color: C.text1, margin: 0, valign: "top", isTextBox: true });
}
function card(slide, x, y, w, h, head, lines, fill) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill || C.background2 }, line: { color: fill || C.background2 },
    rectRadius: 0.08 });
  slide.addText(head, { x: x + 0.25, y: y + 0.15, w: w - 0.5, h: 0.5, fontSize: 18, bold: true, color: C.text2, margin: 0,
    isTextBox: true, fontFace: THEME.headFontFace });
  slide.addText(lines.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < lines.length - 1 } })),
    { x: x + 0.25, y: y + 0.7, w: w - 0.5, h: h - 0.85, fontSize: 16, color: C.text1, valign: "top", paraSpaceAfter: 4,
      margin: 0, isTextBox: true });
}
function content(title, section) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}
function notes(s, text) { s.addNotes(text); NOTES.push(text); }
function caption(s, text, y) {
  s.addText(text, { x: 0.6, y: y || 6.85, w: 11.5, h: 0.35, fontSize: 10, italic: true, color: C.accent3, margin: 0, isTextBox: true });
}

// 1 ---------------------------------------------------------------------------------------
pres.addSection({ title: "Overview" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Overview" });
s.addText("HeisenBig: Big Data uncertainty quantification for nuclear data, and a physics-informed heat-transport surrogate",
  { placeholder: "title" });
s.addText([
  { text: "NYU CS-GY Big Data, Fall 2026 — final project", options: { breakLine: true } },
  { text: "Dharun Ramesh, Seho Kim", options: { breakLine: true } },
  { text: "Spark · Parquet/HDFS · PyTorch · Ray · Monte-Carlo UQ · PINNs" },
], { placeholder: "body" });
notes(s, "Hi, we are Dharun and Seho. Our project asks one question in two settings: how do we keep physics and uncertainty " +
  "honest when the data get big? The first track is the HeisenBig pipeline: uncertainty quantification on evaluated nuclear " +
  "cross sections, which have up to millions of dimensions. The second track is a physics-informed neural network for a " +
  "simplified fusion-plasma heat-transport equation, evaluated at scale with Spark. Everything we show today was measured; " +
  "where something is only a proposal, we say so. (~40 s)");

// 2 ---------------------------------------------------------------------------------------
s = content("Two tracks, one Big Data workflow", "Overview");
card(s, 0.6, 1.6, 5.9, 3.6, "A. Nuclear-data UQ (fission)  — implemented", [
  "ENDF/B-VIII.1 + POINT2025: 558 materials, 5 temperatures",
  "Spark ETL → Parquet/HDFS (152 M rows)",
  "Dimensionality reduction: PCA vs autoencoder (Ray)",
  "Monte-Carlo UQ in the latent space with ENDF covariances",
  "Reactor quantities: k∞, Doppler and void coefficients",
]);
card(s, 6.85, 1.6, 5.9, 3.6, "B. Fusion heat-transport PINN  — implemented", [
  "1-D normalised plasma heat equation, exact solution",
  "Spark-generated Parquet training / evaluation sets",
  "PyTorch PINN vs data-only network, 18-run ablation",
  "Spark distributed inference, cached model per worker",
  "Serial vs Spark scalability, 10⁴ – 10⁷ points",
]);
s.addText("Proposed, not implemented: multi-node cluster runs, transport-code FOM (OpenMC), cylindrical/toroidal plasma geometry, " +
  "experimental plasma data.", { x: 0.6, y: 5.6, w: 12.1, h: 0.6, fontSize: 15, italic: true, color: C.accent4, margin: 0, isTextBox: true });
notes(s, "Here is the map. Track A is the main HeisenBig pipeline: we ETL the whole ENDF library with Spark, compress the " +
  "cross-section curves, and propagate the evaluated uncertainties with Monte-Carlo in the compressed space. Track B reuses " +
  "the same infrastructure for a physics-informed neural network. Both are implemented end to end. The red line lists what " +
  "we did not do: no multi-node cluster, no transport code, no real plasma geometry or data. Keep that in mind for the " +
  "scaling numbers later. (~50 s)");

// 3 ---------------------------------------------------------------------------------------
pres.addSection({ title: "Track A: nuclear-data UQ" });
s = content("Architecture: Spark ETL → compression → latent Monte-Carlo", "Track A: nuclear-data UQ");
const steps = [
  ["1  ETL", "Spark, one task per ENDF/POINT2025 file → long Parquet (HDFS optional)"],
  ["2  Grid", "applyInPandas resampling, 1,758 curves × 20,000 energies"],
  ["3  Compress", "PCA (k = 64) vs masked MLP autoencoder (Ray sweep)"],
  ["4  UQ", "Spark Monte-Carlo, MF=33 covariance prior, paired designs"],
];
steps.forEach(([h, t], i) => {
  const x = 0.6 + i * 3.1;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.6, w: 2.8, h: 2.3, fill: { color: i % 2 ? C.background2 : C.accent5 },
    line: { color: C.accent3 }, rectRadius: 0.08 });
  s.addText(h, { x: x + 0.2, y: 1.75, w: 2.4, h: 0.5, fontSize: 20, bold: true, color: C.text2, margin: 0, isTextBox: true,
    fontFace: THEME.headFontFace });
  s.addText(t, { x: x + 0.2, y: 2.3, w: 2.4, h: 1.5, fontSize: 14, color: C.text1, margin: 0, valign: "top", isTextBox: true });
  if (i < 3) s.addShape(pres.shapes.RIGHT_ARROW, { x: x + 2.83, y: 2.6, w: 0.25, h: 0.3, fill: { color: C.accent1 }, line: { color: C.accent1 } });
});
stat(s, 0.6, 4.4, 3.8, "2,790 files", "4.93 GB of ENDF-6 text, 5 temperatures");
stat(s, 4.75, 4.4, 3.8, "151.8 M rows", "long Parquet table after stage 1");
stat(s, 8.9, 4.4, 3.8, "20,000-dim", "σ(E) per curve on the shared grid");
caption(s, "Measured on a 10-vCPU Docker VM, PySpark 4.3 local mode. Source: AGENTS.md decisions log, docs/experiments_report.md.");
notes(s, "The pipeline has four stages. Spark parses every evaluated file in parallel, one task per file, and writes a tidy " +
  "Parquet table. With five temperatures that is 2,790 files and 4.9 gigabytes of text, turned into 152 million rows. " +
  "Stage two resamples every curve onto one shared energy grid, so each cross section becomes a 20,000-dimensional vector. " +
  "Stage three compresses those vectors, and stage four runs Monte-Carlo uncertainty propagation with Spark, using the " +
  "covariance data that the evaluators publish. (~55 s)");

// 4 ---------------------------------------------------------------------------------------
s = content("Spark at scale: the ETL scales until file skew dominates", "Track A: nuclear-data UQ");
fit(s, FIG("scale_spark.png"), 0.6, 1.4, 8.0, 4.9, "Stage 1 ETL strong scaling and throughput");
stat(s, 9.0, 1.5, 3.7, "4.37×", "speed-up on 8 cores (1.87× / 3.17× on 2 / 4)");
stat(s, 9.0, 3.1, 3.7, "556 s", "stage 1 for all 151.8 M rows (stage 2: 264 s)");
stat(s, 9.0, 4.7, 3.7, "4.43×", "on 10 cores: one task per file, largest files set the tail", C.accent4);
caption(s, "Strong scaling of stage 1 at 293.6 K. Memory fix: Parquet reader batch 256 rows for 20,000-value arrays.");
notes(s, "Does it scale? Stage one reaches 4.4 times on 8 cores, then flattens. The reason is skew: we use one task per file, " +
  "and a few uranium and plutonium files are much larger than the rest, so they set the tail. The second lesson was memory: " +
  "with 20,000-element arrays per row, Spark's default Parquet batch of 4,096 rows needs 650 megabytes per task and crashed " +
  "the executor, so we cut the batch to 256 rows. (~45 s)");

// 5 ---------------------------------------------------------------------------------------
s = content("Dimensionality reduction: PCA beats the deep autoencoder", "Track A: nuclear-data UQ");
fit(s, FIG("library_pass.png"), 0.6, 1.4, 8.4, 3.6, "Library-wide reproduction of evaluated uncertainty by PCA and AE");
stat(s, 9.3, 1.5, 3.5, "92.4 %", "of 1,682 uncertain QoIs reproduced by PCA k = 64");
stat(s, 9.3, 3.1, 3.5, "28.8 %", "by the autoencoder k = 8", C.accent4);
s.addText([
  { text: "312× smaller representation (20,000 → 64) keeps the uncertainty of held-out curves too (92.2 %).", options: { bullet: true, breakLine: true } },
  { text: "Deep compression is reported as a negative result: PCA wins on reconstruction, k∞ bias and library UQ.", options: { bullet: true } },
], { x: 0.6, y: 5.25, w: 12.1, h: 1.3, fontSize: 15, color: C.text1, margin: 0, paraSpaceAfter: 6, isTextBox: true });
caption(s, "Reproduced = correlation ≥ 0.9 and std ratio within ±10 % vs full-space Monte-Carlo, 3-group flux-weighted σ of every curve.");
notes(s, "The dimensionality-reduction result surprised us. We compared PCA with a masked autoencoder trained with Ray. " +
  "The test is strict: for every one of 1,682 uncertain quantities in the library, perturb in the compressed space and check " +
  "that we get the same uncertainty as perturbing the full 20,000-dimensional curve. PCA with 64 components passes 92 percent, " +
  "including curves it never saw. The autoencoder passes 29 percent, because its encoder is unstable under small perturbations. " +
  "So for this data, a linear latent space is enough, and we report deep compression as a negative result. (~60 s)");

// 6 ---------------------------------------------------------------------------------------
s = content("Uncertainty quantification with evaluated covariances", "Track A: nuclear-data UQ");
fit(s, FIG("mf33_paired.png"), 0.6, 1.4, 7.6, 3.4, "Paired Monte-Carlo: full space vs PCA latent space");
stat(s, 8.6, 1.5, 4.1, "±0.752 %", "k∞ from ENDF MF=33/31 covariances (MC = first order)");
stat(s, 8.6, 3.1, 4.1, "corr 0.92–0.94", "PCA latent vs full-space Δk, slope ≈ 1 (AE: 0.27–0.37)");
s.addText([
  { text: "Doppler coefficient α_D = −2.70 ± 0.022 pcm/K; void α_V = −62.2 ± 1.3 pcm/%void (2,000 paired samples).", options: { bullet: true, breakLine: true } },
  { text: "Variance owners: U-238 capture (resonances), U-235 ν̄ and fission; the model form changes α_D 4× — more than the data.", options: { bullet: true } },
], { x: 0.6, y: 5.15, w: 12.1, h: 1.4, fontSize: 15, color: C.text1, margin: 0, paraSpaceAfter: 6, isTextBox: true });
caption(s, "Proxy figures of merit (infinite-medium k∞, balance model); no transport solve — see limitations.");
notes(s, "For uncertainty quantification we sample log-normal multipliers from the evaluators' own covariance files. " +
  "The reactor multiplication factor gets a 0.75 percent uncertainty, and the first-order sandwich rule agrees with Monte-Carlo. " +
  "In a paired design, the PCA latent space tracks the full-space result with correlation above 0.9. For safety coefficients, " +
  "the Doppler coefficient comes out at minus 2.70 plus or minus 0.02 pcm per kelvin. The honest caveat: these are proxy " +
  "models, not a transport code, and changing the model changes the Doppler coefficient four times more than the nuclear " +
  "data do. (~60 s)");

// 7 ---------------------------------------------------------------------------------------
pres.addSection({ title: "Track B: fusion PINN" });
s = content("Track B: a physics-informed plasma heat-transport surrogate", "Track B: fusion PINN");
s.addText([
  { text: "∂T/∂t = χ ∂²T/∂x² + S(x,t),  x, t ∈ [0,1]", options: { bold: true, breakLine: true } },
  { text: "T(x,0) = sin πx,  T(0,t) = T(1,t) = 0,  χ = 0.1", options: { breakLine: true } },
  { text: "Exact: T* = e^(−t) sin πx  ⇒  S = (χπ² − 1) e^(−t) sin πx", options: { breakLine: true } },
], { x: 0.6, y: 1.45, w: 6.3, h: 1.6, fontSize: 17, color: C.text2, margin: 0, isTextBox: true });
s.addText([
  { text: "MLP 2 → 4×64 tanh → 1, Xavier init, autograd derivatives", options: { bullet: true, breakLine: true } },
  { text: "L = λ_pde·r² + λ_ic + λ_bc + λ_data;  r = T_t − χT_xx − S", options: { bullet: true, breakLine: true } },
  { text: "Baseline: same network, seed, data, steps — only λ_pde = 0", options: { bullet: true, breakLine: true } },
  { text: "Educational, normalised slab surrogate — not a validated fusion-plasma model", options: { bullet: true, bold: true } },
], { x: 0.6, y: 3.2, w: 6.3, h: 2.6, fontSize: 15, color: C.text1, margin: 0, paraSpaceAfter: 6, isTextBox: true });
fit(s, FIG("pinn_exact_field.png"), 7.1, 1.6, 5.7, 3.6, "Analytical temperature field, profiles and source");
caption(s, "Manufactured solution verified three ways (analytic, finite differences, autograd): residual < 1e-12.");
notes(s, "Track B. Radial heat transport in a tokamak is a diffusion equation with heating. We keep only that core: a " +
  "one-dimensional, normalised slab with constant diffusivity and a source. We choose the exact solution first and derive " +
  "the source, so we know the right answer everywhere. The network takes x and t and predicts temperature; automatic " +
  "differentiation gives the derivatives for the PDE residual. The baseline is identical except it ignores the physics term. " +
  "And to be clear: this is an educational surrogate, not a validated plasma model. (~55 s)");

// 8 ---------------------------------------------------------------------------------------
s = content("Physics buys accuracy — and extrapolation", "Track B: fusion PINN");
fit(s, FIG("pinn_fields_extrap_t05.png"), 0.6, 1.35, 8.6, 3.8, "Ground truth, predictions and errors with labels only for t ≤ 0.5");
stat(s, 9.5, 1.4, 3.3, "15×", "lower grid rel. L2: 1.0e-3 → 6.5e-5 (labels everywhere)");
stat(s, 9.5, 3.0, 3.3, "0.48 → 4.9e-5", "rel. L2 when labels stop at t = 0.5", C.accent2);
stat(s, 9.5, 4.6, 3.3, "60×", "lower PDE residual RMS (2.0e-2 → 3.4e-4)");
caption(s, "Phase 2 runs: seed 0, 3,000 epochs, held-out 201 × 101 grid. Figure: ablation seed 0, Spark-evaluated grid.", 6.9);
notes(s, "Here is the core result. With 256 labelled points spread over the whole domain, the plain network already does " +
  "well, about 0.1 percent error, but the PINN is 15 times more accurate and its PDE residual is 60 times smaller. The " +
  "striking case is extrapolation: if the labels stop at t equals one half, the data-only network fails, with the wrong sign " +
  "at the end — that's the dark band in the second panel. The PINN is unaffected, because the equation, initial and boundary " +
  "conditions pin down the solution where there are no data. (~55 s)");

// 9 ---------------------------------------------------------------------------------------
s = content("Ablation: physics weight × 3 seeds, fixed compute budget", "Track B: fusion PINN");
const hdr = (t) => ({ text: t, options: { bold: true, color: HEX.lt1, fill: { color: HEX.dk2 } } });
const rows = [
  [hdr("Matched epoch (val rel. L2)"), hdr("data-only"), hdr("PINN λ=0.1"), hdr("PINN λ=1")],
  ["Whole domain, epoch 450 (n=3)", "6.9e-3 ± 3.1e-3", "9.6e-3 ± 7.3e-3", "1.2e-2 ± 6.6e-3"],
  ["Whole domain, epoch 1650", "1.73e-3 ± 7.9e-5", "2.45e-4 ± 5.0e-5", "3.02e-4 ± 6.3e-5 (n=2)"],
  ["Labels t ≤ 0.5, epoch 450 (n=3)", "0.56 ± 0.17", "4.9e-3 ± 3.0e-3", "5.7e-3 ± 4.0e-3"],
  ["Labels t ≤ 0.5, epoch 1775", "0.48 ± 0.14", "2.4e-4 ± 1.0e-4", "1.19e-4 ± 2.1e-5 (n=2)"],
];
s.addTable(rows, { x: 0.6, y: 1.45, w: 7.3, colW: [2.5, 1.55, 1.55, 1.7], fontSize: 12, color: HEX.dk1,
  border: { type: "solid", pt: 0.5, color: "C7CEDB" }, fill: { color: HEX.lt1 }, rowH: 0.5 });
fit(s, FIG("pinn_ablation_training.png"), 8.2, 1.45, 4.6, 3.6, "Ablation convergence per seed");
s.addText([
  { text: "40-min budget per run: λ=1 runs stopped at 1,658–1,821 epochs; two seed-2 runs interrupted at 450 for the deadline.", options: { bullet: true, breakLine: true } },
  { text: "No PINN run converged — losses still falling. Early on (epoch 450) data-only was slightly ahead.", options: { bullet: true } },
], { x: 0.6, y: 4.3, w: 7.3, h: 1.9, fontSize: 14, color: C.text1, margin: 0, paraSpaceAfter: 6, isTextBox: true });
caption(s, "Mean ± std over seeds of validation rel. L2 at the highest common epoch. Final-checkpoint table: docs/fusion_pinn_report.md §9.2.");
notes(s, "We repeated this with three seeds and two physics weights, under a fixed compute budget, and we did not get to " +
  "finish every run, so we compare at matched epochs. Two honest observations. First, the physics term is not free early on: " +
  "at epoch 450 the data-only network was slightly ahead on the full domain. Second, by epoch 1650 both PINN weights are six " +
  "to seven times better, and on the extrapolation task two to four thousand times better. The stronger physics weight gives " +
  "a four times lower residual, but with two or three seeds and unconverged runs we cannot separate the two weights on " +
  "accuracy. (~60 s)");

// 10 --------------------------------------------------------------------------------------
pres.addSection({ title: "Spark evaluation" });
s = content("Spark evaluation: inference only, model cached per worker", "Spark evaluation");
fit(s, FIG("pinn_workflow.png"), 0.6, 1.35, 12.1, 3.2, "Data, training and Spark evaluation workflow");
card(s, 0.6, 4.75, 5.9, 1.95, "Design", [
  "Broadcast checkpoint bytes; one load per model per worker (SHA-1 cache)",
  "mapInPandas over Arrow batches of 65,536 · only aggregates reach the driver",
]);
card(s, 6.85, 4.75, 5.9, 1.95, "Verified", [
  "Spark = serial to 1e-6 for 1, 3, 8 partitions",
  "Loads counted: 1 per core cold, 0 when warm",
]);
notes(s, "On the Big Data side of Track B, Spark never trains. Models are trained once; Spark does inference and evaluation " +
  "on independent partitions. The checkpoint is broadcast, and each Python worker loads it once and caches it — we count " +
  "the loads with an accumulator, and it is exactly one per core, zero on repeat jobs. Inference is vectorised over Arrow " +
  "batches, and the metrics are Spark aggregations, so the point data never reach the driver. Distributed and serial " +
  "metrics agree to one part in a million, whatever the partitioning. (~50 s)");

// 11 --------------------------------------------------------------------------------------
s = content("Scalability: Spark's fixed cost vs one multi-core machine", "Spark evaluation");
fit(s, FIG("pinn_bench_throughput.png"), 0.6, 1.35, 12.1, 3.4, "Throughput vs size and strong scaling");
stat(s, 0.6, 4.95, 3.8, "15.8 s", "Spark local[*], 10⁷ points + residual (serial: 39.6 s on 1 thread)");
stat(s, 4.75, 4.95, 3.8, "12.9 s", "serial PyTorch, 10 threads — still the fastest here", C.accent4);
stat(s, 8.9, 4.95, 3.8, "~7 s", "Spark cold overhead (session + scan + workers); 2.7× on 8 cores");
notes(s, "And the honest scalability result. On one ten-core machine, multi-threaded PyTorch beats Spark at every size we " +
  "measured, up to ten million points. Spark pays about seven seconds to start and about half a second per job. It overtakes " +
  "single-threaded inference only at ten million points — two and a half times faster with the residual. Strong scaling " +
  "reaches 2.7 times on 8 cores, then the JVM, Arrow serialisation and the host compete for the same cores. What Spark buys " +
  "is a path that would run unchanged on a cluster, which we did not have. (~55 s)");

// 12 --------------------------------------------------------------------------------------
pres.addSection({ title: "Conclusion" });
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Conclusion" });
s.addText("Conclusions and limitations", { placeholder: "title" });
s.addText([
  { text: "Spark makes 152 M rows of nuclear data and 10⁷-point evaluations routine and exactly reproducible.", options: { bullet: true, breakLine: true, color: C.background1 } },
  { text: "A 64-dim PCA latent space carries the evaluated uncertainty of 92 % of library QoIs; deep AE does not.", options: { bullet: true, breakLine: true, color: C.background1 } },
  { text: "Physics constraints give the PINN 15× accuracy and correct extrapolation where data stop.", options: { bullet: true, breakLine: true, color: C.background1 } },
  { text: "Limits: proxy reactor models, educational plasma surrogate, single machine, few seeds, unconverged ablation runs.", options: { bullet: true, breakLine: true, color: C.background1 } },
  { text: "Next: multi-node runs, transport-code FOM, cylindrical geometry with χ(ρ,T), real plasma profiles.", options: { bullet: true, color: C.background1 } },
], { placeholder: "body", fontSize: 18, color: C.background1, paraSpaceAfter: 8 });
notes(s, "To wrap up. Spark made a 150-million-row nuclear-data pipeline and ten-million-point evaluations routine and " +
  "reproducible, with results that do not depend on partitioning. A linear 64-dimensional latent space is enough to carry " +
  "the evaluated uncertainties; the deep autoencoder was not. And physics constraints made the PINN both more accurate and " +
  "able to extrapolate. The limits are real: proxy models, an educational surrogate, one machine, and a short compute budget. " +
  "Next steps would be a real cluster, a transport code, and realistic plasma geometry and data. Thank you — questions? (~50 s)");

(async () => {
  fs.mkdirSync(path.dirname(OUT), { recursive: true });
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  const md = ["# HeisenBig final presentation — speaker script", "",
    "Deck: `docs/presentation/HeisenBig_final_presentation.pptx` (12 slides, target 10 minutes). " +
    "All numbers are measured results from this repository; sources are cited on each slide.", ""];
  const titles = ["Title", "Two tracks, one Big Data workflow", "Architecture: Spark ETL → compression → latent Monte-Carlo",
    "Spark at scale", "Dimensionality reduction: PCA vs autoencoder", "Uncertainty quantification",
    "Track B: physics-informed surrogate", "Physics buys accuracy and extrapolation", "Ablation under a compute budget",
    "Spark distributed evaluation", "Scalability", "Conclusions and limitations"];
  NOTES.forEach((n, i) => md.push(`## Slide ${i + 1} — ${titles[i]}`, "", n, ""));
  fs.writeFileSync(path.join(REPO, "docs/presentation/presentation_script.md"), md.join("\n"));
  console.log("wrote", OUT);
})();
