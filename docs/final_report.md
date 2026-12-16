---
title: "HeisenBig: Higher-Dimensionality Uncertainty Quantification in Nuclear Reactor Physics"
subtitle: "NYU CS-GY 6513 Big Data, Fall 2026 — Final Project Report"
author: "Dharun Ramesh (dr4075), Seho Kim (sk13811)"
date: "December 2026"
---

# HeisenBig: Higher-Dimensionality Uncertainty Quantification in Nuclear Reactor Physics

*NYU CS-GY 6513 Big Data, Fall 2026 — Final Project Report*

**Team members**
- Dharun Ramesh (NetID: dr4075)
- Seho Kim (NetID: sk13811)

> **The complete project is on GitHub: <https://github.com/dr1810/HeisenBig>**
>
> The repository contains:
> - all source code (`src/heisenbig/`), tests, notebooks and scripts;
> - the Docker environment;
> - this report and the detailed reports in `docs/`;
> - the final presentation in `docs/presentation/`.
>
> The raw nuclear data are not committed. They are downloaded by the scripts in `scripts/`
> (see Section 12).

## Abstract

Evaluated nuclear cross sections are tabulated on very fine energy grids. If every energy point
is treated as an independent uncertain input, uncertainty quantification (UQ) for a reactor
becomes a problem with millions of dimensions. We built a four-stage Big Data pipeline for this
problem:
1. Spark ETL of the whole ENDF/B-VIII.1 neutron library into Parquet;
2. compression of every cross-section curve into a small latent space (PCA, and an autoencoder
   trained with Ray);
3. Monte-Carlo UQ with Spark, both in the full space and in the latent space;
4. analysis of how a local change ("+0.5 % at energy E") propagates to safety-relevant
   quantities.

At full scale the pipeline turns 2,790 files (4.93 GB of text, five temperatures) into
151.8 M rows in one Spark job of about 9 minutes on a 10-core, 12 GB laptop VM.

The main findings are:
- **The latent space works for propagation.** A 64-dimensional PCA space per curve (312× fewer
  numbers than the 20,000-point grid) carries the evaluated covariance uncertainty of
  **92 %** of 1,682 uncertain library quantities. Curves it was never fitted on do equally well.
- **Deep compression is a negative result.** The autoencoder reaches 29 % on the same test and
  costs a 36-minute Ray sweep, against under 1 s for PCA.
- **The physics results are plausible.** The k∞ uncertainty from the evaluated covariances is
  0.5–0.75 % (500–750 pcm), depending on the model. The Doppler and void coefficients have
  data uncertainties of only 0.8 % and 2.1 %, because the data errors cancel between reactor
  states. The choice of physics model changes the same coefficients by factors, and flips the
  sign of the void coefficient.
- **The latent space has limits.** It has the energy resolution of only 3–6 groups, so
  energy-resolved sensitivities must be computed in full space.

A second track applies the same infrastructure to a physics-informed neural network (PINN) for
a simplified fusion-plasma heat equation. Physics constraints make it 15× more accurate than a
data-only network, and they let it extrapolate where the data-only network fails. Spark
evaluation matches serial evaluation to 10⁻⁶. On one machine, however, multi-threaded PyTorch
is faster than Spark.

---

## 1. Introduction

### 1.1 Problem

A **cross section** σ(E) measures how likely a neutron of energy E is to react with a nucleus
(fission, capture, scattering). It is not smooth. In the **resonance region**, roughly 1 eV to
tens of keV for uranium, σ(E) has thousands of narrow peaks spanning three to four orders of
magnitude. Reactor design depends on these data, and they are uncertain. The evaluators publish
their uncertainties as covariance matrices.

The engineering question from our proposal is:

> *"If our cross-section data are off by 0.5 % at a certain energy, how much does that change
> the safety margins and the reactor power?"*

Answering it honestly means treating every energy point as an uncertain input. A single
reconstructed curve can have more than a million points (U-238 capture at 0 K: 1.79 M), and the
library has thousands of curves. This dimensionality is the Big Data problem.

### 1.2 Approach and project questions

Our hypothesis was that the curves have a compact structure. If they do, we can (a) compress
them into a low-dimensional latent space, (b) run Monte-Carlo UQ in that space, and (c) still get
the same answer as in the full space. The pipeline from the proposal is:

```
[1] ENDF → Spark ETL → Parquet  →  [2] compression (PCA / Ray autoencoder)
      →  [3] latent-space Monte-Carlo UQ (Spark)  →  [4] analysis of safety quantities
```

We set ourselves four questions:
- **Q1 (Big Data):** Can the pipeline process the whole library, at several temperatures, with
  reproducible results? Where does it stop scaling?
- **Q2 (compression):** Does a compact latent space keep the information that UQ needs? Is a
  deep (non-linear) model better than a linear one?
- **Q3 (UQ):** How large is the uncertainty of the reactor's multiplication factor k∞, and which
  data drive it?
- **Q4 (safety):** What does "+0.5 % at energy E" do to k∞? How uncertain are the safety
  feedback coefficients (Doppler and void)?

A second track (Section 8) reuses the same infrastructure for a physics-informed neural
network.

---

## 2. Background

**ENDF/B-VIII.1** is the current US evaluated nuclear data library. Its neutron sublibrary has
558 materials in the fixed-width ENDF-6 text format. Each file is split into "files" (MF, the
data type) and "sections" (MT, the reaction). This project uses:
- MF=3 for cross sections, and MF=1 for ν̄, the mean number of neutrons per fission;
- MT 1 (total), MT 2 (elastic), MT 18 (fission) and MT 102 (radiative capture);
- MF=33 and MF=31 for the covariances of cross sections and of ν̄.

**Resonances are stored as parameters, not points.** In the resonance region, MF=3 holds only a
smooth background, and the resonances are stored as parameters in MF=2. Turning the parameters
into σ(E) requires resonance reconstruction and Doppler broadening, as done by NJOY or PREPRO.
NNDC distributes the result as **POINT2025**: the same evaluation, reconstructed, Doppler-broadened
at 0, 293.6, 600, 900 and 1200 K, and stored as lin-lin tables.

**The quantity of interest** is k∞, the infinite-medium multiplication factor of a homogenised
cell of 4 % enriched UO₂ and water:

  k∞ = Σ N ν̄ ⟨σ_f⟩ / Σ N (⟨σ_f⟩ + ⟨σ_c⟩),

where N are number densities and ⟨·⟩ are averages weighted by the neutron flux spectrum.
Reactivity is ρ = 1 − 1/k, measured in pcm (10⁻⁵). We use three flux models, called figures of
merit (FOM), of increasing realism. Section 5.5 defines them.

**Safety coefficients** are the reactivity change per unit change of the reactor state:
- the **Doppler coefficient** α_D, per kelvin of fuel temperature;
- the **void coefficient** α_V, per % of water density lost.

Both must be negative for a self-limiting reactor.

---

## 3. Data

| Dataset | Content | Size |
|---|---|---|
| ENDF/B-VIII.1 neutrons | 558 ENDF-6 files: MF=3 cross sections, MF=1 ν̄, MF=33/31 covariances | 1.3 GB text |
| POINT2025, 293.6 K | 558 pointwise files, resonances reconstructed | 0.7 GB text → 21.0 M rows |
| POINT2025, five temperatures | 0, 293.6, 600, 900, 1200 K; 2,790 files | **4.93 GB** text → **151.8 M rows** |

We use four reactions (MT 1/2/18/102) of all 558 materials: **1,758 curves per temperature**.

**Sparse vs dense data.** The table compares the two forms at 293.6 K.

| | ENDF MF=3 | POINT2025 293.6 K |
|---|---|---|
| tabulated points (long rows) | 0.54 M | **21.0 M** (39×) |
| points per curve, median / max | 97 / 41,080 | 4,255 / 273,142 |
| exact zeros on the 20,000-point grid | 49.5 % | 0.1 % |
| k∞ from the original curves | 0.664 | **1.005** |

In MF=3, U-235 fission is exactly 0 from 10⁻⁵ eV to 2.24 keV, because the resonances are in MF=2.
So a k∞ from MF=3 has no physical meaning. **Every physics result in this report uses POINT2025.**
MF=3 was used for the first, thin end-to-end pipeline.

![Same curves from ENDF MF=3 and POINT2025](figures/endf_vs_point2025_curves.png)

**Data quality issues found:**
- **Parser crashes.** 53 POINT2025 files crash the `endf` parser (v0.1.12) on unresolved-resonance
  MF=2 records. We never use MF=2, so we drop it before parsing. All 558 files then parse.
- **Lost covariance values.** The parser silently drops the last pairs of LB=1 covariance
  records, so we wrote our own MF=31/33 reader.
- **Invalid covariances.** The O-16 and Li-6 elastic covariances in ENDF/B-VIII.1 have
  correlations up to 2 × 10⁶. We mark them invalid instead of "repairing" them.
- **Missing covariances.** ENDF/B-VIII.1 has no usable covariances for 341 of the 558 materials.

---

## 4. System architecture

### 4.1 Pipeline

```
 ENDF / POINT2025 text files (558 per temperature, up to 4.9 GB)
        │  stage 1 (etl.py): Spark RDD, one task per file → arrays per curve → posexplode
        ▼
 xs_long  (Parquet, partitioned by nuclide; 21 M rows per temperature, 152 M for five)
        │  stage 2a (grid.py): groupBy(nuclide, MT, T).applyInPandas → bin averages, 20,000-point grid
        ▼
 xs_wide  (Parquet, one row per curve, σ as array<double>; 281 MB per temperature)
        │  stage 2b: PCA fit on the driver (sklearn)  |  autoencoder sweep with Ray (spawned process)
        ▼
 models   (broadcast to Spark workers)
        │  stage 3  (uq.py, coefficients.py): one Spark task per batch of MC samples
        │  stage 3c (library_uq.py):          groupBy(nuclide).applyInPandas, 558 tasks
        │  stage 4  (sensitivity.py):         one Spark task per (input, 25 energy bins), 96 tasks
        ▼
 summaries (JSON) + sample/stat Parquet  →  notebooks, figures, this report
```

### 4.2 Technology stack and where the work runs

The environment is one Docker image, shared by the team. It pins Python 3.12, PySpark 4.3 in
local mode, OpenJDK 17, PyTorch 2.15 (CPU), Ray 2.60, scikit-learn and the `endf` package. An
optional HDFS service runs in Docker Compose.

| Component | Work | Why there |
|---|---|---|
| Spark tasks | parsing, resampling, MC sampling, library UQ, sensitivities, coefficients | parallel over files, curves, nuclides or sample batches |
| Spark driver | PCA fit, one temperature slice at a time, summaries | the wide matrix is small (281 MB per temperature) |
| Ray, in a spawned child process | autoencoder training sweep, one task per latent size k | few, long, stateful jobs; must not share a process with Spark's Py4J |
| Parquet (local FS or HDFS) | `xs_long`, `xs_wide`, MC samples, library statistics | columnar, compressed, re-readable by every stage |
| Local files | JSON summaries, models, figures | small artifacts |

### 4.3 Data model

- **Long table** (`xs_long`): one row per tabulated point, with the columns
  `(za, nuclide, mat, mt, reaction, temperature_k, energy_ev, xs_barn, interp_law, source, idx)`.
  It is partitioned by nuclide.
  - ENDF repeats an energy at discontinuities, so an explicit `idx` column keeps the original
    point order.
  - `interp_law` keeps the ENDF interpolation law, so the original curve can be rebuilt exactly.
- **Wide table** (`xs_wide`): one row per curve. σ is stored as one `array<double>` column of
  length 20,000, not as 20,000 columns. The grid is stored once, in `xs_wide_grid.json`.
- **Outputs are named by their configuration** (prior, FOM, tag), so each stage can be re-run
  alone without overwriting earlier results.

### 4.4 Design principles

1. **Coarse Python→JVM boundary.** A stage-1 task parses one file and emits one record per curve,
   holding the arrays. Spark explodes them on the JVM side. This avoids creating millions of
   Python `Row` objects.
2. **The unit of parallelism follows the step:** a file for parsing, a curve for resampling, a
   nuclide for library UQ, a batch of samples for Monte Carlo.
3. **Reproducible randomness.** Each MC batch is seeded by (seed, method, batch id), never by
   partition or worker. Results are identical with 4 or 10 partitions, and on local disk or HDFS.
4. **Paired comparisons.** Under the physical prior, every method uses the same random draws.
   Latent and full space can therefore be compared sample by sample.
5. **Failures are data.** Each file is parsed in its own `try` block, errors go to
   `etl_errors.json`, and the job continues. Invalid covariance blocks are reported, not repaired.

### 4.5 Proposal vs implementation

| Proposal | Implemented |
|---|---|
| HDFS/Parquet storage | Parquet everywhere. HDFS works (`--hdfs`) and gives identical results; local FS is the default. |
| Spark ETL | Yes: one job for one or five temperatures. |
| Distributed PyTorch / Ray for non-linear reduction | Yes: masked MLP autoencoder, Ray sweep over k. A linear PCA baseline was added and won. |
| Spark Monte-Carlo UQ in latent space | Yes: full and latent space, synthetic and evaluated (MF=33/31) priors. |
| Final analysis of safety margins | Yes: energy-resolved sensitivities, Doppler and void coefficients. |
| Cluster deployment | Not done: all measurements are on one 10-core VM (Section 7.4). |

---

## 5. Methods

### 5.1 Stage 1 — ETL

- `etl.run_etl` takes a list of directories, one per temperature, and parallelises over file
  paths.
- Each task reads one file and drops MF=2. It then extracts MF=3 (and the ν̄ data of MF=1) with
  the `endf` package, and returns one record per curve.
- Spark `posexplode`s the records into the long table and writes Parquet partitioned by nuclide.
- POINT2025 file names (`ZA092235`) are mapped to ENDF names (`U235`), so both sources join
  one-to-one. The temperature comes from MF=1/MT=451.

### 5.2 Stage 2a — resampling onto a shared grid

- Every curve is resampled onto one log-uniform grid from 10⁻⁵ eV to 20 MeV with N = 20,000
  points.
- For dense data we use **exact bin averages**: the lin-lin integral over each bin, with edges at
  the geometric midpoints. Point sampling aliases narrow resonances. Against a 400,000-point
  reference, the one-group U-238 capture error is +4.4 % at N = 2,000 with point sampling,
  but ≤ 0.02 % at every N with bin averages.
- The work runs as `groupBy(nuclide, mt, temperature_k).applyInPandas`. The features are
  log₁₀(σ + 10⁻¹⁰).

### 5.3 Stage 2b — compression

- **PCA**: scikit-learn, fitted on the driver, k ≤ 64. It needs under 1 s on the
  1,758 × 20,000 matrix.
- **Masked autoencoder**:
  - architecture: MLP 2N → 512 → 256 → k → 256 → 512 → 2N, about 41 M parameters at N = 20,000;
  - input: standardised log σ plus a presence mask for exact zeros;
  - loss: BCE on the mask plus MSE on the log values;
  - training: AdamW with a OneCycle schedule, 150 epochs;
  - Ray sweep over k, one task per k, in a spawned process. It takes 36 min for k ∈ {8, 32}.
- **Fair comparison**: a shared 80/20 split of curves, with the reactor nuclides kept in
  training. Every compressor is evaluated on the same held-out curves.
- **Metrics**:
  - relative L2 on the grid, for shape;
  - **collapse error** |⟨σ̂⟩ − ⟨σ⟩|/⟨σ⟩, for what k∞ actually sees.

### 5.4 Stage 3 — Monte-Carlo UQ

- **Prior.** The evaluated relative covariances come from MF=33 (cross sections) and MF=31 (ν̄).
  Cross-reaction and cross-material blocks are included.
  - We parse the ENDF formats LB 1, 2, 5, 6 and 8 ourselves.
  - Each parameter's blocks are expanded onto the union of its group boundaries: 1,763 groups
    for the reactor prior.
- **Sampling.** Multipliers are log-normal: ln m ~ N(−diag Σ/2, Σ) with Σ = ln(1 + C), so
  E[m] = 1 and Cov(m) = C exactly.
- **Full-space MC.** The multipliers are applied to the original curves.
- **Latent MC, anchored.** The perturbed curve is encoded and decoded, and only the latent
  *change* is applied to the original curve:
  log σ = log σ_orig + g(z₀ + δ) − g(z₀).
  This removes the compression bias from the mean (Section 6.3).
- **Distribution.** One Spark task per batch of samples. Each task is capped at 4 × 10⁶ values
  (samples × rows × N), and seeds are per batch.
- **Validation.** Every MC result is checked against the first-order "sandwich" rule
  σ²(k) ≈ SᵀCS, where S are finite-difference sensitivities.

### 5.5 Figures of merit

| FOM | Flux | Sees | Used for |
|---|---|---|---|
| `dilute` | fixed analytic spectrum (Maxwellian + 1/E + Watt) | curve integrals only | first experiments |
| `shielded` | fixed spectrum × narrow-resonance self-shielding Σ_ref/Σ_t (0.625 eV–1 MeV) | resonance shapes | UQ, Doppler |
| `balance` | infinite-medium slowing-down balance: a Watt source; per-bin absorption 1 − exp(−Σ_aΣ_p/(ξΣ_pΣ_t)Δu); thermal absorption of survivors | shapes, and a spectrum that responds to moderation | safety coefficients |

All three are proxies, not transport calculations. Section 9.3 discusses what that means.

### 5.6 Stage 4 — energy-resolved sensitivity

- For each reactor row and for ν̄, σ is raised by +0.5 % in one of 300 log-uniform energy bins.
  The sensitivity is S(bin) = Δln k∞ / 0.005.
- This is done both in full space and through the latent space.
- Spark runs one task per (input, chunk of 25 bins): 96 tasks, 12–18 s per FOM.
- Check: the sum over bins equals the response to a uniform +0.5 % on the whole row, within 0.4 %.

### 5.7 Safety coefficients

- **States.** α_D uses fuel cross sections at 600 K → 900 K. α_V uses a water density reduced
  by 10 %. The moderator stays at 293.6 K.
- **Prior.** MF=33/31 for U-235/U-238 fission, capture and ν̄, H-1/O-16 capture, and H-1
  elastic scattering.
- **Sampling.** 2,000 paired samples. Each draw is applied to all three states, so the
  coefficients are computed sample by sample.
- **Spark.** One task per 50 samples.

---

## 6. Results — nuclear-data UQ (Track A)

### 6.1 Compression: PCA beats the autoencoder (Q2)

Held-out curves, POINT2025 293.6 K:

| Compressor | L2 median | collapse median | training time |
|---|---|---|---|
| PCA k=8 | 0.32 | 0.137 | < 1 s |
| **PCA k=32** | **0.24** | **0.083** | < 1 s |
| AE k=8 | 0.34 | 0.132 | 723 s |
| AE k=32 | 0.33 | 0.109 | 733 s |

- **On sparse MF=3 data, the autoencoder won** (L2 0.21 vs 0.32 for PCA k=64). Its mask head
  models the cliffs from 49.5 % exact zeros.
- **On dense data that advantage is gone** (0.1 % zeros). PCA is more accurate, and about 1,000×
  cheaper to train.

![PCA vs autoencoder on both data forms](figures/endf_vs_point2025_compressors.png)

### 6.2 A hidden bias: compression in log space (Q2)

**Problem.** A low-rank model of log σ returns roughly the *geometric* mean of a resonance comb.
Reaction rates depend on the *arithmetic* mean (Jensen's inequality).

**Effect.**
- U-238 capture, the main loss of neutrons in the resonance region, drops from ⟨σ_c⟩ = 6.94 b
  to 1.94 b with PCA k=64 and to 0.87 b with the AE.
- The reconstructed k∞ is 1.54 (PCA) and 1.75 (AE), instead of 1.005.
- The L2 metric hid this. We added the collapse error to every pipeline output because of it.

**What fixes it.**
- Storing each curve's exact mean over the resonance window as one extra latent coordinate
  removes the integral bias: collapse error 0.005, k∞ 0.997 at k=64.
- This variant also has the best shape error (0.205).
- Compressing linear σ instead of log σ also fixes the integral, but it gives worse shapes. Its
  latent space also carries only 19 % of the true k∞ spread.

![Resonance-window variants vs k](figures/rrr_linear_metrics.png)

### 6.3 Anchored latent Monte Carlo

Anchoring (Section 5.4) uses the latent space only for perturbation *directions*. It moves every
latent MC mean to within 3 × 10⁻⁴ of the true nominal k∞. Examples: PCA 1.5382 → 1.0048, AE
1.7506 → 1.0049, against 1.0049 in full space. All further latent results are anchored.

### 6.4 How uncertain is k∞, and who owns the uncertainty? (Q3)

**Evaluated covariances, 2,000 samples:**

| FOM | first order | Monte Carlo | top contributors (share of variance) |
|---|---|---|---|
| dilute | 0.752 % | 0.752 % | U-238 capture 52 %, U-235 ν̄ 34 %, U-235 fission 13 % |
| shielded | 0.490 % | 0.481 % | U-235 ν̄ 80 %, U-235 fission 9 %, U-238 capture 5.5 %, H-1 capture 4.7 % |
| balance | 514 pcm | 507 pcm | U-235 ν̄ 70 %, U-238 capture 15 % |

- **The first-order estimate and Monte Carlo agree.** This validates both the covariance
  assembly and the sampler.
- **The physical prior matters.** Its k∞ spread is 1.8× that of our earlier synthetic prior
  (0.42 %).
- **The FOM changes the answer.**
  - Without self-shielding, U-238 resonance capture looks like the main source of uncertainty.
  - With self-shielding, the flux is depressed inside the resonances. The k∞ uncertainty drops
    to about 490 pcm, and U-235 ν̄ dominates.
  - With self-shielding, 94 % of the variance comes from the thermal range (< 0.625 eV).

![Variance contributions, dilute vs shielded](figures/shielded_contributions.png)

**Does the latent space carry this uncertainty?** The table compares paired samples, latent
against full space.

| Run | PCA k=64: corr / std ratio | AE k=8: corr / std ratio |
|---|---|---|
| dilute, σ only | 0.92 / 1.06 | 0.27 / 3.06 |
| shielded, σ only | **0.992 / 1.01** | 0.65 / 1.44 |
| shielded, σ and ν̄ | **0.998 / 1.01** | 0.89 / 1.12 |

The "σ only" rows are the fair test of the compressor: ν̄ is not compressed, so it gets the
same perturbation in every method.

- **PCA tracks the full-space result sample by sample.**
- **The AE does not.** Its encoder responds to small perturbations with changes unrelated to
  them, so its spread is up to 3× too large.

![Paired latent vs full k∞ samples](figures/mf33_paired.png)

### 6.5 The project claim, tested on the whole library (Q2)

**Claim.** One reactor number is not a strong test, so we tested the claim on every curve.

**Test.**
- Curves: every curve in the library that has a usable covariance, i.e. 649 curves of 217
  nuclides.
- Quantities: the 3-group (thermal / resonance / fast) flux-weighted σ of each curve. This gives
  **1,682 quantities with non-negligible uncertainty**.
- Prior: each nuclide's own MF=33 covariance, 300 paired samples.
- Verdict: a quantity is *reproduced* if corr(latent, full) ≥ 0.9 **and** the std ratio is
  within ±10 %.
- Spark: one task per nuclide (`groupBy("nuclide").applyInPandas`), 558 tasks. Each task reads
  its own ENDF file, builds the prior and runs every compressor.

**Validation.** Full-space MC matches the first-order std with a median difference of 3.7 %. This
is within the sampling noise of 300 samples.

| Latent space | dims per curve | reproduced | train curves | held-out curves |
|---|---|---|---|---|
| PCA k=64 (fitted on the training split) | 64 | **92.3 %** | 92.2 % | **92.6 %** |
| AE k=8 | 8 | 28.8 % | 29.5 % | 26.1 % |

**Repeats** with five MC seeds and five splits, refitting PCA each time:

| Latent space | pass rate | runs |
|---|---|---|
| PCA | **92.1 ± 0.3 %** | 5 |
| AE | 29.5 ± 0.6 % | 3 |

The 62-point gap is about 100× the run-to-run spread.

![Library pass rates](figures/library_pass.png)

**Where PCA fails** (8 %):
- **In the resonance group:** 84 % pass, against 95 % thermal and 98 % fast.
- **In quantities with < 1 % uncertainty,** where the noise of the encode–decode round trip is
  comparable to the signal.
- **The worst nuclides** are resonance-rich structural and heavy materials (Au-197, Ni-60,
  W, Pt), with 40–50 % of their quantities reproduced.

**Dimensions.** The 649 curves span 12.98 M grid values, and their PCA latent space has 41,536.
That is a **312× reduction**.

**Cost.** 558 Spark tasks take 90 s with PCA only, or 420 s with the AE. The AE limits
concurrency to 4 because of memory.

### 6.6 "+0.5 % at energy E" (Q4)

Δk∞ in pcm for +0.5 % in one energy bin:

| Perturbation | dilute FOM | shielded FOM | shielded, through PCA |
|---|---|---|---|
| U-235 fission at the thermal peak (0.0253 eV) | +10.3 | +9.3 | +6.1 |
| U-235 ν̄ at the thermal peak | — | +28.9 | — |
| U-238 capture at the 6.67 eV resonance | **−71.9** | **−3.8** | −3.3 |
| U-238 capture at the 20.9 eV resonance | −51.1 | −3.0 | −2.8 |

- **Self-shielding makes resonance peaks nearly irrelevant.** Inside a strong resonance, extra
  capture also depresses the flux, and the two effects almost cancel.
- **The integrals survive the latent space.** Whole-row sensitivities through PCA are within
  0.3 % of full space; through the AE they are off by up to 21 %.
- **Local detail does not survive.**
  - The PCA profile is within 3–8 % at 3 groups, but 30–70 % off at 15–300 groups.
  - A perturbation through the latent space can only move along ≤ 64 basis directions shared by
    1,758 curves, so a localised bump is smeared over about a decade.

![Sensitivity profiles, full vs latent](figures/sens_profiles.png)

**Recipe that follows:** compute energy-resolved sensitivities in full space; it takes 12–18 s on
Spark. Use the latent space for sampling-based propagation to integral quantities.

### 6.7 Scale-up to five temperatures and the Doppler effect (Q1, Q4)

| Temperature | long rows | U-238 capture points |
|---|---|---|
| 0 K | 75.2 M | 1,786,851 |
| 293.6 K | 21.0 M | 211,133 |
| 600 K | 19.4 M | 153,678 |
| 900 K | 18.4 M | 126,088 |
| 1200 K | 17.7 M | 108,037 |
| **total** | **151.8 M** (2.99 GB Parquet) | |

- **Run times.** Stage 1 takes 556 s, with 0 failures. Stage 2 (8,790 curves × 20,000 bin
  averages) takes 264 s.
- **Fewer points at higher T.** Doppler broadening smooths resonances, so higher temperatures
  need fewer points.

**Doppler coefficient** (fuel at T, moderator at 293.6 K, shielded FOM):

| T interval | α_D |
|---|---|
| 293.6 → 600 K | −0.91 pcm/K |
| 600 → 900 K | −0.75 pcm/K |
| 900 → 1200 K | −0.66 pcm/K |

- **It follows the textbook trend.** The magnitude falls roughly as −20/√T.
- **Infinite dilution sees no Doppler effect at all** (≈ +0.05 pcm/K). Broadening conserves
  resonance integrals.
- **The latent space does not carry the temperature effect.**
  - A PCA basis from 293.6 K gives values 14–42 % too small.
  - A basis fitted on all temperatures gets the wrong sign.
  - Doppler is a pure resonance-shape effect.

![Doppler coefficient vs temperature](figures/scale_doppler.png)

### 6.8 Safety coefficients under nuclear-data uncertainty (Q4)

| FOM | k∞ (fuel 600 K) | α_D [pcm/K] | α_V [pcm/%void] |
|---|---|---|---|
| dilute (fixed spectrum) | 1.005 | +0.06 | +31 (wrong sign) |
| shielded (fixed spectrum) | 1.643 | −0.75 ± 0.006 | +52 ± 0.7 (wrong sign) |
| **balance (slowing-down)** | **1.384** | **−2.70 ± 0.022** | **−62.2 ± 1.3** |

(± is 1σ from the nuclear data, 2,000 samples.)

- **Only the balance FOM gives both textbook signs.**
  - α_D is −2.7 pcm/K, inside the usual −2 to −4 pcm/K for UO₂.
  - α_V is negative, as in an under-moderated light-water lattice.
  - Fixed-spectrum FOMs get the void coefficient wrong: removing water then only removes
    hydrogen capture.
- **The data uncertainty of the coefficients is small:** 0.8 % (α_D) and 2.1 % (α_V), against
  0.5 % (507 pcm) for k∞ itself.
  - The k∞ values of the three states correlate at 0.9994–0.9999 across samples.
  - Most of the error cancels in the difference.
  - Both coefficients keep their sign in every sample.
- **Each quantity has a different "uncertainty owner":**
  - k∞: U-235 ν̄ (70 %);
  - α_D: U-238 capture (54 %);
  - α_V: hydrogen capture and scattering (about 58 % together).
- **Leaving out H-1 elastic** underestimates σ(α_V) by 14 %.
- **The PCA latent space reproduces the coefficient uncertainties:** std ratio 1.00–1.01,
  corr 0.99.

![Model form vs nuclear data for the coefficients](figures/coef_model_vs_data.png)

**Answer to the project question.**
- Nuclear-data uncertainty mainly moves the absolute multiplication factor, by about 500 pcm.
- The feedback that makes the reactor self-limiting is robust to it.
- What decides the coefficients is the physics model: it moves α_D by 4× and flips the sign of
  α_V. Model-form uncertainty dominates data uncertainty by one to two orders of magnitude.

---

## 7. Big Data evaluation

### 7.1 Throughput and cost

| Step | Scale | Wall clock |
|---|---|---|
| Stage 1 ETL, one temperature | 558 files → 21 M rows | 45–50 s (MF=3: 35 s for 0.54 M rows) |
| Stage 1 ETL, five temperatures | 2,790 files, 4.93 GB → 151.8 M rows | 556 s |
| Stage 2 resampling, five temperatures | 8,790 curves × 20,000 bin averages | 264 s |
| PCA fit | 1,758 × 20,000 | < 1 s |
| AE sweep (Ray) | 41 M parameters, k ∈ {8, 32} | 2,168 s |
| Reactor MC, full space | 2,000 samples, N = 20,000 | 8 s |
| Library UQ | 558 tasks × 300 samples | 90 s (PCA) / 420 s (with AE) |
| Sensitivities | 96 tasks, 300 bins × 8 inputs | 12–18 s per FOM |
| Whole PCA-only pipeline, one temperature | stages 1–3 | 2.5 min |

A 39× increase in rows (MF=3 → POINT2025) cost only 15 s more of ETL.

### 7.2 Strong scaling of stage 1 (293.6 K, 21 M rows)

| local cores | 1 | 2 | 4 | 8 | 10 |
|---|---|---|---|---|---|
| time [s] | 156 | 83 | 49 | 36 | 35 |
| speedup | 1.0 | 1.87 | 3.17 | 4.37 | 4.43 |
| efficiency | 100 % | 94 % | 79 % | 55 % | 44 % |

![Stage-1 strong scaling](figures/scale_spark.png)

**Scaling is near-linear to 4 cores, then plateaus at 4.4×.**
- **The cause is skew.** We use one task per file, and a few files (U-238, Pu-239, …) hold
  10⁵–10⁶ points. Their tasks finish last and set the total time.
- **The 0 K data make it worse.** The five-temperature job runs at 273 k rows/s, against
  597 k rows/s for 293.6 K alone, because the 0 K files are 3.5× larger on average.
- **The fix is a finer unit of work:** one task per curve, or splitting the largest curves.

### 7.3 Lessons learned

The full list (30 items, each with symptom, cause, fix and lesson) is in
[`bigdata_architecture.md`](bigdata_architecture.md). The most important are:

| Area | What happened | Fix | Lesson |
|---|---|---|---|
| Task design | One library-UQ task took 157 s while most took 2–6 s. O-16's 1,585-group grid was applied to every reaction, giving a 4,761 × 4,761 eigendecomposition. | Per-parameter group grids; all tasks now take 2–18 s. | Watch the slowest task, not the mean. |
| Memory | Spark's default Parquet batch of 4,096 rows needs about 650 MB per task when each row holds 20,000 values. The executors ran out of memory. | `columnarReaderBatchSize=256` | Spark's defaults assume narrow rows. |
| Memory | 10 workers each loaded the 41 M-parameter AE, and the JVM crashed. | At most 4 partitions for model-based tasks | Memory = model size × concurrency. |
| Memory | The driver held several temperature slices at once, and the OS killed the JVM. The error looked like a Py4J failure. | One slice at a time, then `gc` | Py4J errors are often memory kills in disguise. |
| Memory | An N × N eigendecomposition at N = 20,000 would take hours and 3.2 GB. | Noise on a 2,000-point grid, interpolated; a cap per task | Batch sizes chosen for small N do not survive large N. |
| Process boundaries | Starting Ray inside the Spark driver broke Py4J. | Ray in a spawned child process | Two distributed runtimes should not share one process. |
| Serialization | Workers could not unpickle a config class defined in `__main__`. | Broadcast a plain dict | Broadcast only plain data or importable classes. |
| Reproducibility | Results could depend on the partitioning. | Seed by (seed, method, batch) | Seed by the logical unit of work. |
| Robustness | 53 files crashed the parser; some covariance blocks were nonsense. | Parse only what is needed; reject invalid blocks visibly | Treat failures as data. |
| Cost | The distributed AE was the most expensive component (36 min, memory caps), and a linear baseline beat it. | PCA as the default | Keep the cheap baseline in every comparison. |

### 7.4 Toward a cluster

Every stage uses only standard Spark APIs and Parquet, and HDFS mode gives identical results. A
move to Dataproc or an HPC cluster needs six changes:
1. Put the raw files on shared storage (HDFS or GCS).
2. Use one task per curve, so the 4.4× plateau becomes a cluster-wide speedup.
3. Partition `xs_wide` by temperature.
4. Keep the driver's working set to one temperature slice, and switch to a distributed SVD if the
   grid grows.
5. Drop the AE broadcast, which is no longer needed.
6. Set the reader batch size and executor memory explicitly.

We did not have a cluster, so **all scaling numbers here are single-machine numbers.**

---

## 8. Track B — physics-informed neural network for fusion heat transport

*Full report: [`fusion_pinn_report.md`](fusion_pinn_report.md); equations and assumptions:
[`fusion_pinn.md`](fusion_pinn.md).*

**Problem.**
- Radial heat transport in a tokamak is a diffusion equation with heating. We keep only that
  core: a normalised 1-D slab, T_t = χT_xx + S on [0,1]², with χ = 0.1, T = 0 at x = 0 and 1,
  and the initial condition T = sin(πx).
- We choose the exact solution T* = e^{−t} sin(πx) first, and derive the source S from it.
  The right answer is therefore known everywhere.
- This is an educational surrogate, not a validated plasma model.

**Model.**
- A 4 × 64 tanh MLP maps (x, t) to T. Automatic differentiation gives the PDE residual.
- The **data-only baseline** is identical (same architecture, initial weights and 256 labelled
  points), except that the physics weight is zero.

**Results** (held-out 201 × 101 grid, 3,000 epochs):

| | data-only | PINN |
|---|---|---|
| rel. L2, labels over the whole domain | 1.0 × 10⁻³ | **6.5 × 10⁻⁵** (15×) |
| PDE residual RMS | 2.0 × 10⁻² | **3.4 × 10⁻⁴** (60×) |
| rel. L2, labels only for t ≤ 0.5 | 0.48 (wrong sign at t = 1) | **4.9 × 10⁻⁵** |
| training time | 460 s | 1,386 s |

![Data-only vs PINN, labels only for t ≤ 0.5](figures/pinn_predictions_extrap_t05.png)

**Ablation** (physics weight 0 / 0.1 / 1, three seeds, 40-minute budget; the PINN runs did not
converge):
- At epoch 450 the data-only network was still slightly ahead on the whole domain.
- By epoch 1650 both PINN weights are 6–7× more accurate.
- With labels only for t ≤ 0.5, the PINNs are 2,000–4,000× more accurate.

**Big Data side.** Spark does inference and evaluation only, never training.
- **Model shipping.** Checkpoints are broadcast and cached once per Python worker. An accumulator
  confirms one load per core, and zero on repeat jobs.
- **Vectorised inference.** One `mapInPandas` call per Arrow batch of 65,536 points.
- **No collection.** Metrics are Spark aggregations, so the point data never reach the driver.
- **Correctness.** Spark equals serial evaluation to 10⁻⁶ for any partitioning.

**Scalability.**
- On one 10-core machine, multi-threaded PyTorch beats Spark at every size up to 10⁷ points.
- Spark costs about 7 s cold and 0.4 s per job. It overtakes single-threaded inference only at
  10⁷ points (2.5× with the residual).
- Strong scaling reaches 2.7× on 8 cores.

**What this track shows.** A small model is compute-light, so Spark's value here is a path
that runs unchanged on a cluster, not speed on one machine.

---

## 9. Discussion

### 9.1 Answers to the project questions

| Question | Answer |
|---|---|
| **Q1** Big Data | Yes. 152 M rows from five temperatures in one 9-minute Spark job; library UQ as 558 tasks in 90 s; results independent of partitioning and storage. Scaling stops at 4.4× because of file-size skew; memory, not CPU, was the practical limit. |
| **Q2** compression | A 64-dimensional **linear** latent space per curve (312× smaller) carries the evaluated uncertainty of 92 % of library quantities, on unseen curves too. The deep autoencoder does not (29 %): deep compression is a negative result on this data. The latent space keeps integrals and perturbation directions, but not resonance shapes. |
| **Q3** k∞ uncertainty | 0.5–0.75 % (500–750 pcm), depending on the FOM. It is driven by U-235 ν̄ once self-shielding is modelled, and by U-238 resonance capture without it. |
| **Q4** safety | +0.5 % U-238 capture at 6.67 eV costs 72 pcm without self-shielding, but 4 pcm with it. The Doppler and void coefficients have only 1–2 % data uncertainty; the physics model changes them by factors and signs. |

### 9.2 What surprised us

- **The proposal expected deep, non-linear compression to be necessary.** On dense data a linear
  basis was better on every test, and about 1,000× cheaper.
  - The autoencoder's advantage came from exact zeros in the sparse MF=3 data, and it disappeared
    with POINT2025.
  - Its latent space was also unstable under small perturbations, which matters more for UQ than
    reconstruction error.
- **Validation metrics can hide the error that matters.** Reconstruction L2 looked fine while
  U-238 capture was under-counted 3–8×. Integral metrics looked fine while every resonance was
  smeared. A shape-sensitive FOM was needed to see this.
- **The Big Data limits were not CPU.** They were skew (one task per file) and memory (wide rows,
  model copies, the driver).

### 9.3 Limitations

- **The physics models are proxies.**
  - The cell is homogenised and infinite, with no transport solution.
  - There is no thermal scattering law, the moderator is at one temperature, and fission
    spectrum and inelastic uncertainties are missing.
  - So absolute values (k∞ 1.38, α_V −62 pcm/%void) are proxy values. The relative conclusions
    are the results: data vs model form, the uncertainty owners, latent vs full space.
- **Covariance coverage is incomplete.** ENDF/B-VIII.1 has no usable covariances for 341 of 558
  materials. The library test covers the 649 curves that have them.
- **One machine.** No result was measured on a multi-node cluster.
- **Limited repeats.** The autoencoder was trained on one split only, and the PINN ablation
  stopped before convergence because of the compute budget.

### 9.4 Future work

- **Compress resonance shapes, not only integrals.** Candidates are per-nuclide or local
  (wavelet) bases, several energy bands with exact means, or resonance-parameter space (MF=2/32).
  This would also address most of the 8 % library failures and the Doppler error.
- **Use a finer unit of work** (one task per curve) and run on the course cluster.
- **Replace the proxy FOMs** with a transport code such as OpenMC for absolute values.
- **Track B:** converged ablations, realistic geometry and diffusivity, and real plasma data.

---

## 10. Conclusion

We built and measured a complete Big Data pipeline for high-dimensional nuclear-data UQ. It
covers the whole ENDF/B-VIII.1 neutron library at five temperatures, and it is reproducible and
partition-independent.

The central claim of the proposal holds, with one change: a compact latent space can carry the
evaluated uncertainties, but a **linear** one, not a deep one. A 64-dimensional PCA space per
curve reproduces the propagated uncertainty of 92 % of the library's uncertain quantities. It
also keeps whole-curve sensitivities and the uncertainty of the safety coefficients.

The latent space's limits are just as clear: it has the energy resolution of a few groups, and
it does not keep resonance shapes. Energy-resolved and temperature studies therefore belong in
full space, which Spark makes cheap.

For reactor safety, the evaluated data move k∞ by about 500 pcm but move the feedback
coefficients by only 1–2 %. The choice of physics model matters far more.

The PINN track shows the same pattern from another side. Physics constraints buy accuracy and
extrapolation, and Spark buys a scalable, verifiable evaluation path, though not speed on one
machine.

---

## 11. Team contributions

| Member | Contributions |
|---|---|
| Seho Kim | Shared Docker environment; Track A pipeline (stage 1 ETL, stage 2 grid and PCA, stage 3 MC UQ); masked autoencoder and Ray sweep; POINT2025 integration and bin-average resampling; resonance-window compressors; MF=33/31 covariance prior; self-shielded and balance FOMs; library-wide UQ and error bars; stage-4 sensitivities; five-temperature scale-up and Doppler coefficient; reactivity-coefficient UQ; architecture and experiment documentation |
| Dharun Ramesh | Repository setup; Track B: fusion heat-transport PINN (physics, Spark/Parquet datasets, model and training, ablation), Spark distributed evaluation and benchmarks, PINN report; final presentation deck |

---

## 12. Reproducibility

Everything runs in the project's Docker container. Raw data are downloaded by scripts and never
committed. Tests: `docker compose exec dev pytest -q`.

```bash
bash scripts/download_endf.sh && bash scripts/download_point2025.sh   # + 0K 600K 900K 1200K
docker compose up -d --build
bash scripts/run_thin_e2e.sh --source point --compressor ae --latent-anchor           # stages 1–3
docker compose exec dev python -m heisenbig.pipeline --source point --uq-only --prior mf33 --fom shielded
docker compose exec dev python -m heisenbig.library_uq --run data/processed/point2025-293.6K --compressors pca pca_split ae
docker compose exec dev python -m heisenbig.sensitivity --run data/processed/point2025-293.6K --fom shielded
docker compose exec dev python -m heisenbig.multitemp --temps 0K 293.6K 600K 900K 1200K --out data/processed/point2025-multiT
docker compose exec dev python -m heisenbig.coefficients --fom balance
docker compose exec -e CORES="1 2 4 8 10" dev bash scripts/spark_scaling.sh 293.6K
docker compose exec dev python -m heisenbig.pinn.experiment                            # Track B
```

The complete command list, including the repeats and variants, is in
[`experiments_report.md`](experiments_report.md) ("Reproduce") and
[`fusion_pinn_report.md`](fusion_pinn_report.md) (Appendix A). The notebooks `02`–`10` produce
every figure in this report.

---

## References

1. NNDC, Brookhaven National Laboratory. *ENDF/B-VIII.1 Evaluated Nuclear Data Library.*
   https://www.nndc.bnl.gov/endf-releases/
2. NNDC. *ENDF/B-VIII.1 POINT2025 pointwise library.*
   https://www.nndc.bnl.gov/endf-library/B-VIII.1/POINT2025
3. CSEWG. *ENDF-6 Formats Manual* (ENDF-102). https://www.nndc.bnl.gov/endfdocs/ENDF-102-2023.pdf
4. `endf` Python package documentation. https://endf-python.readthedocs.io
5. M. Zaharia et al. "Apache Spark: A Unified Engine for Big Data Processing."
   *Communications of the ACM* 59(11), 2016.
6. P. Moritz et al. "Ray: A Distributed Framework for Emerging AI Applications." *OSDI*, 2018.
7. F. Pedregosa et al. "Scikit-learn: Machine Learning in Python." *JMLR* 12, 2011.
8. A. Paszke et al. "PyTorch: An Imperative Style, High-Performance Deep Learning Library."
   *NeurIPS*, 2019.
9. J. J. Duderstadt and L. J. Hamilton. *Nuclear Reactor Analysis.* Wiley, 1976.
10. M. Raissi, P. Perdikaris and G. E. Karniadakis. "Physics-informed neural networks."
    *Journal of Computational Physics* 378, 686–707, 2019.
