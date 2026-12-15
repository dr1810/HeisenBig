# HeisenBig — Experiments on dense cross-section data (report material)

This file collects the experiments run after the thin end-to-end pipeline, in a form meant to be lifted into the final report and slides. It covers:
- moving from ENDF MF=3 to the dense POINT2025 data;
- comparing PCA and the autoencoder on that data;
- diagnosing the bias in k∞;
- anchoring the latent Monte Carlo;
- testing a linear transform in the resonance region;
- replacing the synthetic MC prior with the evaluated ENDF covariances (MF=33/MF=31);
- a figure of merit that sees resonance shapes (narrow-resonance self-shielding);
- the project claim tested on the whole library: does the latent space carry the evaluated uncertainty of every curve?
- error bars from repeated seeds and splits;
- stage 4: what "+0.5 % at energy E" does to k∞, in full space and through the latent space;
- scale-up: five temperatures (152 M rows) in one Spark job, strong scaling, and the Doppler coefficient;
- how nuclear-data uncertainty moves the reactivity coefficients (Doppler and void), with a slowing-down balance FOM.

Each section has a **key message**, the numbers, and the figure to use. §15 gives a suggested slide outline.

All figures are in [`docs/figures/`](figures/). The detailed lab notes are in [`endf_vs_point2025.md`](endf_vs_point2025.md). The source notebooks are `notebooks/02_endf_vs_point2025.ipynb`, `notebooks/03_rrr_linear.ipynb`, `notebooks/04_mf33_prior.ipynb`, `notebooks/05_shielded_fom.ipynb`, `notebooks/06_library_uq.ipynb`, `notebooks/07_error_bars.ipynb`, `notebooks/08_energy_sensitivity.ipynb`, `notebooks/09_scale_up.ipynb` and `notebooks/10_reactivity_coefficients.ipynb`.

---

## TL;DR

1. **Dense data is required for any physics statement.**
   - In ENDF MF=3, the resolved resonance region (RRR) holds only a background: U-235 fission is exactly 0 below 2.24 keV.
   - POINT2025 (resonances reconstructed, 293.6 K) has 39× more points: 21 M rows vs 0.54 M.
   - Spark absorbs that growth: ETL takes 50 s instead of 35 s.
2. **On dense data, PCA beats the autoencoder.**
   - It is more accurate: held-out median rel. L2 0.24 vs 0.33 at k=32.
   - It is ~1000× cheaper to train: < 1 s vs ~12 min per k.
   - The AE's advantage on MF=3 (modelling 49.5 % exact zeros) disappears: POINT2025 has 0.1 % zeros.
3. **Log-space compressors under-count resonance absorption (Jensen bias).**
   - U-238 capture ⟨σc⟩ drops from 6.94 b to 0.9–1.9 b.
   - As a result, k∞ is 1.54–1.75 instead of 1.005.
4. **Anchoring the latent Monte Carlo removes that bias from UQ.**
   - Anchored means are within 3e-4 of the true nominal.
   - The spread then depends on the perturbation prior: the latent std is 1.25–1.6× the full-space std.
5. **Storing the window integral fixes the bias; a linear transform does not.**
   - "log-PCA + one exact window-mean coordinate" gives collapse error 0.005 and k∞ 0.997 at k=64, and has the best shape error (0.205).
   - Linear features also fix the integral, but have worse shapes. Their latent space yields only 19 % of the full-space k∞ spread.
6. **With the evaluated covariances, the UQ result becomes physical: k∞ uncertainty ≈ 750 pcm.**
   - First-order (sandwich) 0.752 % and Monte Carlo 0.752 % agree.
   - Drivers: U-238 capture 52 % of the variance (mostly in the resonance region), U-235 ν̄ 34 %, U-235 fission 13 %.
   - The PCA latent space (k=64) follows the physical perturbations sample by sample (corr 0.94, slope 1.00). The AE latent space does not: corr 0.37, and its spread is 2.5× too large.
7. **A figure of merit that sees resonance shapes changes both conclusions.** It uses narrow-resonance (NR) self-shielding.
   - The integral-preserving compressor that looked perfect under infinite dilution (k∞ error < 2 %) is off by 9–33 %. No compressor keeps resonance shapes.
   - Self-shielding removes most U-238 resonance capture (6.94 → 1.31 b). The k∞ uncertainty drops to ≈ 490 pcm, with U-235 ν̄ at 80 % of the variance and U-238 capture at only 5.5 %.
8. **The project claim holds library-wide for PCA, not for the AE.**
   - Test set: every curve in ENDF/B-VIII.1 with a usable covariance, i.e. 649 curves of 217 nuclides and 1,682 uncertain 3-group QoIs.
   - PCA with 64 latent dimensions per curve (312× fewer than the grid) reproduces the propagated uncertainty of **92 %** of the QoIs: corr ≥ 0.9 and std within ±10 %.
   - It does equally well on curves it was never fitted on (92 %).
   - The AE (k=8) reproduces 29 %.
   - The whole job is 558 Spark tasks and takes 7 minutes (90 s with PCA only).
   - Over 5 seeds/splits the pass rate is 92.1 ± 0.3 % for PCA and 29.5 ± 0.6 % for the AE (3 seeds). The conclusions do not depend on the seed or split.
9. **Stage 4: the latent space keeps integral sensitivities exactly, but its energy resolution is only ~3–6 groups.**
   - "+0.5 % in one energy bin" is computed for 300 bins × 8 inputs.
   - Through PCA, the whole-row sensitivity is within 0.3 % of full space.
   - But a localised perturbation is smeared. The profile error is ≤ 10 % only at ≤ 6 groups, and 30–70 % at 15–300 groups.
   - Self-shielding also flips the physics: +0.5 % U-238 capture at the 6.67 eV resonance costs 72 pcm at infinite dilution but only 4 pcm when shielded.
10. **Scale-up: 5 temperatures, 2,790 files, 4.9 GB of text → 152 M rows in one Spark job.**
    - Stage 1 takes 556 s and stage 2 takes 264 s on the 12 GB Docker VM.
    - Stage 1 scales to 4.4× on 8 cores.
    - The data give a negative fuel-temperature (Doppler) coefficient of −0.9 to −0.7 pcm/K that follows 1/√T. Infinite dilution sees no Doppler effect at all. The PCA latent space gets it 14–42 % too small, or with the wrong sign.
11. **Nuclear-data uncertainty barely moves the reactivity coefficients; the model form moves them a lot.**
    - With a slowing-down balance FOM (k∞ 1.38), the coefficients are α_D = −2.70 ± 0.022 pcm/K and α_V = −62.2 ± 1.3 pcm/%void. That is 0.8 % and 2.1 %, against 0.5 % (507 pcm) for k∞ itself.
    - The states share most of the data error, which cancels in the difference: k∞ of the three states correlate at 0.9994–0.9999.
    - The choice of FOM changes α_D by 4× and flips the sign of α_V: fixed-spectrum FOMs give a positive void coefficient. Model-form uncertainty dominates data uncertainty by one to two orders of magnitude.
    - The PCA latent space reproduces the coefficient uncertainties (corr 0.99, std ratio 1.00–1.01).
12. **Deep compression is a negative result on this data.** The linear PCA beats the autoencoder on every test: reconstruction, nominal k∞, library UQ (92 % vs 29 %) and sensitivity profiles. A linear latent space is sufficient here.

---

## 1. Setup

```
[1] ENDF files → Spark ETL → long Parquet   (one Spark task per file, 558 files)
[2] resample to shared log grid → wide matrix (1,758 curves × N) → compressor (PCA / AE / window variants)
[3] Monte-Carlo UQ in full grid space vs latent space (Spark, batches of samples per task)
```

| Item | Value |
|---|---|
| Library | ENDF/B-VIII.1 neutron sublibrary, 558 materials |
| Reactions | MT 1 (total), 2 (elastic), 18 (fission), 102 (capture) → 1,758 curves |
| Data forms | ENDF MF=3 (0 K, as distributed) vs NNDC POINT2025 (reconstructed, Doppler-broadened, 293.6 K) |
| Grid | log-uniform 1e-5 eV – 20 MeV; MF=3: N = 2,000 point values; POINT2025: N = 20,000 exact bin averages |
| Features | log10(σ + 1e-10) |
| Figure of merit | one-group infinite-medium k∞ = Σ N ν̄σf / Σ N (σf + σc), homogenised 4 % UO₂ + water, analytic Maxwellian + 1/E + Watt flux |
| MC | 2,000 samples, every method calibrated to 0.75 % RMS relative σ perturbation of the U-235/U-238/H-1/O-16 fission and capture rows |
| Environment | Docker, PySpark 4 local mode, PyTorch CPU, Ray; 12 GB VM |

**Metrics used throughout**
- **rel. L2** = ‖σ̂ − σ‖ / ‖σ‖ on the grid → how well the *shape* is kept.
- **collapse error** = |⟨σ̂⟩ − ⟨σ⟩| / ⟨σ⟩, with ⟨·⟩ the flux-weighted one-group average → what k∞ actually sees.
- **Held-out evaluation**: a fixed 80/20 split of curves (352 held out). The reactor nuclides are always in training, because stage 3 encodes them.

> Caveat for every k∞ number: it is an infinite-dilution, one-group proxy with an analytic flux, with no self-shielding and no transport solve. Use it to compare methods, not as a reactor-physics result.

---

## 2. Experiment A — sparse vs dense data

**Key message:** MF=3 misses the resonances entirely, so its k∞ (0.664) is meaningless. POINT2025 gives k∞ = 1.005. Spark handles the 39× larger data at almost no extra cost.

| 558 materials, MT 1/2/18/102 | ENDF MF=3 | POINT2025 293.6 K |
|---|---|---|
| long rows = tabulated points | 0.54 M | **21.0 M** (39×) |
| points per curve, median / max | 97 / 41,080 | 4,255 / 273,142 |
| `xs_long` Parquet | 9 MB | 411 MB |
| wide matrix | 1,758 × 2,000 | 1,758 × 20,000 |
| exact zeros on the grid | 49.5 % | 0.1 % |
| ETL wall clock (Spark) | 35 s | 50 s |
| k∞ from original curves | 0.664 | **1.005** |

**Sub-result: grid sampling.** Narrow resonances fall between grid points, so point sampling aliases them. The table shows the U-238 capture one-group error against a 400k-point reference:

| N | point sampling | exact bin averages |
|---|---|---|
| 2,000 | +4.4 % | ≤ 0.02 % |
| 5,000 | −1.6 % | ≤ 0.02 % |
| 10,000 | +0.19 % | ≤ 0.02 % |
| 20,000 | −0.01 % | ≤ 0.02 % |

With averaging, the grid size decides how much resonance *shape* is kept, but not the integral accuracy.

**Engineering note:** 53 POINT2025 files crash the `endf` parser in MF=2 (unresolved-resonance records). We never use MF=2, so it is dropped before parsing, and 558/558 files parse.

**Figure:** `figures/endf_vs_point2025_curves.png` shows the same curves from both sources.

![curves](figures/endf_vs_point2025_curves.png)

---

## 3. Experiment B — PCA vs autoencoder on both data forms

**Key message:** the AE wins on MF=3 because its mask head models the zero "cliffs". On dense data, that advantage is gone, and PCA is better and about 1000× cheaper.

| Data | Compressor | L2 median | L2 p90 | collapse median | collapse p90 | training time |
|---|---|---|---|---|---|---|
| ENDF | PCA k=8 | 1.18 | 4.89 | 0.330 | 1.13 | < 1 s |
| ENDF | PCA k=64 | 0.32 | 3.24 | **0.027** | 0.30 | < 1 s |
| ENDF | AE k=8 | **0.21** | **0.73** | 0.051 | **0.24** | 222 s |
| POINT2025 | PCA k=8 | 0.32 | 0.98 | 0.137 | 0.56 | < 1 s |
| POINT2025 | PCA k=32 | **0.24** | **0.96** | **0.083** | **0.45** | < 1 s |
| POINT2025 | AE k=8 | 0.34 | 0.98 | 0.132 | 0.56 | 723 s |
| POINT2025 | AE k=32 | 0.33 | 0.98 | 0.109 | 0.52 | 733 s |

- On POINT2025, the AE has ~41 M parameters (input layer 2N = 40,000) and takes ~14 s/epoch on 2 threads. The Ray sweep over k ∈ {8, 32} took 36 min.
- On POINT2025, p90 ≈ 1 for every model: the worst 10 % of curves lose almost all their structure.

**Figure:** `figures/endf_vs_point2025_compressors.png`

![compressors](figures/endf_vs_point2025_compressors.png)

---

## 4. Experiment C — why the compressors bias k∞ (Jensen's inequality)

**Key message:** a low-rank model in log σ returns roughly a *geometric* mean of a resonance comb. That is far below the arithmetic mean that drives reaction rates ∫σφ. U-238 capture is under-counted by 3–8×, so k∞ is biased by +50–75 %.

Reactor rows (flux-collapsed ⟨σ⟩ in barns, original → reconstructed):

| Row | ENDF: PCA k=64 | ENDF: AE k=8 | POINT2025: PCA k=64 | POINT2025: AE k=8 |
|---|---|---|---|---|
| U-235 fission | 0.793 → 0.955 | 0.793 → 0.896 | 139.6 → 138.1 | 139.6 → 136.7 |
| U-235 capture | 0.135 → 0.189 | 0.135 → 0.150 | 26.1 → 25.2 | 26.1 → 23.1 |
| U-238 capture | 0.045 → 0.046 | 0.045 → 0.040 | **6.94 → 1.94** | **6.94 → 0.87** |

| k∞ | ENDF MF=3 | POINT2025 |
|---|---|---|
| original curves | 0.664 | 1.005 |
| PCA-reconstructed (k=64) | 0.702 | 1.538 |
| AE-reconstructed (k=8) | 0.603 | 1.751 |

**Evidence**
- 90 % of U-238 ⟨σc⟩ comes from the 1 eV–20 keV window.
- Smoothing log σ over 25 grid bins gives 2.94 b. Smoothing linear σ keeps 6.94 b.
- The rel. L2 metric alone hid this. The collapse error was added to the pipeline outputs because of it.

---

## 5. Experiment D — anchored latent Monte Carlo

**Key message:** using the latent space only for perturbation *directions* removes the compression bias from UQ:

  log σ = log σ_orig + [g(z0 + δ) − g(z0)]

The remaining difference between methods is the spread, and that depends on the perturbation prior.

| k∞ MC, 2,000 samples | ENDF mean | ENDF std | POINT2025 mean | POINT2025 std |
|---|---|---|---|---|
| full grid space (reference) | 0.6642 | 0.0040 | 1.0049 | 0.0042 |
| latent PCA, plain | 0.7019 | 0.0043 | 1.5382 | 0.0046 |
| **latent PCA, anchored** | 0.6644 | 0.0042 | 1.0048 | 0.0052 |
| latent AE, plain | 0.6030 | 0.0038 | 1.7506 | 0.0045 |
| **latent AE, anchored** | 0.6642 | 0.0041 | 1.0049 | 0.0066 |

- Every anchored mean is within 3e-4 of the original nominal. The anchored methods use the same random draws as the plain ones.
- On POINT2025, the anchored std exceeds the full-space std: PCA by +24 %, AE by +56 %.
  - Latent directions move σ coherently over wide energy ranges.
  - The full-space kernel (squared-exponential, 0.5-decade correlation) partly averages out.
  - The prior therefore matters. The next step is to replace the synthetic kernel with ENDF MF=33 covariances.

**Figure:** `figures/endf_vs_point2025_kinf.png` (k∞ histograms)

![kinf](figures/endf_vs_point2025_kinf.png)

---

## 6. Experiment E — linear transform in the resonance region

**Question:** if the bias comes from working in log σ, does compressing *linear* σ inside the resonance window fix it?

**Variants**, all with the same latent budget k and the same held-out split on POINT2025. s denotes the curve's mean σ over the window (1 eV–20 keV).

| Variant | in the window | outside | latent coordinates |
|---|---|---|---|
| log-PCA (baseline) | log10 σ | log10 σ | k PCA codes |
| linear β (`HybridPCACompressor`) | σ / s (linear, row-scaled), block weight β | log10 σ | log10 s + (k−1) PCA codes |
| log + exact window mean (`WindowMeanPCACompressor`, control) | log10 σ, decoded window rescaled to mean s | log10 σ | log10 s + (k−1) PCA codes |

The control isolates two possible causes: the stored window integral and the linear transform itself.

### 6.1 Reconstruction

Targets: U-238 ⟨σc⟩ = 6.94 b, k∞ = 1.005.

| k | Variant | L2 median | window L2 median | collapse median | collapse p90 | U-238 ⟨σc⟩ [b] | k∞ reconstructed |
|---|---|---|---|---|---|---|---|
| 16 | log-PCA | **0.274** | 0.942 | 0.102 | 0.502 | 0.83 | 1.729 |
| 16 | linear β=1 | 0.418 | 0.941 | 0.066 | 0.223 | 7.09 | 1.124 |
| 16 | linear β=0.5 | 0.350 | 0.953 | 0.027 | 0.146 | 7.04 | 0.986 |
| 16 | linear β=0.25 | 0.354 | 0.967 | **0.010** | 0.082 | 7.02 | 1.006 |
| 16 | log + exact window mean | 0.277 | **0.917** | 0.015 | **0.069** | **6.95** | 0.984 |
| 32 | log-PCA | 0.242 | 0.906 | 0.083 | 0.452 | 0.90 | 1.740 |
| 32 | linear β=1 | 0.347 | 0.907 | 0.048 | 0.199 | 7.03 | 0.969 |
| 32 | linear β=0.5 | 0.334 | 0.922 | 0.020 | 0.097 | 7.02 | 0.997 |
| 32 | linear β=0.25 | 0.334 | 0.943 | 0.009 | 0.085 | 7.00 | 1.003 |
| 32 | log + exact window mean | **0.234** | **0.877** | **0.008** | **0.051** | **6.92** | 1.020 |
| 64 | log-PCA | 0.220 | 0.848 | 0.071 | 0.396 | 2.94 | 1.384 |
| 64 | linear β=1 | 0.305 | 0.857 | 0.044 | 0.220 | 7.48 | 0.929 |
| 64 | linear β=0.5 | 0.286 | 0.886 | 0.016 | 0.121 | 7.51 | 0.966 |
| 64 | linear β=0.25 | 0.299 | 0.899 | 0.013 | 0.088 | 7.43 | 0.974 |
| 64 | log + exact window mean | **0.205** | **0.760** | **0.005** | **0.034** | **6.94** | **0.997** |

(Every variant uses exactly k latent coordinates. All fit in 2–4 s on the 1,406 × 20,000 training matrix.)

- **Linear features remove the integral bias.** At k=32, the collapse median drops from 0.083 to 0.009, and k∞ goes from 1.740 to 1.003.
- **The control does as well or better at every k, and it keeps log features.** The cause is therefore the exactly stored window mean, not linearity. On a log grid with a 1/E flux, that mean *is* the window's contribution to ⟨σ⟩.
- **The control also has the best shape error at k=32 and k=64** (0.205 at k=64 vs 0.220 for log-PCA and 0.30 for linear). At k=16 it ties with log-PCA (0.277 vs 0.274). The linear variants trade shape for integral.
- **At k=64 the linear variants overshoot** (U-238 7.4–7.5 b). Negative reconstructed σ is clipped to 0, which biases the window mean upward.

**Figures:**
- `figures/rrr_linear_metrics.png`: shape error, collapse error and k∞ vs k.
- `figures/rrr_linear_u238.png`: U-238 capture at k=32.

![rrr metrics](figures/rrr_linear_metrics.png)

![rrr u238](figures/rrr_linear_u238.png)

How to read the U-238 figure:
- **log-PCA (blue)** follows the resonance troughs but loses the peaks, which gives the geometric-mean bias.
- **linear (red)** is noisy, with spurious spikes.
- **log + exact window mean (purple)** is a smeared plateau with the correct integral.

None of the three reproduces individual resonances.

### 6.2 Choice of window (k = 32)

| Window | Variant | L2 median | collapse median | U-238 ⟨σc⟩ [b] | k∞ |
|---|---|---|---|---|---|
| 1 eV – 20 keV | linear β=0.25 | 0.334 | 0.009 | 7.00 | 1.003 |
| 1 eV – 20 keV | log + exact window mean | 0.234 | 0.008 | 6.92 | 1.020 |
| 0.5 eV – 100 keV | linear β=0.25 | 0.343 | 0.011 | 7.04 | 1.002 |
| 0.5 eV – 100 keV | log + exact window mean | 0.234 | **0.007** | 6.94 | 1.019 |
| 0.1 eV – 1 MeV | linear β=0.25 | 0.339 | 0.045 | 8.03 | 0.935 |
| 0.1 eV – 1 MeV | log + exact window mean | 0.237 | 0.020 | 7.60 | 0.978 |

- The results are robust between 1 eV–20 keV and 0.5 eV–100 keV.
- A wider window is worse, because one scale then has to cover the thermal 1/v region and the fast range too.
- This suggests **several bands**, each with its own exact mean.

### 6.3 Monte-Carlo UQ in each latent space (k = 32)

The method matches stage 3 (calibrated to 0.75 % RMS relative σ perturbation, 2,000 samples). It ran locally with `uq.run_batch` using batches of 100. The full-space reference is therefore 0.0041 here, vs 0.0042 in the pipeline run with batches of 33.

| Latent space | Variant | k∞ mean | k∞ std | std / full |
|---|---|---|---|---|
| full grid space (reference) | — | 1.0048 | 0.0041 | 1.00 |
| log-PCA | plain | 1.7404 | 0.0039 | 0.96 |
| log-PCA | anchored | 1.0048 | 0.0052 | 1.27 |
| linear β=0.25 | plain | 1.0029 | **0.0008** | **0.19** |
| linear β=0.25 | anchored | 1.0048 | 0.0008 | 0.19 |
| log + exact window mean | plain | 1.0205 | 0.0051 | 1.25 |
| log + exact window mean | anchored | 1.0049 | 0.0051 | 1.25 |

- **The linear latent space is a poor UQ space.** Its k∞ spread is only 19 % of full space.
  - In linear σ, a latent step makes its largest *relative* changes in the troughs between resonances.
  - Those troughs contribute little to ∫σφ.
  - So the 0.75 % calibration leaves the integrals almost still.
- **With the window-mean compressor, even plain latent MC is nearly unbiased** (mean 1.0205 vs 1.740 for log-PCA). Anchoring brings it to 1.0049.

### 6.4 Conclusion of Experiment E

**Key message:** use `WindowMeanPCACompressor`, i.e. log-PCA plus an exact window-mean coordinate, rather than linear features.
- It is the best variant, or tied for best, on shape, integral and k∞, and its latent space stays usable for UQ.
- Its cost is one extra latent coordinate.
- **Limitation:** window L2 stays at 0.76–0.97 for every variant, so resonance *shapes* are not reproduced. This is enough for the one-group k∞ proxy. Self-shielding, multigroup or energy-resolved sensitivities ("+0.5 % at E") would need more.

---

## 7. Experiment F — the evaluated covariances as the Monte-Carlo prior

**Question:** the earlier MC used a synthetic prior (0.75 % RMS, squared-exponential kernel), so its spread only reflected our own choice. What do the evaluated ENDF/B-VIII.1 covariances give, what drives the result, and how much of that physical uncertainty passes through the latent space?

**Prior** (`heisenbig/covariance.py`, `--prior mf33`):
- **Rows covered:** the relative group covariances of the six perturbed rows from MF=33 (U-235/U-238 fission and capture, H-1/O-16 capture), plus ν̄_total of U-235/U-238 from MF=31.
- **Blocks included:**
  - cross-reaction, e.g. U-235 σf–σc;
  - cross-material, U-235 σf with U-238 σf/σc (from fission-ratio measurements).
- **Size:** 1,763 groups in total (U-235 fission: 688). Each parameter uses the union of the boundaries of the blocks it belongs to. The eigenvalues clipped to make the matrix positive semi-definite are 0.27 % of the trace.
- **Sampling:** log-normal, with E[m] = 1 and Cov(m) = C exactly.
- **Data source:** POINT2025 carries no covariances. They are read from the ENDF/B-VIII.1 files of the same evaluation.
- **Paired design:** every method uses the *same* draws. `full` applies them to the original curves, and the latent methods encode → decode the perturbed curve. Each latent result can therefore be compared to `full` sample by sample.
- **Implementation notes:**
  - endf 0.1.12 drops the last pairs of LB=1 records, so the sections are parsed with our own reader.
  - ν̄_total is derived as delayed + prompt. Its relative covariance is taken from prompt ν̄: delayed ν̄ is < 1.6 % of the total, so its contribution to the relative variance is ~1e-6.

![prior](figures/mf33_prior_relstd.png)

### 7.1 How large the k∞ uncertainty is, and what drives it

**Key message:** the evaluated data give a k∞ uncertainty of **≈ 750 pcm**. The linear (sandwich) estimate and 2,000 MC samples agree, which validates both the covariance assembly and the sampler.

| | σ and ν̄ perturbed | σ only |
|---|---|---|
| first order, √(SᵀCS) | 0.752 % | 0.610 % |
| Monte Carlo (2,000 samples, full space) | 0.752 % (std 0.0076) | 0.602 % (std 0.0060) |
| synthetic prior, for comparison | 0.42 % (std 0.0042) | — |

Share of the k∞ variance, by reaction and energy region (thermal < 0.625 eV < epithermal/resonance < 0.1 MeV < fast):

| Parameter | thermal | epithermal / resonance | fast | total | signed std |
|---|---|---|---|---|---|
| U-238 (n,γ) | 4.3 % | **47.5 %** | 0.0 % | **51.8 %** | 541 pcm |
| U-235 ν̄ | 32.7 % | 1.3 % | 0.0 % | **34.0 %** | 438 pcm |
| U-235 (n,f) | 12.9 % | 0.2 % | 0.0 % | **13.2 %** | 273 pcm |
| H-1 (n,γ) | 0.7 % | 0.0 % | 0.0 % | 0.7 % | 64 pcm |
| all cross terms, U-238 (n,f), U-238 ν̄, U-235 (n,γ), O-16 (n,γ) | | | | < 0.5 % | |

![contributions](figures/mf33_kinf_contributions.png)

- **The ranking is the one usually reported for LWR fuel:** U-238 capture, U-235 ν̄ and U-235 fission dominate.
- **The U-238 capture share is probably overstated.** It comes from the resonance region, and the infinite-dilution proxy has no self-shielding, so it over-weights exactly those resonances.
- **The physical prior changes the answer.** Its spread is 1.8× the synthetic one, and the uncertainty is concentrated in a few reactions and energy regions, not spread evenly.

### 7.2 Does the latent space carry the physical uncertainty?

**Key message:** for PCA (k=64), yes. ~85 % of the per-sample k∞ variation passes through (corr² for σ only), with no systematic scaling (slope ≈ 1). For the AE (k=8), no: encoding and decoding a slightly perturbed curve adds noise larger than the perturbation itself.

| Prior | Method | k∞ mean | k∞ std | std / full | corr with full | slope |
|---|---|---|---|---|---|---|
| σ and ν̄ | full | 1.0044 | 0.0076 | 1.00 | — | — |
| σ and ν̄ | latent PCA (k=64), anchored | 1.0043 | 0.0080 | 1.06 | **0.94** | **1.00** |
| σ and ν̄ | latent AE (k=8), anchored | 1.0003 | 0.0193 | 2.55 | 0.37 | 0.95 |
| σ only | full | 1.0048 | 0.0060 | 1.00 | — | — |
| σ only | latent PCA (k=64), anchored | 1.0048 | 0.0064 | 1.06 | **0.92** | **0.98** |
| σ only | latent AE (k=8), anchored | 1.0012 | 0.0185 | 3.06 | 0.27 | 0.82 |

(ν̄ is not compressed and gets the same perturbation in every method, so the "σ only" rows are the fair test of the compressor.)

![paired](figures/mf33_paired.png)

**How to read the figure:** a perfect latent space puts every point on the dashed line. PCA (blue) lies along it with some scatter. The AE (red) is a wide cloud.

- **Under the synthetic prior, PCA's latent std looked 24 % too large.** Under the physical prior, the excess is only 6 %. The earlier mismatch came mostly from the synthetic kernel, not from the latent space.
- **The AE's failure is new information.** With the synthetic prior, the AE was perturbed in its own latent coordinates, which hid how unstable its encoder is around a given curve.
- **Cost:** the prior takes ~6 s to build. MC is 8 s (full) to 21 s (AE) for 2,000 samples on N = 20,000.

---

## 8. Experiment G — a figure of merit that sees resonance shapes

**Problem:** the infinite-dilution one-group k∞ only sees curve *integrals* ⟨σ⟩.
- So `WindowMeanPCACompressor` passes (§6), even though it smears every resonance.
- With no self-shielding, it also over-counts U-238 resonance capture. That inflates its weight in the uncertainty (§7).

**FOM `shielded`** (`uq.shielding_factor`, `--fom shielded`) uses the narrow-resonance (NR) approximation in the homogenised mixture:

  φ(E) = φ_ref(E) · Σ_ref(E) / Σ_t(E)   for 0.625 eV < E < 1 MeV, else φ_ref(E)

- Σ_t uses the MT1 totals of U-235, U-238, H-1 and O-16.
- Σ_ref keeps the moderator totals and replaces the uranium totals by a constant potential scattering σ_p: the median elastic σ over 1 eV–10 keV, which is 11.7 b for U-235 and 10.5 b for U-238.
- The factor is therefore ≈ 1 between resonances and dips inside them, down to 0.01 at the big U-238 resonances.
- Perturbing σf/σc changes Σ_t by the same amount, so the collapse weights are per sample.
- For sensitivities, the sandwich rule uses central finite differences through the same FOM (`uq.fom_sensitivities`). The dilute FOM keeps its analytic form, and a test checks that both agree.

![flux](figures/shielded_flux.png)

| One-group ⟨σ⟩ [b] | infinite dilution | NR self-shielded |
|---|---|---|
| U-235 (n,f) | 139.6 | 140.2 |
| U-235 (n,γ) | 26.1 | 26.0 |
| U-238 (n,γ) | **6.94** | **1.31** |
| k∞ (original curves) | 1.005 | 1.651 |

**Caveat:** 1.65 is still a proxy. The spectrum shape (thermal/slowing-down/fission fractions) is fixed and does not react to absorption, and the cell is homogenised. A real 4 % UO₂ lattice has a lower k∞. The FOM is used here to *compare methods*, as before.

### 8.1 Which compressors reproduce k∞?

The totals (MT1) are reconstructed with the same model, since Σ_t enters the flux.

| Reconstructed curves | k∞ error, dilute | k∞ error, shielded | U-238 ⟨σc⟩ shielded (true 1.31 b) |
|---|---|---|---|
| log-PCA k=16 | +72.1 % | +4.8 % | 0.82 b |
| log-PCA k=32 | +73.2 % | +5.7 % | 0.89 b |
| log-PCA k=64 | +37.7 % | −5.3 % | 1.78 b |
| window-mean PCA k=16 | −2.1 % | **−33.1 %** | 5.67 b |
| window-mean PCA k=32 | +1.5 % | **−28.0 %** | 5.08 b |
| window-mean PCA k=64 | −0.8 % | **−9.2 %** | 2.24 b |
| AE k=8 | +74.2 % | +6.1 % | 0.87 b |

![compressors](figures/shielded_compressors.png)

**Key message:** keeping integrals is not enough.
- **The window-mean compressor fails the shielded FOM.** It was the best on the integral-only FOM, but its smeared resonances are not self-shielded, so it over-counts U-238 capture by 1.7–4.3×.
- **Log-PCA's small shielded k∞ error (~5 %) is a cancellation, not a success.**
  - Its geometric-mean bias flattens resonance peaks, which acts roughly like self-shielding.
  - U-238 capture is still 32–37 % too low at k = 16–32.
  - The error does not shrink steadily as k grows (k=64 flips sign).
- **No compressor reproduces resonance shapes well enough for a shape-sensitive FOM.** This is the open problem for stage 2.

### 8.2 Uncertainty with the ENDF covariances: dilute vs shielded

| | dilute | shielded |
|---|---|---|
| k∞ rel. std, first order / MC (σ and ν̄) | 0.752 % / 0.752 % | **0.490 % / 0.481 %** |
| k∞ rel. std, first order / MC (σ only) | 0.610 % / 0.602 % | **0.217 % / 0.215 %** |
| share of variance: U-238 (n,γ) | 51.8 % | 5.5 % |
| share of variance: U-235 ν̄ | 34.0 % | **80.0 %** |
| share of variance: U-235 (n,f) | 13.2 % | 9.3 % |
| share of variance: H-1 (n,γ) | 0.7 % | 4.7 % |

![contributions](figures/shielded_contributions.png)

- **Self-shielding cuts the U-238 capture contribution from 541 to 115 pcm.** The resonance region, where its covariance lives, is weighted by a depressed flux.
- **U-235 ν̄ then dominates** at 439 pcm. Its contribution does not depend on the flux shape.
- **The infinite-dilution proxy therefore overstated the total uncertainty by ~1.5×,** and it got the ranking wrong.

Paired latent vs full space, physical prior:

| Run | latent PCA k=64 anchored: corr / slope / std ratio | latent AE k=8 anchored: corr / slope / std ratio |
|---|---|---|
| dilute, σ and ν̄ | 0.943 / 1.00 / 1.06 | 0.372 / 0.95 / 2.55 |
| **shielded, σ and ν̄** | **0.998 / 1.00 / 1.01** | 0.894 / 1.00 / 1.12 |
| dilute, σ only | 0.917 / 0.98 / 1.06 | 0.269 / 0.82 / 3.06 |
| **shielded, σ only** | **0.992 / 1.00 / 1.01** | 0.651 / 0.93 / 1.44 |

- **With the shielded FOM, the PCA latent space carries 98 % of the per-sample k∞ variance** (corr² for σ only).
  - The poorly compressed resonance region now matters less, because the flux there is depressed.
  - The perturbations that do matter (thermal U-235, H-1) are smooth and easy to compress.
- **The AE remains clearly worse.**

---

## 9. Experiment H — the project claim, tested on the whole library

**Claim:** a compact latent space is a faithful representation for uncertainty propagation. The perturbation that the evaluated covariances induce in a curve should survive the round trip encode → decode, for *every* curve, not only for one reactor scalar.

Why the earlier experiments cannot test this:
- k∞ is a single number. Its uncertainty is carried by a handful of directions: 90 % of its variance lies in 8–70 eigen-directions of the prior.
- The ENDF covariances are already a coarse group representation. The reactor prior has 1,763 groups and rank ≈ 800, versus 120,000 grid values.
- So a one-QoI study says little about whether the latent space is a good *general* UQ representation.

**Setup** (`heisenbig/library_uq.py`, `python -m heisenbig.library_uq --run …`):

| Item | Choice |
|---|---|
| QoIs | for every curve (558 nuclides × MT 1/2/18/102 = 1,758 curves): 3-group flux-weighted σ (thermal < 0.625 eV < resonance < 0.1 MeV < fast) → 5,274 QoIs |
| Prior | each nuclide's own MF=33 covariances, including cross-MT blocks; log-normal; 300 paired draws |
| Methods | `full`; `pca` = pipeline PCA k=64 (fitted on all rows); `pca_split` = PCA k=64 refitted on the 80 % training split; `ae` = pipeline AE k=8 (training split). All latent methods are anchored |
| Verdict per QoI | *reproduced* if corr(ΔQ_latent, ΔQ_full) ≥ 0.9 **and** \|std ratio − 1\| ≤ 10 %. QoIs with full-space rel. std < 1e-4 are excluded |
| Distribution | `xs_wide` grouped by nuclide (`applyInPandas`). Each task reads its ENDF file, builds the prior, samples and runs the compressors |

**Covariance coverage:**

| | MT1 | MT2 | MT18 | MT102 | all |
|---|---|---|---|---|---|
| curves with usable covariance | 163 | 199 | 73 | 214 | **649** (217 nuclides) |
| no MF=33, or only derived (NC) / LB=0 data | 395 | 357 | 15 | 340 | 1,107 |
| invalid (not positive semi-definite) | — | 2 | — | — | 2 (O-16, Li-6 MT2) |

Coverage note: ENDF/B-VIII.1 itself has no covariances for 341 of 558 materials. The 1,682 QoIs with non-negligible uncertainty are the test set.

New format support was needed for the library:
- LB=8 (short-range variance, grid-dependent) is now implemented.
- Blocks that are grossly non-PSD are rejected rather than "repaired". O-16 and Li-6 elastic have correlations up to 2×10⁶.

### 9.1 Validation and what the library's uncertainty looks like

![validation](figures/library_validation.png)

- **Full-space MC matches the first-order std.** The median difference is 3.7 % and the p95 is 15 %, consistent with 300-sample noise (±4 %). The QoIs are linear in the multipliers, so this checks the whole sampler: parsing, block expansion, log-normal transform and grid mapping.
- **The evaluated relative uncertainties span four decades:** 5th / 50th / 95th percentiles are 0.7 % / 9 % / 84 %.

### 9.2 Verdict

| Latent space | dims per curve | uncertain QoIs | **reproduced** | corr ≥ 0.9 | std within ±10 % | median corr | median std ratio |
|---|---|---|---|---|---|---|---|
| PCA k=64, fitted on all rows | 64 | 1,682 | **92.4 %** | 97.2 % | 92.7 % | 0.9999 | 0.999 |
| PCA k=64, fitted on the training split | 64 | 1,682 | **92.3 %** | 97.0 % | 92.4 % | 0.9999 | 0.998 |
| AE k=8, training split | 8 | 1,682 | 28.8 % | 66.1 % | 35.8 % | 0.953 | 0.961 |

| Reproduced [%] | train curves | held-out curves |
|---|---|---|
| PCA (training split) | 92.2 | 92.6 |
| AE | 29.5 | 26.1 |

![pass](figures/library_pass.png)

![corr vs ratio](figures/library_corr_ratio.png)

**Key message:**
- **The claim holds for PCA.** With 64 numbers per curve instead of 20,000 (312× smaller), the latent space carries the evaluated uncertainty of 92 % of all library QoIs.
- **This is not memorisation.** Held-out curves do as well as training curves.
- **The AE latent space is not a usable UQ representation.** Its encoder reacts to small perturbations with changes unrelated to them.

**Where PCA fails** (130 of 1,682 QoIs, training-split PCA):

| | thermal | resonance | fast |
|---|---|---|---|
| reproduced | 94.7 % | **83.9 %** | 98.5 % |
| std ratio > 1.1 | 1.8 % | 12.6 % | 0.9 % |

| full-space rel. std of the QoI | < 0.1 % | 0.1–1 % | 1–10 % | > 10 % |
|---|---|---|---|---|
| QoIs | 10 | 114 | 765 | 793 |
| reproduced (PCA, training split) | 0 % | 56 % | 94 % | 97 % |

- **Most failures inflate the std** (90 of 130 fail by ratio > 1.1). The round trip adds noise that is unrelated to the perturbation.
- **The failures concentrate in two places:**
  - in the resonance group, where §3 and §8 already showed that the compression is weakest;
  - in QoIs that are barely uncertain (< 1 %), where that noise floor is comparable to the physical signal.
- **The worst nuclides** are resonance-rich structural and heavy materials: Au-197, Ni-60, W-180/184 and Pt-194/196/197, with 40–50 % of their QoIs reproduced.

### 9.3 Dimensions and cost

| Representation | dimensions | reduction |
|---|---|---|
| energy grid, all 1,758 curves | 35,160,000 | |
| energy grid, the 649 curves with covariance | 12,980,000 | 1× |
| PCA latent (k=64), same curves | 41,536 | **312×** |
| AE latent (k=8), same curves | 5,192 | 2,500× (but fails) |

- **Wall clock: 420 s** for all 558 nuclides, 300 samples and 3 compressors on the 12 GB Docker VM. PCA only, at 16-way concurrency, takes **90 s**.
  - The AE limits the job to 4 concurrent tasks (memory).
  - A PCA-only run takes 34 s for 8 nuclides at 16-way concurrency.
- **Per-nuclide task time** (prior build + 300 samples × 3 compressors): the median is 5.9 s and the largest is Fe-56 at 18 s. That is 1,421 task-seconds in total, so 4-way concurrency gives the 420 s wall clock (~85 % parallel efficiency).
- **The job needs no driver-side data beyond the broadcast models.** Each task reads its own ENDF file and its rows of `xs_wide`.

---

## 10. Experiment I — error bars

Every result above came from one MC seed and one train/held-out split. `notebooks/07_error_bars.ipynb` repeats the headline numbers:
- **Library pass rates:** 5 runs for PCA, each with a new MC seed *and* a new split (`pca_split` is refitted each time); 3 MC seeds for the AE. Retraining the AE per split costs ~12 min per k, so its split stays fixed.
- **Held-out compressor metrics:** 5 splits.
- **Reactor MC:** bootstrap 95 % confidence intervals from the 2,000 stored paired samples.

**Library pass rates** (mean ± std over runs, %):

| | runs | reproduced | thermal | resonance | fast | train curves | held-out curves |
|---|---|---|---|---|---|---|---|
| PCA k=64 (refit per split) | 5 | **92.1 ± 0.3** | 95.2 ± 0.6 | 83.7 ± 0.5 | 97.9 ± 0.5 | 92.1 ± 0.2 | 92.2 ± 2.0 |
| AE k=8 | 3 | **29.5 ± 0.6** | 36.4 ± 0.8 | 37.9 ± 0.6 | 17.1 ± 0.8 | 30.1 ± 0.7 | 27.0 ± 1.1 |

**Held-out compressor metrics** (5 splits, mean ± std):

| | L2 median | collapse median | k∞ error, dilute | k∞ error, shielded |
|---|---|---|---|---|
| log-PCA k=64 | 0.257 ± 0.057 | 0.062 ± 0.006 | +37.2 ± 3.5 % | −5.7 ± 0.9 % |
| window-mean PCA k=64 | 0.246 ± 0.057 | 0.005 ± 0.001 | −0.2 ± 0.3 % | −10.1 ± 1.9 % |

**Reactor k∞ MC** (bootstrap 95 % CI):

| Run | full rel. std | PCA corr | PCA std ratio | AE corr | AE std ratio |
|---|---|---|---|---|---|
| dilute, σ+ν̄ | 0.752 % [0.731, 0.775] | 0.943 [0.939, 0.948] | 1.058 [1.042, 1.072] | 0.37 [0.33, 0.41] | 2.55 [2.44, 2.65] |
| dilute, σ only | 0.602 % [0.583, 0.620] | 0.917 [0.910, 0.924] | 1.064 [1.046, 1.082] | 0.27 [0.23, 0.31] | 3.06 [2.93, 3.18] |
| shielded, σ+ν̄ | 0.481 % [0.466, 0.495] | 0.998 [0.998, 0.999] | 1.005 [1.002, 1.007] | 0.89 [0.88, 0.90] | 1.12 [1.10, 1.14] |
| shielded, σ only | 0.215 % [0.209, 0.221] | 0.992 [0.991, 0.993] | 1.012 [1.006, 1.017] | 0.65 [0.62, 0.68] | 1.44 [1.39, 1.48] |

**Key message:** every conclusion survives the repeats.
- The PCA vs AE gap in pass rate (62 points) is about 100× the run-to-run spread.
- The dilute-vs-shielded change in k∞ uncertainty (752 vs 481 pcm) is far outside the CIs.
- The held-out split moves the shape error (L2) the most, ±0.06. Compare compressors on the *same* split, as all tables here do.
- **One honest limit:** the AE was trained on one split only. Its numbers carry no split-to-split error bar.

---

## 11. Experiment J — stage 4: what does "+0.5 % at energy E" do to k∞?

**Question** (the project's stage 4): how does a localised change in a cross section propagate to a safety-relevant quantity, and does it survive the latent space?

**Setup** (`heisenbig/sensitivity.py`, `python -m heisenbig.sensitivity --run … --fom shielded|dilute`):
- **Inputs:** the 6 reactor rows and ν̄ of U-235/U-238.
- **Perturbation:** +0.5 % in one of 300 log-uniform energy bins (~0.04 decades each). The response is S(bin) = Δln k∞ / 0.005.
- **Methods:**
  - `full` perturbs the curve.
  - `pca` / `ae` encode and decode the perturbed curve (anchored). ν̄ is not compressed.
- **Spark:** 96 tasks, one per (input, chunk of 25 bins), taking 12–18 s per FOM.
- **Linearity check:** for every input, the sum over bins equals the response to a uniform +0.5 % on the whole row, within 0.4 %.

![profiles](figures/sens_profiles.png)

### 11.1 Concrete answers (Δk∞ in pcm for +0.5 % in one bin)

| Perturbation | FOM | full space | through PCA k=64 | through AE k=8 |
|---|---|---|---|---|
| U-235 (n,f) at the thermal peak (0.0253 eV) | dilute | +10.3 | +6.7 | +2.1 |
| | shielded | +9.3 | +6.1 | +1.9 |
| U-235 ν̄ at the thermal peak | shielded | +28.9 | — | — |
| U-238 (n,γ) at the 6.67 eV resonance | dilute | **−71.9** | −42.0 | −6.5 |
| | shielded | **−3.8** | −3.3 | −0.7 |
| U-238 (n,γ) at the 20.9 eV resonance | dilute | −51.1 | −34.6 | −6.1 |
| | shielded | −3.0 | −2.8 | −0.7 |
| H-1 (n,γ) at thermal | shielded | −1.5 | −1.0 | −0.3 |

![u238](figures/sens_u238_dilute_vs_shielded.png)

**Physics:** self-shielding makes resonance peaks nearly irrelevant. Inside a strong resonance, extra capture also depresses the flux, and the two effects almost cancel. Raising U-238 capture by 0.5 % at 6.67 eV costs 72 pcm at infinite dilution but only 4 pcm when shielded. The total U-238 capture sensitivity drops from −0.48 to −0.12, and its weight moves from the resonance peaks to their wings and to the thermal range.

### 11.2 Whole-row (integral) sensitivities

| Input | S dilute (full / PCA / AE) | S shielded (full / PCA / AE) |
|---|---|---|
| U-235 (n,f) | 0.572 / 0.571 / 0.605 | 0.313 / 0.313 / 0.331 |
| U-235 (n,γ) | −0.075 / −0.075 / −0.080 | −0.122 / −0.122 / −0.128 |
| U-238 (n,γ) | −0.481 / −0.481 / −0.379 | −0.125 / −0.125 / −0.098 |
| H-1 (n,γ) | −0.031 / −0.031 / −0.031 | −0.051 / −0.051 / −0.051 |
| U-235 ν̄ | 0.976 | 0.976 |

PCA keeps every integral sensitivity within 0.3 %. The AE is off by up to 21 %, for U-238 capture.

### 11.3 The energy resolution of the latent space

Because S is linear, summing fine bins gives the response to a perturbation over a coarser group. The table shows the relative L1 error of the PCA profile:

| groups → | 1 | 3 | 6 | 15 | 30 | 100 | 300 |
|---|---|---|---|---|---|---|---|
| U-235 (n,f), shielded | 0.002 | 0.072 | 0.094 | 0.461 | 0.521 | 0.670 | 0.726 |
| U-238 (n,γ), shielded | 0.001 | 0.046 | 0.073 | 0.319 | 0.346 | 0.472 | 0.567 |
| U-238 (n,γ), dilute | 0.001 | 0.029 | 0.153 | 0.420 | 0.647 | 1.365 | 2.187 |
| H-1 (n,γ), shielded | 0.002 | 0.077 | 0.102 | 0.481 | 0.530 | 0.677 | 0.729 |

![resolution](figures/sens_resolution.png)

**Key message:**
- **Integrals are exact.** The PCA latent space reproduces whole-row sensitivities within 0.3 %. Its 3-group profile is within 3–8 %.
- **Energy resolution is limited.** At 15 or more groups the profile error is 30–70 %. A localised bump is smeared over about a decade, so the latent space cannot answer "+0.5 % at E" on its own.
  - This is structural. Through the latent space, a perturbation of one curve can only move along ≤ k = 64 basis directions, shared by 1,758 curves. So it cannot represent 300 independent localised bumps.
  - Even the smooth thermal peak of U-235 fission comes out 35 % too low.
- **This complements Experiment H.** There the QoIs were 3-group integrals, which is exactly the resolution the latent space has.
- **Practical recipe:** compute energy-resolved sensitivities in full space, which is cheap (12–18 s on Spark). Use the latent space for sampling-based propagation to integral quantities.

### 11.4 Where the k∞ uncertainty comes from, by energy

The MF=33/MF=31 prior is combined with the shielded sensitivity profile: the variance contribution of each group is S_d (CS)_d.

![density](figures/sens_uncertainty_density.png)

| share of k∞ variance [%] | thermal | resonance | fast | total |
|---|---|---|---|---|
| U-235 ν̄ | 77.4 | 2.5 | 0.0 | 80.0 |
| U-235 (n,f) | 9.0 | 0.2 | 0.0 | 9.2 |
| U-238 (n,γ) | 3.5 | 2.0 | 0.0 | 5.4 |
| H-1 (n,γ) | 4.5 | 0.2 | 0.0 | 4.7 |

With self-shielding, **94 % of the 490 pcm comes from the thermal range**: thermal ν̄ and fission of U-235, and thermal capture in U-238 and H-1. The resonance region, where the data are hardest to compress, contributes ~5 %.

---

## 12. Experiment K — scale-up: five temperatures, Spark scaling, and the Doppler coefficient

**Setup** (`heisenbig/multitemp.py`, `scripts/spark_scaling.sh`):
- **Data:** POINT2025 at 0 K, 293.6 K, 600 K, 900 K and 1200 K, i.e. 5 × 558 = 2,790 files. 0 K is the reconstructed but unbroadened data, the densest form.
- **Pipeline:** one ETL job over all directories and one resampling job, with `temperature_k` part of the curve key.
- **Analysis:** one temperature slice at a time, so the driver never holds more than 1,758 × 20,000 values.

### 12.1 Data volume and Spark performance

| | value |
|---|---|
| input | 2,790 files, **4.93 GB** of ENDF text |
| stage 1 output | **151.8 M** long rows, 2.99 GB Parquet; 0 failures |
| stage 1 time | 556 s (273 k rows/s) |
| stage 2 | 8,790 curves × 20,000 bin averages, 264 s → 1.41 GB |
| largest single curve | U-238 (n,γ) at 0 K: **1.79 M points** (108 k at 1200 K) |

| T | long rows | mean points per curve | U-238 (n,γ) points |
|---|---|---|---|
| 0 K | 75.2 M | 42,782 | 1,786,851 |
| 293.6 K | 21.0 M | 11,962 | 211,133 |
| 600 K | 19.4 M | 11,061 | 153,678 |
| 900 K | 18.4 M | 10,487 | 126,088 |
| 1200 K | 17.7 M | 10,079 | 108,037 |

Doppler broadening merges resonance structure, so higher temperatures need fewer points. The 0 K data alone are half of all rows.

**Strong scaling of stage 1** (293.6 K, 558 files, 21 M rows):

| local cores | 1 | 2 | 4 | 8 | 10 |
|---|---|---|---|---|---|
| time [s] | 156 | 83 | 49 | 36 | 35 |
| speedup | 1.0 | 1.87 | 3.17 | 4.37 | 4.43 |
| efficiency | 100 % | 94 % | 79 % | 55 % | 44 % |

![spark](figures/scale_spark.png)

- **Near-linear to 4 cores, then a plateau at ~4.4×.** One task parses one file, and file sizes are very skewed: the largest (U-238, Pu-239, …) hold ~10⁵–10⁶ points. A few long tasks therefore set the floor, together with the shared Parquet write and the Docker VM's I/O.
- **Throughput drops with the 0 K data.** The 5-temperature job runs at 273 k rows/s versus 597 k rows/s for 293.6 K alone. Its files are 3.5× larger on average, so the skew is worse. Splitting big curves inside a file, rather than one task per file, would be the next step.
- **Memory was the practical limit on the 12 GB VM, not CPU.** Two failures were fixed along the way:
  - the analysis driver held several temperature slices at once (fixed by freeing each slice);
  - Spark's default Parquet batch of 4,096 rows needs ~650 MB per task for 20,000-value rows (fixed with a 256-row batch).

### 12.2 The Doppler coefficient

k∞ is computed with the fuel (U-235, U-238) at temperature T and the moderator at 293.6 K, using both figures of merit. Its slope, α_D = dρ/dT, is the fuel-temperature coefficient: the prompt negative feedback that makes an LWR self-limiting.

![doppler](figures/scale_doppler.png)

| T interval | α_D, shielded FOM | α_D, infinite dilution | α_D via PCA basis (293.6 K) | α_D via PCA basis (all T) |
|---|---|---|---|---|
| 293.6 → 600 K | **−0.91 pcm/K** | +0.05 | −0.78 | +0.09 |
| 600 → 900 K | **−0.75 pcm/K** | +0.06 | −0.48 | +2.05 |
| 900 → 1200 K | **−0.66 pcm/K** | +0.06 | −0.38 | +2.50 |

**Key message:**
- **The dense data reproduce the physics of Doppler feedback.**
  - The coefficient is negative, and its magnitude falls with temperature as α ≈ −20/√T, the textbook behaviour.
  - Its size is smaller than the −2 to −4 pcm/K of a real UO₂ lattice. A homogenised mixture has weaker resonance self-shielding than a fuel pin, so this is expected for the proxy.
- **Infinite dilution cannot see Doppler at all** (≈ 0). Broadening conserves resonance integrals, so a Doppler study needs the shielded FOM.
- **The latent space does not carry the temperature effect.**
  - The 293.6 K basis gets the sign but is 14–42 % too small; the error grows with temperature.
  - A basis fitted on all temperatures gets the *wrong sign*. Its components are spent on the extreme 0 K resonance spikes, and its nominal k∞ is off by −21 to −23 %.
  - Doppler is a pure resonance-*shape* effect, the same weakness as in Experiments G and J. Temperature studies should run on the full-space data, which Spark handles in minutes.

---

## 13. Experiment L — how nuclear-data uncertainty moves the reactivity coefficients

**Question:** the project asks how uncertainty propagates to *safety-relevant* quantities. In reactor safety these are the feedback coefficients, more than k itself. How much does the evaluated nuclear-data uncertainty move them?

**Coefficients** (`heisenbig/coefficients.py`; the homogenised 4 % UO₂ + water cell, moderator cross sections at 293.6 K):
- **Doppler (fuel-temperature) coefficient** α_D = Δρ/ΔT, with the fuel cross sections at 600 K → 900 K (from the multi-temperature run).
- **Void coefficient** α_V = Δρ per % void, with the water density reduced by 10 % (H and the water's O scaled).

**A figure of merit that can compute them.** The two fixed-spectrum FOMs cannot:
- removing water then only removes H capture, so the void coefficient comes out **positive**;
- Doppler broadening conserves integrals, so infinite dilution sees no Doppler effect at all.

The new **`balance` FOM** (`uq.balance_kinf`) is a textbook infinite-medium slowing-down balance:
- Fission neutrons (Watt spectrum) slow down. In each energy bin a fraction 1 − exp(−a) is absorbed, with a = Σ_a Σ_p/(ξΣ_p Σ_t) Δu (narrow-resonance escape, with the shielding of §8).
- Survivors are absorbed in a thermal Maxwellian.
- k∞ = Σ absorbed × νΣ_f/Σ_a per source neutron. The neutron balance is exact.
- The spectrum now depends on the moderating power ξΣ_s, which is what the void coefficient needs.

The nominal k∞ is 1.40 at 293.6 K (1.38 with the fuel at 600 K), a plausible value for cold 4 % UO₂.

**Uncertainty:**
- **Prior:** MF=33/MF=31 for U-235/U-238 fission and capture, H-1/O-16 capture, U-235/U-238 ν̄, and the moderator elastic scattering (H-1 MT2: 0.83 % relative; O-16 MT2 is rejected as invalid).
- **Sampling:** 2,000 paired log-normal samples. Each draw is applied to all three states, so the coefficients are computed per sample.
- **Distribution:** one Spark task per 50 samples.
- **Check:** a first-order (sandwich) estimate from finite-difference sensitivities.

### 13.1 Model form vs nuclear data

| FOM | k∞ (fuel 600 K) | α_D [pcm/K] | α_V [pcm/%void] |
|---|---|---|---|
| dilute (fixed spectrum) | 1.005 | +0.06 | **+31** (wrong sign) |
| shielded (fixed spectrum, NR) | 1.643 | −0.75 ± 0.006 | **+52 ± 0.7** (wrong sign) |
| **balance (slowing-down, NR)** | **1.384** | **−2.70 ± 0.022** | **−62.2 ± 1.3** |

(± is the 1σ from nuclear data, 2,000 samples.)

![model vs data](figures/coef_model_vs_data.png)

**Key message:** the nuclear-data error bars are invisible at this scale. Moving between physically reasonable FOMs changes α_D by 4× and flips α_V's sign. For the coefficients, **model-form uncertainty dominates data uncertainty by one to two orders of magnitude**.

The balance-FOM values have the textbook signs. Doppler is −2.7 pcm/K, inside the usual −2 to −4 pcm/K for UO₂, and the void coefficient is negative, as in an under-moderated LWR lattice.

### 13.2 Uncertainty of k∞ and of the coefficients (balance FOM)

| Quantity | nominal | std, MC | std, first order | relative | PCA latent: std ratio / corr |
|---|---|---|---|---|---|
| k∞ | 1.384 | 507 pcm | 514 pcm | 0.51 % | 1.004 / 0.997 |
| α_D | −2.70 pcm/K | 0.0218 | 0.0220 | **0.81 %** | 1.003 / 0.988 |
| α_V | −62.2 pcm/%void | 1.32 | 1.35 | **2.1 %** | 1.007 / 0.989 |

![contributions](figures/coef_contributions.png)

| share of variance | k∞ | α_D | α_V |
|---|---|---|---|
| U-235 ν̄ | **70 %** | 25 % | — |
| U-238 (n,γ) | 15 % | **54 %** | 22 % |
| H-1 (n,γ) | 5 % | 1 % | **31 %** |
| H-1 elastic | 5 % | 16 % | 18 % (+9 % with its correlation to H-1 capture) |
| U-238 ν̄ | < 1 % | < 1 % | 6 % |

- **Different coefficients have different "uncertainty owners".**
  - k∞ is dominated by U-235 ν̄.
  - α_D by U-238 capture: Doppler acts on its resonances.
  - α_V by hydrogen, both capture and scattering, because voiding removes hydrogen.
  - So reducing the k uncertainty (better ν̄) would barely help the coefficients.
- **H-1 elastic scattering matters for the coefficients.** Leaving it out underestimates σ(α_V) by 14 % (1.14 → 1.32) and σ(α_D) by 8 % (0.0201 → 0.0218).
- **The PCA latent space carries the coefficient uncertainties** (std ratio 1.00–1.01, corr ≈ 0.99), although Experiment K showed it does not carry the coefficients' *nominal* values. Perturbation directions survive compression; resonance shapes do not.

### 13.3 Why the coefficients barely move

![distributions](figures/coef_distributions.png)

Across the 2,000 samples, k∞ of the reference, hot and voided states correlate at **0.9994–0.9999**. A coefficient is a difference between these states, so most of the 507 pcm cancels:

| Step | reactivity change | its nuclear-data std |
|---|---|---|
| fuel 600 → 900 K | −810 pcm | 6.5 pcm |
| 10 % void | −622 pcm | 13.2 pcm |
| (k∞ itself) | — | 507 pcm |

**Answer to the project question:** the evaluated nuclear-data uncertainty mainly shifts the *absolute* multiplication factor (~500 pcm, 1σ). The *feedback* that makes the reactor self-limiting is robust to it: the Doppler and void effects carry 1–2 % uncertainty and keep their sign in every sample. What decides the coefficients is the physics model. A fixed spectrum gets the void sign wrong.

**Limitations:**
- The cell is homogenised, infinite-medium and one-temperature for the moderator. There is no thermal-scattering law S(α,β).
- Not included: fission-spectrum (MF=35) and inelastic uncertainties, and cross-material covariances beyond U-235/U-238 fission.
- So absolute values (k∞ 1.38, α_V −62 pcm/%void) are proxy values. The *relative* conclusions (data vs model form, the uncertainty owners) are the result.

---

## 14. Big-data view: cost of the dense data

(How the pipeline is distributed, and every failure and fix along the way, is in [`bigdata_architecture.md`](bigdata_architecture.md).)

| Wall clock | ENDF MF=3 | POINT2025 |
|---|---|---|
| stage 1 ETL (Spark, 558 tasks) | 35 s | 50 s |
| stage 2 grid + PCA (+ held-out refits) | 22 s | 96 s |
| stage 2 AE sweep (Ray) | 246 s (4 k values) | 2,168 s (2 k values) |
| stage 3 latent AE MC | ~2 s | 8 s |
| AE parameters | ~4 M | ~41 M |
| full PCA-only pipeline | — | 2.5 min |

- **Spark scales well.** A 39× increase in rows costs +15 s of ETL.
- **The bottleneck moves to stage 2 and model size.**
  - The dense MLP AE grows linearly with N.
  - 10 concurrent Spark workers, each holding a 41 M-parameter model, crashed the JVM on the 12 GB VM. Torch-model MC is now capped at 4 partitions, and results are unchanged because seeds are set per batch.
- **The full-space MC needed a change at N = 20,000,** where an N×N `eigh` is infeasible.
  - Noise is drawn on a 2,000-point grid and interpolated.
  - Each Spark task is capped at 4e6 values, which means 33 samples per task.
- **The wide matrix is still small enough for the driver** (281 MB), so a distributed SVD is not needed yet.
- **The window compressors fit in 2–4 s,** about the same cost as plain PCA.

---

## 15. Suggested slide outline

| # | Slide title | One-line message | Visual |
|---|---|---|---|
| 1 | Sparse vs dense cross sections | MF=3 has no resonances; POINT2025 has 39× more points and a physical k∞ (1.005 vs 0.664) | `endf_vs_point2025_curves.png` + table §2 |
| 2 | Spark handles the growth | 21 M rows, ETL 50 s; bottleneck moves to the model | table §14 |
| 3 | PCA vs AE on dense data | PCA more accurate and ~1000× cheaper; AE's zero-mask advantage is gone | `endf_vs_point2025_compressors.png` |
| 4 | The hidden bias: Jensen's inequality | log-space models under-count U-238 capture 6.94 → 0.9–1.9 b → k∞ +50–75 % | table §4 (U-238 row) |
| 5 | Anchored latent MC | anchoring removes the bias; spread depends on the prior | `endf_vs_point2025_kinf.png` |
| 6 | Linear features in the resonance window? | fixes the integral, but the stored window mean is the real fix | `rrr_linear_metrics.png` |
| 7 | What the reconstructions look like | correct integrals, smeared shapes | `rrr_linear_u238.png` |
| 8 | Latent space as a UQ space | linear latent gives 19 % of the true spread; window-mean PCA ~1.25× | table §6.3 |
| 9 | A physical prior: ENDF covariances | k∞ uncertainty ≈ 750 pcm; U-238 capture, U-235 ν̄, U-235 fission dominate | `mf33_prior_relstd.png` + `mf33_kinf_contributions.png` |
| 10 | Does the latent space carry the physical uncertainty? | PCA yes (corr 0.92–0.94, slope ≈ 1), AE no (corr 0.27–0.37) | `mf33_paired.png` |
| 11 | A figure of merit that sees shapes | self-shielding: the "perfect" integral-preserving compressor is off by 9–33 % | `shielded_flux.png` + `shielded_compressors.png` |
| 12 | Uncertainty, done right | 490 pcm, U-235 ν̄ 80 %; infinite dilution overstated it 1.5× and ranked U-238 capture first | `shielded_contributions.png` |
| 13 | The claim, library-wide | PCA k=64 (312× smaller) reproduces the evaluated uncertainty of 92 % of 1,682 QoIs, held-out curves included; AE 29 % | `library_pass.png` + table §9.2 |
| 14 | Where it fails, and what it cost | resonance group and < 1 % QoIs; 558 Spark tasks in 7 min | `library_corr_ratio.png` + table §9.3 |
| 15 | Are these numbers stable? | 5 seeds/splits: PCA 92.1 ± 0.3 %, AE 29.5 ± 0.6 %; bootstrap CIs on all k∞ results | tables §10 |
| 16 | "+0.5 % at energy E" | U-238 capture at 6.67 eV: −72 pcm (dilute) vs −4 pcm (shielded); 94 % of the uncertainty is thermal | `sens_u238_dilute_vs_shielded.png` + `sens_uncertainty_density.png` |
| 17 | Energy resolution of the latent space | integrals exact (< 0.3 %), but only ~3–6 groups of energy resolution | `sens_profiles.png` + `sens_resolution.png` |
| 18 | Scale-up: 5 temperatures | 2,790 files, 4.9 GB → 152 M rows in one Spark job; 4.4× on 8 cores; skew and memory are the limits | `scale_spark.png` + tables §12.1 |
| 19 | Doppler feedback from the data | α_D = −0.9 → −0.7 pcm/K ∝ 1/√T; invisible at infinite dilution; latent space 14–42 % low or wrong sign | `scale_doppler.png` |
| 20 | Safety coefficients under uncertainty | α_D −2.70 ± 0.02 pcm/K, α_V −62 ± 1.3 pcm/%void: 1–2 %, vs 507 pcm on k∞; states correlate at 0.9995 | `coef_distributions.png` + table §13.2 |
| 21 | Model form beats nuclear data | fixed-spectrum FOMs flip the void sign; FOM choice moves α_D 4× | `coef_model_vs_data.png` |
| 22 | Who owns the uncertainty | k∞: U-235 ν̄; α_D: U-238 capture; α_V: hydrogen | `coef_contributions.png` |
| 23 | Takeaways and next steps | see §16 | — |

---

## 16. Takeaways and next steps

1. Use POINT2025, with bin-averaged resampling, for every physics statement.
2. Use PCA, not the AE, on dense data. Deep compression is a negative result here: the linear latent space wins on every test, so a linear representation is sufficient for this data.
3. Use anchored latent MC for UQ.
4. Store band integrals exactly. `WindowMeanPCACompressor` fixes the one-group bias at the cost of one coordinate.
5. Use the ENDF covariances (`--prior mf33`) for any statement about the size of the uncertainty. The synthetic prior is only a test signal.
6. Judge compressors with a shape-sensitive FOM (`--fom shielded`). Integral-only metrics hide smeared resonances, and they over-weight U-238 capture in the uncertainty.
7. The supported claim: **a 64-dimensional PCA latent space per curve carries the evaluated uncertainty of 92 % of the library's QoIs.** The remaining 8 % sit in the resonance region and in barely uncertain QoIs.
8. The latent space has the energy resolution of a few groups. Compute energy-resolved sensitivities in full space (seconds on Spark), and use the latent space for propagation to integral quantities.
9. Temperature (Doppler) effects are resonance-shape effects. Run them on the full-space data, with a shape-sensitive FOM.
10. For safety coefficients, use a FOM whose spectrum responds to the state (`--fom balance`). Nuclear data move the coefficients by 1–2 %; the model form moves them by factors and signs.

Next steps:
- Generalise to **several energy bands with exact means** (multigroup-preserving), and wire this in as a pipeline compressor option.
- **Compress resonance shapes, not only integrals.** Under the shielded FOM, no current compressor is within 5 % for the right reason. The same weakness causes most of the 8 % library failures.
- **AE split repeats** (~12 min per k per split) would complete the error bars. Every other headline number now has one.
- For energy-resolved sensitivities *through* a compact space, a representation with local support would be needed, e.g. per-nuclide or wavelet bases, or resonance-parameter (MF=2/MF=32) space.
- If time allows: a different deep-compression experiment (the current MLP AE is a negative result).
- **Spark ETL skew:** split the largest curves into several tasks (or use one task per curve, not per file) to get past the 4.4× plateau. Then run on the course cluster.

## Reproduce

```bash
bash scripts/download_endf.sh && bash scripts/download_point2025.sh
docker compose up -d --build
bash scripts/run_thin_e2e.sh --compressor ae --latent-anchor                  # ENDF MF=3 → data/processed/
bash scripts/run_thin_e2e.sh --source point --compressor ae --latent-anchor   # POINT2025 → data/processed/point2025-293.6K/
docker compose exec dev python -m heisenbig.pipeline --source point --compressor ae --uq-only --prior mf33
docker compose exec dev python -m heisenbig.pipeline --source point --compressor ae --uq-only --prior mf33 --prior-no-nubar
# the same three stage-3 runs again with --fom shielded (synthetic, mf33, mf33 --prior-no-nubar)
docker compose exec dev python -m heisenbig.library_uq --run data/processed/point2025-293.6K --n-samples 300 --compressors pca pca_split ae
# repeats: see the commands at the top of notebooks/07_error_bars.ipynb
docker compose exec dev python -m heisenbig.sensitivity --run data/processed/point2025-293.6K --fom shielded   # and --fom dilute
bash scripts/download_point2025.sh 0K 600K 900K 1200K
docker compose exec dev python -m heisenbig.coefficients --fom balance        # + --no-scattering; and --fom shielded
docker compose exec dev python -m heisenbig.multitemp --temps 0K 293.6K 600K 900K 1200K --out data/processed/point2025-multiT
docker compose exec -e CORES="1 2 4 8 10" dev bash scripts/spark_scaling.sh 293.6K
# then run notebooks 02_endf_vs_point2025 … 09_scale_up
```
