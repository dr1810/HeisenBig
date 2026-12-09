# ENDF MF=3 vs POINT2025: data, compressors and UQ

The same ENDF/B-VIII.1 evaluation in two forms, run through the same pipeline. All numbers come from the two full runs below. The tables and figures are reproduced by `notebooks/02_endf_vs_point2025.ipynb`, and the figures are saved to `data/processed/figures/endf_vs_point2025_*.png` (copies used by the report: `docs/figures/`). For a report/slide-ready version of all experiments, see [`experiments_report.md`](experiments_report.md).

```bash
bash scripts/run_thin_e2e.sh --compressor ae --latent-anchor                  # ENDF MF=3  → data/processed/
bash scripts/run_thin_e2e.sh --source point --compressor ae --latent-anchor   # POINT2025  → data/processed/point2025-293.6K/
```

## 1. The data

**ENDF MF=3** (`--source endf`) is the evaluated file as distributed. In the resolved resonance region (RRR), the resonances are stored as *parameters* (MF=2), and MF=3 holds only a smooth background. For U-235, fission and capture are exactly 0 from 1e-5 eV to 2.24 keV. **POINT2025** (`--source point`) is the same evaluation after NNDC reconstructed the resonances into pointwise σ(E) and Doppler-broadened them, here to 293.6 K.

| 558 materials, MT 1/2/18/102 | ENDF MF=3 | POINT2025 293.6 K |
|---|---|---|
| curves (nuclide, MT) | 1,758 | 1,758 |
| long rows = tabulated points | 0.54 M | **21.0 M** (39×) |
| points per curve, median / max | 97 / 41,080 | 4,255 / 273,142 |
| `xs_long` Parquet on disk | 9 MB | 411 MB |
| grid, resampling | 2,000 pts, point values | 20,000 pts, exact bin averages |
| wide matrix | 1,758 × 2,000 | 1,758 × 20,000 |
| exact zeros on the grid | **49.5 %** | **0.1 %** |
| stage 1 ETL wall clock | 35 s | 50 s |

Why bin averages: with ~10⁵ points per curve, narrow resonances fall between grid energies. Point sampling then hits or misses peaks at random. For U-238 capture, the one-group error at N=2000 is +4.4 % with point sampling and below 0.02 % with averaging. The two forms also change what is hard for a compressor: MF=3 is hard because of the zero "cliffs", and POINT2025 because of the resonance combs (figure `endf_vs_point2025_curves.png`).

## 2. Compressors (held-out curves)

Both compressors use the same 80/20 split of curves (352 held out). The reactor nuclides (U-235, U-238, H-1, O-16) are forced into training. Two metrics are reported:
- **rel. L2**: ‖σ̂ − σ‖ / ‖σ‖ on the grid, i.e. how well the shape is kept.
- **collapse error**: the error of the flux-weighted one-group ⟨σ⟩, i.e. what k∞ actually sees.

| Data | Compressor | L2 median | L2 p90 | collapse median | collapse p90 | training |
|---|---|---|---|---|---|---|
| ENDF | PCA k=8 | 1.18 | 4.89 | 0.330 | 1.13 | < 1 s |
| ENDF | PCA k=64 | 0.32 | 3.24 | **0.027** | 0.30 | < 1 s |
| ENDF | AE k=8 | **0.21** | **0.73** | 0.051 | **0.24** | 222 s |
| POINT2025 | PCA k=8 | 0.32 | 0.98 | 0.137 | 0.56 | < 1 s |
| POINT2025 | PCA k=32 | **0.24** | **0.96** | **0.083** | **0.45** | < 1 s |
| POINT2025 | AE k=8 | 0.34 | 0.98 | 0.132 | 0.56 | 723 s |
| POINT2025 | AE k=32 | 0.33 | 0.98 | 0.109 | 0.52 | 733 s |

(The POINT2025 sweep used k ∈ {8, 32} because of AE cost. See §4.)

- **On MF=3 the AE wins clearly**, because its mask head models the 49.5 % exact zeros.
- **On POINT2025 that advantage disappears.** There are only 0.1 % zeros, and PCA is as good as or better than the AE at every k, at a tiny fraction of the cost.
- **p90 ≈ 1 on POINT2025 for every model**: the worst 10 % of curves lose essentially all their structure.

## 3. Why both compressors fail on resonances, and what k∞ sees

These are the reactor rows that stage 3 perturbs (flux-collapsed ⟨σ⟩ in barns, original → reconstructed):

| Row | ENDF: PCA k=64 | ENDF: AE k=8 | POINT2025: PCA k=64 | POINT2025: AE k=8 |
|---|---|---|---|---|
| U-235 fission | 0.793 → 0.955 | 0.793 → 0.896 | 139.6 → 138.1 | 139.6 → 136.7 |
| U-235 capture | 0.135 → 0.189 | 0.135 → 0.150 | 26.1 → 25.2 | 26.1 → 23.1 |
| U-238 capture | 0.045 → 0.046 | 0.045 → 0.040 | **6.94 → 1.94** | **6.94 → 0.87** |

U-238 capture is the problem:
- 90 % of its ⟨σc⟩ comes from the resonance region (1 eV–20 keV).
- Both models work in log10 σ. A model that cannot represent every resonance returns roughly a *local average of log σ*. That is a geometric mean, far below the arithmetic mean that drives ∫σφ (Jensen's inequality).
- Checked directly: smoothing log σ over 25 grid bins gives ⟨σc⟩ = 2.94 b, while smoothing linear σ keeps it at 6.94 b.

The models under-count U-238 absorption, and k∞ from the reconstructed curves is biased:

| k∞ (one-group proxy) | ENDF MF=3 | POINT2025 |
|---|---|---|
| original curves | 0.664 | **1.005** |
| PCA-reconstructed (k=64) | 0.702 | 1.538 |
| AE-reconstructed (k=8) | 0.603 | 1.751 |

This is structural. Resonance positions are specific to each nuclide, so a single global basis with k ≤ 64 shared by 1,758 curves cannot hold every nuclide's resonance comb.

## 4. Monte-Carlo UQ: anchoring the latent space

**Plain latent MC** samples z0 + δ and decodes the result, so it is centred on the *reconstructed* curves and inherits the bias above.

**Anchored latent MC** (`--latent-anchor`, which adds the `latent_*_anchored` methods) instead computes log σ = log σ_orig + [g(z0+δ) − g(z0)]. The latent space still defines the perturbation directions, but the nominal is exact. The anchored methods use the same random draws as the plain ones.

All methods are calibrated to the same ~0.75 % RMS relative perturbation of σ.

| k∞ MC, 2000 samples | ENDF mean | ENDF std | POINT2025 mean | POINT2025 std |
|---|---|---|---|---|
| full grid space (reference) | 0.6642 | 0.0040 | 1.0049 | 0.0042 |
| latent PCA, plain | 0.7019 | 0.0043 | 1.5382 | 0.0046 |
| **latent PCA, anchored** | 0.6644 | 0.0042 | 1.0048 | 0.0052 |
| latent AE, plain | 0.6030 | 0.0038 | 1.7506 | 0.0045 |
| **latent AE, anchored** | 0.6642 | 0.0041 | 1.0049 | 0.0066 |

- Anchoring removes the bias on both datasets: every anchored mean is within 0.0003 of the original nominal.
- On MF=3 the anchored stds match full-space sampling within 5 %. **On POINT2025 they are larger: PCA +24 %, AE +56 %.** At equal RMS perturbation, the latent directions move σ coherently over large energy ranges, and those changes add up in the integral. The full-space kernel (0.5-decade correlation length) partly averages out. In other words, the UQ answer depends on the perturbation *prior*. Replacing the synthetic kernel with ENDF MF=33 covariances would give a physically motivated prior.

## 5. Cost of the dense data (big-data view)

| Wall clock | ENDF MF=3 | POINT2025 |
|---|---|---|
| stage 1 ETL (Spark, 558 tasks) | 35 s | 50 s |
| stage 2 grid + PCA (+ held-out PCA refits) | 22 s | 96 s |
| stage 2 AE sweep (Ray) | 246 s (4 k values) | 2,168 s (2 k values) |
| stage 3, latent AE MC | ~2 s | 8 s (at most 4 tasks hold the model) |
| AE parameters | ~4 M | ~41 M (input layer 2N = 40,000) |

- Spark absorbs the 39× growth in rows almost for free.
- The cost moves to stage 2. The dense MLP AE grows linearly in N (≈ 14 s/epoch on 2 threads), and its 41 M-parameter copies limit stage 3 concurrency on a 12 GB VM. Without the partition cap, 10 concurrent workers crash the JVM.
- Driver memory is still fine at N = 20,000 (the wide matrix is 281 MB), so distributed SVD is not needed yet.

## 6. Takeaways and next steps

1. Use POINT2025 for any physics statement. MF=3 k∞ (0.664) misses thermal U-235 fission entirely.
2. On dense data, prefer PCA over the current AE: it is more accurate here and about 1000× cheaper to train. The AE's design target (zero cliffs) is absent.
3. Use anchored latent MC for UQ. Plain latent MC is dominated by compression bias (+50–75 % in k∞ on POINT2025).
4. Better compression of resonance-dominated rows is the open problem. Candidates:
   - per-nuclide or per-energy-region bases, so resonance combs are not shared across nuclides;
   - compressing linear σ (or a variance-stabilised transform) instead of log σ in the RRR, which avoids the geometric-mean bias;
   - a flux-weighted loss for the AE.
5. Replace the synthetic full-space kernel with MF=33 covariances, since §4 shows the prior drives the std.

Caveat: k∞ is an infinite-dilution one-group proxy, with no resonance self-shielding and an analytic flux. It is not a reactor-physics result.

## 7. Follow-up: a linear transform in the resonance region (`notebooks/03_rrr_linear.ipynb`)

This tests whether linear features in the resonance window (1 eV–20 keV) fix the geometric-mean bias of §3. All variants use the same latent budget k and the same held-out split, on POINT2025.

| k = 32 | held-out L2 median | collapse median / p90 | U-238 ⟨σc⟩ (true 6.94 b) | k∞ reconstructed (true 1.005) | anchored MC std (full: 0.0041) |
|---|---|---|---|---|---|
| log-PCA | 0.242 | 0.083 / 0.452 | 0.90 b | 1.740 | 0.0052 |
| linear window, β = 0.25 (`HybridPCACompressor`) | 0.334 | 0.009 / 0.085 | 7.00 b | 1.003 | **0.0008** |
| log + exact window mean (`WindowMeanPCACompressor`) | **0.234** | **0.008 / 0.051** | 6.92 b | 1.020 | 0.0051 |

(At k = 64 the control is better still: L2 0.205, collapse 0.005 / 0.034, U-238 6.94 b, k∞ 0.997.)

- **The integral bias goes away, but not because of the linear transform.** It goes away because the window mean is stored exactly as one latent coordinate (on the log grid with a 1/E flux, that mean *is* the window's share of ⟨σ⟩). The control keeps log features plus that coordinate, and it is equal or better on every metric, including shape.
- **The linear latent space is a poor UQ space.** At the calibrated 0.75 % RMS perturbation, its k∞ std is only 19 % of full space, because relative changes land in the troughs between resonances.
- **No variant reproduces resonance shapes** (window L2 0.76–0.97). Integrals are right, shapes are smeared. That is enough for the one-group k∞ proxy, but not for self-shielding or energy-resolved sensitivities.
- **Recommendation:** use `WindowMeanPCACompressor` (window 1 eV–20 keV or 0.5 eV–100 keV). Next, generalise it to several bands with exact means (multigroup-preserving) and wire it into the pipeline as a compressor option.
