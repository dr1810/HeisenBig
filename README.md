# HeisenBig

Higher-dimensionality uncertainty quantification on ENDF/B-VIII.1 nuclear cross-section data.
This is the final project for NYU CS-GY Big Data, Fall 2026. The pipeline is Spark ETL → Ray/PyTorch compression → Spark Monte-Carlo UQ.

Background, conventions and the `endf` API cheat sheet are in **[AGENTS.md](AGENTS.md)**.

## Quick start

Requirements: Docker Desktop (or Docker Engine + Compose v2). The setup works natively on arm64 and amd64.

```bash
# 1. Data (not in git)
bash scripts/download_endf.sh          # ENDF/B-VIII.1 neutron sublibrary: 558 files, ~1.3 GB unpacked
bash scripts/download_point2025.sh     # optional: POINT2025 293.6 K, resonances reconstructed (243 MB; 0.7 GB unpacked)
bash scripts/download_ace_sample.sh    # optional: 80198.710nc ACE sample (streams a 3.5 GB archive)

# 2. Environment
docker compose up -d --build           # first build ~10 min; image ~4 GB
open http://localhost:8888             # JupyterLab, no token

# 3. Verify
docker compose exec dev pytest -q      # endf / Spark / PyTorch / Ray smoke tests
docker compose exec -w /workspace/notebooks dev \
  jupyter nbconvert --to notebook --execute --inplace 00_endf_docs_smoke_test.ipynb

# Optional: single-node HDFS (namenode:9000, UI http://localhost:9870)
docker compose --profile hdfs up -d
```

In code, use `from heisenbig.spark import get_spark` and call `get_spark(hdfs=True)` for HDFS.

| Port | Service |
|---|---|
| 8888 | JupyterLab |
| 4040 | Spark UI (while a session is alive) |
| 8265 | Ray dashboard |
| 9870 | HDFS NameNode UI (`hdfs` profile) |

To add a Python dependency, pin it in `docker/requirements.txt`, then run `docker compose build`.

## Thin end-to-end pipeline

A minimal version of all four stages. It runs on the ENDF files from `scripts/download_endf.sh` and needs nothing else.

| Stage | Module | What it does |
|---|---|---|
| 1 ETL | `heisenbig.etl` | Spark parses each ENDF file in a worker and writes MF=3 σ(E) for MT 1/2/18/102 to long Parquet `xs_long/`, partitioned by nuclide |
| 2 Grid + compression | `heisenbig.grid`, `heisenbig.compress`, `heisenbig.autoencoder` | Resamples every curve onto a shared 2000-point log grid (1e-5 eV–20 MeV) with ENDF interpolation laws, writes `xs_wide/`, and fits PCA on log10(σ). With `--compressor ae`, it also trains a masked autoencoder (one per k, in parallel on Ray) and compares it with PCA on a held-out split |
| 3 UQ | `heisenbig.uq` | One-group k∞ of a homogenised 4 % UO₂ + water mix. Monte Carlo runs in each compressor's latent space and in full grid space, distributed with Spark |
| 4 Analysis | `notebooks/01_thin_e2e.ipynb` | Plots the saved outputs: curves with reconstructions, reconstruction error vs k (PCA vs AE), and k∞ histograms |

```bash
bash scripts/run_thin_e2e.sh --quick                  # 8 nuclides, N=500, 400 samples → data/processed/quick/  (~20 s)
bash scripts/run_thin_e2e.sh                          # all 558 files, N=2000, 2000 samples → data/processed/  (~1.5 min)
bash scripts/run_thin_e2e.sh --compressor ae          # + autoencoder sweep k ∈ {8,16,32,64}, 150 epochs  (~7 min)
bash scripts/run_thin_e2e.sh --quick --compressor ae  # AE plumbing check: k ∈ {4,8}, 40 epochs  (~50 s)
bash scripts/run_thin_e2e.sh --source point          # POINT2025 293.6 K, N=20000 bin-averaged → data/processed/point2025-293.6K/  (~2.5 min)
bash scripts/run_thin_e2e.sh --source point --quick  # 8 nuclides, N=2000  (~30 s)
bash scripts/run_thin_e2e.sh --source point --compressor ae --latent-anchor   # + AE (k ∈ {8,32}) + anchored latent MC  (~40 min)
bash scripts/run_thin_e2e.sh --source point --uq-only --latent-anchor        # rerun stage 3 only, from saved models
bash scripts/run_thin_e2e.sh --help    # --source, --temperature, --latent-anchor, --uq-only, --nuclides, --n-grid, --n-samples, --k, --hdfs, --out, --ae-epochs, --ae-ks

docker compose exec dev pytest -q tests/test_pipeline.py
docker compose exec -w /workspace/notebooks dev \
  jupyter nbconvert --to notebook --execute --inplace 01_thin_e2e.ipynb
# the notebook reads data/processed/ by default; HEISENBIG_RUN=point2025-293.6K (or quick) picks another run
docker compose exec -w /workspace/notebooks dev \
  jupyter nbconvert --to notebook --execute --inplace 02_endf_vs_point2025.ipynb   # needs both full AE runs
```

The script runs inside the dev container; it calls `docker compose exec` for you when started on the host.
With `--hdfs`, start HDFS first and wait for it: `docker compose --profile hdfs up -d && docker compose exec namenode hdfs dfsadmin -safemode wait`.

### Autoencoder vs PCA (full run, 352 held-out curves, both trained on the same 1,406)

The autoencoder models *where* σ is exactly zero (a mask head) separately from *how large* it is (a log-value head). Those zero "cliffs" are what PCA fails on.

| Held-out rel. L2 error (linear σ) | PCA k=8 | PCA k=64 | **AE k=8** |
|---|---|---|---|
| median | 1.18 | 0.32 | **0.21** |
| mean | 2.29 | 1.34 | **0.58** |
| 90th percentile | 4.89 | 3.24 | **0.73** |

The AE plateaus at a median of about 0.21 for every k ∈ {8…64}, so the selection rule picks k=8. It reconstructs U-235 fission and capture about 10× better than PCA (rel. error 0.24 vs 2.5), with an exact zero mask.

**Better reconstruction does not yet mean a smaller k∞ bias.** The nominal k∞ is 0.664 from the original curves, 0.702 from PCA and 0.603 from the AE. The AE underestimates the flux-weighted U-238 fission and capture (−18 % / −10 %). PCA's smaller bias comes partly from its errors cancelling. Weighting the AE loss by flux importance is a natural next step.

### Dense data: POINT2025 (`--source point`)

NNDC's POINT2025 is the same ENDF/B-VIII.1 evaluation with the resonances reconstructed into pointwise σ(E) and Doppler-broadened (here 293.6 K). Stage 1 reads it unchanged: same Spark job, same long schema, with `source='point'` and the real temperature. Stage 2 bin-averages each curve onto the grid instead of point-sampling it, which would alias the narrow resonances. **Full comparison: [docs/endf_vs_point2025.md](docs/endf_vs_point2025.md)** (notebook `02_endf_vs_point2025.ipynb`). A report- and slide-ready write-up of all experiments, including the resonance-window test, is in **[docs/experiments_report.md](docs/experiments_report.md)**.

| Full run, 558 materials | ENDF MF=3 | POINT2025 293.6 K |
|---|---|---|
| long rows (stage 1) / exact zeros on grid | 0.54 M / 49.5 % | **21.0 M** / 0.1 % |
| wide matrix | 1758 × 2000 | 1758 × 20000 |
| held-out median rel. L2: PCA k=32 / AE k=8 | 0.60 / **0.21** | **0.24** / 0.34 |
| nominal k∞: original / PCA k=64 / AE k=8 | 0.664 / 0.702 / 0.603 | **1.005** / 1.538 / 1.751 |
| MC std of k∞: full / anchored PCA / anchored AE | 0.0040 / 0.0042 / 0.0041 | 0.0042 / 0.0052 / 0.0066 |

- **The AE's advantage disappears on dense data.** It was built for MF=3's exact-zero cliffs, which are gone. On POINT2025, PCA is as good or better and trains in under a second, while the AE sweep takes 36 min.
- **Both compressors lose the U-238 capture resonances** (⟨σc⟩ 6.94 b → 1.94 b with PCA, 0.87 b with the AE). Averaging log σ yields a geometric mean, far below ∫σ dE. That is why k∞ from reconstructed curves is +50–75 % too high.
- **`--latent-anchor`** centres latent MC on the original curves, so the latent space only supplies the perturbation directions. Its mean matches the original nominal within 0.0003 on both datasets.
- k∞ is an infinite-dilution proxy: it has no resonance self-shielding and uses an analytic flux.

**Physical prior (`--prior mf33`).** Stage 3 can sample the evaluated ENDF covariances (MF=33 cross sections, MF=31 ν̄) instead of the synthetic kernel:

```bash
docker compose exec dev python -m heisenbig.pipeline --source point --compressor ae --uq-only --prior mf33
```

On POINT2025, the k∞ uncertainty is ≈ 750 pcm (first order 0.752 %, MC 0.752 %). It is driven by U-238 capture (52 % of the variance), U-235 ν̄ (34 %) and U-235 fission (13 %). Every method shares the same draws, so each latent space is compared sample by sample: PCA k=64 follows the full-space Δk (corr 0.94, slope 1.00), while the AE does not (corr 0.37). Details: [docs/experiments_report.md](docs/experiments_report.md) §7, `notebooks/04_mf33_prior.ipynb`.

**Shape-sensitive figure of merit (`--fom shielded`).** The infinite-dilution k∞ only sees curve integrals. `--fom shielded` self-shields the flux with the narrow-resonance approximation (φ ∝ Σ_ref/Σ_t inside resonances), so k∞ depends on resonance shapes. This moves U-238 ⟨σc⟩ from 6.94 to 1.31 b and k∞ from 1.005 to 1.651.
- **Uncertainty:** with `--prior mf33` it is 490 pcm, dominated by U-235 ν̄ (80 %).
- **Compressors:** an integral-preserving one that looked exact under infinite dilution is off by 9–33 %.

Details: [docs/experiments_report.md](docs/experiments_report.md) §8, `notebooks/05_shielded_fom.ipynb`.

**Library-wide UQ (`python -m heisenbig.library_uq --run data/processed/point2025-293.6K`).** This tests the project claim on every curve that has an ENDF covariance: 649 curves of 217 nuclides, giving 1,682 uncertain 3-group QoIs. One Spark task per nuclide samples its MF=33 prior and compares full-space propagation with each latent space, paired per sample.
- **PCA k=64** (312× fewer dimensions than the 20,000-point grid) reproduces 92 % of the QoIs (corr ≥ 0.9, std within ±10 %), held-out curves included.
- **The AE** reproduces 29 %.
- **Runtime:** 7 min for all 558 nuclides.

Details: [docs/experiments_report.md](docs/experiments_report.md) §9, `notebooks/06_library_uq.ipynb`.

**Stage 4: "+0.5 % at energy E" (`python -m heisenbig.sensitivity --run … --fom shielded`).** This computes sensitivity profiles of k∞ for every reactor input over 300 energy bins, both in full space and through the latent space.
- **Integrals:** PCA keeps the integral sensitivities exactly (< 0.3 %).
- **Energy resolution:** only about 3–6 groups. Localised perturbations are smeared, so energy-resolved sensitivities should be computed in full space.
- **Self-shielding:** +0.5 % U-238 capture at the 6.67 eV resonance costs 72 pcm at infinite dilution but only 4 pcm when shielded.

**Scale-up (`python -m heisenbig.multitemp --temps 0K 293.6K 600K 900K 1200K`).** Five POINT2025 temperatures go through one Spark job.
- **Volume:** 2,790 files and 4.9 GB of text become 152 M rows in 556 s. Stage 1 scales to 4.4× on 8 cores (`scripts/spark_scaling.sh`).
- **Physics:** the fuel-temperature (Doppler) coefficient is −0.9 to −0.7 pcm/K, ∝ 1/√T. It is invisible at infinite dilution, and the PCA latent space gets it 14–42 % too small. Details: §12 of the report, `notebooks/09_scale_up.ipynb`. What broke along the way, and how the pipeline is distributed: [docs/bigdata_architecture.md](docs/bigdata_architecture.md).

**Reactivity coefficients under nuclear-data uncertainty (`python -m heisenbig.coefficients --fom balance`).** A slowing-down balance FOM (`--fom balance`) gets the textbook signs: Doppler −2.70 pcm/K and void −62 pcm/%void. With the ENDF covariances, these coefficients move by only 0.8 % and 2.1 % (1σ), while k∞ moves by 507 pcm. The states share their data errors, which cancel. The choice of figure of merit matters far more: fixed-spectrum FOMs flip the void sign. Details: §13 of the report, `notebooks/10_reactivity_coefficients.ipynb`.

Deep compression (the MLP autoencoder) is a negative result on this data: linear PCA wins on every test. Details: [docs/experiments_report.md](docs/experiments_report.md) §11, `notebooks/08_energy_sensitivity.ipynb`.

**Limitations of this version**
- **With `--source endf`, absolute k∞ is not physical.** ENDF MF=3 holds only a background in the resolved resonance region. U-235 fission and capture are exactly zero below 2.24 keV, so thermal fission is missing entirely. Use `--source point` for the resonances.
- **ν̄** is read from ENDF MF=1/MT=452 for U-235 and U-238. The constants 2.43 and 2.8 are only used if that read fails; they are not used in the current runs.
- **The flux spectrum is an analytic shape**, not a transport solution. Details and the decisions log are in [AGENTS.md](AGENTS.md) §8.

## Side project: fusion heat-transport PINN

`src/heisenbig/pinn/` holds a physics-informed neural network (PINN) for a normalised 1-D plasma
heat-transport surrogate with a manufactured exact solution. It is an educational surrogate, not
a validated fusion-plasma model. The project includes:
- Spark-generated Parquet datasets;
- PyTorch training of a PINN and a matched data-only baseline;
- an ablation over the physics weight with several seeds;
- Spark distributed evaluation with per-worker model caching;
- serial-vs-Spark scalability benchmarks.

```bash
bash scripts/run_pinn.sh smoke     # every step at toy size, ~5 min
docker compose exec dev pytest -q tests/test_pinn_physics.py tests/test_pinn_training.py tests/test_pinn_distributed.py
```

- README with all commands: [src/heisenbig/pinn/README.md](src/heisenbig/pinn/README.md)
- Technical report: [docs/fusion_pinn_report.md](docs/fusion_pinn_report.md)
- Lab notes: [docs/fusion_pinn.md](docs/fusion_pinn.md)

## Final presentation

[`presentation/`](presentation/README.md): `Final_Project_Presentation.pptx` (12 editable slides, 10 min,
speaker notes) and its PDF, `Speaker_Script.md`, `Q_and_A_Preparation.md`, and `generate_presentation.py`, which
rebuilds the deck. The shorter phase-4 deck remains in `docs/presentation/`.
