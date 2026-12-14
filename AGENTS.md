# AGENTS.md — HeisenBig project context

Shared context for AI coding agents (Claude Code, Codex, Cursor, …) and new teammates.
Read this before writing code. Keep it current when decisions change.

---

## 1. Project in one paragraph

**Higher-Dimensionality Uncertainty Quantification in Nuclear Reactor Physics** — NYU CS-GY Big Data,
Fall 2026 final project. Team: Dharun Ramesh, Seho Kim.

Evaluated nuclear cross sections (ENDF/B-VIII.1) are tabulated on very fine energy grids; treating
every energy point as an independent uncertain input gives UQ problems with up to millions of
dimensions. We (1) ETL the cross-section data with Spark into Parquet on HDFS, (2) learn a compact
non-linear latent representation with distributed PyTorch / Ray, (3) run Monte-Carlo UQ in that
latent space with Spark, and (4) analyse how perturbations (e.g. "+0.5 % at energy E") propagate to
safety-relevant quantities.

```
[1] ENDF → Spark ETL → Parquet/HDFS  →  [2] Deep compression (Ray / DDP PyTorch)
      →  [3] Latent-space Monte-Carlo UQ (Spark)  →  [4] Final analysis
```

---

## 2. Repository layout

```
AGENTS.md              ← this file (CLAUDE.md just points here)
docker-compose.yml     ← shared environment (dev container + optional HDFS)
docker/                ← Dockerfile, pinned requirements, HDFS image/config
scripts/               ← download_endf.sh, download_point2025.sh, download_ace_sample.sh, spark_scaling.sh;
                         run_thin_e2e.sh (pipeline entry point)
notebooks/             ← 00_endf_docs_smoke_test (env check), 01_thin_e2e (stage 4 analysis),
                         02_endf_vs_point2025 (MF=3 vs POINT2025 comparison),
                         03_rrr_linear (resonance-window transform experiment),
                         04_mf33_prior (ENDF covariances as the MC prior),
                         05_shielded_fom (NR self-shielded k∞, a shape-sensitive FOM),
                         06_library_uq (the project claim tested on the whole library),
                         07_error_bars (repeats over seeds/splits, bootstrap CIs),
                         08_energy_sensitivity (stage 4: sensitivity profiles, latent energy resolution),
                         09_scale_up (5 temperatures, Spark scaling, Doppler coefficient),
                         10_reactivity_coefficients (UQ of the Doppler and void coefficients)
src/heisenbig/         ← importable project code (PYTHONPATH=/workspace/src in container)
  spark.py             ← get_spark(hdfs=...) SparkSession factory
  etl.py               ← stage 1: ENDF files → long Parquet (Spark, one task per file)
  grid.py              ← stage 2a: shared log grid + resampling via Tabulated1D (applyInPandas)
  compress.py          ← stage 2b: Compressor interface (encode/decode) + PCA baseline, split helpers
  autoencoder.py       ← stage 2b option: masked MLP autoencoder + Ray sweep over k (--compressor ae)
  uq.py                ← stage 3: k_inf figure of merit, reference flux, Spark MC (latent vs full)
  covariance.py        ← stage 3 option: ENDF MF=33/MF=31 covariance prior (--prior mf33), sandwich rule
  library_uq.py        ← stage 3c: library-wide UQ (every curve's 3-group QoIs, full vs latent, Spark)
  sensitivity.py       ← stage 4: energy-resolved "+0.5 % at E" sensitivities of k∞ (full vs latent, Spark)
  multitemp.py         ← scale-up: several POINT2025 temperatures in one run, Doppler coefficient
  coefficients.py      ← nuclear-data uncertainty of the Doppler and void coefficients (balance FOM)
  pipeline.py          ← `python -m heisenbig.pipeline [--quick] [--hdfs]` runs stages 1→3
  pinn/                ← side project: fusion heat-transport PINN (physics, sampling, Spark/Parquet
                         datasets, plots; `python -m heisenbig.pinn.generate [--quick]`; model.py,
                         train.py, experiment.py: `python -m heisenbig.pinn.experiment` baseline vs PINN;
                         distributed.py, bench.py, ablation.py, report.py: Spark evaluation, benchmarks)
tests/                 ← pytest; test_environment.py (env), test_pipeline.py (pipeline),
                         test_covariance.py (MF=33 prior), test_pinn_physics.py (PINN physics/data),
                         test_pinn_training.py (PINN model/training),
                         test_pinn_distributed.py (Spark evaluation, ablation, report)
docs/                  ← longer notes: bigdata_architecture.md (distribution design, lessons learned),
                         endf_vs_point2025.md (lab notes), experiments_report.md
                         (report/slide-ready summary of all experiments), figures/ (PNGs it embeds)
                         fusion_pinn.md (PINN equations, assumptions, dataset layout)
data/                  ← git-ignored. raw/, processed/, downloads/
```

Data layout (after running the scripts):

| Path | Content |
|---|---|
| `data/raw/endf-b8.1/neutrons/n-ZZZ_Sy_AAA.endf` | 558 ENDF-6 neutron sublibrary files (~1.3 GB) |
| `data/raw/point2025/<T>/ZAzzzaaa[.mN]` | POINT2025 pointwise files per temperature (293.6 K: 558 files, ~0.7 GB) |
| `data/raw/ace/80198.710nc` | One sample ACE table (Hg-198, ENDF/B-VII.1, 293.6 K) |
| `data/processed/` | Full pipeline outputs (see `pipeline.py` docstring for the file list) |
| `data/processed/quick/` | `--quick` run outputs (kept separate so they never overwrite the full run) |
| `data/processed/point2025-<T>/` | `--source point` run outputs (`quick/` inside for `--quick`) |
| `data/processed/pinn/<quick\|full>/` | PINN point sets (`train/`, `eval/`, `metadata.json`, `figures/`) |

---

## 3. Environment (everyone uses the same container)

```bash
bash scripts/download_endf.sh          # ENDF/B-VIII.1 neutrons (~344 MB download)
bash scripts/download_point2025.sh     # POINT2025 293.6 K, dense pointwise (~243 MB download)
bash scripts/download_ace_sample.sh    # optional: one ACE table for the ACE examples
docker compose up -d --build           # JupyterLab → http://localhost:8888 (no token)
docker compose exec dev bash           # shell inside the container
docker compose --profile hdfs up -d    # + HDFS (namenode:9000, UI http://localhost:9870)
docker compose exec dev pytest -q      # environment smoke tests
```

Stack inside `heisenbig/dev` (pinned in `docker/requirements.txt`):
Python 3.12 · OpenJDK 17 · PySpark 4.3 (local mode) · PyTorch 2.15 CPU · Ray 2.60 · endf 0.1.12 ·
numpy/scipy/pandas/pyarrow/matplotlib/seaborn · scikit-learn (PCA/SVD baselines) · tqdm · JupyterLab. Repo is bind-mounted at `/workspace`.

Rules for agents:
- **Run code inside the container** (`docker compose exec dev …`), not on the host — host Python
  versions differ.
- Add a dependency by pinning it in `docker/requirements.txt` and rebuilding; never `pip install`
  ad hoc in notebooks.
- Never commit anything under `data/`. Use the download scripts.
- Spark local mode is the default; for HDFS use `src/heisenbig/spark.py::get_spark(hdfs=True)` which
  sets `dfs.client.use.datanode.hostname=true` (required across containers).
- The Docker Desktop VM has ~12 GB RAM on the reference machine — don't load all 558 materials into
  one driver process; parallelise per file with Spark.

---

## 4. Physics background (just enough to not make mistakes)

**Microscopic cross section σ(E)** — effective area (unit **barn**, 1 b = 1e-24 cm²) describing the
probability that a neutron of incident energy **E** undergoes a given reaction with a nucleus.
Depends on target nuclide, reaction channel, energy, and temperature (Doppler broadening).

**Energy range**: ~1e-5 eV (thermal tail) → 20 MeV (up to 150–200 MeV for some evaluations).
Always plot on log-log axes. All ENDF energies are in **eV**.

**Energy regions**
1. *Thermal* (< ~1 eV): smooth, often ∝ 1/v for capture.
2. *Resolved resonance region (RRR)*: sharp, narrow peaks (resonances) where E matches a compound
   nucleus level. U-235 RRR extends to a few keV; U-238 to ~20 keV. Peaks can span 3–4 orders of
   magnitude → this is where "millions of points" come from after reconstruction.
3. *Unresolved resonance region (URR)*: resonances overlap/unmeasurable; given as averaged
   parameters + probability tables.
4. *Fast / continuum*: smooth, model-based.

**Key point for this project**: in an ENDF-6 file, resonances are stored as **parameters (MF=2)**,
not as points. MF=3 only contains a smooth *background* in the RRR. A dense pointwise σ(E) requires
resonance reconstruction (+ Doppler broadening), as done by NJOY (RECONR/BROADR) — the `endf`
package does **not** do this. Pointwise sources:
- NNDC **ENDF/B-VIII.1 POINT2025** library (pre-reconstructed, several temperatures) —
  https://www.nndc.bnl.gov/endf-library/B-VIII.1/POINT2025 — likely the best dense source for us.
- **ACE** files (LANL Lib81 for VIII.1, ~9.4 GB; ENDF71x for VII.1) — already reconstructed and
  broadened; readable with `endf.ace`.
- OpenMC's `openmc.data` can also reconstruct RRR from MF=2 (not installed yet).

**Uncertainty/covariance data**: ENDF provides covariance files — MF=33 (cross-section covariances,
on coarse energy groups), MF=32 (resonance parameter covariances), MF=31 (ν̄), MF=34/35
(angular/energy distributions). These are the physically motivated priors for UQ sampling.
Verified with endf 0.1.12 on VIII.1 U-235: **MF=33 is parsed** into `section_data[33, MT]`
(87 sections, keys `ZA, AWR, MTL, NL, subsections`); **MF=31 and MF=35 are NOT parsed** (UserWarning
"ignored") — only `section_text` is available for those, so parse them ourselves if needed.

Verified scale gap: U-235 (n,γ) in ENDF MF=3 has only **111 points**; the reconstructed ACE Hg-198
(n,γ) has **3,180** points on its grid. Use a pointwise source (below) for the dense data.

**Quantities of interest for UQ** (stage 4): k_eff (criticality/reactivity margin), reaction rates,
power peaking. A cheap proxy without a transport code: one-group / few-group collapsed cross
sections with a fixed flux spectrum (e.g. thermal Maxwellian + 1/E + fission spectrum), and
infinite-medium k∞ = ν Σ_f / Σ_a.

---

## 5. ENDF-6 format essentials

Fixed-width 80-column text. Each line: 6 × 11-char fields, then MAT (4), MF (2), MT (3), line no.
Floats omit the "E": `9.223500+4` = 9.2235e4.

- **MAT** — material id (U-235 = 9228).
- **MF** — file = data type. **MT** — section = reaction.
- **TAB1 record** → `endf.Tabulated1D` (x, y, breakpoints, interpolation laws).

| MF | Content | MF | Content |
|---|---|---|---|
| 1 | General info, ν̄ (MT452/455/456) | 6 | Energy–angle distributions |
| 2 | Resonance parameters (MT151) | 12–15 | Photon production |
| 3 | Cross sections σ(E) | 31–35 | Covariances (33 = σ covariances) |
| 4 | Angular distributions | 40 | Radionuclide production covariances |
| 5 | Energy distributions | | |

| MT | Reaction | MT | Reaction |
|---|---|---|---|
| 1 | total | 102 | (n,γ) radiative capture |
| 2 | elastic | 103 / 107 | (n,p) / (n,α) |
| 4 | inelastic (sum of 51–91) | 452 | ν̄ total |
| 16 / 17 | (n,2n) / (n,3n) | 455 / 456 | ν̄ delayed / prompt |
| 18 | fission (total) | 151 | resonance parameters (MF=2) |

Interpolation laws (INT): 1 histogram, 2 lin-lin, 3 lin-log (y linear in ln x), 4 log-lin,
5 log-log. Never resample with plain `np.interp` when INT≠2 — call the `Tabulated1D` object.

ENDF-6 manual: https://www.nndc.bnl.gov/endfdocs/ENDF-102-2023.pdf

---

## 6. `endf` Python package cheat sheet (v0.1.x, docs PDF v0.1.1)

```python
import endf

# Low-level
mat = endf.Material('data/raw/endf-b8.1/neutrons/n-092_U_235.endf')
mat.MAT, mat.sections                     # 9228, [(MF, MT), ...]
mat.section_text[12, 75]                  # raw 80-col text of a section
mat.section_data[3, 16]                   # dict: ZA, AWR, QM, QI, LR, sigma(Tabulated1D)
endf.get_materials(path)                  # list[Material] for multi-material files

# Tabulated1D (TAB1)
xs = mat.section_data[3, 16]['sigma']
xs.x, xs.y, xs.breakpoints, xs.interpolation, xs.n_pairs, xs.n_regions
xs(9.5e6); xs(np.linspace(6e6, 8e6, 10)); xs.integral()

# High-level
u235 = mat.interpret()                    # or endf.IncidentNeutron.from_endf(path)
u235.reactions                            # {MT: Reaction}
u235[18], u235['n,2n']                    # index by MT or reaction name
rx = u235[16]; rx.xs['0K']; rx.products; rx.q_reaction; rx.q_massdiff; rx.redundant
p = rx.products[-1]; p.name, p.yield_, p.emission_mode, p.distribution

# ACE (arrays are 1-based: index 0 is a padding zero)
table = endf.ace.get_table('data/raw/ace/80198.710nc')
table.nxs, table.jxs, table.xss, table.temperature, table.zaid, table.data_type
hg198 = table.interpret()                 # IncidentNeutron; xs keys like '294K'
endf.ace.get_tables(path), endf.ace.get_libraries_from_xsdir(xsdir)
```

Gotchas: ENDF-sourced cross sections only exist at `'0K'`; ACE data has temperature keys.
ACE energies are converted MeV→eV by `Tabulated1D.from_ace(convert_units=True)`.
Docs: https://endf-python.readthedocs.io

---

## 7. Data-engineering conventions (implemented in the thin pipeline)

Long/tidy Parquet partitioned by nuclide, one row per (nuclide, MT, temperature, energy):

```
za:int, nuclide:str, mat:int, mt:int, reaction:str, temperature_k:float,
energy_ev:double, xs_barn:double, interp_law:int, source:str ('endf'|'ace'|'point'), idx:int
```

`idx` is the point's position within its curve. ENDF repeats an energy at discontinuities, so
order by `idx`, never by `energy_ev`. `interp_law` is the law of the interval *ending* at that
point; `etl.arrays_to_tab` rebuilds an equivalent `Tabulated1D` from (energy, xs, interp_law).

Wide table (`xs_wide/`): one row per (nuclide, MT) with metadata + `n_points` + `xs`, an
`array<double>` of length N whose element j is σ at grid energy j. Grid definition is in
`xs_wide_grid.json` (emin, emax, n, energies).

---

## 8. Open questions / decisions log

Open:
- UQ figure of merit: k∞ proxies (dilute / shielded / balance) vs real transport (OpenMC). The
  balance FOM gets the coefficient signs right; a transport solve is out of scope for now.
- Cluster target: local Docker for dev; course cluster (Dataproc/HPC) for scale runs. *TBD.*
- Compressor: the masked AE beats PCA on reconstruction (below), but its nominal k∞ bias is
  larger (−0.061 vs PCA +0.038) because it underestimates the flux-weighted U-238 σf and σc.
  Candidates: a flux-importance-weighted loss, more epochs (best checkpoints sit at the end of
  training), and re-checking on dense POINT2025 data, where the curve structure differs.
- Compressing resonance-dominated rows (POINT2025): PCA and AE both lose U-238 capture
  (⟨σc⟩ 6.94 b → 1.94 / 0.87 b). Cause: log-space models return ~10^mean(log σ), a geometric
  mean. Candidates: per-nuclide / per-region bases, a linear or variance-stabilised transform in
  the RRR, flux-weighted AE loss. Details: docs/endf_vs_point2025.md.
- Error bars: the AE has no split-to-split repeats (retraining costs ~12 min per k per split).
- Resonance shapes: under the shielded FOM no compressor is right for the right reason. Window-mean
  PCA is −9 to −33 % in k∞. Log-PCA is ~±5 %, but only by cancellation (U-238 σc −32 to −37 %).
  Candidates: per-nuclide or per-resonance bases, compressing the shielded flux-weighted
  quantity, a shape-aware loss for the AE.
- The shielded k∞ (1.65) has a fixed spectrum shape and a homogenised cell, so it is still a proxy.
- Multiple temperatures: `multitemp.py` runs several in one job, but `pipeline.py` / `library_uq` /
  `sensitivity` still take one temperature per run.

Decisions (thin end-to-end pipeline, branch `feat/thin-e2e`, 2026-11-25):
- **Data**: thin version uses ENDF MF=3 at 0 K, MT 1/2/18/102 only. MF=3 is only a background
  in the RRR, e.g. U-235 MT18/102 are exactly 0 from 1e-5 eV to 2.24 keV. Absolute k∞ is
  therefore not physical; the pipeline is built so a pointwise source can replace stage 1 input.
- **ETL**: Spark parallelises over file paths; each task parses one file and emits one record
  per curve with arrays, which Spark explodes (avoids millions of Python Row objects). Failures
  are logged to `etl_errors.json`, not fatal. All 558 files currently parse.
- **Grid**: log-uniform, 1e-5 eV–20 MeV, N=2000 (quick: 500). Values outside a curve's range
  are 0. Wide rows store σ as an array column, not 2000 separate columns.
- **Features**: log10(σ + 1e-10). Zeros become −10, which creates cliffs PCA handles poorly.
- **PCA**: fitted once with up to 64 components; error = per-curve relative L2 in linear σ.
  `choose_k` = smallest k with median error ≤ 1 %, else the largest k. On the full run nothing
  meets 1 % (k=64 median 30 %), so k=64 is chosen.
- **Figure of merit**: one-group k∞ = Σ N ν̄σf / Σ N (σf + σc) for homogenised 4 % UO₂ + water
  (fuel/water volume 0.35/0.65, cold densities; derivation in `uq.py`). ν̄(E) is read from
  MF=1/MT=452 for U-235/U-238 (constants 2.43 / 2.8 are only a fallback). The reference flux is an
  analytic Maxwellian + 1/E + Watt mix (25/35/40 % of flux), not a transport solution.
- **MC**: both schemes are calibrated to ~0.75 % RMS relative σ perturbation and applied to the
  MT18/MT102 rows of U235/U238/H1/O16. Full space: squared-exponential correlation in log10 E,
  length 0.5 decades, factor via `eigh` (its cost is included in full-space timing). One Spark task
  per batch of 250 samples, seeded by (seed, method, batch) so results do not depend on
  partitioning. They are identical on local FS and HDFS. (Latent scheme: see the AE decisions below;
  PR #2 used an isotropic σ_z = 0.0075/ln10·√(N/k) instead.)

Decisions (autoencoder option, branch `feat/autoencoder`, 2026-11-26):
- **Option, not default**: `--compressor ae` adds the AE; PCA alone stays the default. PCA-only
  runs delete a stale `compressor_comparison.json` / `models/ae.pt` from the output dir.
- **Model**: MLP 2N → 512 → 256 → k → 256 → 512 → 2N. Input is [standardised log10 σ (0 where
  σ = 0) | presence mask]. Outputs are [mask logits | log-values]. Loss is BCE(mask) + MSE(log-value
  where σ > 0). Decoding gives exactly 0 where logit ≤ 0 and clips log-values to the training range.
  A 1-D conv AE was tried first and dropped: ~9 s/epoch on CPU vs ~1 s for the MLP.
- **Training**: AdamW + OneCycle (peak 2e-3), batch 64, 150 epochs. A validation check every 10
  epochs keeps the best checkpoint by held-out median error. The torch seed is set *before* the
  network is built; otherwise weight init depends on process RNG state and runs differ.
- **Fair comparison**: a shared 80/20 row split (seed 0). The reactor nuclides' rows are forced
  into training, because stage 3 encodes them. PCA is refit on the training split for the table,
  `compressor_comparison.json`. If no rows can be held out (e.g. `--nuclides` with only reactor
  nuclides), it falls back to in-sample evaluation and records `"in_sample": true`.
- **AE k**: `choose_k_tolerance` = smallest k meeting 1 %, else within 10 % of the best held-out
  median. "Largest k" would waste dimensions on a plateau. Full run → k=8.
- **Ray**: one Ray task per k (CPUs split evenly), run in a *spawned child process*. Starting Ray
  inside the Spark driver process breaks Py4J (ConnectionResetError on the next Spark call, even
  without `ray.shutdown()`).
- **Latent MC (all compressors)**: perturb z0 + c·s∘ε, where s is the per-dimension std of the
  compressor's codes over all rows. The scalar c is calibrated empirically (fixed-point on a fixed
  draw) to the target RMS relative σ perturbation, since AE latent units are arbitrary. This also
  changes the PCA latent MC: std 0.0018 (PR #2, isotropic) → 0.0043, now comparable to full space
  (0.0040).
- **Spark workers** decode the AE with `torch.set_num_threads(1)` to avoid oversubscription. The
  model is pickled via `torch.save` bytes (`__getstate__`).
- **HDFS**: `--hdfs` puts the Parquet datasets under `/heisenbig/<out-name>/`; JSON and model
  artifacts stay local. After `--profile hdfs up`, run
  `docker compose exec namenode hdfs dfsadmin -safemode wait` before writing, or the namenode
  rejects writes while still in safe mode.

Decisions (dense data, branch `feat/point2025`, 2026-12-07):
- **Source**: NNDC POINT2025 (PREPRO 2025: resonances reconstructed, Doppler-broadened, all
  lin-lin, MF=1–3), chosen over ACE Lib81 (~9.4 GB, MeV units, ACE-only tooling) and openmc
  reconstruction (new dependency). `--source point --temperature 293.6K`; the default stays
  `--source endf`, whose outputs are bit-identical to before.
- **Download**: `scripts/download_point2025.sh [T ...]`. NNDC publishes no checksum for POINT2025,
  so the 293.6 K MD5 is recorded in the script and other temperatures get `gzip -t`.
- **Names**: `ZA092235` → `U235`, `ZA095242.m1` → `Am242_m1`, so nuclide names match the ENDF
  library one-to-one (558 = 558). `temperature_k` comes from MF=1/MT=451 TEMP and `source` from
  the filename.
- **MF=2 is dropped before parsing** (`etl.read_material`): endf 0.1.12 fails on the
  unresolved-region MF=2 records of 53 POINT2025 files (float-formatted integer fields). We never
  use MF=2. With it dropped, 558/558 files parse.
- **Grid mode `average`** for point data: exact lin-lin bin averages (edges at the geometric
  midpoints). Point sampling aliases narrow resonances. One-group U-238 σc error vs a
  400k-point reference is +4.4 % (N=2000), −1.6 % (5000), +0.19 % (10000) and −0.01 % (20000)
  with point sampling, but ≤ 0.02 % at every N with averaging. The default N for point is 20000
  (quick: 2000). Averaging makes the grid size choose how much resonance shape is kept, not
  the k∞ accuracy.
- **Full-space MC at large N**: an N×N `eigh` is infeasible at N=20000. When N > `full_corr_n`
  (2000), noise is drawn on a 2000-point log grid and linearly interpolated, so runs with N ≤ 2000
  are unchanged. The MC batch is capped at `max_batch_values` = 4e6 (samples × rows × N) per Spark
  task: 250 → 33 samples at N=20000.
- **Full run (293.6 K)**: 21.0 M long rows (MF=3: 0.54 M, 39×), wide 1758 × 20000. Wall clock:
  2.5 min (ETL 45 s, grid + PCA 78 s, UQ 25 s). k∞ (original) = 1.005, an infinite-dilution
  proxy (no self-shielding), vs 0.664 on MF=3. MC std: full 0.0042, latent PCA 0.0046.
- **AE on POINT2025** (`--compressor ae`, default k ∈ {8, 32}): ~41 M parameters, 14 s/epoch on
  2 threads, sweep 2,168 s. Held-out median rel. L2: AE k=32 0.33 vs PCA k=32 0.24, and
  collapse error 0.109 vs 0.083. The mask head has nothing to do: only 0.1 % of the grid is
  exactly 0 (MF=3: 49.5 %). PCA is the recommended compressor on dense data for now.
- **Collapse error metric**: |⟨σ̂⟩ − ⟨σ⟩| / ⟨σ⟩ with the stage-3 flux weights, added to
  `pca_errors.json` and `compressor_comparison.json`. `uq_summary.json["reactor_reconstruction"]`
  holds rel. L2 and collapsed σ per reactor row and compressor. L2 alone hid the U-238 problem.
- **`--latent-anchor`** adds `latent_<name>_anchored` methods: log σ = log σ_orig + g(z0+δ) − g(z0),
  using the same draws as the plain method. The bias disappears (means within 3e-4 of the
  original nominal on both sources). The plain methods are kept for comparison.
- **`--uq-only`** reruns stage 3 from the saved wide table and models, avoiding the 36-min AE retrain.
- **Torch MC concurrency**: latent methods with a torch model use ≤ `torch_partitions` (4)
  Spark partitions. At N=20000, 10 concurrent workers each holding the AE crashed the JVM
  (12 GB VM). Seeds are per batch, so the results are unchanged.

Decisions (resonance-window experiment, branch `feat/rrr-linear`, 2026-12-08):
- **Tested a linear transform in the RRR window** (`compress.HybridPCACompressor`: linear σ/s in
  1 eV–20 keV, log elsewhere, exact log10 s as latent coordinate 0). It removes the integral bias
  (k=32: U-238 ⟨σc⟩ 7.00 b, k∞ 1.003), but its shape error is worse than log-PCA (L2 0.33 vs 0.24),
  and its latent MC std is only 19 % of full space (relative changes land in resonance troughs).
- **Control wins**: `compress.WindowMeanPCACompressor` (log-PCA + exact window mean, decoded
  window rescaled). It is equal or better on the integral (k=64: collapse 0.005, k∞ 0.997) and
  best on shape (L2 0.205). The stored integral is the fix, not linearity. This is the preferred
  direction. It is not wired into the pipeline yet; the experiment lives in `notebooks/03_rrr_linear.ipynb`.
- Neither reproduces resonance shapes (window L2 0.76–0.97): fine for the one-group k∞ proxy, but
  not for energy-resolved sensitivities.

Decisions (physical MC prior, branch `feat/mf33-prior`, 2026-12-12):
- **`--prior mf33`** (`covariance.py`) replaces the synthetic kernel with the evaluated relative
  covariances. The perturbed rows (U-235/U-238 σf, σc; H-1/O-16 σc) come from MF=33, and ν̄_total of
  U-235/U-238 from MF=31 (as MT456 prompt; delayed < 1.6 % of ν̄, negligible). Cross-reaction and
  cross-material (MAT1 ≠ 0) blocks are included when both sides are parameters. Covariances are
  read from the ENDF files (`--cov-dir`); POINT2025 has none, but it is the same evaluation.
- **Own parser** for MF=31/33 sections, using endf's record readers: endf 0.1.12 drops the last
  pairs of LB 0–4 records. Supported: LB 1, 2, 5 (LS 0/1), 6; others are skipped with a warning
  (none occur for the reactor rows).
- **Grids**: each parameter uses the union of the boundaries of the blocks it is a side of
  (reactor prior: 1,763 groups; U-235 σf 688). Blocks are expanded exactly onto them. A per-nuclide
  union was tried first: it blew O-16 up to 4,761 groups (its 1,585-point MT2 grid applied to every
  MT). PSD repair clips negative eigenvalues (0.27 % of the trace). A parameter whose own block
  has > 1 % negative mass is marked invalid and left unperturbed (O-16 and Li-6 MT2: correlations
  up to 2e6 in ENDF/B-VIII.1).
- **Sampling** is log-normal: ln m ~ N(−diag Σ/2, Σ), Σ = ln(1 + C), so E[m] = 1 and Cov(m) = C.
  A grid point takes its group's multiplier.
- **Paired design**: under `mf33`, every method uses the same draws (one seed code).
  - `full` applies them to the original curves.
  - `latent_*` encodes and decodes the perturbed curve. `_anchored` variants are always added.
  - The summary records the correlation, slope and std ratio of each latent method's Δk against `full`.
  - ν̄ is not compressed, so `--prior-no-nubar` gives the fair σ-only comparison.
  - Outputs: `uq_summary_mf33[_xs].json`, `uq/samples_mf33[_xs]`. The synthetic results are kept.
- **Result (POINT2025)**:
  - k∞ uncertainty: first order 0.752 %, MC 0.752 % (σ-only: 0.610 / 0.602 %). That is 1.8× the
    synthetic prior.
  - Variance split: U-238 σc 52 % (mostly resonance region), U-235 ν̄ 34 %, U-235 σf 13 %.
  - PCA k=64 latent: corr 0.92–0.94, slope ≈ 1, std +6 %.
  - AE k=8 latent: corr 0.27–0.37, std 2.5–3×, so its encoder is unstable under small perturbations.

Decisions (shape-sensitive FOM, branch `feat/mf33-prior`, 2026-12-12):
- **`--fom shielded`** (`uq.shielding_factor`): NR self-shielding in the homogenised mixture,
  φ = φ_ref·Σ_ref/Σ_t for 0.625 eV–1 MeV.
  - Σ_t uses the MT1 totals of the 4 nuclides. Σ_ref keeps the H/O totals and puts constant σ_p
    for U-235/U-238 (median elastic σ over 1 eV–10 keV: 11.7 / 10.5 b).
  - A constant Σ_p over all energies was tried first and rejected: it inflated the fast flux
    (H σ_t falls) and halved ⟨σf,U235⟩.
  - Perturbed σf/σc shift Σ_t, so the weights are per sample.
  - Plain latent methods use the reconstructed MT1 totals; anchored and full use the originals.
- **Sensitivities** for the sandwich rule: `uq.fom_sensitivities` (central differences through the
  FOM, chunks of 64 groups). For the dilute FOM they match the analytic ones (test).
- **Output names** get a `_shielded` suffix, so the default (`dilute`) results are kept.
- **Result (POINT2025)**:
  - k∞ 1.005 → 1.651, U-238 ⟨σc⟩ 6.94 → 1.31 b.
  - mf33 uncertainty 0.490 % (MC 0.481 %); σ-only 0.217 %.
  - Variance split: U-235 ν̄ 80 %, U-235 σf 9 %, U-238 σc 5.5 %, H-1 σc 4.7 %.
  - Paired PCA latent: corr 0.998 / 0.992 (σ+ν̄ / σ only). AE: 0.894 / 0.651.

Decisions (library-wide UQ, branch `feat/library-uq`, 2026-12-12):
- **Claim under test**: the latent space carries the evaluated uncertainty of every curve, not only
  one reactor scalar.
  - QoIs: 3-group flux-weighted σ of all 1,758 curves.
  - Prior: each nuclide's own MF=33 (cross-MT, no cross-material). 300 paired log-normal draws.
  - Verdict: *reproduced* = corr ≥ 0.9 and std ratio within ±10 %. QoIs with rel. std < 1e-4 are excluded.
- **Spark**: `xs_wide` → `groupBy("nuclide").applyInPandas`.
  - Each task reads its ENDF file, builds the prior, samples and runs the broadcast compressors.
  - `spark.sql.shuffle.partitions` bounds concurrency: 16, or 4 with the AE.
  - The config travels as a dict: a dataclass defined in `__main__` (`python -m`) cannot be unpickled by the workers.
- **`covariance.py` changes for the library**:
  - LB=8 is implemented (F_k·ΔE_k/ΔE_g).
  - Group grids are per parameter.
  - Grossly non-PSD blocks are marked invalid (O-16, Li-6 MT2).
- **Result (POINT2025 293.6 K)**:
  - Coverage: 649 curves / 217 nuclides have usable covariances. ENDF/B-VIII.1 has none for 341 materials.
  - 1,682 uncertain QoIs. Full MC vs sandwich: median 3.7 % (sampling noise).
  - Reproduced: PCA k=64 92.4 % (training-split refit 92.3 %; held-out curves 92.2 %); AE k=8 28.8 %.
  - PCA failures: resonance group (84 % pass) and QoIs with < 1 % uncertainty; mostly inflated std.
  - Wall clock: 420 s for 558 tasks (4 concurrent because of the AE).
- **Repeats** (`library_uq --seed --split-seed --tag`, notebook 07):
  - Library pass rate: PCA 92.1 ± 0.3 % (5 seeds and splits), AE 29.5 ± 0.6 % (3 MC seeds, one split).
  - Held-out L2 varies ±0.06 between splits, so compare compressors on the same split.
  - Reactor MC conclusions hold within bootstrap 95 % CIs.
  - A PCA-only library run takes 90 s.

Decisions (stage 4 and deep compression, branch `feat/energy-sensitivity`, 2026-12-12):
- **Deep compression is reported as a negative result.** Linear PCA beats the MLP AE on every
  test (reconstruction, k∞ bias, library UQ 92 % vs 29 %, sensitivity profiles), so a linear
  latent space is sufficient for this data. Another deep-compression experiment is optional,
  if time allows.
- **`sensitivity.py`**: +0.5 % in one of 300 log-uniform bins for each reactor row and for ν̄
  gives S = Δln k/0.005.
  - Methods: full vs encode → decode (anchored).
  - Spark: one task per (input, 25-bin chunk), 96 tasks, 12–18 s per FOM.
  - `uq.fom_context` was factored out of `run_uq` so stage 4 builds the same FOM.
- **Result (POINT2025)**:
  - PCA keeps whole-row sensitivities within 0.3 % (AE: up to 21 %).
  - Profile error ≤ 10 % only at ≤ 6 groups, and 30–70 % at 15–300 groups. A perturbation through
    the latent space spans ≤ k shared directions, so localised bumps smear.
  - U-238 σc at 6.67 eV, +0.5 %: −72 pcm dilute vs −4 pcm shielded.
  - 94 % of the shielded k∞ variance comes from the thermal range.
  - Recipe: energy-resolved sensitivities in full space; the latent space for propagation to
    integral QoIs.

Decisions (scale-up, branch `feat/scale-up`, 2026-12-12):
- **Data**: POINT2025 0 K, 293.6 K, 600 K, 900 K, 1200 K (MD5s recorded in `download_point2025.sh`).
  - `etl.run_etl` takes a list of dirs.
  - `grid.resample_long` groups by (nuclide, MT, temperature_k).
  - `grid.load_wide` accepts a `where` filter. Single-temperature outputs are unchanged.
- **Memory on the 12 GB VM**:
  - Analyse one temperature slice at a time and free it (`gc`).
  - Set `spark.sql.parquet.columnarReaderBatchSize=256` for 20,000-value rows; the default 4,096-row
    batch needs ~650 MB per task and OOMs the executor heap.
- **Result**:
  - 2,790 files / 4.93 GB text → 151.8 M rows (0 K: 75 M; U-238 σc at 0 K: 1.79 M points).
    Stage 1 takes 556 s, stage 2 264 s.
  - Strong scaling of stage 1 (293.6 K): 1.87× / 3.17× / 4.37× / 4.43× on 2/4/8/10 cores. File-size skew
    (one task per file) is the plateau.
  - Doppler coefficient (fuel at T, moderator at 293.6 K, shielded): −0.91 / −0.75 / −0.66 pcm/K
    for 293.6→600→900→1200 K, ≈ −20/√T. Infinite dilution gives ≈ 0.
  - PCA bases: the 293.6 K basis is 14–42 % low; the all-T basis gets the wrong sign.

Decisions (reactivity coefficients, branch `feat/reactivity-coefficients`, 2026-12-12):
- **`--fom balance`** (`uq.balance_kinf`): infinite-medium slowing-down balance.
  - Watt source; per-bin absorption 1 − exp(−Σ_aΣ_p/(ξΣ_pΣ_t)·Δu); survivors are absorbed in a thermal
    Maxwellian below 0.625 eV; k = Σ absorbed · νΣ_f/Σ_a (exact neutron balance).
  - ξ: H 1, O 0.120, U 0.0084.
  - Why it is needed: the fixed-spectrum FOMs give a *positive* void coefficient (dilute +31, shielded
    +52 pcm/%void) because removing water only removes H capture.
  - Nominal k∞ 1.40 (293.6 K).
- **`coefficients.py`**:
  - α_D: fuel 600 → 900 K. α_V: water density −10 %. Moderator cross sections at 293.6 K.
  - Prior: MF=33/31, plus moderator elastic (H-1 MT2; O-16 MT2 invalid). An elastic perturbation also
    moves σ_t.
  - 2,000 paired samples; one draw is applied to all three states.
  - Spark: one task per 50 samples. Sandwich check from generic finite-difference sensitivities.
- **Result (balance FOM)**:
  - α_D = −2.70 ± 0.022 pcm/K (0.8 %); α_V = −62.2 ± 1.3 pcm/%void (2.1 %); k∞ ± 507 pcm (0.5 %).
  - States correlate at 0.9994–0.9999, so data errors cancel in the coefficients.
  - Uncertainty owners: k∞ U-235 ν̄ (70 %); α_D U-238 σc (54 %); α_V H-1 σc + elastic (~58 % with their
    correlation).
  - Without H elastic, σ(α_V) is 14 % low.
  - PCA latent: std ratio 1.00–1.01, corr 0.99.
  - FOM choice changes α_D 4× and the sign of α_V: model form ≫ nuclear data.

Decisions (fusion PINN side project, phase 1, branch `feat/fusion-pinn`, 2026-12-13):
- **Scope**: a separate subpackage `heisenbig.pinn`, not part of the nuclear-data pipeline. It is an
  educational plasma heat-transport surrogate, not a validated reactor model.
  - PDE: T_t = χ T_xx + S on [0,1]², Dirichlet T = 0 at x = 0, 1, IC sin(πx).
  - Manufactured T* = e^{−t} sin(πx), so S = (χπ² − 1) e^{−t} sin(πx). Default χ = 0.1.
  - Details: docs/fusion_pinn.md.
- **Data**: train/{collocation, ic, bc} and eval/{grid, test}, as Parquet, all float64.
  - Collocation points carry no T label; the test points use their own seed stream.
  - Seeds per (kind, chunk) via `SeedSequence(seed, spawn_key=...)`, so Spark output equals NumPy output.
- **Spark is optional**: `--engine auto` falls back to NumPy without PySpark/Java and records why
  in `metadata.json`. No new dependencies.

Decisions (fusion PINN side project, phase 2, branch `feat/fusion-pinn`, 2026-12-14):
- **New splits**: `train/data` (256 sparse labelled interior points, optional noise and t window) and
  `val/val` (model selection). `eval/` is read only after training.
- **Model**: 4 × 64 tanh MLP, Xavier-normal, inputs mapped to [−1, 1].
  - Loss: λ_pde·r² + λ_ic + λ_bc + λ_data, with derivatives from autograd.
  - Baseline: same everything with λ_pde = 0 (same seed, so identical initial weights).
- **Training**: Adam with a cosine lr schedule, grad clip 1.0.
  - NaN/inf raises `NonFiniteError`.
  - `best.pt` is chosen by val rel. L2. `--max-minutes` marks unfinished runs as `stopped_early`.
- **Result** (3,000 epochs, CPU float32, one seed):
  - Grid rel. L2: baseline 1.0e-3 vs PINN 6.5e-5. Residual RMS: 2.0e-2 vs 3.4e-4.
  - With data only for t ≤ 0.5: baseline 0.48 (wrong sign at t = 1) vs PINN 4.9e-5.
  - The PINN costs ~3× the training time. Details: docs/fusion_pinn.md §7.

Decisions (fusion PINN side project, phase 3, branch `feat/fusion-pinn`, 2026-12-14):
- **Spark does inference/evaluation only.** Checkpoint bytes are broadcast and cached per Python worker
  by SHA-1 (an accumulator counts loads: one per model per worker). `mapInPandas` processes Arrow batches
  of 65,536 with `torch.set_num_threads(1)`. Metrics are Spark sums; only aggregates reach the driver.
- **Correctness**: Spark = serial to rel. 1e-6 for 1/3/8 partitions; merged partial sums are
  partition-independent (1e-9).
- **Benchmarks** (`bench suite`, a fresh process per config, 10-vCPU VM): multi-threaded PyTorch beats
  Spark local mode at every size up to 1e7 points. Spark's fixed cost is ~7 s cold and ~0.4 s per job;
  it beats single-thread serial only at 1e7. Scaling at 1e6 with residual: 2.7× on 8 cores.
- **Ablation** (λ_pde 0 / 0.1 / 1, 3 seeds, 2,000 epochs, 40-min budget): several PINN runs stopped
  early and two were interrupted at epoch 450 for the deadline. `ablation finalize` reports
  matched-epoch (val history) and final-checkpoint tables separately. At epoch 1650/1775 the PINNs are
  6–7× (whole domain) and 2,000–4,000× (labels t ≤ 0.5) more accurate than data-only; at epoch 450
  data-only was still ahead on the whole domain. No PINN run converged.
