# Q&A preparation — likely professor questions

Higher Dimensionality Uncertainty Quantification in Nuclear Reactor Physics — Dharun Ramesh, Seho Kim
(NYU Tandon CS-GY 6513 Big Data, Fall 2026).

The answers are based on the repository as implemented. Numbers come from `docs/experiments_report.md`,
`docs/bigdata_architecture.md`, `docs/fusion_pinn_report.md` and the outputs in `data/processed/pinn/`.
Keep each answer to about 30 seconds; the **bold** line is the one-sentence answer.

---

## Data and problem

### 1. Why did you choose nuclear cross-section data?
**It is a real scientific dataset whose dimensionality is the actual obstacle to uncertainty quantification.**
Cross sections are the input to every reactor calculation. Evaluators publish them together with covariance
matrices (ENDF MF=33/MF=31), so there is a physical uncertainty model to propagate, not an invented one.
The data are also open: ENDF/B-VIII.1 and the POINT2025 pointwise library are public from NNDC.

### 2. What makes this a Big Data problem?
**Volume and dimensionality: 2,790 files and 4.93 GB of text become 151.8 M rows, and every energy point is an uncertain input.**
- One curve can hold 1.79 M points (U-238 capture at 0 K).
- On a common grid the library has 35.2 M dimensions (1,758 curves × 20,000 energies).
- A dense covariance for one 20,000-point curve has 4 × 10⁸ entries (3.2 GB). Eigendecomposing it was infeasible
  on our machine.
- On our 12 GB VM, memory was the binding constraint: four out-of-memory failures had to be engineered away.

Be honest about the difference: we processed 152 M rows on one machine. The "millions of dimensions" in the
proposal is the theoretical scale if every point were an independent input.

### 3. Why use HDFS?
**For a shared, replicated, block-distributed store that every Spark executor can read, which a multi-node run needs.**
- We ran a single-node HDFS (NameNode + DataNode) in Docker. `--hdfs` writes the Parquet datasets under
  `/heisenbig/<run>/`.
- The Monte-Carlo results were identical on HDFS and on the local file system.
- Practical lessons:
  - writes must wait for the NameNode to leave safe mode;
  - containers need `dfs.client.use.datanode.hostname=true`.
- On one machine HDFS adds no speed. Its value is that the same job runs unchanged on a cluster. We did not
  measure a multi-node HDFS.

### 4. Why use Parquet?
**It is columnar, compressed, typed and partitionable, and every later stage re-reads it.**
- 4.93 GB of fixed-width ENDF text became 2.99 GB of Parquet, with a typed schema: za, nuclide, mt, temperature,
  energy, σ, interpolation law, idx.
- `xs_long` is partitioned by nuclide, so a stage that needs one nuclide reads only that partition.
- The wide table stores each 20,000-value curve as one `array<double>` column, not 20,000 columns.
- Stages can be restarted from Parquet. For example, `--uq-only` reruns the Monte Carlo without retraining the
  36-minute autoencoder.

### 5. Why Spark instead of Pandas?
**The data and the work are parallel over files, curves, nuclides and samples, and the data do not fit in one process.**
- 151.8 M rows do not fit in one driver next to a JVM on a 12 GB VM. Holding several 281 MB temperature slices
  at once killed the JVM (lesson M3).
- Spark gives us parallel parsing (4.37× on 8 cores), fault isolation (one bad file does not stop the job) and
  group-aware APIs (`groupBy().applyInPandas`).
- We still use pandas inside Spark tasks for per-group numerics. That is the intended pattern.
- Where data are small, we do not use Spark: the PCA is fitted on the driver because the wide matrix of one
  temperature is only 281 MB.

### 6. How does data partitioning work?
**The unit of parallelism follows the logical unit of work.**

| Stage | Partitioning |
|---|---|
| ETL | an RDD over file paths, one task per file; each task emits one record per curve with arrays, and Spark explodes them on the JVM side |
| `xs_long` | written with `partitionBy("nuclide")` |
| Resampling | `groupBy("nuclide", "mt", "temperature_k").applyInPandas`; temperature is in the key so that curves of different temperatures never merge |
| Library UQ | `groupBy("nuclide")`, 558 tasks; concurrency bounded by `spark.sql.shuffle.partitions` (16, or 4 with the AE) |
| Monte Carlo | one task per batch of samples, capped at 4 × 10⁶ values per task; seeded by (seed, method, batch), so results do not depend on the partition count |
| PINN evaluation | Parquet files packed into a target number of partitions; Arrow batches of 65,536 rows |

### 7. Where does Spark introduce overhead?
**Start-up, per-job scheduling, Python↔JVM serialisation, skew and per-worker memory.** Measured on the PINN
benchmark:
- session start 2.0–2.4 s, Parquet scan 1.3–1.5 s, and 3.3–3.9 s extra on the first (cold) evaluation:
  about 7 s fixed in total;
- then about 0.4 s per job.

Effects:
- At ≤ 10⁶ points, multi-threaded PyTorch on one machine is faster than Spark. At 10⁷ points with the residual,
  Spark takes 15.8 s, against 39.6 s single-thread serial and 12.9 s 10-thread serial.
- In the ETL, file-size skew caps the speed-up at 4.4×: a few files hold 10⁵–10⁶ points.
- Broadcast models are copied per worker. Ten workers each holding the 41 M-parameter AE crashed the JVM, so torch
  methods are capped at 4 partitions.

## Dimensionality reduction

### 8. Why use dimensionality reduction?
**To propagate uncertainty in a space with 64 coordinates per curve instead of 20,000, and to test whether
that compressed space is faithful.**
- Monte Carlo and sensitivity studies scale with the number of inputs.
- A compact latent space makes sampling cheap, and it gives a basis in which correlated perturbations can be
  expressed.
- The scientific claim we tested is whether uncertainty propagated through the latent space matches full-space
  propagation.
- On 1,682 uncertain library quantities, PCA k=64 (312× compression) reproduces 92.4 %. The autoencoder
  reproduces 28.8 %.

### 9. How do you measure information loss?
**At four levels, from shape to uncertainty, always on held-out curves where possible.**
1. Relative L2 error ‖σ̂ − σ‖/‖σ‖ on 352 held-out curves. Median at k=32: PCA 0.24, AE 0.33.
2. Collapse error: the error of the flux-weighted average that reactor physics actually sees. This exposed a
   Jensen bias: log-space reconstructions under-count U-238 capture (6.94 b → 0.9–1.9 b), so we anchor the Monte
   Carlo on the original curves.
3. Uncertainty fidelity: correlation, slope and std ratio of latent vs full-space Δk on the same random draws.
   PCA: corr 0.94, slope 1.00. AE: corr 0.37.
4. Library pass rate: corr ≥ 0.9 and std within ±10 %. PCA 92.1 ± 0.3 % over 5 seeds and splits.

Plus sensitivity profiles: integral sensitivities are kept within 0.3 %, but the energy resolution is only about
3–6 groups.

### 9b. Why did the deep autoencoder lose?
**Its encoder is not stable under small perturbations, and its advantage on sparse data disappeared on dense data.**
- On raw ENDF MF=3 (49.5 % exact zeros), the AE's zero-mask head made it more accurate than PCA (0.21 vs 0.32).
- On dense POINT2025 (0.1 % zeros), PCA is more accurate and about 1000× cheaper (under 1 s vs 36 min for the Ray
  sweep).
- For UQ, encoding a slightly perturbed curve moves the AE's code in directions unrelated to the perturbation, so
  its spread is 2.5–3× too large.
- We report deep compression as a negative result.

## PINN

### 10. What is a Physics-Informed Neural Network?
**A network trained to fit data *and* to satisfy a governing equation, by adding the equation residual to the loss.**
- Ours solves a separate proof-of-concept problem, a normalised 1-D plasma heat equation
  T_t = χ T_xx + S with χ = 0.1. It is not the ENDF data.
- The exact solution is manufactured: T* = e^(−t) sin πx.
- Loss: L = λ_pde‖r‖² + λ_ic + λ_bc + λ_data, with r = T_t − χT_xx − S at 20,000 unlabelled collocation points.
- The baseline is the identical network with λ_pde = 0: same seed, data, initial weights and steps.
- Results (seed 0, 3,000 epochs):
  - grid rel. L2 6.5e-5 vs 1.0e-3;
  - when labels stop at t = 0.5: 4.9e-5 vs 0.48.

### 11. How does automatic differentiation work?
**PyTorch records the operations of the forward pass and applies the chain rule backwards, giving exact derivatives of the network function.**
- We call `torch.autograd.grad(T, (x, t), create_graph=True)` to get T_x and T_t.
- We differentiate T_x again to get T_xx. `create_graph=True` keeps the graph, so the loss can itself be
  differentiated with respect to the weights.
- These are exact derivatives of the network output, up to floating point. There is no mesh and no
  finite-difference truncation error.
- The physics module checks the manufactured solution three ways (analytic, finite differences, autograd).

### 11b. How is the PINN connected to the nuclear-data pipeline?
**Through the infrastructure, not the physics.**
- It reuses the same Spark, Parquet and PyTorch stack:
  - Spark-generated, seeded point sets;
  - PyTorch training;
  - Spark inference with per-worker model caching and only aggregates returned to the driver.
- It does not model cross sections. It is a separate proof of concept for physics-constrained learning.

## Uncertainty quantification

### 12. How does uncertainty propagation work?
**Sample physically consistent perturbations, push each one through the model, and look at the distribution of the output.**
1. Read the evaluated relative covariances. MF=33 gives cross sections (1,763 groups for the reactor rows) and
   MF=31 gives ν̄. We use our own parser, because endf 0.1.12 drops record pairs.
2. Draw log-normal multipliers, ln m ~ N(−diag Σ/2, Σ) with Σ = ln(1 + C), so E[m] = 1 and Cov(m) = C exactly.
3. Apply each draw to the curves. Either evaluate directly (full space), or encode and decode first (latent space,
   anchored on the original curve).
4. Compute k∞ or the coefficients per sample. Spark runs one task per batch.

Validation:
- the first-order sandwich rule √(SᵀCS) gives 0.752 %, the same as Monte Carlo;
- every method uses the same draws, so the comparison is paired.

Results:
- k∞ ± 507 pcm (balance FOM);
- Doppler coefficient −2.70 ± 0.022 pcm/K (0.8 %);
- void coefficient −62.2 ± 1.3 pcm/%void (2.1 %).

### 13. What assumptions does your model make?
- **Reactor model.** A homogenised 4 % UO₂ + water cell, infinite medium, analytic flux (Maxwellian + 1/E + Watt).
  Narrow-resonance self-shielding for the shielded FOM, and a slowing-down balance for the coefficients.
  There is no transport solve and no thermal scattering law S(α,β).
- **Statistics.**
  - Log-normal multipliers that reproduce the evaluated covariances.
  - Within an energy group, a grid point takes its group's multiplier.
  - Non-PSD blocks are clipped (0.27 % of the trace) or rejected if grossly invalid (O-16 and Li-6 elastic).
  - Not included: fission-spectrum (MF=35) and resonance-parameter (MF=32) uncertainties.
- **Compression.** PCA in log10 σ; latent Monte Carlo anchored on the original curve.
- **PINN.** Constant χ, 1-D slab, normalised units, manufactured source; float32 on CPU.

The synthetic 0.75 % kernel used early on was only a test signal, not a physical uncertainty model.

### 14. What are the limitations of your experiments?
- **Single machine.** One 10-vCPU, ~12 GB Docker VM, Spark local mode, single-node HDFS. No multi-node
  measurements, so no cluster speed-up is claimed.
- **Proxy figures of merit.** Absolute k∞ (1.38–1.65 depending on the FOM) is not a reactor prediction. The choice
  of FOM changes α_D by 4× and can flip the sign of α_V. Relative conclusions are the result.
- **Resonance shapes.** The latent space smears resonance shapes. Doppler effects through the latent space are
  14–42 % too small, and energy resolution is about 3–6 groups. Use full space for those questions.
- **Coverage.** ENDF/B-VIII.1 has no covariances for 341 of 558 materials, so the library test covers 649 curves
  of 217 nuclides.
- **PINN.**
  - It is an educational 1-D PDE with 3 seeds per ablation variant.
  - Several runs were budget-stopped at 1,658–1,821 epochs, and two were interrupted at 450.
  - No PINN run converged.
  - The AE has no split-to-split repeats.

### 15. What would change on a larger computing cluster?
**Storage and task granularity first; we would expect the ETL plateau to move, but we have not measured it.**
Changes, from `docs/bigdata_architecture.md` §4:
1. Put the raw files on HDFS/GCS or read them with `binaryFiles`. Today tasks open local paths.
2. Use one task per curve, or split large curves, to remove the 4.4× skew plateau.
3. Partition `xs_wide` by temperature.
4. Keep the driver to one slice, or use a distributed SVD if the grid or the number of temperatures grows.
5. Set executor memory, Parquet batch size and shuffle partitions explicitly.

For the PINN, Spark's ~7 s fixed cost only pays off at ≥ 10⁷ points per job on one node. On a cluster, the
per-node throughput would add up, but we would have to measure it.

## Other likely questions

### 16. Why POINT2025 instead of the raw ENDF files?
*(Seho Kim's POINT2025 study: feat/point2025 and feat/rrr-linear, PRs #4 and #5.)*

**Raw ENDF stores resonances as parameters (MF=2); its MF=3 holds only a smooth background there.**
For example, U-235 fission in MF=3 is exactly 0 from 1e-5 eV to 2.24 keV. POINT2025 is the same evaluation,
reconstructed and Doppler-broadened:
- 39× more points (21.0 M rows vs 0.54 M at 293.6 K);
- a meaningful k∞ (≈ 1.00 vs 0.664).

We bin-average onto the grid because point sampling aliases narrow resonances: a +4.4 % one-group error at
N = 2,000, against ≤ 0.02 % with bin averages.

The same study found the Jensen bias of log-space compressors and fixed it in two ways:
- anchored latent Monte Carlo, whose means are within 3e-4 of the original nominal;
- a resonance-window PCA that stores the exact window mean, giving k∞ 0.997 vs 1.005 at k = 64.

### 17. What does "92 % reproduced" mean, and where does it fail?
**For each of 1,682 uncertain 3-group quantities, latent and full-space Monte Carlo agree.** Agreement means
correlation ≥ 0.9 and std within ±10 %, on 300 paired draws.
- Curves never seen by PCA do as well (92.2 %), so this is not memorisation.
- Failures concentrate in two places:
  - the resonance group (84 % pass);
  - quantities with < 1 % uncertainty, where reconstruction noise is comparable to the signal.
- Resonance-rich materials (Au-197, W isotopes) do worst.

### 18. Why did Spark lose to plain PyTorch in your benchmark?
**The model is tiny (12.7 k parameters) and one machine has 10 cores.**
- Multi-threaded PyTorch already uses the cores without Spark's fixed costs: about 7 s to start and about 0.4 s
  per job, plus Arrow serialisation.
- Spark wins over single-thread inference only at 10⁷ points, and inference scales 2.7× on 8 cores.
- We report this as measured. Spark's value here is the same code path on a cluster, and memory-bounded
  streaming over Parquet.

### 19. How do you make distributed results reproducible?
**Seed by the logical unit of work, never by partition or worker.**
- Monte Carlo batches are seeded by (seed, method, batch).
- PINN point sets by `SeedSequence(seed, spawn_key=(kind, chunk))`.
- Results are identical across partition counts (Monte Carlo on 4 or 10 partitions; PINN evaluation equals serial
  to 1e-6 on 1, 3 or 8 partitions) and on HDFS vs local FS.
- The torch seed is set before the network is built.
- Ray runs in a spawned child process, because starting it inside the Spark driver breaks Py4J.

### 20. What is pcm, and why do coefficients matter more than k?
**1 pcm = 10⁻⁵ in reactivity.**
- Feedback coefficients decide whether a reactor is self-limiting: Doppler α_D < 0 and void α_V < 0.
- Their nuclear-data uncertainty is small, 0.8 % and 2.1 %, against 507 pcm on k∞.
- The reason: the reference, hot and voided states share the same data errors. Their k∞ values correlate at
  0.9994–0.9999, so the errors cancel in the difference.
