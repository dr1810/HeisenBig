# Fusion heat-transport PINN — Phase 1: physics and datasets

`src/heisenbig/pinn/` is a side project inside HeisenBig: a physics-informed neural network (PINN)
for a simplified plasma heat-transport problem. It reuses the HeisenBig container, Spark and
PyTorch. It does not touch the nuclear-data pipeline.

> **Scope.** This is an *educational plasma-transport surrogate* with a manufactured solution.
> It is not a validated tokamak or reactor transport model. Its purpose is to show how a
> governing equation constrains a network's predictions, with an exact answer to check against.

## 1. Model

Normalised one-dimensional slab, time dependent:

$$
\frac{\partial T}{\partial t} = \chi \frac{\partial^2 T}{\partial x^2} + S(x,t),
\qquad x \in [0,1],\; t \in [0,1]
$$

| Symbol | Meaning | Value / range |
|---|---|---|
| $T(x,t)$ | normalised plasma temperature | dimensionless |
| $x$ | normalised radial position (slab: no $1/r$ geometry term) | $[0,1]$ |
| $t$ | normalised time | $[0,1]$ |
| $\chi$ | thermal diffusivity, constant in space and time | default 0.1, any $\chi > 0$ |
| $S(x,t)$ | external heat source (e.g. auxiliary heating) | derived below |

Assumptions: slab geometry instead of cylindrical/toroidal flux coordinates; constant,
temperature-independent $\chi$ (real plasma transport is non-linear and often turbulent);
a prescribed source with no coupling to density, radiation or fusion power; homogeneous
Dirichlet edges, i.e. a fixed (cold) wall temperature at both ends of the slab.

## 2. Manufactured solution

Choose

$$
T^*(x,t) = e^{-t}\sin(\pi x).
$$

Derivatives:

$$
T^*_t = -e^{-t}\sin(\pi x), \qquad
T^*_x = \pi e^{-t}\cos(\pi x), \qquad
T^*_{xx} = -\pi^2 e^{-t}\sin(\pi x).
$$

Inserting into the PDE, $S = T^*_t - \chi T^*_{xx}$:

$$
\boxed{S(x,t) = (\chi\pi^2 - 1)\,e^{-t}\sin(\pi x)}
$$

So $T^*$ satisfies the PDE exactly for every $\chi$. For $\chi = 1/\pi^2$ the source vanishes
and $T^*$ is a free decay mode. For $\chi < 1/\pi^2$, $S < 0$ (a sink); for $\chi > 1/\pi^2$,
$S > 0$ (heating that balances part of the diffusive loss). At the default $\chi = 0.1$,
$\chi\pi^2 - 1 \approx -0.013$, which is nearly the free decay mode.

Initial and boundary conditions, taken from $T^*$:

$$
T(x,0) = \sin(\pi x), \qquad T(0,t) = T(1,t) = 0 .
$$

They are compatible at the corners: $\sin(0) = \sin(\pi) = 0$.

## 3. Code

| Module | Content |
|---|---|
| `physics.py` | `HeatProblem(chi)`: `exact`, `exact_t`, `exact_x`, `exact_xx`, `source`, `initial_condition`, `boundary_condition`, `residual`, `exact_residual`, `fd_residual`, `torch_residual` (autograd, for Phase 2) |
| `sampling.py` | `PointConfig`, seeded chunked samplers (uniform or Latin hypercube), evaluation grid |
| `data.py` | `generate(cfg, problem, out, engine="auto"|"spark"|"numpy")`, `load`, `load_split`, `verify` |
| `viz.py` | `plot_exact_field`, `plot_points` |
| `generate.py` | CLI for the datasets |
| `model.py` | `MLP`: (x, t) → T, inputs mapped to [−1, 1], Xavier-normal init (Phase 2) |
| `train.py` | `TrainConfig`, losses, training loop, checkpoints, `evaluate`, CLI (Phase 2) |
| `experiment.py` | data-only baseline vs PINN, comparison table and plots, CLI (Phase 2) |

Precision: every array and stored column is float64 (`physics.DTYPE`). The torch residual
keeps the input dtype; the test uses float64.

## 4. Datasets

| Split / kind | Points | Columns |
|---|---|---|
| `train/collocation` | interior, $x\in(0,1)$, $t\in(0,1]$ | `x, t, source` (no label) |
| `train/ic` | $t=0$, $x\in[0,1]$ | `x, t, source, T_target` |
| `train/bc` | $x\in\{0,1\}$ (half each), $t\in[0,1]$ | `x, t, source, T_target` |
| `train/data` | sparse interior "measurements", $t\in(0, t_\text{data}]$, optional noise | `x, t, source, T_target` |
| `val/val` | random interior points, own seed stream; checkpoint selection | `x, t, source, T_exact` |
| `eval/grid` | regular `grid_nx × grid_nt` grid over the closed domain | `x, t, source, T_exact` |
| `eval/test` | random interior points, independent seed stream | `x, t, source, T_exact` |

Every table also has `split, kind, chunk, idx`; canonical order is `(chunk, idx)`.

Separation of training and evaluation data:
- Training collocation points carry **no** exact temperature. The only interior labels are the
  sparse `train/data` points (default 256), which every model gets.
- `val` (model selection) and `test` come from their own seed streams, which no training kind uses.
- `train/`, `val/` and `eval/` are separate directories. The training loop reads `train` and
  `val`; `eval` is read only after training, by `evaluate_checkpoint`.

Reproducibility: chunk `c` of kind `k` is drawn from
`SeedSequence(seed, spawn_key=(stream[k], c))`. The output does not depend on the engine or on
how chunks are spread over Spark tasks (`test_spark_matches_numpy`).

Spark: one task per chunk via `mapInPandas`, written as Parquet. With `--engine auto`
(default), a missing PySpark or Java, or a JVM that fails to start, falls back to NumPy. The
fallback reason is recorded in `metadata.json` (`engine`, `engine_note`). `--engine spark`
fails instead of falling back.

`metadata.json` also stores the problem, the point config, counts, timing and `checks`
(domain, label error, and the max residual of $T^*$ on the grid).

## 5. Usage

```bash
docker compose exec dev python -m heisenbig.pinn.generate --quick          # data/processed/pinn/quick/
docker compose exec dev python -m heisenbig.pinn.generate                  # data/processed/pinn/full/
docker compose exec dev python -m heisenbig.pinn.generate --engine spark \
    --n-collocation 2000000 --chunk-size 100000 --method lhs --out data/processed/pinn/big
docker compose exec dev pytest -q tests/test_pinn_physics.py
```

Defaults (full / quick): 20,000 / 2,000 collocation, 512 / 128 IC, 1,024 / 256 BC,
10,000 / 1,000 test points, a 201 × 101 / 51 × 26 grid, $\chi = 0.1$, seed 0.

Figures: `<out>/figures/exact_field.png` (heat map of $T^*$, profiles, source) and
`<out>/figures/points.png` (training and test points).

## 6. Verification

`tests/test_pinn_physics.py`:
- the PDE residual of $T^*$ from analytic derivatives is < 1e-14 for several $\chi$, including
  $\chi = 1/\pi^2$ ($S = 0$);
- the residual from central finite differences of $T^*$ alone is < 1e-5 (relative), so the test
  does not depend on the hand-written derivatives;
- a source built with the wrong $\chi$ gives a residual of O(1), so the test can fail;
- the torch autograd residual of $T^*$ is < 1e-12 (float64);
- IC/BC match $T^*$, and the corners are compatible;
- sampling is reproducible, stays in the domain, is independent of chunk count, LHS stratifies;
- train and eval sets are disjoint, and collocation has no label;
- Parquet round trip, NumPy fallback, and Spark output identical to NumPy.

## 7. Phase 2: PINN training

### Model

`MLP(hidden=64, layers=4, activation="tanh")`: 2 → 64 → 64 → 64 → 64 → 1, tanh, 12,737
parameters. The inputs are mapped affinely to $[-1,1]$ inside the model. Weights use
Xavier-normal init (tanh gain 5/3), and biases start at 0. Only smooth activations are offered
(`tanh`, `sin`, `silu`, `gelu`), because the loss needs $T_{xx}$.

### Loss

$$
L = \lambda_\text{pde}\,\overline{r^2}
  + \lambda_\text{ic}\,\overline{(T(x,0)-\sin\pi x)^2}
  + \lambda_\text{bc}\,\overline{T(0|1,t)^2}
  + \lambda_\text{data}\,\overline{(T-T_\text{obs})^2},
\qquad r = T_t - \chi T_{xx} - S
$$

$T_t$, $T_x$ and $T_{xx}$ come from `torch.autograd.grad` (`physics.torch_derivatives`), with
`create_graph=True` so the residual can be back-propagated. Every weight is a flag
(`--lambda-pde` …). Each unweighted term is logged per epoch, together with the total and the
gradient norm.

- **PINN** (`mode="pinn"`): all four terms, all weights 1.
- **Data-only baseline** (`mode="data"`): the same, with $\lambda_\text{pde}=0$. It uses the same
  network, seed (so identical initial weights), optimiser, schedule, number of steps and labelled
  points (IC, BC, data). The PDE residual is still *measured* at validation and evaluation.

### Training loop

- **Epochs and batches.** One epoch is one shuffled pass over the 20,000 collocation points in
  batches of 2,048, i.e. 10 Adam steps. IC, BC and data points are used in full at every step.
  The baseline takes the same steps.
- **Optional settings.** `--resample` draws fresh uniform collocation points every epoch.
  `--scheduler` is one of `cosine` (default, down to `lr_min`), `step`, `plateau` or `none`.
  `--grad-clip` sets a max global norm (default 1.0; 0 disables).
- **Device and precision.** `--device auto|cpu|cuda`; `--dtype float32` (default) or `float64`.
- **Non-finite values.** A NaN or inf in the loss or gradient norm raises `NonFiniteError`.
- **Reproducibility.** The seed fixes the torch/NumPy RNGs before the model is built, and a
  dedicated `torch.Generator` shuffles the batches. Two runs give identical loss histories
  (tested, CPU).
- **Validation and checkpoints.** Every `eval_every` epochs, `val` is scored: MSE, rel. L2,
  PDE residual RMS, BC and IC MSE. `best.pt` is saved when the val rel. L2 improves; `last.pt`
  is saved at the end. Checkpoints hold the model, optimiser, scheduler, config, problem,
  history and RNG states, so `--resume` continues a run.
- **Time budget.** `--max-minutes` stops a run early and records `stopped_early: true`; an
  unfinished run is never reported as complete.

Per-run outputs: `config.json`, `best.pt`, `last.pt`, `history.json`, `history_epochs.csv`,
`history_evals.csv`, `train_summary.json` and `metrics.json` (the best checkpoint on `eval/grid`
and `eval/test`).

Evaluation metrics, on the held-out 201 × 101 grid (20,301 points, $T^*$ known):
- **MSE** and **rel. L2** $=\lVert T-T^*\rVert_2/\lVert T^*\rVert_2$;
- **max abs error**;
- **PDE residual RMS** on interior grid points (autograd);
- **BC MSE** at $x=0,1$ on 201 times;
- **IC MSE** at $t=0$ on 201 points.

The same metrics are also computed on the 10,000 random test points.

### Reproduce

```bash
docker compose exec dev python -m heisenbig.pinn.generate                       # data/processed/pinn/full
docker compose exec dev python -m heisenbig.pinn.experiment \
    --data data/processed/pinn/full --out data/processed/pinn/runs/main \
    --epochs 3000 --eval-every 25 --threads 5
# extrapolation variant: labelled data only for t <= 0.5
docker compose exec dev python -m heisenbig.pinn.generate --data-t-max 0.5 --out data/processed/pinn/extrap_t05
docker compose exec dev python -m heisenbig.pinn.experiment \
    --data data/processed/pinn/extrap_t05 --out data/processed/pinn/runs/extrap_t05 \
    --epochs 3000 --eval-every 25 --threads 5
# a single model
docker compose exec dev python -m heisenbig.pinn.train --mode pinn --epochs 500 --out data/processed/pinn/runs/single
docker compose exec dev pytest -q tests/test_pinn_physics.py tests/test_pinn_training.py
```

`experiment` writes `baseline/`, `pinn/`, `comparison.json`, `comparison.md` and
`figures/{loss_curves,predictions,metrics}.png`. `--plots-only` redraws them from saved runs.

### Results

Executed on 2026-12-14 in the container: CPU only (no CUDA), float32, PyTorch 2.15. Both
experiments ran at the same time with 5 threads each on the 10-core Docker VM, so the absolute
times include that contention. Within an experiment, the baseline and the PINN ran one after
the other under the same load.

**Configuration (both models, both experiments).**
- Model: 4 × 64 tanh MLP (12,737 parameters), seed 0.
- Optimiser: Adam, lr 1e-3, cosine schedule to 1e-5, grad-norm clip 1.0, 3,000 epochs.
- Batches: collocation batch 2,048 (10 steps per epoch, 30,000 steps).
- Loss weights: all λ = 1. The baseline has λ_pde = 0.
- Validation every 25 epochs; best checkpoint by val rel. L2.
- Data: χ = 0.1; 20,000 collocation, 512 IC, 1,024 BC, 256 labelled interior, 2,000 val points;
  evaluation on the 201 × 101 grid and 10,000 test points.

**A. Main experiment.** Labelled data covers the whole domain (`runs/main`).

| Metric | Data-only baseline | PINN |
|---|---|---|
| Grid MSE | 2.149e-07 | 9.043e-10 |
| Grid relative L2 | 9.980e-04 | 6.474e-05 |
| Grid max abs error | 1.784e-03 | 1.414e-04 |
| Test MSE | 2.191e-07 | 8.773e-10 |
| Test relative L2 | 1.009e-03 | 6.382e-05 |
| PDE residual RMS (grid interior) | 2.021e-02 | 3.396e-04 |
| BC MSE (x = 0, 1) | 2.332e-08 | 3.568e-09 |
| IC MSE (t = 0) | 3.810e-08 | 2.664e-09 |
| Training time [s] | 460.3 | 1385.9 |
| Best epoch (val) | 3000 | 2825 |
| Epochs completed / planned | 3000 / 3000 | 3000 / 3000 |

**B. Extrapolation experiment.** Labelled interior data only for t ≤ 0.5
(`--data-t-max 0.5`, `runs/extrap_t05`). Everything else is unchanged.

| Metric | Data-only baseline | PINN |
|---|---|---|
| Grid MSE | 4.967e-02 | 5.235e-10 |
| Grid relative L2 | 4.798e-01 | 4.925e-05 |
| Grid max abs error | 9.783e-01 | 2.188e-04 |
| Test MSE | 4.802e-02 | 5.268e-10 |
| Test relative L2 | 4.721e-01 | 4.945e-05 |
| PDE residual RMS (grid interior) | 1.254e+00 | 3.859e-04 |
| BC MSE (x = 0, 1) | 4.234e-08 | 2.700e-09 |
| IC MSE (t = 0) | 3.750e-08 | 7.491e-10 |
| Training time [s] | 452.2 | 1386.0 |
| Best epoch (val) | 3000 | 2925 |
| Epochs completed / planned | 3000 / 3000 | 3000 / 3000 |

What the numbers say:
- **Same data, whole domain.** With 256 noise-free labels spread over the whole domain, the
  data-only network already interpolates well: rel. L2 1.0e-3. The PDE term lowers that 15×
  (6.5e-5), the residual 60×, and the BC/IC errors ~7–14×.
- **Extrapolation.** With labels only up to t = 0.5, the data-only model fails for t > 0.5:
  rel. L2 0.48, and at t = 1 the profile has the wrong sign (max error 0.98). The PINN's
  accuracy does not change (rel. L2 4.9e-5): the PDE, IC and BC fully determine the solution,
  so the interior labels are barely needed. This is the clearest demonstration that the
  physics term constrains the prediction.
- **Cost.** The PINN costs ~3× the baseline's training time per run, because of the second
  derivatives on 2,048 collocation points per step.
- **Noisy loss curves.** The training losses oscillate by up to ~2 decades until the cosine
  schedule lowers the lr below ~3e-4. A lower peak lr or a final L-BFGS stage would give
  smoother convergence; this was not tuned.

Figures: `docs/figures/pinn_loss_curves.png`, `pinn_predictions_main.png`,
`pinn_predictions_extrap_t05.png` and `pinn_metrics_main.png` (copied from the run dirs).

![PINN vs baseline, extrapolation](figures/pinn_predictions_extrap_t05.png)

Limitations:
- **One seed.** Each result comes from one seed and one data draw; there are no error bars yet.
- **CPU only.** The CUDA path (`--device cuda`) is implemented but not exercised; this machine
  has no GPU.
- **Easy, smooth problem.** χ = 0.1 makes S ≈ −0.013·T*, nearly free decay, so the
  manufactured problem is smooth and easy. Harder cases (small χ, sharper sources, noisy data)
  are untested.
- **Untuned settings.** The λ weights are all fixed at 1; there is no adaptive weighting or
  hyper-parameter search.

## 8. Phase 3: Spark evaluation, benchmarks, ablation

### Code

| Module | Content |
|---|---|
| `distributed.py` | `generate_points` (Spark, seeded per chunk), `evaluate_spark` (broadcast checkpoints, `mapInPandas`, Spark aggregations, binned and per-partition tables, optional per-point Parquet output), `evaluate_serial`, shared `eval_batch` / `partial_sums` / `finalize` |
| `bench.py` | `bench one` (one configuration, JSON line) and `bench suite` (all configurations, each in a fresh subprocess) |
| `ablation.py` | `ablation train` (variants × seeds as parallel `train` processes, restartable) and `ablation summarize` (mean ± std) |
| `report.py` | `report spark-eval` (all ablation checkpoints in one Spark pass per point set) and `report figures` |

### How the distributed evaluation works

Spark only does inference and evaluation. Training happens once, outside Spark (Phase 2 / `ablation train`).

1. **Points.** `generate_points` writes N random interior points `(chunk, idx, x, t)` as Parquet,
   20 files by default, one Spark task per file. Chunk `c` uses
   `SeedSequence(seed, spawn_key=(100, c))`, so the values do not depend on the partitioning.
2. **Reading.** `spark.read.parquet`. The partition count comes from the file layout. It can be
   packed to a target with `spark.sql.files.maxPartitionBytes` (no shuffle) or set with
   `repartition(P)`.
3. **Model loading.** The checkpoint bytes are broadcast once. Each Python worker deserialises
   each model on its first batch and caches it in a module-level dict keyed by the checkpoint's
   SHA-1. Spark reuses Python workers (`spark.python.worker.reuse`, default true), so later
   tasks do not reload. An accumulator counts the loads. In every benchmark, a cold evaluation
   loaded each model exactly once per core (1, 2, 4, 8 or 10), and every warm repeat loaded it
   0 times.
4. **Inference.** `mapInPandas` with Arrow batches of 65,536 rows, `torch.set_num_threads(1)` per
   task, and vectorised over each batch. It computes T*, the prediction, the per-sample squared
   error and, optionally, the autograd residual. Several checkpoints are evaluated in the same
   pass, one column each.
5. **Aggregation.** Spark sums, counts and maxima give MSE, rel. L2 = √(Σe²/ΣT*²), max abs
   error, residual RMS and the non-finite count. Only one row per model, plus small tables
   (10 × 10 (t, x) bins, per partition), is collected to the driver.

The point data never goes to the driver. The serial reference (`evaluate_serial`) runs the
same `eval_batch` in one process on the same Parquet files.

### Correctness checks

In `tests/test_pinn_distributed.py`:
- merged per-partition sums equal the one-shot metrics for 1, 2, 7 and 64 random splits
  (rel. 1e-9);
- Spark with 1, 3 or 8 partitions equals the serial metrics (rel. 1e-6), and the Spark results
  agree with each other to 1e-9;
- the binned table re-aggregates to the global rel. L2;
- the Spark-generated points equal the driver-side generation bit for bit;
- the per-point output matches T* exactly;
- models load at most once per worker and are reused on the next job;
- bad input (no models, a bad name, missing points or checkpoint) raises a clear error.

In the benchmarks, every configuration of a given size gives the same rel. L2 to all printed
digits, serial and Spark alike (e.g. 6.3714e-05 at 10 M points).

### Scalability benchmark

Command:

```bash
docker compose exec dev python -m heisenbig.pinn.bench suite \
    --ckpt data/processed/pinn/runs/main/pinn/best.pt --out data/processed/pinn/bench \
    --sizes 10000 100000 1000000 10000000 --residual-sizes 10000 100000 1000000 10000000 \
    --scaling-size 1000000 --scaling-cores 1 2 4 8 10 --scaling-residual --repeats 2 --fresh
docker compose exec dev python -m heisenbig.pinn.report figures --bench data/processed/pinn/bench \
    --out data/processed/pinn/figures
```

**Environment.**
- Machine: Docker Desktop VM with 10 vCPUs and 7.9 GB RAM (arm64 host), CPU only.
- Software: PySpark 4.3 in local mode, OpenJDK 17, PyTorch 2.15 CPU.
- Spark settings: driver memory 4 g, Arrow `maxRecordsPerBatch` 65,536, Python worker reuse on.
- Model: the Phase 2 PINN (4 × 64 tanh, float32).
- Runs: each configuration ran in a fresh process. Warm times are the best of 2 repeats.
- Measured 2026-12-14; nothing else ran on the VM during the suite.

**Phases.**
- **Serial:** model load + data load + compute.
- **Spark:** session start (JVM), data scan (`count()`), cold evaluation (Python workers start,
  models load, compute), then warm evaluation (cached models; the Parquet data is re-read).
- **Compute throughput** = N / warm compute time. **End-to-end** = N / (all phases once, cold).

Compute time (warm) and throughput, from `bench/results.csv`:

| N | mode | serial 1 thread | serial 10 threads | Spark local[*], 21 partitions |
|---|---|---|---|---|
| 10 k | forward | 0.009 s (1.1 M/s) | 0.005 s (2.0 M/s) | 0.42 s (24 k/s) |
| 100 k | forward | 0.078 s (1.3 M/s) | 0.030 s (3.4 M/s) | 0.54 s (186 k/s) |
| 1 M | forward | 0.78 s (1.3 M/s) | 0.27 s (3.7 M/s) | 1.04 s (0.96 M/s) |
| 10 M | forward | 7.6 s (1.3 M/s) | 3.1 s (3.2 M/s) | 4.9 s (2.0 M/s) |
| 10 k | + residual | 0.042 s (238 k/s) | 0.014 s (716 k/s) | 0.49 s (21 k/s) |
| 100 k | + residual | 0.25 s (406 k/s) | 0.12 s (828 k/s) | 0.51 s (195 k/s) |
| 1 M | + residual | 2.5 s (401 k/s) | 1.4 s (730 k/s) | 3.7 s (271 k/s) |
| 10 M | + residual | 39.6 s (252 k/s) | 12.9 s (777 k/s) | 15.8 s (632 k/s) |

Spark overhead, the same at every size (all 12 local[*] runs):
- session start 2.0–2.4 s;
- Parquet scan 1.3–1.5 s;
- cold-minus-warm evaluation (worker start-up and model load) 3.3–3.9 s;
- about 0.4 s per job even for 10 k points.

End-to-end at 10 M points: Spark 12.5 s (forward) / 23.1 s (residual), against serial with
10 threads 2.9 s / 12.5 s.

Strong scaling, 1 M points with residual, Spark `local[k]`, about 2k partitions:

| cores k | 1 | 2 | 4 | 8 | 10 |
|---|---|---|---|---|---|
| warm compute [s] | 4.78 | 2.99 | 2.06 | 1.77 | 2.20 |
| speed-up vs k = 1 | 1.00 | 1.60 | 2.32 | 2.70 | 2.17 |
| model loads (cold) | 1 | 2 | 4 | 8 | 10 |

Memory: peak summed RSS of the process tree, sampled every 50 ms. Serial runs used 0.34–1.4 GB
(1.1–1.4 GB at 10 M points). Spark runs used 1.6 GB (local[1]) to 7.5 GB (local[*], 10 M,
residual). The Spark numbers are an **upper bound**: the forked Python workers share
copy-on-write pages with the daemon, and summed RSS counts those pages once per worker. The JVM
RSS also includes heap it has reserved but not used. `ru_maxrss` of the serial process is in
`results.jsonl`.

What the measurements show:
- **Spark does not beat multi-threaded PyTorch here.** On one 10-core VM, a 12.7 k-parameter
  MLP is cheap (≈ 1.3 M forward points/s on one core). Serial PyTorch with 10 threads is faster
  than Spark at every size. Spark's fixed cost (~7 s cold, ~0.4 s per job) only shrinks
  relative to the work at ≥ 10 M points.
- **Against single-threaded serial,** Spark is faster only at 10 M points: 2.5× with the
  residual and 1.6× forward. At 1 M points it is still slower: 271 k vs 401 k points/s with the
  residual, 0.96 M vs 1.3 M forward.
- **Per-core efficiency.** Spark on one core reaches about half the serial single-thread
  throughput (209 k vs 401 k points/s with residual). The extra work is the Arrow transfer
  between the JVM and Python, and re-reading Parquet in every job.
- **Scaling plateau.** Scaling flattens beyond 4–8 cores (2.7× at 8 cores, lower at 10). The
  Docker VM shares its cores with the JVM, the Arrow serialisation and the host, so 10 tasks
  oversubscribe it.
- **Repeat noise.** The same configuration (1 M, residual, 10 cores) measured 3.69 s in the
  size suite and 2.20 s in the scaling suite. Run-to-run noise on this VM is therefore up to
  ~40 %. Each configuration is a single measurement (best of 2 warm repeats); there are no
  confidence intervals.
- **Serial single-thread residual throughput drops at 10 M** (401 k → 252 k points/s). This is
  measured, not explained; a likely cause is memory pressure, from a 10 M × several float64
  arrays plus the autograd graph per 65 k batch.
- **What Spark contributes in this design.** It keeps the evaluation data out of the driver,
  splits it into independent partitions with deterministic seeds, and aggregates the metrics
  exactly. The same code would run unchanged on a multi-node cluster, where the serial path
  cannot follow. Such a cluster run was **not executed**: there is none available. Neither were
  sizes above 10 M points: 100 M points would be about 1.9 GB of Parquet and about 2 min of
  serial compute. That size is feasible but was not run, because the host disk has 17 GB free.

Figures: `docs/figures/pinn_bench_runtime.png` (dataset size vs runtime) and
`docs/figures/pinn_bench_throughput.png` (throughput vs size, plus strong scaling).

### Ablation (physics-loss weight × seeds)

Command: `ablation train` (2000 epochs, 3 seeds, 10 single-thread processes at a time on 10
cores, `--max-minutes 40`), then `ablation finalize` and `report spark-eval`.

**Computational budget and early stopping.** The runs did not all finish:
- The four budget-stopped `pinn_low` seed 0/1 runs (stopped at epochs 1,816–1,872) were resumed
  from `last.pt` to 2,000 epochs.
- Because of the submission deadline, nothing else was resumed. The other budget-stopped runs end
  between epochs 1,658 and 1,821.
- The two λ_pde = 1 seed-2 runs were stopped by hand (SIGTERM) at epoch 450. For them, only
  `best.pt` (selected at the last improving validation) and the log exist.

The training losses of the PINN runs were still falling when they stopped (`ablation_training.png`),
so **none of the PINN runs can be called converged**. The data-only runs flatten out by epoch 2,000.

Epochs completed (of 2,000):

| dataset | variant | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|
| whole domain | data-only | 2000 | 2000 | 2000 |
| whole domain | PINN λ=0.1 | 2000 (resumed) | 2000 (resumed) | 1815 (budget) |
| whole domain | PINN λ=1 | 1658 (budget) | 1811 (budget) | 450 (interrupted) |
| t ≤ 0.5 labels | data-only | 2000 | 2000 | 2000 |
| t ≤ 0.5 labels | PINN λ=0.1 | 2000 (resumed) | 2000 (resumed) | 1785 (budget) |
| t ≤ 0.5 labels | PINN λ=1 | 1821 (budget) | 1815 (budget) | 450 (interrupted) |

**Matched budget.** These are validation metrics (2,000 held-out val points) at the highest epoch
every included run reached, read from the logged validation history. They are mean ± std over seeds.

| dataset | epoch | runs | data-only val rel. L2 | PINN λ=0.1 | PINN λ=1 | residual RMS: data / λ=0.1 / λ=1 |
|---|---|---|---|---|---|---|
| whole domain | 450 | all 9 | 6.9e-3 ± 3.1e-3 | 9.6e-3 ± 7.3e-3 | 1.2e-2 ± 6.6e-3 | 7.4e-2 / 1.0e-2 / 1.3e-2 |
| whole domain | 1650 | 8 (λ=1: n = 2) | 1.73e-3 ± 7.9e-5 | 2.45e-4 ± 5.0e-5 | 3.02e-4 ± 6.3e-5 | 3.4e-2 / 2.3e-3 / 6.0e-4 |
| t ≤ 0.5 labels | 450 | all 9 | 0.56 ± 0.17 | 4.9e-3 ± 3.0e-3 | 5.7e-3 ± 4.0e-3 | 1.30 / 8.6e-3 / 5.2e-3 |
| t ≤ 0.5 labels | 1775 | 8 (λ=1: n = 2) | 0.48 ± 0.14 | 2.4e-4 ± 1.0e-4 | 1.19e-4 ± 2.1e-5 | 1.18 / 2.2e-3 / 5.4e-4 |

**Final available checkpoints.** Budgets are unmatched (see the epochs table). These are the
held-out 201 × 101 grid metrics of each run's `best.pt`, mean ± std over 3 seeds. The λ=1 means
include the seed-2 run interrupted at epoch 450, which explains their large spread.

| dataset | variant | rel. L2 | MSE | PDE residual RMS | IC MSE | BC MSE |
|---|---|---|---|---|---|---|
| whole domain | data-only | 1.50e-3 ± 1.4e-4 | 4.9e-7 ± 8.7e-8 | 2.9e-2 ± 4.8e-3 | 1.6e-7 ± 8.5e-8 | 8.7e-8 ± 4.0e-8 |
| whole domain | PINN λ=0.1 | 1.62e-4 ± 2.7e-5 | 5.8e-9 ± 2.0e-9 | 1.9e-3 ± 3.2e-4 | 7.9e-9 ± 5.2e-10 | 2.4e-8 ± 1.2e-8 |
| whole domain | PINN λ=1 | 4.6e-4 ± 4.4e-4 | 7.4e-8 ± 1.1e-7 | 1.7e-3 ± 2.0e-3 | 1.5e-7 ± 2.2e-7 | 4.1e-7 ± 6.5e-7 |
| t ≤ 0.5 labels | data-only | 0.50 ± 0.15 | 5.7e-2 ± 2.9e-2 | 1.2 ± 0.38 | 1.3e-7 ± 3.4e-8 | 9.5e-8 ± 1.9e-8 |
| t ≤ 0.5 labels | PINN λ=0.1 | 1.68e-4 ± 2.6e-5 | 6.2e-9 ± 2.0e-9 | 2.0e-3 ± 3.0e-4 | 7.6e-9 ± 3.0e-9 | 2.1e-8 ± 9.8e-9 |
| t ≤ 0.5 labels | PINN λ=1 | 4.6e-4 ± 6.2e-4 | 1.0e-7 ± 1.7e-7 | 1.4e-3 ± 1.5e-3 | 2.7e-7 ± 4.5e-7 | 5.5e-7 ± 9.3e-7 |

The two non-interrupted λ=1 runs alone reach rel. L2 2.7e-4 / 1.5e-4 (whole domain) and
1.0e-4 ± 2.5e-6 (t ≤ 0.5), in `final_runs.csv`.

Spark evaluated all 9 checkpoints of each ablation in one pass over 1 M random points
(9 partitions, 19–20 s, 81 model loads = 9 models × 9 tasks), and over 100 k points with the
residual (3.5 s). The Spark metrics agree with the serial grid evaluation, e.g. data-only rel. L2
on 1 M points 1.50e-3 ± 1.4e-4 vs 1.50e-3 ± 1.4e-4 on the grid
(`ablation/*/spark_eval/spark_metrics_summary.csv`).

What the ablation shows:
- **Early in training the physics term does not help** when labels cover the domain. At epoch
  450, the data-only network has the lowest validation error (6.9e-3 vs 9.6e-3 / 1.2e-2, within
  about one std).
- **It helps clearly later.** At matched epoch 1650, both PINN variants are 6–7× more accurate
  than the data-only network, with a 15–60× lower residual.
- **Without late-time labels, the data-only network never recovers** (val rel. L2 ≈ 0.5 at every
  epoch). Both PINNs are already near 5e-3 at epoch 450 and reach ~1e-4 by epoch 1775.
- **λ_pde = 1 vs 0.1.** λ=1 gives a 4× lower PDE residual at matched epochs (6e-4 vs 2.3e-3) and
  a similar rel. L2. With n = 2–3 and unconverged runs, the rel. L2 difference between the two
  weights is not resolved.
- **The Phase 2 seed-0 PINN** reached 6.5e-5 after 3,000 epochs; the ablation runs stopped
  earlier and are correspondingly less accurate.

Figures: `docs/figures/pinn_ablation_training.png` (convergence per seed),
`pinn_ablation_metrics.png` (final checkpoints, mean ± std with individual seeds), and
`pinn_fields_main.png` / `pinn_fields_extrap_t05.png`. The last two show the ground truth,
predictions, |error| and the residual over t, for seed 0 from the Spark grid evaluation.

## 9. Later phases (tentative, not done here)

4. Analysis: sensitivity to $\chi$, noise and data sparsity; perturbation propagation.
