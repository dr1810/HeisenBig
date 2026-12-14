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

## 8. Later phases (tentative, not done here)

3. Distributed training / hyper-parameter sweeps (Ray) and Spark-scale evaluation.
4. Analysis: sensitivity to $\chi$, noise and data sparsity; perturbation propagation.
