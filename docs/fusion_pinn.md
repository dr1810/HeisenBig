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
| `generate.py` | CLI |

Precision: every array and stored column is float64 (`physics.DTYPE`). The torch residual
keeps the input dtype; the test uses float64.

## 4. Datasets

| Split / kind | Points | Columns |
|---|---|---|
| `train/collocation` | interior, $x\in(0,1)$, $t\in(0,1]$ | `x, t, source` (no label) |
| `train/ic` | $t=0$, $x\in[0,1]$ | `x, t, source, T_target` |
| `train/bc` | $x\in\{0,1\}$ (half each), $t\in[0,1]$ | `x, t, source, T_target` |
| `eval/grid` | regular `grid_nx × grid_nt` grid over the closed domain | `x, t, source, T_exact` |
| `eval/test` | random interior points, independent seed stream | `x, t, source, T_exact` |

Every table also has `split, kind, chunk, idx`; canonical order is `(chunk, idx)`.

Separation of training and evaluation data:
- Training collocation points carry **no** exact temperature. The interior is learned from the
  PDE alone, and $T^*$ is used only to score the result.
- The test points come from their own seed stream, which no training kind uses.
- `train/` and `eval/` are separate directories. A training loop should only call
  `data.load_split(out, "train")`.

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

## 7. Later phases (tentative, not done here)

2. PINN model and training loop (PyTorch; loss = PDE residual + IC + BC).
3. Distributed training / hyper-parameter sweeps and Spark-scale evaluation.
4. Analysis: error vs. the exact solution, a data-only baseline, sensitivity to $\chi$.
