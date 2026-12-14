# Fusion heat-transport PINN with Spark evaluation

A physics-informed neural network (PINN) for a normalised, one-dimensional plasma heat-transport
surrogate. It is trained with PyTorch, compared against a data-only network, and evaluated at
scale with Apache Spark. This is a side project inside the HeisenBig repository (NYU CS-GY Big
Data, Fall 2026). It shares the repository's Docker image, Spark setup and coding conventions,
and does not touch the nuclear-data pipeline.

> **Scope.** The model is an *educational, normalised surrogate* with a manufactured exact
> solution. It is **not** a validated model of a fusion plasma: it has no magnetic geometry, no
> turbulent or temperature-dependent transport, and no experimental data. Its purpose is to show,
> with a known answer to check against, how a governing equation constrains a network, and how
> the evaluation scales with Spark.

- Technical report: [`docs/fusion_pinn_report.md`](../../../docs/fusion_pinn_report.md)
- Lab notes (every design decision, all measured tables): [`docs/fusion_pinn.md`](../../../docs/fusion_pinn.md)

## 1. Problem

$$
\partial_t T = \chi\,\partial_{xx} T + S(x,t),\quad x,t\in[0,1],\qquad
T(x,0)=\sin\pi x,\quad T(0,t)=T(1,t)=0
$$

The manufactured solution is $T^*(x,t)=e^{-t}\sin\pi x$. It requires the source
$S=(\chi\pi^2-1)\,e^{-t}\sin\pi x$. The default diffusivity is $\chi=0.1$.

## 2. Architecture

```
 [1] data  (Spark, Parquet)          [2] training (PyTorch, outside Spark)     [3] evaluation (Spark)
 generate.py / sampling.py           model.py  MLP 2→4×64 tanh→1               distributed.py
   train/{collocation,ic,bc,data}    train.py  L = λpde·r² + λic + λbc + λdata   broadcast checkpoints
   val/val      eval/{grid,test}     experiment.py  baseline vs PINN             mapInPandas, cached model
   seeded per (kind, chunk)          ablation.py    λpde × seeds (parallel)      per-sample T*, T̂, e², r
                                                                                 Spark aggregations
                                     bench.py  serial vs Spark scalability  ──►  report.py  tables + figures
```

| Module | Role |
|---|---|
| `physics.py` | `HeatProblem`: exact solution, derivatives, source, IC/BC, NumPy and autograd residuals |
| `sampling.py`, `data.py`, `generate.py` | reproducible point sets (Spark or NumPy, identical output), Parquet I/O, checks |
| `model.py` | `MLP` (Xavier-normal init, inputs mapped to [−1, 1], smooth activations only) |
| `train.py` | losses, mini-batching, Adam + schedulers, clipping, NaN checks, checkpoints/resume, CLI |
| `experiment.py` | data-only baseline vs PINN under identical settings, comparison and plots |
| `ablation.py` | variants × seeds as parallel training processes, mean ± std summary |
| `distributed.py` | Spark evaluation (and the serial reference) of any number of checkpoints |
| `bench.py` | scalability suite, each configuration in a fresh process, timing split by phase |
| `report.py` | Spark evaluation of the ablation, all figures from saved measurements |
| `viz.py` | analytical field and point-set plots |

Splits:
- **train:** collocation points (no labels), IC, BC, and 256 sparse labelled interior points;
- **val:** used only to pick the checkpoint;
- **eval:** a 201 × 101 grid and 10 k test points, read only after training.

Both models get exactly the same labelled points.

## 3. Setup

Requirements: Docker Desktop (or Docker Engine + Compose v2), ~6 GB free disk for the image and
outputs, 8 GB RAM. Everything runs in the repository's container:
- Python 3.12, PyTorch 2.15 CPU, PySpark 4.3 (local mode), OpenJDK 17;
- NumPy, pandas, pyarrow, matplotlib, pytest.

The versions are pinned in `docker/requirements.txt`; the PINN code adds no dependencies.

```bash
git clone <repo> HeisenBig && cd HeisenBig
docker compose up -d --build                 # first build ~10 min
docker compose exec dev pytest -q tests/test_pinn_physics.py tests/test_pinn_training.py tests/test_pinn_distributed.py
```

Spark needs Java. The container has it. Outside the container, `heisenbig.pinn.data` falls back
to NumPy for data generation if PySpark or Java is missing, and records the reason in
`metadata.json`. The Spark evaluation and benchmarks need a working local Spark (`JAVA_HOME` or
`java` on the PATH). The Spark tests are skipped otherwise.

## 4. Commands

All commands run from the repository root with `docker compose exec dev …`; the prefix is
omitted below. Outputs go to `data/processed/pinn/`, which git ignores.

**Everything at once:**

```bash
bash scripts/run_pinn.sh smoke     # every step at toy size, ~5 min → data/processed/pinn/smoke/
bash scripts/run_pinn.sh full      # the experiments in the report, ~2.5 h on 10 cores
```

**Datasets (Spark → Parquet):**

```bash
python -m heisenbig.pinn.generate                                   # data/processed/pinn/full
python -m heisenbig.pinn.generate --data-t-max 0.5 --out data/processed/pinn/extrap_t05
python -m heisenbig.pinn.generate --quick                           # small, for checks
```

**Train one model:**

```bash
python -m heisenbig.pinn.train --data data/processed/pinn/full --mode pinn --epochs 3000 \
    --out data/processed/pinn/runs/single           # --mode data = baseline; see --help for all options
python -m heisenbig.pinn.train ... --resume data/processed/pinn/runs/single/last.pt
```

**Baseline vs PINN:**

```bash
python -m heisenbig.pinn.experiment --data data/processed/pinn/full --out data/processed/pinn/runs/main \
    --epochs 3000 --eval-every 25 --threads 5
```

**Ablation over λ_pde and seeds:**

```bash
python -m heisenbig.pinn.ablation train --data data/processed/pinn/full --out data/processed/pinn/ablation/main \
    --variants data:0 pinn_low:0.1 pinn:1 --seeds 0 1 2 --epochs 2000 --jobs 5 --threads 1
python -m heisenbig.pinn.ablation summarize --out data/processed/pinn/ablation/main
```

**Spark evaluation and benchmarks:**

```bash
python -m heisenbig.pinn.report spark-eval --ablation data/processed/pinn/ablation/main \
    --data data/processed/pinn/full --points data/processed/pinn/bench/points/n1000000 \
    --residual-points data/processed/pinn/bench/points/n100000
python -m heisenbig.pinn.bench suite --ckpt data/processed/pinn/runs/main/pinn/best.pt \
    --out data/processed/pinn/bench --sizes 10000 100000 1000000 10000000 \
    --residual-sizes 10000 100000 1000000 10000000 --scaling-size 1000000 --scaling-cores 1 2 4 8 10 \
    --scaling-residual --fresh
python -m heisenbig.pinn.bench one --engine spark --master 'local[4]' \
    --points data/processed/pinn/bench/points/n1000000 --ckpt data/processed/pinn/runs/main/pinn/best.pt
```

**Figures:**

```bash
python -m heisenbig.pinn.report figures --ablation data/processed/pinn/ablation/main \
    data/processed/pinn/ablation/extrap_t05 --bench data/processed/pinn/bench \
    --field-data data/processed/pinn/full --out data/processed/pinn/figures
```

**Tests:**

```bash
pytest -q tests/test_pinn_physics.py tests/test_pinn_training.py tests/test_pinn_distributed.py
pytest -q                                    # the whole repository
```

## 5. Main results

These numbers were measured on CPU in a 10-vCPU / 7.9 GB Docker VM. Details and the ablation
with seeds are in the report.

| Held-out grid (Phase 2, 3000 epochs, seed 0) | data-only | PINN |
|---|---|---|
| rel. L2, labels over the whole domain | 1.0e-3 | 6.5e-5 |
| rel. L2, labels only for t ≤ 0.5 | 0.48 | 4.9e-5 |
| PDE residual RMS (whole domain) | 2.0e-2 | 3.4e-4 |

At 10 M evaluation points with the PDE residual, Spark `local[*]` took 15.8 s. Serial PyTorch
took 39.6 s on 1 thread and 12.9 s on 10 threads. Spark and serial give identical metrics.

## 6. Known limitations

- **Surrogate, not a validated model.** Slab geometry, constant χ, prescribed source,
  normalised units, manufactured solution.
- **Single machine.** All Spark runs are local mode on one 10-core VM. There, multi-threaded
  PyTorch beats Spark for this small MLP; a multi-node cluster run was not executed.
- **CPU only.** The CUDA path is implemented but untested (no GPU).
- **Few seeds.** The ablation has 3 seeds per variant. Benchmarks are single measurements
  (best of 2 warm repeats), and run-to-run noise reaches ~40 %.
- **Memory figures** for Spark are summed RSS of the process tree, so they over-count shared pages.
