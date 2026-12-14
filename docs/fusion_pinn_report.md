---
title: "Physics-Informed Neural Networks for a Normalised Plasma Heat-Transport Surrogate, with Distributed Evaluation in Apache Spark"
subtitle: "NYU CS-GY Big Data, Fall 2026 — final project (fusion PINN track of the HeisenBig repository)"
date: "December 2026"
---

# Physics-Informed Neural Networks for a Normalised Plasma Heat-Transport Surrogate, with Distributed Evaluation in Apache Spark

*NYU CS-GY Big Data, Fall 2026. Repository: HeisenBig, package `heisenbig.pinn`.*

## Abstract

We train a physics-informed neural network (PINN) for a normalised, one-dimensional,
time-dependent heat-transport equation. The equation is a classroom surrogate for radial heat
transport in a magnetically confined plasma. A manufactured solution, $T^*=e^{-t}\sin\pi x$,
gives an exact reference everywhere.

The PINN and a data-only network share the architecture (4 × 64 tanh MLP), the optimiser, the
initial weights and the labelled data. The only difference is the PDE-residual term in the loss.
On a held-out 201 × 101 grid with labels over the whole domain, the PINN reaches a relative L2
error of $6.5\times10^{-5}$, against $1.0\times10^{-3}$ for the data-only network, and a 60×
smaller PDE residual. When the labelled data stop at $t=0.5$, the data-only network fails
(relative L2 0.48, with the wrong sign at $t=1$), while the PINN is unaffected ($4.9\times10^{-5}$).
An ablation over the physics weight with three seeds, run under a fixed compute budget that
stopped several PINN runs early, confirms the ordering at matched epochs. At epoch 1650, both
PINN weights are 6–7× more accurate than the data-only network when labels cover the domain, and
2,000–4,000× more accurate when they stop at $t=0.5$ (Section 9.2).

Data generation and evaluation run as an Apache Spark workflow:
- seeded Parquet point sets;
- broadcast checkpoints, cached once per Python worker;
- vectorised `mapInPandas` inference and Spark aggregations.

The Spark metrics equal the serial metrics to $10^{-6}$ relative, independent of the
partitioning. On one 10-core machine, multi-threaded PyTorch remains faster than Spark local mode
for this small network at every size measured (up to $10^7$ points). Spark's fixed overhead is
about 7 s cold and 0.4 s per job, and it overtakes single-threaded inference only at $10^7$
points. We report these measurements as they are.

**This is an educational surrogate, not an experimentally validated model of a fusion plasma.**

## 1. Introduction and motivation

Neural surrogates can be evaluated far faster than numerical solvers. A purely data-driven
surrogate, however, knows nothing about the physics it imitates. It interpolates its training
data and can fail badly outside it. PINNs (Raissi et al., 2019) add the governing equation to the
training loss: the network is penalised wherever its derivatives, computed by automatic
differentiation, violate the PDE.

The project has two goals:
1. **Physics.** Show, on a problem with an exact answer, what the physics term buys compared to
   a network trained on the same data without it: accuracy, consistency with the PDE,
   extrapolation.
2. **Big Data.** Build the data and evaluation path as a reproducible, partition-independent
   Spark workflow: point sets as Parquet, distributed inference with per-worker model caching,
   aggregated metrics. Then measure honestly where it helps and where it does not.

## 2. Nuclear fusion and plasma heat transport

In magnetic-confinement fusion (tokamaks, stellarators), a deuterium–tritium plasma must be held
at temperatures above ~10 keV. Fusion power must also exceed the losses. A standard figure of
merit is the energy confinement time $\tau_E$, the ratio of stored thermal energy to loss power.
It enters the Lawson triple product $nT\tau_E$.

Heat leaves the core mainly by transport across the magnetic flux surfaces. The flux-surface-
averaged electron or ion energy equation has the form

$$
\frac{3}{2}\,\frac{\partial (nT)}{\partial t} = \frac{1}{V'}\frac{\partial}{\partial\rho}\Big(V'\,n\,\chi(\rho,T,\nabla T)\,\frac{\partial T}{\partial\rho}\Big) + P_\text{heat} - P_\text{loss},
$$

where:
- $\rho$ is a normalised minor radius;
- $V'$ is a geometric factor;
- $\chi$ is a diffusivity, in reality dominated by turbulence and strongly non-linear;
- $P_\text{heat}$ collects ohmic, neutral-beam, RF and α heating;
- $P_\text{loss}$ collects radiation and other losses.

Transport codes (e.g. integrated-modelling suites) solve such equations with diffusivities from
turbulence models or experiment.

Our surrogate keeps only the core structure: a diffusive temperature equation with a source.
It drops the geometry, the density coupling, the non-linearity of $\chi$ and every real loss
channel.

## 3. Governing equations and assumptions

Normalised slab model, $x\in[0,1]$ (normalised radius), $t\in[0,1]$:

$$
\frac{\partial T}{\partial t} = \chi\,\frac{\partial^2 T}{\partial x^2} + S(x,t),
\qquad T(x,0)=\sin(\pi x),\qquad T(0,t)=T(1,t)=0 .
$$

**Manufactured solution.** Choose $T^*(x,t)=e^{-t}\sin(\pi x)$. Then
$T^*_t=-e^{-t}\sin\pi x$ and $T^*_{xx}=-\pi^2e^{-t}\sin\pi x$. The source that makes $T^*$ an
exact solution is

$$
S(x,t) = T^*_t-\chi T^*_{xx} = (\chi\pi^2-1)\,e^{-t}\sin(\pi x).
$$

The initial and boundary data are compatible at the corners ($\sin 0=\sin\pi=0$). We use
$\chi=0.1$, so $\chi\pi^2-1\approx-0.013$: the problem is close to the free decay mode, with a
weak sink.

**Assumptions:**
- slab geometry: no $1/\rho$ or $V'$ terms;
- constant, temperature-independent $\chi$;
- prescribed source, no coupling to density, radiation or fusion power;
- homogeneous Dirichlet edge, a fixed wall temperature at both ends;
- dimensionless variables throughout.

**Verification.** The residual of $T^*$ is below $10^{-14}$ for several $\chi$, including
$\chi=1/\pi^2$, where $S=0$. This was checked three independent ways:
- with the analytic derivatives;
- with central finite differences of $T^*$ alone (relative error $<10^{-5}$);
- with PyTorch autograd ($<10^{-12}$ in float64).

A source built with the wrong $\chi$ gives an O(1) residual, so the test can fail.

## 4. Physics-informed neural networks

A PINN approximates $T(x,t)\approx T_\theta(x,t)$ with a neural network. It obtains
$\partial_tT_\theta$, $\partial_xT_\theta$ and $\partial_{xx}T_\theta$ by automatic
differentiation of the network with respect to its inputs. It then minimises a weighted sum of:
- the PDE residual on collocation points;
- the initial and boundary conditions;
- optionally, the misfit to observations.

The residual term needs no labels: it constrains the network wherever collocation points are
placed. Known PINN difficulties include:
- unbalanced gradients between the loss terms (Wang et al., 2021);
- spectral bias towards smooth functions;
- sensitivity to loss weights and optimiser settings (Krishnapriyan et al., 2021).

The manufactured problem here is smooth, so it is an easy case for a PINN. That is deliberate:
it isolates the effect of the physics term.

## 5. Model architecture and loss

**Network.** `MLP`: input $(x,t)$ is mapped affinely to $[-1,1]^2$, then 4 hidden layers of
64 tanh units, then a linear output; 12,737 parameters. Weights use Xavier-normal init with tanh
gain, and biases start at zero. Only smooth activations are allowed, because the loss needs
second derivatives.

**Loss:**

$$
L=\lambda_\text{pde}\,\overline{r^2}+\lambda_\text{ic}\,\overline{(T_\theta(x,0)-\sin\pi x)^2}
+\lambda_\text{bc}\,\overline{T_\theta(\{0,1\},t)^2}+\lambda_\text{data}\,\overline{(T_\theta-T_\text{obs})^2},
\qquad r=\partial_tT_\theta-\chi\,\partial_{xx}T_\theta-S .
$$

`torch.autograd.grad(..., create_graph=True)` gives $\partial_tT_\theta$, $\partial_xT_\theta$
and $\partial_{xx}T_\theta$; the second derivative is the gradient of $\partial_xT_\theta$. Each
weight is configurable, and each unweighted term is logged every epoch with the total and the
gradient norm.

**Models compared:**
- **Data-only baseline:** $\lambda_\text{pde}=0$.
- **PINN:** $\lambda_\text{pde}=1$.
- **Reduced-physics PINN:** $\lambda_\text{pde}=0.1$.

All other weights are 1.

**Optimisation.**
- **Optimiser:** Adam with lr $10^{-3}$, cosine decay to $10^{-5}$, gradient-norm clipping at 1.0.
- **Batches:** one epoch is one shuffled pass over 20,000 collocation points in batches of 2,048
  (10 steps); the IC, BC and data points are used in full at every step. The baseline takes
  the same number of steps.
- **Safety checks:** a non-finite loss or gradient stops the run with an error.
- **Reproducibility:** seeding makes runs reproducible on CPU (identical loss histories, tested).
- **Model selection:** the best checkpoint is chosen by relative L2 on a separate validation set.
- **Checkpoints:** they store the model, optimiser, scheduler, RNG states and history, which is
  enough to resume a run exactly.

## 6. Dataset generation and experimental setup

All point sets are generated in chunks. Chunk $c$ of kind $k$ uses
`SeedSequence(seed, spawn_key=(stream_k, c))`, so the values depend only on the seed and the
chunk, never on the engine or the partitioning. The Spark output (one task per chunk,
`mapInPandas`) is identical row for row to the NumPy output (tested).

| Split / kind | Points | Content |
|---|---|---|
| train / collocation | 20,000 interior | $x,t,S$; no temperature label |
| train / ic | 512 at $t=0$ | target $\sin\pi x$ |
| train / bc | 1,024 at $x\in\{0,1\}$ | target 0 |
| train / data | 256 interior | $T^*$ "measurements" (noise-free); the only interior labels |
| val | 2,000 interior, own seed stream | checkpoint selection only |
| eval / grid | 201 × 101 regular grid | final evaluation only |
| eval / test | 10,000 interior, own seed stream | final evaluation only |

The two models see exactly the same labelled points. There are two scenarios:
- **Whole domain:** the 256 labels cover $t\in(0,1]$.
- **Extrapolation:** the labels cover only $t\in(0,0.5]$ (`--data-t-max 0.5`).

**Metrics** on held-out data:
- **MSE** and **relative L2**, $\lVert T_\theta-T^*\rVert_2/\lVert T^*\rVert_2$;
- **max abs error**;
- **PDE residual RMS** on interior points (autograd);
- **IC MSE** on 201 points at $t=0$;
- **BC MSE** on 2 × 201 points at $x=0,1$.

**Hardware.** All runs used a Docker Desktop VM with 10 vCPUs and 7.9 GB RAM on an arm64 host.
Training and inference ran in float32 on the CPU; there is no GPU.

## 7. Apache Spark architecture and Big Data workflow

![Workflow](figures/pinn_workflow.png)

| Stage | Engine | Parallel unit | Output |
|---|---|---|---|
| Training / validation point sets | Spark `mapInPandas` (or NumPy fallback) | one chunk per task | Parquet `train/`, `val/`, `eval/` |
| Training, ablation | PyTorch processes (not Spark) | one (variant, seed) per process | checkpoints, histories |
| Evaluation point sets ($10^4$–$10^7$) | Spark `mapInPandas` | one file per task | Parquet, 20 files |
| Inference + per-sample errors + residual | Spark `mapInPandas`, Arrow batches of 65,536 | one partition per task | in-flight columns, optional Parquet |
| Metrics, binned and per-partition tables | Spark aggregations | — | one row per model collected |

Design decisions:
- **No training inside Spark.** Models are trained once. Spark tasks only run inference and
  evaluation on independent partitions.
- **Model shipping.** Checkpoint bytes are broadcast. Each Python worker deserialises a model on
  its first batch and caches it, keyed by the checkpoint's SHA-1; Spark reuses Python workers,
  so later tasks and jobs do not reload. An accumulator counted the loads in every benchmark:
  exactly one per core (1, 2, 4, 8 or 10) in the cold evaluation, and 0 in the warm repeats.
- **Vectorised inference.** One `torch` call per Arrow batch, `torch.set_num_threads(1)` per task.
  Several checkpoints are evaluated in a single pass, one column each.
- **No driver collection.** Metrics are Spark sums, counts and maxima
  (MSE $=\Sigma e^2/N$, rel. L2 $=\sqrt{\Sigma e^2/\Sigma T^{*2}}$). Only one row per model and
  small 10 × 10 (t, x) and per-partition tables reach the driver.
- **Partitioning.** Partitions come from the Parquet files, packed to a target with
  `spark.sql.files.maxPartitionBytes` (no shuffle) or set with `repartition`.
- **Correctness.** Merged per-partition sums equal the one-shot metrics for 1, 2, 7 and 64 random
  splits (rel. $10^{-9}$). Spark with 1, 3 or 8 partitions equals the serial evaluation
  (rel. $10^{-6}$). The binned tables re-aggregate exactly to the global metrics.

## 8. Experiments

1. **Phase 2:** baseline vs PINN, 3,000 epochs, seed 0, in both scenarios.
2. **Ablation:** data-only / PINN $\lambda_\text{pde}=0.1$ / PINN $\lambda_\text{pde}=1$; seeds 0, 1, 2;
   2,000 epochs; both scenarios (18 runs). All 18 checkpoints were then evaluated together by
   Spark on 1 M random points (forward), 100 k points (residual), the IC and BC lines, and the
   201 × 101 grid.
3. **Scalability:** the Phase 2 PINN checkpoint evaluated on $10^4$, $10^5$, $10^6$ and $10^7$
   points, forward-only and with the autograd residual, by:
   - serial PyTorch (1 and 10 threads);
   - Spark `local[*]`;
   - plus strong scaling of Spark `local[k]`, $k\in\{1,2,4,8,10\}$, at $10^6$ points with residual.

   Each configuration ran in a fresh process.

## 9. Results

### 9.1 Baseline vs PINN (seed 0, 3,000 epochs, held-out grid)

| Metric | Whole domain: data-only | Whole domain: PINN | t ≤ 0.5 labels: data-only | t ≤ 0.5 labels: PINN |
|---|---|---|---|---|
| MSE | 2.15e-07 | 9.04e-10 | 4.97e-02 | 5.24e-10 |
| Relative L2 | 9.98e-04 | 6.47e-05 | 4.80e-01 | 4.93e-05 |
| Max abs error | 1.78e-03 | 1.41e-04 | 9.78e-01 | 2.19e-04 |
| PDE residual RMS | 2.02e-02 | 3.40e-04 | 1.25e+00 | 3.86e-04 |
| IC MSE | 3.81e-08 | 2.66e-09 | 3.75e-08 | 7.49e-10 |
| BC MSE | 2.33e-08 | 3.57e-09 | 4.23e-08 | 2.70e-09 |
| Test-set relative L2 (10 k points) | 1.01e-03 | 6.38e-05 | 4.72e-01 | 4.95e-05 |
| Training time [s] | 460 | 1,386 | 452 | 1,386 |

![Analytical field](figures/pinn_exact_field.png)

![Baseline vs PINN predictions, labels only for t ≤ 0.5](figures/pinn_predictions_extrap_t05.png)

![Ablation fields, labels only for t ≤ 0.5](figures/pinn_fields_extrap_t05.png)

### 9.2 Ablation over the physics weight (3 seeds)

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

![Ablation convergence](figures/pinn_ablation_training.png)

![Ablation final checkpoints](figures/pinn_ablation_metrics.png)

### 9.3 Distributed evaluation agrees with serial evaluation

For each size, the serial and Spark runs of the benchmark report the same relative L2 to every
printed digit:
- $6.4999\times10^{-5}$ at $10^4$;
- $6.3764\times10^{-5}$ at $10^5$;
- $6.3720\times10^{-5}$ at $10^6$;
- $6.3714\times10^{-5}$ at $10^7$.

The values are the same with and without the residual computation. The relative L2 on $10^7$
random points ($6.37\times10^{-5}$) matches the grid value ($6.47\times10^{-5}$), so the grid
metrics are representative.

## 10. Scalability analysis

Environment and settings:
- PySpark 4.3 local mode, OpenJDK 17, driver memory 4 g, Arrow batches of 65,536;
- 21 partitions for `local[*]`, 20 Parquet files per point set;
- warm times are the best of 2 repeats;
- each configuration ran in a fresh process, with nothing else running on the VM.

| N | mode | serial, 1 thread | serial, 10 threads | Spark local[*] (warm) | Spark end-to-end |
|---|---|---|---|---|---|
| $10^4$ | forward | 0.009 s | 0.005 s | 0.42 s | 7.4 s |
| $10^5$ | forward | 0.078 s | 0.030 s | 0.54 s | 7.2 s |
| $10^6$ | forward | 0.78 s | 0.27 s | 1.04 s | 8.1 s |
| $10^7$ | forward | 7.6 s | 3.1 s | 4.9 s | 12.5 s |
| $10^4$ | + residual | 0.042 s | 0.014 s | 0.49 s | 8.1 s |
| $10^5$ | + residual | 0.25 s | 0.12 s | 0.51 s | 7.8 s |
| $10^6$ | + residual | 2.5 s | 1.4 s | 3.7 s | 9.7 s |
| $10^7$ | + residual | 39.6 s | 12.9 s | 15.8 s | 23.1 s |

Spark end-to-end = session start (2.0–2.4 s) + Parquet scan (1.3–1.5 s) + cold evaluation.
The cold evaluation includes Python-worker start-up and model loading, which add 3.3–3.9 s over
a warm run.

Strong scaling at $10^6$ points with the residual:

| Spark local[k] | 1 | 2 | 4 | 8 | 10 |
|---|---|---|---|---|---|
| warm time [s] | 4.78 | 2.99 | 2.06 | 1.77 | 2.20 |
| speed-up | 1.00 | 1.60 | 2.32 | 2.70 | 2.17 |
| throughput [points/s] | 209 k | 335 k | 485 k | 565 k | 455 k |

![Runtime vs dataset size](figures/pinn_bench_runtime.png)

![Throughput and strong scaling](figures/pinn_bench_throughput.png)

What the measurements show:
1. **Fixed overhead dominates small jobs.** Spark costs about 7 s cold and about 0.4 s per job.
   Below $10^6$ points, it is 10–100× slower than serial inference.
2. **Spark overtakes single-threaded inference only at $10^7$ points:** 2.5× with the residual,
   1.6× forward.
3. **Multi-threaded PyTorch on the same 10 cores is faster than Spark at every size.** At
   $10^7$ points with the residual: 12.9 s vs 15.8 s. Inference of a 12.7 k-parameter MLP is
   compute-light, and PyTorch's intra-op threading has no serialisation cost.
4. **Per-core efficiency is about 50 %.** Spark `local[1]` reaches 209 k points/s, against 401 k
   for serial on 1 thread, because of Arrow transfers between the JVM and Python and the Parquet
   re-read in every job.
5. **Scaling plateaus.** It flattens beyond 4–8 cores, because the JVM, Arrow serialisation and
   the host share the VM's cores.
6. **Memory.** The Spark process tree peaked at 1.6–7.5 GB summed RSS, against 0.34–1.4 GB for
   serial. The Spark figure is an upper bound: forked Python workers share pages, and the JVM
   reserves heap it does not use.
7. **Noise.** The same configuration (1 M points, residual, 10 cores) took 3.69 s in one suite and
   2.20 s in the other, so differences below ~40 % are not significant.

## 11. Discussion

**The physics term is what makes the network trustworthy beyond its data.** With dense,
noise-free labels, a plain network already interpolates a smooth field to $10^{-3}$. But its PDE
residual is 60× larger than the PINN's: it matches values, not dynamics. Remove the labels for
$t>0.5$ and it fails. The PINN does not, because the PDE, the initial condition and the boundary
conditions determine the solution even where no labels exist. (We did not train a PINN without
the 256 labels, so how much it relies on them is not measured.)
For real plasma surrogates, the practical lesson is that physics constraints buy extrapolation
in time, to future states, which is where data-driven surrogates are weakest.

**The physics term costs about 3× in training time** at the same number of steps, because of the
second derivatives on every collocation batch. The ablation (Section 9.2) adds that the benefit is
not immediate: at epoch 450, with labels over the whole domain, the data-only network was still
slightly ahead. Under the 40-minute budget, the PINN runs were not converged when they stopped.

**Spark's role.** For a model this small on one machine, Spark is not the fastest way to run
inference, and we do not claim it is. What it adds:
- a data path that never materialises the evaluation set on the driver;
- deterministic, partition-independent generation and aggregation;
- multi-model evaluation in one pass;
- code that would run unchanged on a cluster, which the serial path cannot follow.

Its advantage grows with the cost per point: the residual evaluation is ~3× more expensive and
is where Spark first wins against single-threaded code. It would grow further with larger
networks, higher-dimensional inputs, or data that do not fit on one machine.

## 12. Limitations and future work

**Limitations:**
- **Not a fusion-plasma model.** It is a normalised slab surrogate with constant $\chi$, a
  prescribed source and a manufactured solution, so there is no experimental validation.
- **An easy case.** The problem is smooth and close to free decay ($\chi=0.1$), and the
  manufactured data are noise-free. Harder regimes were not tested: small $\chi$, sharp sources,
  noisy or sparse data.
- **Compute budget.** Several ablation runs stopped before the planned 2,000 epochs (40-minute
  budget; two runs interrupted at epoch 450 for the deadline). No PINN run is converged.
  Matched-epoch and final-checkpoint comparisons are reported separately.
- **Small statistics.** The ablation has 3 seeds per variant (2 for some matched comparisons) on a
  single data draw. Benchmarks
  are single measurements with ~40 % run-to-run noise.
- **Single machine.** All Spark runs are local mode on one VM; no multi-node cluster was available.
- **Untested CUDA path.** It is implemented, but there is no GPU.
- **No tuning.** The loss weights are fixed. No adaptive weighting, L-BFGS refinement or
  hyper-parameter search was done.

**Future work:**
- **Realistic geometry.** Cylindrical or toroidal flux coordinates, with the $1/\rho$ and $V'$
  terms and a regularity condition at $\rho=0$.
- **Physical transport.** Spatially varying and temperature-dependent diffusivity
  $\chi(\rho,T,\nabla T)$, e.g. critical-gradient models; coupled electron and ion temperatures
  and density.
- **Magnetic-confinement effects.** Pedestal and edge boundary conditions, sawteeth, heating and
  radiation sources.
- **Real data.** Inverse problems on experimental plasma profiles, e.g. inferring $\chi$ or the
  source from measured temperatures, with noise and uncertainty quantification.
- **Big Data.** Multi-node Spark, or Ray, for parameter sweeps and ensemble training. Distributed
  evaluation of parameterised (operator-learning) surrogates over large $(x,t,\chi)$ grids, where
  the per-point cost justifies distribution.

## 13. Conclusion

We built a reproducible PINN workflow for a normalised plasma heat-transport surrogate with an
exact solution. It runs from Spark-generated Parquet datasets, through PyTorch training of a PINN
and a matched data-only baseline, to Spark-based distributed evaluation with per-worker model
caching and exact aggregation.

The physics term reduces the held-out error by an order of magnitude when labels cover the
domain. When they do not, it is the difference between a correct and a wrong-signed prediction.
Distributed and serial evaluation agree to $10^{-6}$. On one machine Spark is slower than
multi-threaded PyTorch for this small model, and the measurements quantify its fixed overhead
and its scaling limits.

## 14. References

1. M. Raissi, P. Perdikaris, G. E. Karniadakis, "Physics-informed neural networks: A deep learning
   framework for solving forward and inverse problems involving nonlinear partial differential
   equations," *Journal of Computational Physics* 378, 686–707 (2019).
2. G. E. Karniadakis, I. G. Kevrekidis, L. Lu, P. Perdikaris, S. Wang, L. Yang, "Physics-informed
   machine learning," *Nature Reviews Physics* 3, 422–440 (2021).
3. S. Wang, Y. Teng, P. Perdikaris, "Understanding and mitigating gradient flow pathologies in
   physics-informed neural networks," *SIAM Journal on Scientific Computing* 43(5), A3055–A3081 (2021).
4. A. S. Krishnapriyan, A. Gholami, S. Zhe, R. M. Kirby, M. W. Mahoney, "Characterizing possible
   failure modes in physics-informed neural networks," *NeurIPS* 34 (2021).
5. J. Wesson, *Tokamaks*, 4th ed., Oxford University Press (2011).
6. J. D. Lawson, "Some criteria for a power producing thermonuclear reactor," *Proceedings of the
   Physical Society B* 70, 6–10 (1957).
7. P. J. Roache, "Code verification by the method of manufactured solutions," *Journal of Fluids
   Engineering* 124(1), 4–10 (2002).
8. M. Zaharia et al., "Apache Spark: A unified engine for big data processing," *Communications of
   the ACM* 59(11), 56–65 (2016).
9. A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning library,"
   *NeurIPS* 32 (2019).
10. D. P. Kingma, J. Ba, "Adam: A method for stochastic optimization," *ICLR* (2015).
11. X. Glorot, Y. Bengio, "Understanding the difficulty of training deep feedforward neural
    networks," *AISTATS* (2010).

## Appendix A. Reproduction

```bash
docker compose up -d --build
bash scripts/run_pinn.sh smoke        # every step at toy size (~5 min)
bash scripts/run_pinn.sh full         # the experiments in this report (~2.5 h on 10 cores)
docker compose exec dev pytest -q tests/test_pinn_physics.py tests/test_pinn_training.py tests/test_pinn_distributed.py
```

Measured outputs live in `data/processed/pinn/` (not version-controlled):
- `runs/*/comparison.json`;
- `ablation/*/summary.json` and `ablation/*/spark_eval/spark_metrics.csv`;
- `bench/results.jsonl` and `bench/results.csv`.

The figures in `docs/figures/pinn_*.png` are drawn from these files by `heisenbig.pinn.report`
and `heisenbig.pinn.experiment`. Differences from this report's exact execution:
- the two ablations ran concurrently, 5 jobs each, which affects their training times only;
- the Phase 2 experiments also ran concurrently.

Format for PDF: `pandoc docs/fusion_pinn_report.md -o report.pdf --resource-path=docs`
(pandoc is not part of the container).
