"""Reproducible point sets for the PINN (pure NumPy; Spark calls the same functions per chunk).

Point kinds and splits
----------------------
train / collocation  interior (x, t) in (0, 1) x (0, 1]; stores the source S, no T label
train / ic           t = 0, x in [0, 1]; target T = sin(pi x)
train / bc           x in {0, 1}, t in [0, 1]; target T = 0
train / data         sparse interior "measurements" T*(x, t) (+ optional Gaussian noise),
                     t in (0, data_t_max]; the only interior labels a model may train on
val   / val          random interior points with T*, for checkpoint selection (model selection)
eval  / grid         regular nx x nt grid over the closed domain; T*, S for plots and errors
eval  / test         random interior points from an independent seed stream; T*, S

Training collocation points carry no exact T: interior labels come only from the sparse
``data`` set, so a data-only baseline and the PINN see exactly the same labelled points.
``val`` is used to pick the best checkpoint; ``eval`` is touched only for the final report.

Seeding
-------
Points are generated in chunks of ``chunk_size``. Chunk ``c`` of kind ``k`` uses
``np.random.SeedSequence(seed, spawn_key=(STREAM[k], c))``, so every chunk is an independent,
reproducible stream and the result does not depend on how chunks are spread over Spark tasks.
The test and validation streams are disjoint from every training stream.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from heisenbig.pinn.physics import DTYPE, HeatProblem

STREAM = {"collocation": 0, "ic": 1, "bc": 2, "test": 3, "data": 4, "val": 5}
SPLIT = {"collocation": "train", "ic": "train", "bc": "train", "data": "train",
         "val": "val", "grid": "eval", "test": "eval"}
KINDS = ("collocation", "ic", "bc", "data", "val", "grid", "test")
RANDOM_KINDS = ("collocation", "ic", "bc", "data", "val", "test")
LABEL = {"ic": "T_target", "bc": "T_target", "data": "T_target", "val": "T_exact", "test": "T_exact",
         "grid": "T_exact"}
METHODS = ("uniform", "lhs")


@dataclass(frozen=True)
class PointConfig:
    n_collocation: int = 20_000
    n_ic: int = 512
    n_bc: int = 1_024
    n_test: int = 10_000
    n_data: int = 256            # sparse labelled interior points shared by every model
    n_val: int = 2_000
    data_noise: float = 0.0      # std of Gaussian noise added to the data labels
    data_t_max: float = 1.0      # observations only for t <= data_t_max (extrapolation studies)
    grid_nx: int = 201
    grid_nt: int = 101
    seed: int = 0
    chunk_size: int = 50_000
    method: str = "uniform"      # "uniform" or "lhs" (Latin hypercube within each chunk)

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")
        if self.data_noise < 0 or not 0 < self.data_t_max <= 1:
            raise ValueError("data_noise must be >= 0 and 0 < data_t_max <= 1")
        for name in ("n_collocation", "n_ic", "n_bc", "n_test", "n_data", "n_val", "grid_nx", "grid_nt",
                     "chunk_size"):
            if getattr(self, name) < (2 if name.startswith("grid") else 1):
                raise ValueError(f"{name} is too small: {getattr(self, name)}")

    @classmethod
    def quick(cls, **overrides) -> "PointConfig":
        base = dict(n_collocation=2_000, n_ic=128, n_bc=256, n_test=1_000, n_data=64, n_val=500,
                    grid_nx=51, grid_nt=26)
        return cls(**{**base, **overrides})

    def to_dict(self) -> dict:
        return asdict(self)

    def n_points(self, kind: str) -> int:
        return {"collocation": self.n_collocation, "ic": self.n_ic, "bc": self.n_bc,
                "test": self.n_test, "data": self.n_data, "val": self.n_val,
                "grid": self.grid_nx * self.grid_nt}[kind]


def chunk_specs(cfg: PointConfig, kinds=RANDOM_KINDS) -> list[tuple[str, int, int]]:
    """(kind, chunk_id, n) for every random chunk. The grid is deterministic and not chunked."""
    specs = []
    for kind in kinds:
        n = cfg.n_points(kind)
        for c, start in enumerate(range(0, n, cfg.chunk_size)):
            specs.append((kind, c, min(cfg.chunk_size, n - start)))
    return specs


def _rng(seed: int, kind: str, chunk: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(STREAM[kind], chunk)))


def _unit(rng: np.random.Generator, n: int, d: int, method: str) -> np.ndarray:
    """n points in [0, 1)^d, uniform or Latin hypercube."""
    if method == "uniform":
        return rng.random((n, d), dtype=DTYPE)
    # Latin hypercube: one point per stratum in each dimension, strata shuffled per dimension.
    u = (np.arange(n, dtype=DTYPE)[:, None] + rng.random((n, d), dtype=DTYPE)) / n
    for j in range(d):
        u[:, j] = u[rng.permutation(n), j]
    return u


def sample_chunk(kind: str, chunk: int, n: int, cfg: PointConfig, problem: HeatProblem) -> pd.DataFrame:
    """Generate one chunk of a random point kind with all stored columns."""
    rng = _rng(cfg.seed, kind, chunk)
    p = problem
    noise = None
    if kind in ("collocation", "test", "val", "data"):
        u = _unit(rng, n, 2, cfg.method)
        # interior: x in (x_min, x_max), t in (t_min, t_hi]; rng.random is in [0, 1)
        t_hi = p.t_min + cfg.data_t_max * (p.t_max - p.t_min) if kind == "data" else p.t_max
        x = p.x_min + (p.x_max - p.x_min) * (1.0 - u[:, 0])
        x = np.where(x >= p.x_max, np.nextafter(p.x_max, p.x_min), x)
        t = p.t_min + (t_hi - p.t_min) * (1.0 - u[:, 1])
        if kind == "data" and cfg.data_noise > 0:
            noise = cfg.data_noise * rng.standard_normal(n, dtype=DTYPE)
    elif kind == "ic":
        x = p.x_min + (p.x_max - p.x_min) * _unit(rng, n, 1, cfg.method)[:, 0]
        t = np.full(n, p.t_min, dtype=DTYPE)
    elif kind == "bc":
        t = p.t_min + (p.t_max - p.t_min) * _unit(rng, n, 1, cfg.method)[:, 0]
        x = np.where(np.arange(n) % 2 == 0, p.x_min, p.x_max).astype(DTYPE)   # half per side
    else:
        raise ValueError(f"not a random kind: {kind!r}")
    df = _frame(kind, chunk, x, t, problem)
    if noise is not None:
        df["T_target"] += noise
    return df


def eval_grid(cfg: PointConfig, problem: HeatProblem) -> pd.DataFrame:
    """Regular grid over the closed domain, x fastest (row = it * nx + ix)."""
    xs = np.linspace(problem.x_min, problem.x_max, cfg.grid_nx, dtype=DTYPE)
    ts = np.linspace(problem.t_min, problem.t_max, cfg.grid_nt, dtype=DTYPE)
    X, T = np.meshgrid(xs, ts)
    return _frame("grid", 0, X.ravel(), T.ravel(), problem)


def _frame(kind: str, chunk: int, x: np.ndarray, t: np.ndarray, problem: HeatProblem) -> pd.DataFrame:
    x = np.asarray(x, DTYPE)
    t = np.asarray(t, DTYPE)
    df = pd.DataFrame({
        "split": SPLIT[kind], "kind": kind,
        "chunk": np.full(len(x), chunk, dtype=np.int32),
        "idx": np.arange(len(x), dtype=np.int64),
        "x": x, "t": t,
        "source": problem.source(x, t),
    })
    if kind == "ic":
        df["T_target"] = problem.initial_condition(x)
    elif kind == "bc":
        df["T_target"] = problem.boundary_condition(x, t)
    elif kind == "data":
        df["T_target"] = problem.exact(x, t)
    elif kind in ("grid", "test", "val"):
        df["T_exact"] = problem.exact(x, t)
    # collocation: no label on purpose (physics-only supervision in the interior)
    return df


def generate_numpy(cfg: PointConfig, problem: HeatProblem) -> dict[str, pd.DataFrame]:
    """All point kinds in one process, keyed by kind. Same values as the Spark path."""
    out = {}
    for kind in RANDOM_KINDS:
        frames = [sample_chunk(k, c, n, cfg, problem) for k, c, n in chunk_specs(cfg, (kind,))]
        out[kind] = pd.concat(frames, ignore_index=True)
    out["grid"] = eval_grid(cfg, problem)
    return out
