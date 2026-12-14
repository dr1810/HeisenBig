"""PINN dataset generation (Spark or NumPy) and Parquet I/O.

Layout under ``out_dir``::

    train/collocation/   train/ic/   train/bc/   train/data/   <- what a training loop may read
    val/val/                                                  <- checkpoint selection
    eval/grid/           eval/test/                           <- final evaluation only
    metadata.json        problem, point config, engine, counts, checks

Each leaf is a Parquet dataset (a directory of part files from Spark, a single
``part-0.parquet`` from NumPy); ``pd.read_parquet(dir)`` reads either.

Spark: one task per random chunk via ``mapInPandas``; each task calls
:func:`sampling.sample_chunk` with the chunk's own seed, so the Spark and NumPy outputs are
identical row for row (after sorting by ``chunk, idx``). If PySpark or Java is unavailable,
``engine="auto"`` falls back to NumPy and records it in the metadata.
"""
from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from heisenbig.pinn.physics import HeatProblem
from heisenbig.pinn.sampling import (KINDS, LABEL, RANDOM_KINDS, SPLIT, PointConfig, chunk_specs, eval_grid,
                                    generate_numpy, sample_chunk)

log = logging.getLogger(__name__)

ENGINES = ("auto", "spark", "numpy")


def spark_available() -> tuple[bool, str]:
    """(ok, reason). Checks that pyspark imports and that a JVM is on the PATH / JAVA_HOME."""
    try:
        import pyspark  # noqa: F401
    except ImportError as e:
        return False, f"pyspark not importable: {e}"
    import os
    import shutil as sh

    if not (os.environ.get("JAVA_HOME") or sh.which("java")):
        return False, "no Java runtime (JAVA_HOME unset and 'java' not on PATH)"
    return True, "ok"


def leaf(out_dir: Path, kind: str) -> Path:
    return Path(out_dir) / SPLIT[kind] / kind


def generate_spark(cfg: PointConfig, problem: HeatProblem, out_dir: Path, spark=None) -> dict[str, int]:
    """Generate all random kinds with Spark and write them; the grid is written from the driver."""
    from pyspark.sql import types as T

    from heisenbig.spark import get_spark

    spark = spark or get_spark("heisenbig-pinn-data")
    cfg_d, prob_d = cfg.to_dict(), problem.to_dict()   # plain dicts travel safely to workers
    schema_cols = {
        "split": T.StringType(), "kind": T.StringType(), "chunk": T.IntegerType(),
        "idx": T.LongType(), "x": T.DoubleType(), "t": T.DoubleType(), "source": T.DoubleType(),
    }
    counts = {}
    for kind in RANDOM_KINDS:
        specs = chunk_specs(cfg, (kind,))
        label = LABEL.get(kind)
        fields = [T.StructField(k, v, False) for k, v in schema_cols.items()]
        if label:
            fields.append(T.StructField(label, T.DoubleType(), False))
        schema = T.StructType(fields)
        spec_df = spark.createDataFrame(
            pd.DataFrame(specs, columns=["kind", "chunk", "n"])).repartition(len(specs))

        def gen(batches, cfg_d=cfg_d, prob_d=prob_d):
            c, p = PointConfig(**cfg_d), HeatProblem(**prob_d)
            for b in batches:
                for row in b.itertuples(index=False):
                    yield sample_chunk(row.kind, int(row.chunk), int(row.n), c, p)

        df = spec_df.mapInPandas(gen, schema)
        df.write.mode("overwrite").parquet(str(leaf(out_dir, kind)))
        counts[kind] = cfg.n_points(kind)
    _write_pandas(eval_grid(cfg, problem), leaf(out_dir, "grid"))
    counts["grid"] = cfg.n_points("grid")
    return counts


def _write_pandas(df: pd.DataFrame, path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    df.to_parquet(path / "part-0.parquet", index=False)


def generate(cfg: PointConfig, problem: HeatProblem, out_dir: str | Path, engine: str = "auto",
             spark=None) -> dict:
    """Generate and write every point set; returns the metadata that is also saved as JSON."""
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    used, note = engine, None
    if engine in ("auto", "spark"):
        ok, reason = spark_available()
        if not ok:
            if engine == "spark":
                raise RuntimeError(f"Spark requested but unavailable: {reason}")
            used, note = "numpy", f"Spark unavailable, fell back to NumPy: {reason}"
            log.warning(note)
        else:
            used = "spark"

    t0 = time.perf_counter()
    if used == "spark":
        try:
            counts = generate_spark(cfg, problem, out_dir, spark=spark)
        except Exception as e:  # JVM failed to start, etc.
            if engine == "spark":
                raise
            used, note = "numpy", f"Spark failed, fell back to NumPy: {type(e).__name__}: {e}"
            log.warning(note)
    if used == "numpy":
        frames = generate_numpy(cfg, problem)
        for kind, df in frames.items():
            _write_pandas(df, leaf(out_dir, kind))
        counts = {k: len(v) for k, v in frames.items()}
    elapsed = time.perf_counter() - t0

    meta = {
        "description": "Educational plasma heat-transport surrogate (manufactured solution), "
                       "not a validated reactor simulator.",
        "pde": "T_t = chi*T_xx + S,  S = (chi*pi^2 - 1)*exp(-t)*sin(pi*x),  T* = exp(-t)*sin(pi*x)",
        "problem": problem.to_dict(),
        "points": cfg.to_dict(),
        "engine": used,
        "engine_note": note,
        "counts": counts,
        "splits": {k: SPLIT[k] for k in KINDS},
        "dtype": "float64",
        "seconds": round(elapsed, 3),
        "checks": verify(out_dir, problem),
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    return meta


def load(out_dir: str | Path, kind: str) -> pd.DataFrame:
    """Read one point set, in canonical order (chunk, idx)."""
    df = pd.read_parquet(leaf(Path(out_dir), kind))
    return df.sort_values(["chunk", "idx"], kind="stable").reset_index(drop=True)


def load_split(out_dir: str | Path, split: str) -> dict[str, pd.DataFrame]:
    """All kinds of one split ('train', 'val' or 'eval')."""
    return {k: load(out_dir, k) for k in KINDS if SPLIT[k] == split}


def verify(out_dir: str | Path, problem: HeatProblem) -> dict:
    """Sanity checks on the written data (domain, labels, residual of T* on the grid)."""
    out = {}
    for kind in KINDS:
        df = load(out_dir, kind)
        x, t = df["x"].to_numpy(), df["t"].to_numpy()
        c = {"rows": len(df),
             "in_domain": bool(((x >= problem.x_min) & (x <= problem.x_max)
                                & (t >= problem.t_min) & (t <= problem.t_max)).all())}
        if kind in ("collocation", "test", "val", "data"):
            c["interior"] = bool(((x > problem.x_min) & (x < problem.x_max) & (t > problem.t_min)).all())
        if "T_target" in df:
            ref = problem.initial_condition(x) if kind == "ic" else problem.exact(x, t)
            c["max_label_error"] = float(np.max(np.abs(df["T_target"].to_numpy() - ref)))  # = noise for data
        if kind == "grid":
            c["max_abs_residual_exact"] = float(np.max(np.abs(problem.exact_residual(x, t))))
        out[kind] = c
    return out
