"""Distributed (Spark) and serial evaluation of trained PINN / baseline checkpoints.

Spark is used for *inference and evaluation only*. Models are trained once, outside Spark,
by :mod:`heisenbig.pinn.train`; here their weights are broadcast and each Python worker
evaluates whole Arrow batches.

Pipeline (``evaluate_spark``)
-----------------------------
1. ``generate_points`` writes an evaluation set of random interior (x, t) points as Parquet,
   one Spark task per chunk, seeded per chunk (same values for any partitioning).
2. The Parquet set is read with ``spark.read.parquet``. Partition count: the file layout,
   optionally packed by ``spark.sql.files.maxPartitionBytes`` (no shuffle) or ``repartition``.
3. ``mapInPandas`` runs :func:`eval_batch` on each Arrow batch. The checkpoint bytes arrive as
   a broadcast variable. Each Python worker loads every model **once** and caches it in a
   module-level dict keyed by a content hash, so later batches and tasks on the same reused
   worker do not reload it. Loads are counted with an accumulator.
4. ``eval_batch`` computes the analytical reference T*, the prediction, the per-sample squared
   error and, optionally, the autograd PDE residual. It works in float64 for everything except
   the network's own forward pass.
5. Metrics are Spark aggregations (sums, counts, max). Only one row per model (plus small
   binned tables) reaches the driver; the point-level data is never collected.

``evaluate_serial`` runs the same ``eval_batch`` in one process over the same Parquet set,
which is the serial reference for correctness and benchmarks.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from heisenbig.pinn.physics import DTYPE, HeatProblem
from heisenbig.pinn.sampling import _unit

EVAL_STREAM = 100  # seed stream for benchmark points, disjoint from the sampling.STREAM ids
SUMS = ("count", "sse", "sum_ref2", "max_abs", "sum_res2", "n_res", "n_nonfinite")


# --- 1. evaluation points ----------------------------------------------------------

def chunk_points(seed: int, chunk: int, n: int, problem: HeatProblem) -> pd.DataFrame:
    """Random interior points of one chunk (uniform), deterministic in (seed, chunk)."""
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(EVAL_STREAM, chunk)))
    u = _unit(rng, n, 2, "uniform")
    x = problem.x_min + (problem.x_max - problem.x_min) * (1.0 - u[:, 0])
    x = np.where(x >= problem.x_max, np.nextafter(problem.x_max, problem.x_min), x)
    t = problem.t_min + (problem.t_max - problem.t_min) * (1.0 - u[:, 1])
    return pd.DataFrame({"chunk": np.full(n, chunk, np.int32), "idx": np.arange(n, dtype=np.int64),
                         "x": x.astype(DTYPE), "t": t.astype(DTYPE)})


def generate_points(spark, n: int, out: str | Path, n_files: int = 20, seed: int = 1234,
                    problem: HeatProblem | None = None) -> dict:
    """Write ``n`` evaluation points as ``n_files`` Parquet files (one Spark task per file)."""
    from pyspark.sql import types as T

    if n < 1 or n_files < 1:
        raise ValueError("n and n_files must be >= 1")
    problem = problem or HeatProblem()
    n_files = min(n_files, n)
    size = math.ceil(n / n_files)
    specs = [(c, min(size, n - c * size)) for c in range(n_files) if n - c * size > 0]
    prob_d = problem.to_dict()
    schema = T.StructType([T.StructField("chunk", T.IntegerType(), False), T.StructField("idx", T.LongType(), False),
                           T.StructField("x", T.DoubleType(), False), T.StructField("t", T.DoubleType(), False)])

    def gen(batches, seed=seed, prob_d=prob_d):
        p = HeatProblem(**prob_d)
        for b in batches:
            for row in b.itertuples(index=False):
                yield chunk_points(seed, int(row.chunk), int(row.n), p)

    t0 = time.perf_counter()
    spec_df = spark.createDataFrame(pd.DataFrame(specs, columns=["chunk", "n"])).repartition(len(specs))
    spec_df.mapInPandas(gen, schema).write.mode("overwrite").parquet(str(out))
    meta = {"n": n, "n_files": len(specs), "seed": seed, "problem": prob_d,
            "seconds": time.perf_counter() - t0, "bytes": parquet_bytes(out)}
    Path(out, "_points.json").write_text(json.dumps(meta, indent=2))
    return meta


def parquet_bytes(path) -> int:
    return sum(f.stat().st_size for f in Path(path).glob("*.parquet"))


# --- shared per-batch kernel -----------------------------------------------------------

_MODEL_CACHE: dict = {}


def checkpoint_bytes(path) -> bytes:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    return path.read_bytes()


def model_from_bytes(blob: bytes, key: str | None = None):
    """(model, problem) from checkpoint bytes, cached per process by content hash."""
    import torch

    from heisenbig.pinn.train import DTYPES
    from heisenbig.pinn.model import MLP

    key = key or hashlib.sha1(blob).hexdigest()
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key], False
    state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
    model = MLP(**state["model_hparams"]).to(dtype=DTYPES[state["config"]["dtype"]])
    model.load_state_dict(state["model"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    entry = (model, HeatProblem(**state["problem"]))
    _MODEL_CACHE[key] = entry
    return entry, True


def eval_batch(model, problem: HeatProblem, x: np.ndarray, t: np.ndarray, residual: bool = False,
               batch: int = 65536) -> dict:
    """Prediction, reference, squared error (and residual) for arrays x, t. float64 outputs."""
    import torch

    dtype = next(model.parameters()).dtype
    ref = problem.exact(x, t)
    pred = np.empty(len(x), dtype=DTYPE)
    res = np.full(len(x), np.nan, dtype=DTYPE) if residual else None
    for i in range(0, len(x), batch):
        xb = torch.as_tensor(x[i:i + batch], dtype=dtype).reshape(-1, 1)
        tb = torch.as_tensor(t[i:i + batch], dtype=dtype).reshape(-1, 1)
        if residual:
            r = problem.torch_residual(model, xb, tb, create_graph=False)
            res[i:i + batch] = r.reshape(-1).double().numpy()
        with torch.no_grad():
            pred[i:i + batch] = model(xb, tb).reshape(-1).double().numpy()
    err = pred - ref
    out = {"T_exact": ref, "T_pred": pred, "sq_err": err * err}
    if residual:
        out["residual"] = res
    return out


def partial_sums(cols: dict) -> dict:
    """The aggregates both paths reduce; merged by addition (max for max_abs)."""
    sq = cols["sq_err"]
    finite = np.isfinite(sq)
    d = {"count": int(len(sq)), "sse": float(sq[finite].sum()), "sum_ref2": float((cols["T_exact"] ** 2).sum()),
         "max_abs": float(np.sqrt(sq[finite].max())) if finite.any() else 0.0,
         "n_nonfinite": int((~finite).sum()), "sum_res2": 0.0, "n_res": 0}
    if "residual" in cols:
        r = cols["residual"]
        d["sum_res2"], d["n_res"] = float((r * r).sum()), int(len(r))
    return d


def finalize(s: dict) -> dict:
    """Metrics from merged sums: mse, rel_l2 = sqrt(sse / sum T*^2), max_abs, residual_rms."""
    n = s["count"]
    out = {"count": n, "mse": s["sse"] / n if n else float("nan"),
           "rel_l2": math.sqrt(s["sse"] / s["sum_ref2"]) if s["sum_ref2"] > 0 else float("nan"),
           "max_abs": s["max_abs"], "n_nonfinite": s["n_nonfinite"]}
    if s.get("n_res"):
        out["residual_rms"] = math.sqrt(s["sum_res2"] / s["n_res"])
    return out


# --- 2-5. Spark evaluation -----------------------------------------------------------

@dataclass
class SparkEvalResult:
    metrics: dict              # {model: finalize(...)}
    by_region: pd.DataFrame    # binned (t, x) metrics, small
    by_partition: pd.DataFrame # per-partition counts and sse, small
    n_partitions: int
    model_loads: int
    seconds: float


def _read_points(spark, path, partitions: int | None, target_partitions: int | None):
    if target_partitions:
        # pack files into ~target partitions without a shuffle
        total = parquet_bytes(path)
        spark.conf.set("spark.sql.files.maxPartitionBytes", str(max(1, math.ceil(total / target_partitions))))
        spark.conf.set("spark.sql.files.openCostInBytes", "0")
    df = spark.read.parquet(str(path))
    if partitions:
        df = df.repartition(partitions)
    return df


def evaluate_spark(spark, points, checkpoints: dict, residual: bool = False, partitions: int | None = None,
                   target_partitions: int | None = None, region_bins: int = 10, predictions_out=None,
                   batch: int = 65536) -> SparkEvalResult:
    """Evaluate several checkpoints in one pass over ``points`` (a Parquet dir) with Spark.

    ``checkpoints`` maps a short model name to a checkpoint path. Results are aggregated with
    Spark; ``predictions_out`` optionally writes the per-point table (Parquet, distributed).
    """
    from pyspark.sql import functions as F
    from pyspark.sql import types as T

    if not checkpoints:
        raise ValueError("no checkpoints given")
    for name in checkpoints:
        if not name.isidentifier():
            raise ValueError(f"model name must be an identifier: {name!r}")
    if not Path(points).exists():
        raise FileNotFoundError(f"points not found: {points}")
    sc = spark.sparkContext
    blobs = {k: checkpoint_bytes(p) for k, p in checkpoints.items()}
    keys = {k: hashlib.sha1(b).hexdigest() for k, b in blobs.items()}
    bc = sc.broadcast(blobs)
    loads = sc.accumulator(0)
    names = list(checkpoints)

    fields = [T.StructField("chunk", T.IntegerType()), T.StructField("idx", T.LongType()),
              T.StructField("x", T.DoubleType()), T.StructField("t", T.DoubleType()),
              T.StructField("T_exact", T.DoubleType())]
    for n in names:
        fields += [T.StructField(f"T_pred_{n}", T.DoubleType()), T.StructField(f"sq_err_{n}", T.DoubleType())]
        if residual:
            fields.append(T.StructField(f"residual_{n}", T.DoubleType()))
    schema = T.StructType(fields)

    def run(batches, names=names, keys=keys, residual=residual, batch=batch):
        import torch

        torch.set_num_threads(1)   # one core per Spark task
        models = {}
        for n in names:
            (m, prob), fresh = model_from_bytes(bc.value[n], keys[n])
            if fresh:
                loads.add(1)
            models[n] = (m, prob)
        for b in batches:
            x, t = b["x"].to_numpy(DTYPE), b["t"].to_numpy(DTYPE)
            out = b[["chunk", "idx", "x", "t"]].copy()
            first = True
            for n, (m, prob) in models.items():
                cols = eval_batch(m, prob, x, t, residual=residual, batch=batch)
                if first:
                    out["T_exact"] = cols["T_exact"]
                    first = False
                out[f"T_pred_{n}"] = cols["T_pred"]
                out[f"sq_err_{n}"] = cols["sq_err"]
                if residual:
                    out[f"residual_{n}"] = cols["residual"]
            yield out

    t0 = time.perf_counter()
    df = _read_points(spark, points, partitions, target_partitions)
    n_part = df.rdd.getNumPartitions()
    ev = df.mapInPandas(run, schema)
    if predictions_out:
        ev.write.mode("overwrite").parquet(str(predictions_out))
        ev = spark.read.parquet(str(predictions_out))

    aggs = [F.count(F.lit(1)).alias("count"), F.sum(F.col("T_exact") ** 2).alias("sum_ref2")]
    for n in names:
        sq = F.col(f"sq_err_{n}")
        ok = ~F.isnan(sq) & sq.isNotNull()
        aggs += [F.sum(F.when(ok, sq)).alias(f"{n}__sse"), F.max(F.when(ok, F.sqrt(sq))).alias(f"{n}__max_abs"),
                 F.sum(F.when(~ok, 1).otherwise(0)).alias(f"{n}__n_nonfinite")]
        if residual:
            r = F.col(f"residual_{n}")
            aggs += [F.sum(r * r).alias(f"{n}__sum_res2"), F.count(r).alias(f"{n}__n_res")]
    row = ev.agg(*aggs).collect()[0].asDict()
    metrics = {}
    for n in names:
        s = {"count": row["count"], "sum_ref2": row["sum_ref2"], "sse": row[f"{n}__sse"] or 0.0,
             "max_abs": row[f"{n}__max_abs"] or 0.0, "n_nonfinite": row[f"{n}__n_nonfinite"],
             "sum_res2": row.get(f"{n}__sum_res2") or 0.0, "n_res": row.get(f"{n}__n_res") or 0}
        metrics[n] = finalize(s)

    by_region = by_partition = pd.DataFrame()
    if region_bins:
        # small result tables: these trigger extra passes, so callers timing pure evaluation skip them
        tb = F.least(F.floor(F.col("t") * region_bins), F.lit(region_bins - 1)).cast("int")
        xb = F.least(F.floor(F.col("x") * region_bins), F.lit(region_bins - 1)).cast("int")
        g = [F.count(F.lit(1)).alias("count"), F.sum(F.col("T_exact") ** 2).alias("sum_ref2")]
        for n in names:
            g += [F.avg(f"sq_err_{n}").alias(f"mse_{n}"), F.sum(f"sq_err_{n}").alias(f"sse_{n}")]
            if residual:
                g.append(F.sqrt(F.avg(F.col(f"residual_{n}") ** 2)).alias(f"residual_rms_{n}"))
        by_region = (ev.withColumn("t_bin", tb).withColumn("x_bin", xb).groupBy("t_bin", "x_bin").agg(*g)
                     .orderBy("t_bin", "x_bin").toPandas())
        for n in names:
            by_region[f"rel_l2_{n}"] = np.sqrt(by_region[f"sse_{n}"] / by_region["sum_ref2"])
        pg = [F.count(F.lit(1)).alias("count")] + [F.sum(f"sq_err_{n}").alias(f"sse_{n}") for n in names]
        by_partition = (ev.withColumn("partition", F.spark_partition_id()).groupBy("partition").agg(*pg)
                        .orderBy("partition").toPandas())
    seconds = time.perf_counter() - t0
    bc.unpersist()
    return SparkEvalResult(metrics, by_region, by_partition, n_part, loads.value, seconds)


# --- serial reference ----------------------------------------------------------------

def evaluate_serial(points, checkpoints: dict, residual: bool = False, threads: int | None = None,
                    batch: int = 65536) -> dict:
    """Same metrics in one process: read Parquet with pyarrow, batched torch inference."""
    import pyarrow.parquet as pq
    import torch

    if threads:
        torch.set_num_threads(threads)
    timing = {}
    t0 = time.perf_counter()
    models = {k: model_from_bytes(checkpoint_bytes(p))[0] for k, p in checkpoints.items()}
    timing["model_load"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    tab = pq.read_table(str(points), columns=["x", "t"])
    x, t = tab.column("x").to_numpy(), tab.column("t").to_numpy()
    timing["data_load"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    metrics = {}
    for k, (m, prob) in models.items():
        metrics[k] = finalize(partial_sums(eval_batch(m, prob, x, t, residual=residual, batch=batch)))
    timing["compute"] = time.perf_counter() - t0
    return {"metrics": metrics, "timing": timing, "n": int(len(x)), "threads": torch.get_num_threads()}


def merge_sums(parts: list[dict]) -> dict:
    """Combine partial sums from any partitioning (used to test partition independence)."""
    out = {k: 0 for k in SUMS}
    out["max_abs"] = 0.0
    for p in parts:
        for k in SUMS:
            out[k] = max(out[k], p[k]) if k == "max_abs" else out[k] + p[k]
    return out


def spark_conf_summary(spark) -> dict:
    keys = ("spark.master", "spark.driver.memory", "spark.sql.execution.arrow.maxRecordsPerBatch",
            "spark.python.worker.reuse", "spark.sql.files.maxPartitionBytes", "spark.default.parallelism")
    conf = dict(spark.sparkContext.getConf().getAll())
    out = {k: conf.get(k, spark.conf.get(k, None) if k.startswith("spark.sql") else None) for k in keys}
    out["defaultParallelism"] = spark.sparkContext.defaultParallelism
    out["spark_version"] = spark.version
    out["cpu_count"] = os.cpu_count()
    return out
