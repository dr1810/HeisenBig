"""Tests for Spark distributed evaluation of PINN checkpoints.

    docker compose exec dev pytest -q tests/test_pinn_distributed.py
"""
import json
import math

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from heisenbig.pinn import data, distributed as D  # noqa: E402
from heisenbig.pinn import train as T  # noqa: E402
from heisenbig.pinn.physics import HeatProblem  # noqa: E402
from heisenbig.pinn.sampling import PointConfig  # noqa: E402

needs_spark = pytest.mark.skipif(not data.spark_available()[0], reason="Spark/Java not available")


@pytest.fixture(scope="module")
def ckpts(tmp_path_factory):
    """Two small trained checkpoints (pinn and data-only) on a tiny dataset."""
    root = tmp_path_factory.mktemp("dist")
    d = root / "data"
    data.generate(PointConfig.quick(n_collocation=256, n_ic=32, n_bc=32, n_data=32, n_val=64, n_test=64,
                                    grid_nx=11, grid_nt=6), HeatProblem(chi=0.1), d, engine="numpy")
    out = {}
    for mode in ("pinn", "data"):
        T.train(T.TrainConfig(mode=mode, hidden=16, layers=2, epochs=3, batch_size=128, eval_every=3, threads=1),
                d, root / mode)
        out[mode] = root / mode / "best.pt"
    return out


@pytest.fixture(scope="module")
def spark():
    if not data.spark_available()[0]:
        pytest.skip("Spark/Java not available")
    from heisenbig.spark import get_spark

    s = get_spark("test-pinn-dist", **{"spark.sql.shuffle.partitions": "4"})
    yield s


@pytest.fixture(scope="module")
def points(spark, tmp_path_factory):
    p = tmp_path_factory.mktemp("pts") / "n5000"
    D.generate_points(spark, 5000, p, n_files=7)
    return p


# --- pure functions ------------------------------------------------------------------

def test_chunk_points_deterministic_and_interior():
    p = HeatProblem()
    a, b = D.chunk_points(3, 2, 1000, p), D.chunk_points(3, 2, 1000, p)
    pd.testing.assert_frame_equal(a, b)
    assert ((a.x > 0) & (a.x < 1) & (a.t > 0) & (a.t <= 1)).all()
    assert not np.allclose(a.x, D.chunk_points(3, 3, 1000, p).x)


def test_partial_sums_merge_independent_of_partitioning(ckpts):
    """Metrics from merged per-partition sums equal the one-shot metrics for any split."""
    (m, prob), _ = D.model_from_bytes(D.checkpoint_bytes(ckpts["pinn"]))
    rng = np.random.default_rng(0)
    x, t = rng.random(3001), rng.random(3001)
    whole = D.finalize(D.partial_sums(D.eval_batch(m, prob, x, t, residual=True)))
    for n_parts in (1, 2, 7, 64):
        cuts = np.sort(rng.choice(np.arange(1, 3001), n_parts - 1, replace=False))
        parts = [D.partial_sums(D.eval_batch(m, prob, xs, ts, residual=True))
                 for xs, ts in zip(np.split(x, cuts), np.split(t, cuts))]
        merged = D.finalize(D.merge_sums(parts))
        assert merged["count"] == whole["count"]
        for k in ("mse", "rel_l2", "max_abs", "residual_rms"):
            assert merged[k] == pytest.approx(whole[k], rel=1e-9), (n_parts, k)


def test_eval_batch_matches_training_evaluate(ckpts):
    model, state = T.load_checkpoint(ckpts["pinn"])
    prob = HeatProblem(**state["problem"])
    rng = np.random.default_rng(1)
    x, t = rng.random(500), rng.random(500)
    cols = D.eval_batch(model, prob, x, t, residual=True, batch=128)
    pts = {k: torch.as_tensor(v, dtype=torch.float32).reshape(-1, 1) for k, v in (("x", x), ("t", t))}
    pts["y"] = torch.as_tensor(prob.exact(x, t), dtype=torch.float32).reshape(-1, 1)
    ref = T.evaluate(model, prob, pts)
    got = D.finalize(D.partial_sums(cols))
    assert got["mse"] == pytest.approx(ref["mse"], rel=1e-4)
    assert got["residual_rms"] == pytest.approx(ref["residual_rms"], rel=1e-4)


def test_model_cache_loads_once(ckpts):
    blob = D.checkpoint_bytes(ckpts["data"])
    D._MODEL_CACHE.clear()
    (m1, _), fresh1 = D.model_from_bytes(blob)
    (m2, _), fresh2 = D.model_from_bytes(blob)
    assert fresh1 and not fresh2 and m1 is m2
    assert not any(p.requires_grad for p in m1.parameters())
    D._MODEL_CACHE.clear()


def test_missing_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        D.checkpoint_bytes(tmp_path / "nope.pt")


# --- Spark ---------------------------------------------------------------------------

@needs_spark
def test_generated_points_match_driver_side_generation(spark, points):
    df = spark.read.parquet(str(points)).toPandas().sort_values(["chunk", "idx"]).reset_index(drop=True)
    meta = json.loads((points / "_points.json").read_text())
    assert len(df) == 5000 == meta["n"]
    size = math.ceil(5000 / 7)
    ref = pd.concat([D.chunk_points(meta["seed"], c, min(size, 5000 - c * size), HeatProblem()) for c in range(7)],
                    ignore_index=True)
    np.testing.assert_array_equal(df.x.to_numpy(), ref.x.to_numpy())
    np.testing.assert_array_equal(df.t.to_numpy(), ref.t.to_numpy())


@needs_spark
def test_spark_matches_serial_and_is_partition_independent(spark, points, ckpts):
    serial = D.evaluate_serial(points, {"pinn": ckpts["pinn"], "data": ckpts["data"]}, residual=True)["metrics"]
    seen = {}
    for parts in (1, 3, 8):
        r = D.evaluate_spark(spark, points, {"pinn": ckpts["pinn"], "data": ckpts["data"]}, residual=True,
                             partitions=parts, region_bins=4)
        assert r.n_partitions == parts
        assert int(r.by_partition["count"].sum()) == 5000
        for name in ("pinn", "data"):
            m, s = r.metrics[name], serial[name]
            assert m["count"] == 5000 and m["n_nonfinite"] == 0
            for k in ("mse", "rel_l2", "max_abs", "residual_rms"):
                assert m[k] == pytest.approx(s[k], rel=1e-6), (parts, name, k)
            seen.setdefault(name, []).append(m["rel_l2"])
        # binned table re-aggregates to the global metrics
        sse = r.by_region["sse_pinn"].sum()
        assert math.sqrt(sse / r.by_region["sum_ref2"].sum()) == pytest.approx(r.metrics["pinn"]["rel_l2"], rel=1e-9)
        assert int(r.by_region["count"].sum()) == 5000 and len(r.by_region) == 16
    for v in seen.values():
        assert max(v) - min(v) <= 1e-9 * max(v)


@needs_spark
def test_spark_models_loaded_once_per_worker(spark, points, ckpts, tmp_path):
    # a checkpoint with new bytes (new cache key) that no worker has seen yet
    state = torch.load(ckpts["pinn"], weights_only=False)
    state["note"] = "fresh copy"
    fresh = tmp_path / "fresh.pt"
    torch.save(state, fresh)
    r = D.evaluate_spark(spark, points, {"pinn": fresh}, partitions=8, region_bins=0)
    workers = spark.sparkContext.defaultParallelism
    assert 1 <= r.model_loads <= workers          # never once per batch or per row
    again = D.evaluate_spark(spark, points, {"pinn": fresh}, partitions=8, region_bins=0)
    assert again.model_loads <= r.model_loads      # reused Python workers keep the cache


@needs_spark
def test_spark_predictions_table(spark, points, ckpts, tmp_path):
    out = tmp_path / "pred"
    r = D.evaluate_spark(spark, points, {"pinn": ckpts["pinn"]}, residual=False, partitions=2, region_bins=0,
                         predictions_out=out)
    df = pd.read_parquet(out)
    assert len(df) == 5000 and {"T_exact", "T_pred_pinn", "sq_err_pinn"} <= set(df.columns)
    np.testing.assert_allclose(df.T_exact, HeatProblem().exact(df.x, df.t), atol=0)
    assert df.sq_err_pinn.mean() == pytest.approx(r.metrics["pinn"]["mse"], rel=1e-9)


@needs_spark
def test_spark_rejects_bad_input(spark, points, ckpts, tmp_path):
    with pytest.raises(ValueError):
        D.evaluate_spark(spark, points, {})
    with pytest.raises(ValueError):
        D.evaluate_spark(spark, points, {"bad-name": ckpts["pinn"]})
    with pytest.raises(FileNotFoundError):
        D.evaluate_spark(spark, tmp_path / "missing", {"pinn": ckpts["pinn"]})
    with pytest.raises(FileNotFoundError):
        D.evaluate_spark(spark, points, {"pinn": tmp_path / "missing.pt"})


def test_tree_rss_sampler_reports_memory():
    from heisenbig.pinn.bench import TreeRSS

    with TreeRSS(interval=0.01) as m:
        _ = np.ones(5_000_000)
        import time
        time.sleep(0.05)
    if m.ok:
        assert m.peak_mb > 30
    else:
        assert m.peak_mb is None


# --- ablation + report (tiny end-to-end) ------------------------------------------------

@needs_spark
def test_ablation_spark_eval_and_figures(tmp_path, points):
    from heisenbig.pinn import ablation, report

    d = tmp_path / "data"
    data.generate(PointConfig.quick(n_collocation=256, n_ic=32, n_bc=32, n_data=32, n_val=64, n_test=64,
                                    grid_nx=11, grid_nt=6), HeatProblem(chi=0.1), d, engine="numpy")
    ab = tmp_path / "abl"
    st = ablation.train_all(d, ab, {"data": 0.0, "pinn_low": 0.1, "pinn": 1.0}, [0, 1], epochs=2, jobs=3, threads=1,
                            extra=["--hidden", "8", "--layers", "2", "--batch-size", "128", "--eval-every", "1"])
    assert all(s["returncode"] == 0 for s in st)
    flat = ablation.summarize(ab)
    assert list(flat.variant) == ["data", "pinn_low", "pinn"] and (flat.n_seeds == 2).all()
    assert "| pinn_low | 0.1 | 2 |" in ablation.fmt_table(ab)
    # rerun skips finished runs
    assert ablation.train_all(d, ab, {"data": 0.0}, [0], epochs=2, jobs=1, threads=1, extra=[]) == []

    res = report.spark_eval(ab, d, points, points)
    assert len(res["checkpoints"]) == 6
    for k in res["checkpoints"]:
        assert res["points"]["metrics"][k]["count"] == 5000
        assert res["bc"]["metrics"][k]["count"] == 2 * 2001
    tab = pd.read_csv(ab / "spark_eval" / "spark_metrics.csv")
    assert len(tab) == 6 and tab.pts_residual_rms.notna().all()
    # Spark grid metrics agree with each run's own (serial) evaluation on the same grid
    for k, m in res["grid"]["metrics"].items():
        v, s = k.rsplit("_s", 1)
        ser = json.loads((ab / v / f"seed{s}" / "metrics.json").read_text())["eval_best"]["grid"]
        assert m["mse"] == pytest.approx(ser["mse"], rel=1e-4)
    fin = ablation.finalize(ab, d)
    runs = pd.read_csv(ab / "final_runs.csv")
    assert len(runs) == 6 and set(runs.status) == {"complete"} and (runs.epochs_completed == 2).all()
    assert fin["matched"]["all_runs"]["epoch"] == 2
    assert "Matched budget" in ablation.fmt_final(ab)
    figs = report.figures({"tiny": ab}, None, tmp_path / "figs")
    assert len(figs) == 4 and all(p.stat().st_size > 10_000 for p in figs)


def test_ablation_resumes_budget_stopped_runs(tmp_path):
    from heisenbig.pinn import ablation

    d = tmp_path / "data"
    data.generate(PointConfig.quick(n_collocation=256, n_ic=32, n_bc=32, n_data=32, n_val=64, n_test=64,
                                    grid_nx=11, grid_nt=6), HeatProblem(chi=0.1), d, engine="numpy")
    ab = tmp_path / "abl"
    extra = ["--hidden", "8", "--layers", "2", "--batch-size", "128", "--eval-every", "1", "--max-minutes", "1e-9"]
    ablation.train_all(d, ab, {"pinn": 1.0}, [0], epochs=4, jobs=1, threads=1, extra=extra)
    run = ab / "pinn" / "seed0"
    assert json.loads((run / "train_summary.json").read_text())["stopped_early"]
    st = ablation.train_all(d, ab, {"pinn": 1.0}, [0], epochs=4, jobs=1, threads=1, extra=extra, resume_stopped=True)
    assert [s["returncode"] for s in st] == [0]
    summ = json.loads((run / "train_summary.json").read_text())
    assert summ["epochs_completed"] == 4 and not summ["stopped_early"]
    h = json.loads((run / "history.json").read_text())
    assert [r["epoch"] for r in h["epochs"]] == [1, 2, 3, 4]
