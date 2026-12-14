"""Tests for the fusion heat-transport PINN foundation (physics, sampling, datasets).

    docker compose exec dev pytest -q tests/test_pinn_physics.py
"""
import json

import numpy as np
import pandas as pd
import pytest

from heisenbig.pinn import data
from heisenbig.pinn.physics import DTYPE, HeatProblem
from heisenbig.pinn.sampling import KINDS, SPLIT, PointConfig, chunk_specs, generate_numpy

GRID = np.meshgrid(np.linspace(0, 1, 41), np.linspace(0, 1, 21))


# --- physics -----------------------------------------------------------------

@pytest.mark.parametrize("chi", [0.01, 0.1, 1.0, 1 / np.pi ** 2])
def test_exact_solution_satisfies_pde_analytically(chi):
    p = HeatProblem(chi=chi)
    r = p.exact_residual(*GRID)
    assert r.dtype == DTYPE
    assert np.max(np.abs(r)) < 1e-14


@pytest.mark.parametrize("chi", [0.01, 0.1, 1.0])
def test_exact_solution_satisfies_pde_finite_differences(chi):
    """Independent of the hand-written derivatives: central differences of T* only."""
    p = HeatProblem(chi=chi)
    x, t = np.meshgrid(np.linspace(0.05, 0.95, 19), np.linspace(0.05, 0.95, 19))
    r = p.fd_residual(x, t)
    scale = np.max(np.abs(p.source(x, t))) + np.pi ** 2 * chi
    assert np.max(np.abs(r)) / scale < 1e-5


def test_wrong_source_is_detected():
    """The residual test must fail for a source derived with the wrong chi."""
    p, q = HeatProblem(chi=0.1), HeatProblem(chi=0.2)
    r = p.residual(p.exact_t(*GRID), p.exact_xx(*GRID), *GRID) + p.source(*GRID) - q.source(*GRID)
    assert np.max(np.abs(r)) > 0.5


def test_source_closed_form():
    p = HeatProblem(chi=0.1)
    x, t = GRID
    np.testing.assert_allclose(p.source(x, t), (0.1 * np.pi ** 2 - 1) * np.exp(-t) * np.sin(np.pi * x), rtol=0, atol=1e-15)


def test_derivatives_match_finite_differences():
    p = HeatProblem()
    x, t = np.meshgrid(np.linspace(0.1, 0.9, 9), np.linspace(0.1, 0.9, 9))
    h = 1e-6
    np.testing.assert_allclose(p.exact_x(x, t), (p.exact(x + h, t) - p.exact(x - h, t)) / (2 * h), atol=1e-8)
    np.testing.assert_allclose(p.exact_t(x, t), (p.exact(x, t + h) - p.exact(x, t - h)) / (2 * h), atol=1e-8)


def test_initial_and_boundary_conditions_are_compatible():
    p = HeatProblem()
    x = np.linspace(0, 1, 101)
    t = np.linspace(0, 1, 101)
    np.testing.assert_allclose(p.initial_condition(x), p.exact(x, 0.0), atol=1e-15)
    for xb in (0.0, 1.0):
        np.testing.assert_allclose(p.boundary_condition(xb, t), p.exact(xb, t), atol=1e-15)
    # corner compatibility: IC at x = 0, 1 equals the boundary value at t = 0
    assert abs(p.initial_condition(0.0)) < 1e-15 and abs(p.initial_condition(1.0)) < 1e-15


def test_problem_validation():
    with pytest.raises(ValueError):
        HeatProblem(chi=0.0)
    with pytest.raises(ValueError):
        HeatProblem(t_min=1.0, t_max=0.5)
    with pytest.raises(ValueError):
        HeatProblem(x_max=2.0)


def test_torch_autograd_residual_of_exact_solution():
    torch = pytest.importorskip("torch")
    p = HeatProblem(chi=0.1)
    x = torch.rand(256, 1, dtype=torch.float64)
    t = torch.rand(256, 1, dtype=torch.float64)
    r = p.torch_residual(lambda x, t: torch.exp(-t) * torch.sin(torch.pi * x), x, t)
    assert r.dtype == torch.float64
    assert r.abs().max().item() < 1e-12


# --- sampling ------------------------------------------------------------------

@pytest.mark.parametrize("method", ["uniform", "lhs"])
def test_points_are_reproducible_and_in_domain(method):
    p = HeatProblem()
    cfg = PointConfig.quick(method=method, chunk_size=300)
    a, b = generate_numpy(cfg, p), generate_numpy(cfg, p)
    for kind in KINDS:
        pd.testing.assert_frame_equal(a[kind], b[kind])
        assert len(a[kind]) == cfg.n_points(kind)
        assert (a[kind]["split"] == SPLIT[kind]).all()
        assert a[kind]["x"].dtype == DTYPE and a[kind]["t"].dtype == DTYPE
    col = a["collocation"]
    assert ((col.x > 0) & (col.x < 1) & (col.t > 0) & (col.t <= 1)).all()
    assert (a["ic"].t == 0).all()
    assert set(a["bc"].x) == {0.0, 1.0}
    assert abs((a["bc"].x == 0).mean() - 0.5) < 0.01


def test_different_seed_gives_different_points():
    p = HeatProblem()
    a = generate_numpy(PointConfig.quick(seed=0), p)["collocation"]
    b = generate_numpy(PointConfig.quick(seed=1), p)["collocation"]
    assert not np.allclose(a.x, b.x)


def test_train_and_eval_are_separated():
    p = HeatProblem()
    f = generate_numpy(PointConfig.quick(), p)
    # training collocation carries no exact label; evaluation sets do
    assert "T_exact" not in f["collocation"] and "T_target" not in f["collocation"]
    assert "T_exact" in f["test"] and "T_exact" in f["grid"]
    train = set()
    for k in ("collocation", "data"):
        train |= set(zip(f[k].x, f[k].t))
    assert not train & set(zip(f["test"].x, f["test"].t))
    assert not train & set(zip(f["val"].x, f["val"].t))
    assert not set(zip(f["val"].x, f["val"].t)) & set(zip(f["test"].x, f["test"].t))


def test_data_observations_noise_and_time_window():
    p = HeatProblem()
    clean = generate_numpy(PointConfig.quick(), p)["data"]
    np.testing.assert_allclose(clean.T_target, p.exact(clean.x, clean.t), atol=1e-15)
    early = generate_numpy(PointConfig.quick(data_t_max=0.5), p)["data"]
    assert early.t.max() <= 0.5 and early.t.min() > 0
    noisy = generate_numpy(PointConfig.quick(data_noise=0.01), p)["data"]
    resid = noisy.T_target - p.exact(noisy.x, noisy.t)
    assert 0.005 < resid.std() < 0.02


def test_chunking_does_not_change_first_chunk():
    p = HeatProblem()
    small = generate_numpy(PointConfig.quick(chunk_size=500), p)["collocation"]
    big = generate_numpy(PointConfig.quick(chunk_size=500, n_collocation=5000), p)["collocation"]
    pd.testing.assert_frame_equal(small.iloc[:500], big.iloc[:500])
    assert len(chunk_specs(PointConfig.quick(chunk_size=500), ("collocation",))) == 4


def test_lhs_stratifies_each_dimension():
    p = HeatProblem()
    cfg = PointConfig.quick(method="lhs", n_collocation=100, chunk_size=100)
    x = generate_numpy(cfg, p)["collocation"].x.to_numpy()
    counts = np.bincount(np.minimum((x * 100).astype(int), 99), minlength=100)
    assert (counts == 1).all()


# --- datasets on disk ---------------------------------------------------------

def test_numpy_dataset_round_trip(tmp_path):
    p = HeatProblem()
    cfg = PointConfig.quick(chunk_size=700)
    meta = data.generate(cfg, p, tmp_path, engine="numpy")
    saved = json.loads((tmp_path / "metadata.json").read_text())
    assert saved["engine"] == "numpy" and saved["counts"] == meta["counts"]
    assert saved["checks"]["grid"]["max_abs_residual_exact"] < 1e-14
    assert all(c["in_domain"] for c in saved["checks"].values())
    ref = generate_numpy(cfg, p)
    for kind in KINDS:
        got = data.load(tmp_path, kind)
        pd.testing.assert_frame_equal(got, ref[kind], check_dtype=False)
    assert set(data.load_split(tmp_path, "train")) == {"collocation", "ic", "bc", "data"}
    assert set(data.load_split(tmp_path, "val")) == {"val"}
    assert set(data.load_split(tmp_path, "eval")) == {"grid", "test"}


def test_auto_engine_falls_back_without_spark(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "spark_available", lambda: (False, "test: no java"))
    meta = data.generate(PointConfig.quick(), HeatProblem(), tmp_path, engine="auto")
    assert meta["engine"] == "numpy" and "no java" in meta["engine_note"]
    with pytest.raises(RuntimeError):
        data.generate(PointConfig.quick(), HeatProblem(), tmp_path, engine="spark")


@pytest.mark.skipif(not data.spark_available()[0], reason="Spark/Java not available")
def test_spark_matches_numpy(tmp_path):
    p = HeatProblem(chi=0.05)
    cfg = PointConfig.quick(chunk_size=400, method="lhs")
    meta = data.generate(cfg, p, tmp_path, engine="spark")
    assert meta["engine"] == "spark"
    ref = generate_numpy(cfg, p)
    for kind in KINDS:
        got = data.load(tmp_path, kind)
        pd.testing.assert_frame_equal(got, ref[kind], check_dtype=False)
