"""Tests for the PINN model, autograd physics, training loop and checkpoints.

    docker compose exec dev pytest -q tests/test_pinn_training.py
"""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from heisenbig.pinn import data, experiment  # noqa: E402
from heisenbig.pinn import train as T  # noqa: E402
from heisenbig.pinn.model import MLP  # noqa: E402
from heisenbig.pinn.physics import HeatProblem, torch_derivatives  # noqa: E402
from heisenbig.pinn.sampling import PointConfig  # noqa: E402

F64 = torch.float64


@pytest.fixture(scope="module")
def tiny_data(tmp_path_factory):
    d = tmp_path_factory.mktemp("pinn_data")
    cfg = PointConfig.quick(n_collocation=256, n_ic=32, n_bc=32, n_data=32, n_val=128, n_test=128,
                            grid_nx=11, grid_nt=6)
    data.generate(cfg, HeatProblem(chi=0.1), d, engine="numpy")
    return d


def _smoke_cfg(**kw):
    base = dict(hidden=16, layers=2, epochs=6, batch_size=128, eval_every=2, lr=3e-3, threads=1)
    return T.TrainConfig(**{**base, **kw})


# --- autograd derivatives --------------------------------------------------------

def _xt(n=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, 1, generator=g, dtype=F64), torch.rand(n, 1, generator=g, dtype=F64)


def test_autograd_derivatives_of_known_function():
    x, t = _xt()
    f = lambda x, t: torch.exp(-t) * torch.sin(torch.pi * x) + x ** 3 * t ** 2  # noqa: E731
    d = torch_derivatives(f, x, t, create_graph=False)
    e = torch.exp(-t)
    s, c = torch.sin(torch.pi * x), torch.cos(torch.pi * x)
    torch.testing.assert_close(d["T_t"], -e * s + 2 * x ** 3 * t)
    torch.testing.assert_close(d["T_x"], torch.pi * e * c + 3 * x ** 2 * t ** 2)
    torch.testing.assert_close(d["T_xx"], -torch.pi ** 2 * e * s + 6 * x * t ** 2)


def test_autograd_derivatives_of_network_match_finite_differences():
    torch.manual_seed(0)
    m = MLP(hidden=16, layers=3).to(F64)
    x, t = _xt(32)
    d = torch_derivatives(m, x, t, create_graph=False)
    h = 1e-4
    with torch.no_grad():
        fd_t = (m(x, t + h) - m(x, t - h)) / (2 * h)
        fd_x = (m(x + h, t) - m(x - h, t)) / (2 * h)
        fd_xx = (m(x + h, t) - 2 * m(x, t) + m(x - h, t)) / h ** 2
    torch.testing.assert_close(d["T_t"], fd_t, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(d["T_x"], fd_x, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(d["T_xx"], fd_xx, atol=1e-5, rtol=1e-4)


def test_create_graph_allows_backprop_through_residual():
    m = MLP(hidden=8, layers=2).to(F64)
    x, t = _xt(16)
    r = HeatProblem().torch_residual(m, x, t, create_graph=True)
    (r ** 2).mean().backward()
    # The residual only involves derivatives of T, so the output bias gets no gradient.
    grads = [p.grad for n, p in m.named_parameters() if n != "net.4.bias"]
    assert m.net[4].bias.grad is None
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


# --- PDE residual ----------------------------------------------------------------

@pytest.mark.parametrize("chi", [0.01, 0.1, 1.0])
def test_torch_residual_zero_for_exact_and_nonzero_otherwise(chi):
    p = HeatProblem(chi=chi)
    x, t = _xt(128)
    exact = lambda x, t: torch.exp(-t) * torch.sin(torch.pi * x)  # noqa: E731
    assert p.torch_residual(exact, x, t).abs().max() < 1e-12
    wrong = lambda x, t: torch.exp(-2 * t) * torch.sin(torch.pi * x)  # noqa: E731
    assert p.torch_residual(wrong, x, t).abs().max() > 0.1


def test_torch_residual_matches_numpy_residual():
    p = HeatProblem(chi=0.3)
    x, t = _xt(50)
    f = lambda x, t: torch.sin(2 * x) * torch.cos(t)  # noqa: E731
    r = p.torch_residual(f, x, t, create_graph=False).numpy().ravel()
    xn, tn = x.numpy().ravel(), t.numpy().ravel()
    ref = p.residual(-np.sin(2 * xn) * np.sin(tn), -4 * np.sin(2 * xn) * np.cos(tn), xn, tn)
    np.testing.assert_allclose(r, ref, atol=1e-12)


# --- model -------------------------------------------------------------------------

@pytest.mark.parametrize("shape", [(10, 1), (10,)])
@pytest.mark.parametrize("act", ["tanh", "sin", "silu"])
def test_model_forward_shape(shape, act):
    m = MLP(hidden=64, layers=4, activation=act)
    out = m(torch.rand(*shape), torch.rand(*shape))
    assert out.shape == (10, 1) and torch.isfinite(out).all()


def test_model_architecture_and_init():
    torch.manual_seed(0)
    m = MLP()   # defaults: 4 hidden layers x 64, tanh
    linears = [l for l in m.net if isinstance(l, torch.nn.Linear)]
    assert [(l.in_features, l.out_features) for l in linears] == [(2, 64), (64, 64), (64, 64), (64, 64), (64, 1)]
    assert sum(isinstance(l, torch.nn.Tanh) for l in m.net) == 4
    assert m.n_parameters() == 2 * 64 + 64 + 3 * (64 * 64 + 64) + 64 + 1
    assert all(torch.all(l.bias == 0) for l in linears)
    w = linears[1].weight
    expected = torch.nn.init.calculate_gain("tanh") * (2 / (64 + 64)) ** 0.5   # Xavier normal std
    assert abs(w.std().item() - expected) / expected < 0.1


def test_model_rejects_bad_config():
    with pytest.raises(ValueError):
        MLP(activation="relu")
    with pytest.raises(ValueError):
        T.TrainConfig(scheduler="adamw")


# --- checkpoints -----------------------------------------------------------------

def test_checkpoint_save_load_round_trip(tmp_path):
    torch.manual_seed(1)
    cfg = _smoke_cfg(dtype="float64")
    p = HeatProblem(chi=0.2)
    m = T.build_model(cfg, p).to(F64)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    m(torch.rand(4, 1, dtype=F64), torch.rand(4, 1, dtype=F64)).sum().backward()
    opt.step()
    path = T.save_checkpoint(tmp_path / "c.pt", m, opt, None, cfg, p, 7, {"epochs": [], "evals": []}, None)
    m2, state = T.load_checkpoint(path)
    x, t = _xt(20)
    torch.testing.assert_close(m(x, t), m2(x, t), rtol=0, atol=0)
    assert state["epoch"] == 7 and state["problem"]["chi"] == 0.2 and state["config"]["dtype"] == "float64"
    assert next(m2.parameters()).dtype == F64
    opt2 = torch.optim.Adam(m2.parameters())
    opt2.load_state_dict(state["optimizer"])


# --- training -----------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["pinn", "data"])
def test_smoke_training_end_to_end(tiny_data, tmp_path, mode):
    cfg = _smoke_cfg(mode=mode)
    s = T.train(cfg, tiny_data, tmp_path)
    for f in ("best.pt", "last.pt", "history.json", "history_epochs.csv", "config.json", "train_summary.json"):
        assert (tmp_path / f).exists(), f
    h = json.loads((tmp_path / "history.json").read_text())
    assert len(h["epochs"]) == 6 and len(h["evals"]) == 3
    for rec in h["epochs"]:
        assert np.isfinite(rec["total"]) and np.isfinite(rec["grad_norm"])
        assert (rec["pde"] is None) == (mode == "data")
    first, last = h["epochs"][0]["total"], h["epochs"][-1]["total"]
    assert last < first
    assert s["epochs_completed"] == 6 and not s["stopped_early"]
    ev = T.evaluate_checkpoint(tmp_path / "best.pt", tiny_data)
    for split in ("grid", "test"):
        assert all(np.isfinite(v) for v in ev[split].values())
    m, _ = T.load_checkpoint(tmp_path / "last.pt")
    assert all(torch.isfinite(p).all() for p in m.parameters())


def test_training_is_reproducible(tiny_data, tmp_path):
    a = T.train(_smoke_cfg(epochs=3, eval_every=3), tiny_data, tmp_path / "a")
    b = T.train(_smoke_cfg(epochs=3, eval_every=3), tiny_data, tmp_path / "b")
    assert a["best_val"]["rel_l2"] == b["best_val"]["rel_l2"]
    ha = json.loads((tmp_path / "a/history.json").read_text())["epochs"]
    hb = json.loads((tmp_path / "b/history.json").read_text())["epochs"]
    assert [r["total"] for r in ha] == [r["total"] for r in hb]


def test_resume_continues_training(tiny_data, tmp_path):
    T.train(_smoke_cfg(epochs=4, eval_every=2), tiny_data, tmp_path / "r")
    s = T.train(_smoke_cfg(epochs=6, eval_every=2), tiny_data, tmp_path / "r2", resume=tmp_path / "r/last.pt")
    h = json.loads((tmp_path / "r2/history.json").read_text())
    assert s["epochs_completed"] == 6 and [r["epoch"] for r in h["epochs"]] == list(range(1, 7))


@pytest.mark.parametrize("sched", ["none", "step", "plateau"])
def test_schedulers_and_resampling_run(tiny_data, tmp_path, sched):
    s = T.train(_smoke_cfg(epochs=2, scheduler=sched, step_size=1, resample=True, grad_clip=None),
                tiny_data, tmp_path)
    assert np.isfinite(s["best_val"]["rel_l2"])


def test_nonfinite_loss_is_detected(tiny_data, tmp_path, monkeypatch):
    real = T.loss_terms

    def poisoned(*a, **k):
        out = real(*a, **k)
        out["total"] = out["total"] * float("nan")
        return out

    monkeypatch.setattr(T, "loss_terms", poisoned)
    with pytest.raises(T.NonFiniteError):
        T.train(_smoke_cfg(epochs=1), tiny_data, tmp_path)


def test_time_budget_marks_run_as_stopped_early(tiny_data, tmp_path):
    s = T.train(_smoke_cfg(epochs=50, max_minutes=1e-9), tiny_data, tmp_path)
    assert s["stopped_early"] and s["epochs_completed"] == 1


def test_baseline_and_pinn_share_initial_weights(tiny_data):
    p = HeatProblem()
    T.seed_everything(0)
    a = T.build_model(_smoke_cfg(mode="data"), p)
    T.seed_everything(0)
    b = T.build_model(_smoke_cfg(mode="pinn"), p)
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)


def test_experiment_end_to_end(tiny_data, tmp_path):
    res = experiment.run(_smoke_cfg(epochs=4), tiny_data, tmp_path)
    assert set(res) == {"baseline", "pinn"}
    comp = json.loads((tmp_path / "comparison.json").read_text())
    for name in ("baseline", "pinn"):
        assert {"grid_mse", "grid_rel_l2", "grid_residual_rms", "grid_bc_mse", "train_seconds"} <= set(comp[name])
    assert json.loads((tmp_path / "baseline/config.json").read_text())["train"]["lambda_pde"] == 0
    for f in ("loss_curves.png", "predictions.png", "metrics.png"):
        assert (tmp_path / "figures" / f).stat().st_size > 10_000
    assert "| Grid MSE |" in (tmp_path / "comparison.md").read_text()
