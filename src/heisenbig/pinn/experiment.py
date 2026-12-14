"""Baseline (data-only) vs PINN under identical settings, plus metrics and plots.

    docker compose exec dev python -m heisenbig.pinn.experiment \
        --data data/processed/pinn/full --out data/processed/pinn/runs/main --epochs 2000

Both models share the architecture, seed (hence initial weights), optimiser, schedule,
number of steps, and the training split (IC, BC and the same sparse labelled data). The only
difference is lambda_pde: 0 for the baseline. Final metrics use each model's best checkpoint
(selected on ``val``) and the held-out ``eval`` split (201 x 101 grid and random test points).

Outputs in ``--out``: ``baseline/`` and ``pinn/`` run dirs (config, checkpoints, history,
metrics), ``comparison.json``, ``comparison.md`` and ``figures/``.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from heisenbig.pinn import data as pdata  # noqa: E402
from heisenbig.pinn import train as T  # noqa: E402
from heisenbig.pinn.physics import HeatProblem  # noqa: E402

RUNS = {"baseline": "data", "pinn": "pinn"}
METRICS = ("mse", "rel_l2", "max_abs", "residual_rms", "bc_mse", "ic_mse")


def run(cfg_base: T.TrainConfig, data_dir, out_dir, only=None) -> dict:
    out_dir = Path(out_dir)
    results = {}
    for name, mode in RUNS.items():
        if only and name not in only:
            continue
        cfg = T.TrainConfig.from_dict({**cfg_base.to_dict(), "mode": mode, "lambda_pde": cfg_base.lambda_pde})
        summary = T.train(cfg, data_dir, out_dir / name)
        ev = T.evaluate_checkpoint(out_dir / name / "best.pt", data_dir)
        metrics = {"train": summary, "eval_best": ev}
        (out_dir / name / "metrics.json").write_text(json.dumps(metrics, indent=2))
        results[name] = metrics
    if len(results) == len(RUNS):
        write_comparison(results, out_dir)
        plot_all(out_dir, data_dir)
    return results


def write_comparison(results: dict, out_dir: Path) -> dict:
    comp = {}
    for name, m in results.items():
        g, s = m["eval_best"]["grid"], m["eval_best"]["test"]
        comp[name] = {**{f"grid_{k}": g[k] for k in METRICS}, "test_mse": s["mse"], "test_rel_l2": s["rel_l2"],
                      "train_seconds": m["train"]["train_seconds"], "best_epoch": m["eval_best"]["epoch"],
                      "epochs_completed": m["train"]["epochs_completed"],
                      "epochs_planned": m["train"]["epochs_planned"], "stopped_early": m["train"]["stopped_early"]}
    (out_dir / "comparison.json").write_text(json.dumps(comp, indent=2))
    rows = [("Grid MSE", "grid_mse", ".3e"), ("Grid relative L2", "grid_rel_l2", ".3e"),
            ("Grid max abs error", "grid_max_abs", ".3e"), ("Test MSE", "test_mse", ".3e"),
            ("Test relative L2", "test_rel_l2", ".3e"), ("PDE residual RMS (grid interior)", "grid_residual_rms", ".3e"),
            ("BC MSE (x = 0, 1)", "grid_bc_mse", ".3e"), ("IC MSE (t = 0)", "grid_ic_mse", ".3e"),
            ("Training time [s]", "train_seconds", ".1f"), ("Best epoch (val)", "best_epoch", "d"),
            ("Epochs completed / planned", None, None)]
    lines = ["| Metric | Data-only baseline | PINN |", "|---|---|---|"]
    for label, key, fmt in rows:
        if key is None:
            cells = [f"{comp[n]['epochs_completed']} / {comp[n]['epochs_planned']}" for n in RUNS]
        else:
            cells = [format(comp[n][key], fmt) for n in RUNS]
        lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
    (out_dir / "comparison.md").write_text("\n".join(lines) + "\n")
    return comp


# --- plots -----------------------------------------------------------------------

def plot_all(out_dir, data_dir) -> list[Path]:
    out_dir, fig_dir = Path(out_dir), Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    return [plot_losses(out_dir, fig_dir / "loss_curves.png"),
            plot_predictions(out_dir, data_dir, fig_dir / "predictions.png"),
            plot_metric_bars(out_dir, fig_dir / "metrics.png")]


def plot_losses(out_dir: Path, path: Path) -> Path:
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3), constrained_layout=True)
    colors = {"pde": "tab:purple", "ic": "tab:blue", "bc": "tab:red", "data": "tab:orange", "total": "k"}
    for a, name in zip(ax[:2], RUNS):
        h = json.loads((out_dir / name / "history.json").read_text())
        ep = [r["epoch"] for r in h["epochs"]]
        for k, c in colors.items():
            v = [r[k] for r in h["epochs"]]
            if all(x is not None for x in v):
                a.semilogy(ep, v, color=c, lw=1.6 if k == "total" else 1.0, label=f"L_{k}")
        a.set(xlabel="epoch", ylabel="training loss (unweighted terms)", title=f"{name}: loss components")
        a.legend(frameon=False, fontsize=8)
    for name, c in zip(RUNS, ("tab:gray", "tab:green")):
        ev = json.loads((out_dir / name / "history.json").read_text())["evals"]
        ax[2].semilogy([e["epoch"] for e in ev], [e["rel_l2"] for e in ev], color=c, label=f"{name} val rel. L2")
        ax[2].semilogy([e["epoch"] for e in ev], [e["residual_rms"] for e in ev], color=c, ls="--",
                       label=f"{name} val PDE residual RMS")
    ax[2].set(xlabel="epoch", title="Validation metrics")
    ax[2].legend(frameon=False, fontsize=8)
    return _save(fig, path)


def _grid_predictions(out_dir: Path, data_dir) -> tuple:
    grid = pdata.load(data_dir, "grid")
    nx = grid["x"].nunique()
    nt = grid["t"].nunique()
    x, t = grid["x"].to_numpy().reshape(nt, nx), grid["t"].to_numpy().reshape(nt, nx)
    exact = grid["T_exact"].to_numpy().reshape(nt, nx)
    preds, res = {}, {}
    for name in RUNS:
        model, state = T.load_checkpoint(out_dir / name / "best.pt")
        problem = HeatProblem(**state["problem"])
        dt = next(model.parameters()).dtype
        xt = torch.as_tensor(x.reshape(-1, 1), dtype=dt)
        tt = torch.as_tensor(t.reshape(-1, 1), dtype=dt)
        preds[name] = T._predict(model, xt, tt).numpy().reshape(nt, nx)
        res[name] = T._residual(model, problem, xt, tt).numpy().reshape(nt, nx)
    return x, t, exact, preds, res


def plot_predictions(out_dir: Path, data_dir, path: Path) -> Path:
    x, t, exact, preds, res = _grid_predictions(out_dir, data_dir)
    xs, ts = x[0], t[:, 0]
    fig, ax = plt.subplots(2, 4, figsize=(19, 8), constrained_layout=True)
    err_max = max(np.abs(p - exact).max() for p in preds.values())
    res_max = max(np.abs(r).max() for r in res.values())
    for i, name in enumerate(RUNS):
        p = preds[name]
        im = ax[i, 0].pcolormesh(xs, ts, p, shading="auto", cmap="inferno", vmin=0, vmax=1)
        fig.colorbar(im, ax=ax[i, 0])
        ax[i, 0].set(title=f"{name}: predicted T", xlabel="x", ylabel="t")
        im = ax[i, 1].pcolormesh(xs, ts, np.abs(p - exact), shading="auto", cmap="viridis", vmin=0, vmax=err_max)
        fig.colorbar(im, ax=ax[i, 1])
        ax[i, 1].set(title=f"{name}: |T - T*| (max {np.abs(p - exact).max():.2e})", xlabel="x", ylabel="t")
        im = ax[i, 2].pcolormesh(xs, ts, np.abs(res[name]), shading="auto", cmap="magma",
                                 norm=matplotlib.colors.LogNorm(vmin=max(res_max * 1e-4, 1e-8), vmax=res_max))
        fig.colorbar(im, ax=ax[i, 2])
        ax[i, 2].set(title=f"{name}: |PDE residual|", xlabel="x", ylabel="t")
        for j, tv in enumerate((0.0, 0.5, 1.0)):
            k = int(np.argmin(np.abs(ts - tv)))
            c = f"C{j}"
            ax[i, 3].plot(xs, exact[k], color=c, lw=2.5, alpha=0.35, label=f"T* t={ts[k]:.2f}")
            ax[i, 3].plot(xs, p[k], color=c, ls="--", lw=1.2, label=f"{name} t={ts[k]:.2f}")
        ax[i, 3].set(title=f"{name}: profiles (thick = exact)", xlabel="x", ylabel="T")
        ax[i, 3].legend(frameon=False, fontsize=7)
    return _save(fig, path)


def plot_metric_bars(out_dir: Path, path: Path) -> Path:
    comp = json.loads((out_dir / "comparison.json").read_text())
    keys = [("grid_mse", "MSE"), ("grid_rel_l2", "rel. L2"), ("grid_residual_rms", "PDE residual RMS"),
            ("grid_bc_mse", "BC MSE"), ("grid_ic_mse", "IC MSE")]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4), constrained_layout=True, gridspec_kw={"width_ratios": [4, 1]})
    w = 0.38
    pos = np.arange(len(keys))
    for i, (name, c) in enumerate(zip(RUNS, ("tab:gray", "tab:green"))):
        vals = [comp[name][k] for k, _ in keys]
        ax[0].bar(pos + (i - 0.5) * w, vals, w, color=c, label=name)
        ax[1].bar(i, comp[name]["train_seconds"], color=c)
    ax[0].set_yscale("log")
    ax[0].set_xticks(pos, [l for _, l in keys])
    ax[0].set(title="Held-out evaluation grid (lower is better)")
    ax[0].legend(frameon=False)
    ax[1].set_xticks([0, 1], list(RUNS))
    ax[1].set(title="Training time [s]")
    return _save(fig, path)


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/processed/pinn/full"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*", choices=list(RUNS), help="train only these runs")
    ap.add_argument("--plots-only", action="store_true", help="redraw figures/comparison from saved runs")
    T.add_config_args(ap)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.plots_only:
        results = {n: json.loads((a.out / n / "metrics.json").read_text()) for n in RUNS}
        write_comparison(results, a.out)
        plot_all(a.out, a.data)
    else:
        results = run(T.config_from_args(a, "pinn"), a.data, a.out, only=a.only)
    if (a.out / "comparison.md").exists():
        print((a.out / "comparison.md").read_text())
    return results


if __name__ == "__main__":
    main()
