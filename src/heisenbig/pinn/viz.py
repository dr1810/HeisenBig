"""Plots of the analytical temperature field and the generated point sets."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from heisenbig.pinn.physics import DTYPE, HeatProblem  # noqa: E402


def plot_exact_field(problem: HeatProblem, path: str | Path, nx: int = 201, nt: int = 101) -> Path:
    """Heat map of T*(x, t), profiles at several times, and the source S(x, t)."""
    x = np.linspace(problem.x_min, problem.x_max, nx, dtype=DTYPE)
    t = np.linspace(problem.t_min, problem.t_max, nt, dtype=DTYPE)
    X, Tm = np.meshgrid(x, t)
    T = problem.exact(X, Tm)
    S = problem.source(X, Tm)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    im = ax[0].pcolormesh(x, t, T, shading="auto", cmap="inferno")
    fig.colorbar(im, ax=ax[0], label="T*(x, t)")
    ax[0].set(xlabel="x (normalised radius)", ylabel="t (normalised time)", title="Exact temperature T*")

    for tv in (0.0, 0.25, 0.5, 0.75, 1.0):
        ax[1].plot(x, problem.exact(x, np.full_like(x, tv)), label=f"t = {tv:g}")
    ax[1].set(xlabel="x", ylabel="T*", title="Profiles T*(x, t)")
    ax[1].legend(frameon=False)

    lim = np.abs(S).max() or 1.0
    im = ax[2].pcolormesh(x, t, S, shading="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
    fig.colorbar(im, ax=ax[2], label="S(x, t)")
    ax[2].set(xlabel="x", ylabel="t", title=f"Source S, chi = {problem.chi:g}")
    return _save(fig, path)


def plot_points(frames: dict, problem: HeatProblem, path: str | Path, max_points: int = 4000) -> Path:
    """Scatter of training collocation / IC / BC points and evaluation test points."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True, sharey=True)
    style = {"collocation": dict(s=2, c="0.55", label="collocation"),
             "ic": dict(s=8, c="tab:blue", label="initial condition"),
             "bc": dict(s=8, c="tab:red", label="boundary condition"),
             "data": dict(s=14, c="tab:orange", marker="x", label="labelled data"),
             "test": dict(s=2, c="tab:green", label="test")}
    for kind in ("collocation", "ic", "bc", "data"):
        if kind not in frames:
            continue
        df = frames[kind].iloc[:max_points]
        ax[0].scatter(df["x"], df["t"], **style[kind])
    ax[0].set(xlabel="x", ylabel="t", title="Training points")
    ax[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, markerscale=2)
    df = frames["test"].iloc[:max_points]
    ax[1].scatter(df["x"], df["t"], **style["test"])
    ax[1].set(xlabel="x", title="Evaluation test points (independent stream)")
    for a in ax:
        a.set(xlim=(problem.x_min - 0.03, problem.x_max + 0.03), ylim=(problem.t_min - 0.03, problem.t_max + 0.03))
    return _save(fig, path)


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path
