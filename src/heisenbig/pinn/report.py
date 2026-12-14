"""Spark evaluation of the ablation checkpoints and all Phase-3 figures.

    # evaluate every ablation checkpoint with Spark (1 pass per point set, all models at once)
    docker compose exec dev python -m heisenbig.pinn.report spark-eval \
        --ablation data/processed/pinn/ablation/main --data data/processed/pinn/full \
        --points data/processed/pinn/bench/points/n1000000 \
        --residual-points data/processed/pinn/bench/points/n100000

    # figures from the saved measurements
    docker compose exec dev python -m heisenbig.pinn.report figures \
        --ablation data/processed/pinn/ablation/main data/processed/pinn/ablation/extrap_t05 \
        --bench data/processed/pinn/bench --out data/processed/pinn/figures

Every figure is drawn from files written by measured runs (``results.jsonl``, ``history.json``,
``summary.json``, Spark prediction tables); nothing is typed in by hand.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from heisenbig.pinn import distributed as D  # noqa: E402
from heisenbig.pinn.physics import DTYPE, HeatProblem  # noqa: E402

COLORS = {"data": "tab:gray", "pinn_low": "tab:orange", "pinn": "tab:green"}
LABELS = {"data": "data-only", "pinn_low": "PINN λ_pde=0.1", "pinn": "PINN λ_pde=1"}


# --- Spark evaluation of the ablation --------------------------------------------------

def _ablation_ckpts(ablation: Path, seeds=None) -> dict:
    cfg = json.loads((ablation / "ablation.json").read_text())
    out = {}
    for v in cfg["variants"]:
        for s in seeds if seeds is not None else cfg["seeds"]:
            p = ablation / v / f"seed{s}" / "best.pt"
            if p.exists():
                out[f"{v}_s{s}"] = p
    if not out:
        raise FileNotFoundError(f"no checkpoints under {ablation}")
    return out


def _write_line_points(path: Path, kind: str, n: int, problem: HeatProblem) -> Path:
    """IC (t = 0) or BC (x = 0 and 1) points as a small Parquet set in the evaluation schema."""
    if kind == "ic":
        x = np.linspace(problem.x_min, problem.x_max, n, dtype=DTYPE)
        t = np.full(n, problem.t_min, dtype=DTYPE)
    else:
        tt = np.linspace(problem.t_min, problem.t_max, n, dtype=DTYPE)
        x = np.concatenate([np.full(n, problem.x_min), np.full(n, problem.x_max)]).astype(DTYPE)
        t = np.concatenate([tt, tt])
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"chunk": np.zeros(len(x), np.int32), "idx": np.arange(len(x), dtype=np.int64), "x": x, "t": t}
                 ).to_parquet(path / "part-0.parquet", index=False)
    (path / "_points.json").write_text(json.dumps({"n": int(len(x)), "kind": kind}))
    return path


def spark_eval(ablation: Path, data_dir: Path, points: Path, residual_points: Path | None) -> dict:
    from heisenbig.pinn.data import load_split  # noqa: F401  (documents the eval split dependency)
    from heisenbig.spark import get_spark

    spark = get_spark("heisenbig-pinn-ablation-eval")
    spark.sparkContext.setLogLevel("ERROR")
    ck = _ablation_ckpts(ablation)
    problem = HeatProblem(**json.loads((data_dir / "metadata.json").read_text())["problem"])
    out = ablation / "spark_eval"
    out.mkdir(parents=True, exist_ok=True)
    res = {"checkpoints": {k: str(v) for k, v in ck.items()}}

    r = D.evaluate_spark(spark, points, ck, residual=False)
    res["points"] = {"path": str(points), "n_partitions": r.n_partitions, "model_loads": r.model_loads,
                     "seconds": r.seconds, "metrics": r.metrics}
    r.by_region.to_csv(out / "by_region.csv", index=False)
    r.by_partition.to_csv(out / "by_partition.csv", index=False)
    if residual_points:
        r = D.evaluate_spark(spark, residual_points, ck, residual=True, region_bins=0)
        res["residual_points"] = {"path": str(residual_points), "n_partitions": r.n_partitions,
                                  "seconds": r.seconds, "metrics": r.metrics}
    for kind in ("ic", "bc"):
        p = _write_line_points(out / f"{kind}_points", kind, 2001, problem)
        r = D.evaluate_spark(spark, p, ck, residual=False, region_bins=0)
        res[kind] = {"n": r.metrics[next(iter(ck))]["count"], "metrics": r.metrics}
    # per-point predictions on the 201 x 101 eval grid for the seed-0 models (heat maps)
    ck0 = {k: v for k, v in ck.items() if k.endswith("_s0")}
    r = D.evaluate_spark(spark, data_dir / "eval" / "grid", ck0, residual=True, region_bins=0,
                         predictions_out=out / "grid_predictions")
    res["grid"] = {"metrics": r.metrics, "predictions": str(out / "grid_predictions")}
    spark.stop()
    (out / "spark_eval.json").write_text(json.dumps(res, indent=2))
    rows = []
    for k in ck:
        v, s = k.rsplit("_s", 1)
        row = {"model": k, "variant": v, "seed": int(s)}
        row.update({f"pts_{m}": res["points"]["metrics"][k][m] for m in ("mse", "rel_l2", "max_abs")})
        if "residual_points" in res:
            row["pts_residual_rms"] = res["residual_points"]["metrics"][k]["residual_rms"]
        row["ic_mse"], row["bc_mse"] = res["ic"]["metrics"][k]["mse"], res["bc"]["metrics"][k]["mse"]
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "spark_metrics.csv", index=False)
    agg = tab.drop(columns=["model", "seed"]).groupby("variant", sort=False).agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.to_csv(out / "spark_metrics_summary.csv")
    return res


# --- figures ------------------------------------------------------------------------------

def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_fields(ablation: Path, path: Path, title: str) -> Path:
    """Ground truth, predictions and |error| heat maps from the Spark grid prediction table."""
    df = pd.read_parquet(ablation / "spark_eval" / "grid_predictions").sort_values(["t", "x"])
    xs, ts = np.sort(df.x.unique()), np.sort(df.t.unique())
    shape = (len(ts), len(xs))
    variants = [v for v in ("data", "pinn_low", "pinn") if f"T_pred_{v}_s0" in df]
    fig, ax = plt.subplots(2, len(variants) + 1, figsize=(4.6 * (len(variants) + 1), 8), constrained_layout=True)
    exact = df.T_exact.to_numpy().reshape(shape)
    im = ax[0, 0].pcolormesh(xs, ts, exact, shading="auto", cmap="inferno", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax[0, 0])
    ax[0, 0].set(title="ground truth T*", xlabel="x", ylabel="t")
    errs = {v: np.abs(df[f"T_pred_{v}_s0"].to_numpy().reshape(shape) - exact) for v in variants}
    lo = max(min(e[e > 0].min() for e in errs.values()), 1e-7)
    hi = max(e.max() for e in errs.values())
    for j, v in enumerate(variants, start=1):
        pred = df[f"T_pred_{v}_s0"].to_numpy().reshape(shape)
        im = ax[0, j].pcolormesh(xs, ts, pred, shading="auto", cmap="inferno", vmin=0, vmax=1)
        fig.colorbar(im, ax=ax[0, j])
        ax[0, j].set(title=f"predicted T: {LABELS[v]}", xlabel="x", ylabel="t")
        im = ax[1, j].pcolormesh(xs, ts, errs[v], shading="auto", cmap="viridis",
                                 norm=matplotlib.colors.LogNorm(vmin=lo, vmax=hi))
        fig.colorbar(im, ax=ax[1, j])
        ax[1, j].set(title=f"|T − T*|: {LABELS[v]} (max {errs[v].max():.1e})", xlabel="x", ylabel="t")
    res = {v: np.abs(df[f"residual_{v}_s0"].to_numpy().reshape(shape)) for v in variants}
    rmax = max(r.max() for r in res.values())
    for v in variants:  # residual profile over t (x-averaged), one panel
        ax[1, 0].semilogy(ts, np.sqrt((res[v] ** 2).mean(axis=1)), color=COLORS[v], label=LABELS[v])
    ax[1, 0].set(title="PDE residual RMS over x, vs t", xlabel="t", ylim=(None, rmax * 2))
    ax[1, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{title} (seed 0, Spark-evaluated 201 × 101 grid)")
    return _save(fig, path)


def fig_training(ablations: dict, path: Path) -> Path:
    """Per-seed validation rel. L2 (from the run logs, so interrupted runs are included) and
    training loss (history.json, where it exists). Thin lines = seeds; lines end where a run stopped."""
    from heisenbig.pinn.ablation import _log_evals

    fig, ax = plt.subplots(len(ablations), 2, figsize=(13, 4 * len(ablations)), constrained_layout=True, squeeze=False)
    for i, (title, ab) in enumerate(ablations.items()):
        cfg = json.loads((ab / "ablation.json").read_text())
        for v in cfg["variants"]:
            c = COLORS.get(v)
            for k, s in enumerate(cfg["seeds"]):
                d = ab / v / f"seed{s}"
                ev = _log_evals(d / "train.log")
                lab = LABELS.get(v, v) if k == 0 else None
                if ev:
                    ax[i, 1].semilogy([e["epoch"] for e in ev], [e["rel_l2"] for e in ev], color=c, lw=0.9,
                                      alpha=0.85, label=lab)
                if (d / "history.json").exists():
                    h = json.loads((d / "history.json").read_text())["epochs"]
                    ax[i, 0].semilogy([r["epoch"] for r in h], [r["total"] for r in h], color=c, lw=0.6, alpha=0.6,
                                      label=lab)
        ax[i, 0].set(title=f"{title}: training loss (total, weighted)", xlabel="epoch")
        ax[i, 1].set(title=f"{title}: validation relative L2", xlabel="epoch")
        for a in ax[i]:
            a.legend(frameon=False, fontsize=8)
    fig.text(0.5, -0.01, "one line per seed; a line ends where its run stopped (budget or interruption)",
             ha="center", fontsize=9)
    return _save(fig, path)


def fig_ablation_metrics(ablations: dict, path: Path) -> Path:
    """Final available checkpoints (unmatched budgets): mean ± std over seeds on the held-out grid."""
    keys = [("grid_rel_l2", "relative L2"), ("grid_mse", "MSE"), ("grid_residual_rms", "PDE residual RMS"),
            ("grid_ic_mse", "IC MSE"), ("grid_bc_mse", "BC MSE")]
    fig, ax = plt.subplots(len(ablations), len(keys), figsize=(3.1 * len(keys), 3.6 * len(ablations)),
                           constrained_layout=True, squeeze=False)
    for i, (title, ab) in enumerate(ablations.items()):
        runs = pd.read_csv(ab / "final_runs.csv")
        runs = runs[runs.status != "missing"]
        names = list(dict.fromkeys(runs.variant))
        for j, (k, lab) in enumerate(keys):
            for x, v in enumerate(names):
                vals = runs.loc[runs.variant == v, k].to_numpy()
                ax[i, j].bar(x, vals.mean(), yerr=vals.std(ddof=1) if len(vals) > 1 else 0, capsize=4,
                             color=COLORS.get(v), alpha=0.8)
                ax[i, j].scatter(np.full(len(vals), x), vals, color="k", s=10, zorder=3)
            ax[i, j].set_xticks(range(len(names)), [LABELS.get(v, v).replace("PINN ", "PINN\n") for v in names],
                                fontsize=7)
            ax[i, j].set_yscale("log")
            ax[i, j].set_title(f"{title}\n{lab}" if j == 0 else lab, fontsize=9)
    fig.text(0.5, -0.01, "bars: mean ± std over seeds; dots: individual seeds; best checkpoint of each run on the "
             "held-out 201 × 101 grid (training budgets differ, see runs table)", ha="center", fontsize=9)
    return _save(fig, path)


def load_bench(bench: Path) -> pd.DataFrame:
    rows = [json.loads(l) for l in (bench / "results.jsonl").read_text().splitlines() if l.strip()]
    ok = [r for r in rows if r.get("status") == "ok"]
    df = pd.DataFrame([{
        "suite": r["suite"], "engine": r["engine"], "n": r["n"], "residual": r["residual"],
        "label": (f"serial, {r['threads']} thread{'s' if r['threads'] > 1 else ''}" if r["engine"] == "serial"
                  else f"Spark {r['spark_conf']['spark.master']}"),
        "cores": (r["threads"] if r["engine"] == "serial" else
                  int(r["spark_conf"]["defaultParallelism"])),
        "partitions": r.get("n_partitions"), "compute_s": r["compute_seconds"], "e2e_s": r["end_to_end_seconds"],
        "thr_compute": r["throughput_compute"], "thr_e2e": r["throughput_end_to_end"],
        "peak_rss_mb": r["peak_rss_mb"], "rel_l2": r["metrics"]["rel_l2"], "mse": r["metrics"]["mse"],
        "residual_rms": r["metrics"].get("residual_rms"), **{f"phase_{k}": v for k, v in r["phases"].items()},
    } for r in ok])
    df.to_csv(bench / "results.csv", index=False)
    return df


def _bench_color(label: str) -> str:
    if label.startswith("Spark"):
        return "tab:red"
    return "tab:blue" if "1 thread" in label and "threads" not in label else "tab:cyan"


def fig_bench_runtime(df: pd.DataFrame, path: Path) -> Path:
    d = df[df.suite == "size"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True, sharey=True)
    for a, res in zip(ax, (False, True)):
        for lab, g in d[d.residual == res].groupby("label", sort=True):
            c = _bench_color(lab)
            g = g.sort_values("n")
            a.loglog(g.n, g.compute_s, "o-", color=c, label=f"{lab}: compute (warm)")
            a.loglog(g.n, g.e2e_s, "s--", color=c, alpha=0.6, label=f"{lab}: end-to-end (cold)")
        a.set(xlabel="evaluation points", title="forward + error" if not res else "forward + error + autograd residual")
        a.grid(True, which="both", alpha=0.3)
        a.legend(frameon=False, fontsize=7)
    ax[0].set_ylabel("wall-clock time [s]")
    return _save(fig, path)


def fig_bench_throughput(df: pd.DataFrame, path: Path) -> Path:
    d = df[df.suite == "size"]
    sc = df[df.suite == "scaling"].sort_values("cores")
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6), constrained_layout=True)
    for a, res in zip(ax[:2], (False, True)):
        for lab, g in d[d.residual == res].groupby("label", sort=True):
            c = _bench_color(lab)
            g = g.sort_values("n")
            a.semilogx(g.n, g.thr_compute, "o-", color=c, label=f"{lab} (warm)")
            a.semilogx(g.n, g.thr_e2e, "s--", color=c, alpha=0.6, label=f"{lab} (end-to-end)")
        a.set_yscale("log")
        a.set(xlabel="evaluation points", ylabel="points / s",
              title="throughput: forward + error" if not res else "throughput: + autograd residual")
        a.grid(True, which="both", alpha=0.3)
        a.legend(frameon=False, fontsize=7)
    if len(sc):
        n = int(sc.n.iloc[0])
        base = sc.thr_compute.iloc[0] / sc.cores.iloc[0]
        ax[2].plot(sc.cores, sc.thr_compute, "o-", color="tab:red", label="Spark (warm)")
        ax[2].plot(sc.cores, sc.thr_e2e, "s--", color="tab:red", alpha=0.6, label="Spark (end-to-end)")
        ax[2].plot(sc.cores, base * sc.cores, ":", color="k", label="linear from 1 core")
        ser = d[(d.n == n) & (d.residual == bool(sc.residual.iloc[0])) & (d.engine == "serial")]
        for _, r in ser.iterrows():
            ax[2].scatter([r.cores], [r.thr_compute], marker="*", s=120, color=_bench_color(r.label),
                          label=f"{r.label} (warm)", zorder=3)
        ax[2].set(xlabel="cores (Spark local[k], partitions = 2k)", ylabel="points / s",
                  title=f"strong scaling, {n:,} points" + (", with residual" if sc.residual.iloc[0] else ""))
        ax[2].grid(True, alpha=0.3)
        ax[2].legend(frameon=False, fontsize=7)
    return _save(fig, path)


def fig_workflow(path: Path) -> Path:
    """Block diagram of the data → training → Spark evaluation workflow (static, no data)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.set(xlim=(0, 13), ylim=(0, 4.2))
    ax.axis("off")
    boxes = [
        (0.2, 2.2, "Spark: point generation\nmapInPandas, 1 task / chunk\nSeedSequence(seed, (kind, chunk))", "#dbe9f6"),
        (3.4, 2.2, "Parquet\ntrain/ (colloc., IC, BC, data)\nval/   eval/ (grid, test)", "#eeeeee"),
        (6.6, 2.2, "PyTorch training (not Spark)\nPINN / data-only / ablation\nparallel processes, seeds", "#e3f1df"),
        (9.8, 2.2, "Checkpoints\nbest.pt (val rel. L2)\nlast.pt (resume)", "#eeeeee"),
        (3.4, 0.2, "Spark: evaluation points\n10^4 – 10^7, Parquet,\n20 files", "#dbe9f6"),
        (6.6, 0.2, "Spark mapInPandas inference\nbroadcast ckpt, cached / worker\nT*, T̂, e², autograd residual", "#dbe9f6"),
        (9.8, 0.2, "Spark aggregations\nMSE, rel. L2, residual RMS\nbinned + per-partition tables", "#fbe3d6"),
    ]
    for x, y, txt, c in boxes:
        ax.add_patch(FancyBboxPatch((x, y), 2.9, 1.6, boxstyle="round,pad=0.05", fc=c, ec="0.3"))
        ax.text(x + 1.45, y + 0.8, txt, ha="center", va="center", fontsize=8.5)
    arrows = [((3.15, 3.0), (3.4, 3.0)), ((6.35, 3.0), (6.6, 3.0)), ((9.55, 3.0), (9.8, 3.0)),
              ((6.35, 1.0), (6.6, 1.0)), ((9.55, 1.0), (9.8, 1.0)), ((11.25, 2.2), (8.6, 1.85))]
    for a, b in arrows:
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color="0.25"))
    ax.text(0.2, 1.0, "serial reference:\nsame eval_batch,\none process", fontsize=8, va="center", color="0.3")
    return _save(fig, path)


def figures(ablations: dict, bench: Path | None, out: Path, field_data: Path | None = None) -> list[Path]:
    paths = [fig_workflow(out / "workflow.png")]
    if field_data is not None:
        from heisenbig.pinn import viz

        problem = HeatProblem(**json.loads((field_data / "metadata.json").read_text())["problem"])
        paths.append(viz.plot_exact_field(problem, out / "exact_field.png"))
    for title, ab in ablations.items():
        if (ab / "spark_eval" / "grid_predictions").exists():
            paths.append(fig_fields(ab, out / f"fields_{ab.name}.png", title))
    if ablations:
        paths.append(fig_training(ablations, out / "ablation_training.png"))
        paths.append(fig_ablation_metrics(ablations, out / "ablation_metrics.png"))
    if bench is not None and (bench / "results.jsonl").exists():
        df = load_bench(bench)
        paths.append(fig_bench_runtime(df, out / "bench_runtime.png"))
        paths.append(fig_bench_throughput(df, out / "bench_throughput.png"))
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    se = sub.add_parser("spark-eval")
    se.add_argument("--ablation", type=Path, required=True)
    se.add_argument("--data", type=Path, required=True, help="dataset dir with eval/grid and metadata.json")
    se.add_argument("--points", type=Path, required=True)
    se.add_argument("--residual-points", type=Path)
    fg = sub.add_parser("figures")
    fg.add_argument("--ablation", type=Path, nargs="*", default=[])
    fg.add_argument("--bench", type=Path)
    fg.add_argument("--field-data", type=Path, help="dataset dir; adds the analytical field figure")
    fg.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "spark-eval":
        res = spark_eval(a.ablation, a.data, a.points, a.residual_points)
        print(json.dumps({k: res[k]["metrics"] for k in ("points", "ic", "bc") if k in res}, indent=1)[:4000])
    else:
        titles = {"main": "labels over whole domain", "extrap_t05": "labels only for t ≤ 0.5"}
        abl = {titles.get(p.name, p.name): p for p in a.ablation}
        for p in figures(abl, a.bench, a.out, a.field_data):
            print(p)


if __name__ == "__main__":
    main()
