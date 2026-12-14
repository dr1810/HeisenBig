"""Ablation over the physics-loss weight, with several seeds.

    docker compose exec dev python -m heisenbig.pinn.ablation train \
        --data data/processed/pinn/full --out data/processed/pinn/ablation/main \
        --variants data:0 pinn_low:0.1 pinn:1 --seeds 0 1 2 --epochs 1500 --jobs 5 --threads 2
    docker compose exec dev python -m heisenbig.pinn.ablation summarize --out data/processed/pinn/ablation/main

Training stays outside Spark: each (variant, seed) is one ``heisenbig.pinn.train`` process.
``--jobs`` processes run at once, each with ``--threads`` torch threads. A run whose
``metrics.json`` exists is skipped, so an interrupted ablation can be restarted. With
``--resume-stopped``, runs that hit ``--max-minutes`` are continued from ``last.pt`` (optimiser,
scheduler and RNG state restored) to the planned number of epochs.

The seed changes the network initialisation and the batch order. The dataset (and so the
labelled points) is the same for every run. Variant ``data`` is the data-only baseline
(lambda_pde = 0). The others are PINNs with the given lambda_pde.

``summarize`` writes ``runs.csv`` (one row per run), ``summary.csv`` / ``summary.json``
(mean, std, n per variant) from each run's best checkpoint on the held-out eval grid and test points.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

METRICS = ("mse", "rel_l2", "max_abs", "residual_rms", "bc_mse", "ic_mse")


def parse_variants(items: list[str]) -> dict[str, float]:
    out = {}
    for it in items:
        name, _, lam = it.partition(":")
        if not name.isidentifier() or not lam:
            raise ValueError(f"variant must look like name:lambda_pde, got {it!r}")
        out[name] = float(lam)
    return out


def run_dir(out: Path, variant: str, seed: int) -> Path:
    return Path(out) / variant / f"seed{seed}"


def _stopped_early(d: Path) -> bool:
    f = d / "train_summary.json"
    return f.exists() and json.loads(f.read_text()).get("stopped_early", False)


def _without_budget(extra: list[str]) -> list[str]:
    out, skip = [], False
    for x in extra:
        if skip:
            skip = False
            continue
        if x == "--max-minutes":
            skip = True
            continue
        out.append(x)
    return out


def train_all(data: Path, out: Path, variants: dict, seeds: list[int], epochs: int, jobs: int, threads: int,
              extra: list[str], resume_stopped: bool = False) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "ablation.json"
    old = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    # a rerun on a subset must not drop the variants / seeds of earlier calls
    all_variants = {**old.get("variants", {}), **variants}
    all_seeds = sorted(set(old.get("seeds", [])) | set(seeds))
    cfg_path.write_text(json.dumps(
        {"data": str(data), "variants": all_variants, "seeds": all_seeds, "epochs": epochs, "jobs": jobs,
         "threads": threads, "extra_args": extra}, indent=2))
    tasks = []
    for v, lam in variants.items():
        for s in seeds:
            d = run_dir(out, v, s)
            mode = "data" if lam == 0 else "pinn"
            cmd = [sys.executable, "-m", "heisenbig.pinn.train", "--data", str(data), "--out", str(d), "--mode", mode,
                   "--lambda-pde", str(lam), "--seed", str(s), "--epochs", str(epochs), "--threads", str(threads)]
            if (d / "metrics.json").exists():
                if resume_stopped and _stopped_early(d):
                    # continue from last.pt (optimiser, scheduler, RNG restored) to the planned epochs
                    cmd += ["--resume", str(d / "last.pt"), *_without_budget(extra)]
                    tasks.append((v, s, d, cmd))
                    continue
                print(f"skip {v} seed {s} (done)", flush=True)
                continue
            cmd += extra
            tasks.append((v, s, d, cmd))

    def go(task):
        v, s, d, cmd = task
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        with open(d / "train.log", "a") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
        status = {"variant": v, "seed": s, "returncode": rc, "seconds": time.perf_counter() - t0}
        print(f"{'done' if rc == 0 else 'FAILED'} {v} seed {s} in {status['seconds']:.0f}s (rc {rc})", flush=True)
        return status

    with ThreadPoolExecutor(max_workers=jobs) as ex:
        statuses = list(ex.map(go, tasks))
    failed = [s for s in statuses if s["returncode"] != 0]
    if failed:
        print(f"{len(failed)} run(s) failed; see their train.log", flush=True)
    return statuses


def summarize(out: Path) -> pd.DataFrame:
    cfg = json.loads((out / "ablation.json").read_text())
    rows = []
    for v, lam in cfg["variants"].items():
        for s in cfg["seeds"]:
            f = run_dir(out, v, s) / "metrics.json"
            if not f.exists():
                rows.append({"variant": v, "lambda_pde": lam, "seed": s, "status": "missing"})
                continue
            m = json.loads(f.read_text())
            g, t = m["eval_best"]["grid"], m["eval_best"]["test"]
            rows.append({"variant": v, "lambda_pde": lam, "seed": s, "status": "ok",
                         **{f"grid_{k}": g[k] for k in METRICS}, "test_mse": t["mse"], "test_rel_l2": t["rel_l2"],
                         "train_seconds": m["train"]["train_seconds"], "best_epoch": m["eval_best"]["epoch"],
                         "epochs_completed": m["train"]["epochs_completed"],
                         "stopped_early": m["train"]["stopped_early"]})
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    ok = runs[runs.status == "ok"]
    cols = [c for c in ok.columns if c.startswith(("grid_", "test_")) or c == "train_seconds"]
    summary = {}
    for v, g in ok.groupby("variant", sort=False):
        summary[v] = {"lambda_pde": float(g.lambda_pde.iloc[0]), "n_seeds": int(len(g)),
                      **{c: {"mean": float(g[c].mean()), "std": float(g[c].std(ddof=1)) if len(g) > 1 else float("nan"),
                             "min": float(g[c].min()), "max": float(g[c].max())} for c in cols}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    flat = pd.DataFrame([{"variant": v, "lambda_pde": s["lambda_pde"], "n_seeds": s["n_seeds"],
                          **{f"{c}_{k}": s[c][k] for c in cols for k in ("mean", "std")}} for v, s in summary.items()])
    flat.to_csv(out / "summary.csv", index=False)
    return flat


_LOG_RE = None


def _log_evals(log: Path) -> list[dict]:
    """(epoch, val rel_l2, val residual_rms) from a train.log (covers runs stopped without history.json)."""
    import re

    global _LOG_RE
    _LOG_RE = _LOG_RE or re.compile(r"epoch +(\d+) .*val relL2 ([0-9.e+-]+) +res ([0-9.e+-]+)")
    out = {}
    if log.exists():
        for line in log.read_text().splitlines():
            m = _LOG_RE.search(line)
            if m:
                out[int(m.group(1))] = {"epoch": int(m.group(1)), "rel_l2": float(m.group(2)),
                                        "residual_rms": float(m.group(3))}
    return [out[k] for k in sorted(out)]


def finalize(out: Path, data_dir: Path) -> dict:
    """Final ablation tables from whatever runs exist, complete or not.

    * status per run: complete / budget-stopped / interrupted (no train_summary.json)
    * matched-budget comparison: validation rel. L2 and residual at the highest epoch that every
      run (and, separately, every non-interrupted run) reached, from the logged validation history
    * final-checkpoint comparison: each run's best.pt on the held-out eval grid (unmatched budgets)
    """
    import torch  # noqa: F401  (evaluate_checkpoint)

    from heisenbig.pinn.train import evaluate_checkpoint, load_checkpoint

    cfg = json.loads((out / "ablation.json").read_text())
    rows, evals = [], {}
    for v, lam in cfg["variants"].items():
        for s in cfg["seeds"]:
            d = run_dir(out, v, s)
            if not (d / "best.pt").exists():
                rows.append({"variant": v, "lambda_pde": lam, "seed": s, "status": "missing"})
                continue
            ev = _log_evals(d / "train.log")
            summ = json.loads((d / "train_summary.json").read_text()) if (d / "train_summary.json").exists() else None
            if summ is None:
                status, epochs = "interrupted", (ev[-1]["epoch"] if ev else None)
            elif summ["stopped_early"]:
                status, epochs = "budget-stopped", summ["epochs_completed"]
            else:
                status, epochs = "complete", summ["epochs_completed"]
            if (d / "metrics.json").exists():
                m = json.loads((d / "metrics.json").read_text())["eval_best"]
            else:
                m = evaluate_checkpoint(d / "best.pt", data_dir)
            _, state = load_checkpoint(d / "best.pt")
            g = m["grid"]
            rows.append({"variant": v, "lambda_pde": lam, "seed": s, "status": status,
                         "epochs_planned": cfg["epochs"], "epochs_completed": epochs, "best_epoch": state["epoch"],
                         **{f"grid_{k}": g[k] for k in METRICS}, "test_rel_l2": m["test"]["rel_l2"],
                         "train_seconds": (summ or {}).get("train_seconds")})
            evals[(v, s)] = {e["epoch"]: e for e in ev}
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "final_runs.csv", index=False)

    def matched(sel) -> tuple[int | None, pd.DataFrame]:
        keys = [(r.variant, r.seed) for r in sel.itertuples()]
        common = set.intersection(*(set(evals[k]) for k in keys)) if keys else set()
        if not common:
            return None, pd.DataFrame()
        e = max(common)
        tab = pd.DataFrame([{"variant": v, "seed": s, "epoch": e, "val_rel_l2": evals[(v, s)][e]["rel_l2"],
                             "val_residual_rms": evals[(v, s)][e]["residual_rms"]} for v, s in keys])
        return e, tab

    ok = runs[runs.status != "missing"]
    res = {"runs": rows, "matched": {}}
    for label, sel in (("all_runs", ok), ("excluding_interrupted", ok[ok.status != "interrupted"])):
        e, tab = matched(sel)
        if e is None:
            continue
        tab.to_csv(out / f"matched_epoch_{label}.csv", index=False)
        agg = tab.groupby("variant", sort=False).agg(
            n=("seed", "count"), val_rel_l2_mean=("val_rel_l2", "mean"), val_rel_l2_std=("val_rel_l2", "std"),
            val_residual_rms_mean=("val_residual_rms", "mean"), val_residual_rms_std=("val_residual_rms", "std"))
        res["matched"][label] = {"epoch": e, "table": agg.reset_index().to_dict(orient="records")}
    cols = [c for c in ok.columns if c.startswith(("grid_", "test_"))] + ["epochs_completed"]
    fin = ok.groupby("variant", sort=False)[cols].agg(["mean", "std", "count"])
    fin.columns = [f"{a}_{b}" for a, b in fin.columns]
    fin.reset_index().to_csv(out / "final_checkpoints_summary.csv", index=False)
    res["final"] = fin.reset_index().to_dict(orient="records")
    (out / "final_summary.json").write_text(json.dumps(res, indent=2, default=str))
    return res


def fmt_final(out: Path) -> str:
    """Markdown: run status, matched-budget and final-checkpoint tables (mean ± std over seeds)."""
    r = json.loads((out / "final_summary.json").read_text())
    runs = pd.DataFrame(r["runs"])
    lines = ["Runs (epochs completed of the planned 2000; status):", "",
             "| variant | seed 0 | seed 1 | seed 2 |", "|---|---|---|---|"]
    for v, g in runs.groupby("variant", sort=False):
        cells = [f"{int(x.epochs_completed)} ({x.status})" if x.status != "missing" else "missing"
                 for x in g.sort_values("seed").itertuples()]
        lines.append(f"| {v} | " + " | ".join(cells) + " |")
    for label, m in r["matched"].items():
        lines += ["", f"Matched budget ({label.replace('_', ' ')}): validation metrics at epoch {m['epoch']}:", "",
                  "| variant | n | val rel. L2 | val PDE residual RMS |", "|---|---|---|---|"]
        for t in m["table"]:
            lines.append(f"| {t['variant']} | {t['n']} | {t['val_rel_l2_mean']:.2e} ± {t['val_rel_l2_std']:.1e} | "
                         f"{t['val_residual_rms_mean']:.2e} ± {t['val_residual_rms_std']:.1e} |")
    lines += ["", "Final available checkpoint (best.pt by val rel. L2; unmatched budgets), held-out 201 × 101 grid:", "",
              "| variant | n | epochs completed | rel. L2 | MSE | PDE residual RMS | IC MSE | BC MSE |",
              "|---|---|---|---|---|---|---|---|"]
    for f in r["final"]:
        def ms(k):
            return f"{f[k + '_mean']:.2e} ± {f[k + '_std']:.1e}"
        lines.append(f"| {f['variant']} | {int(f['grid_rel_l2_count'])} | {f['epochs_completed_mean']:.0f} "
                     f"(min–max in runs table) | {ms('grid_rel_l2')} | {ms('grid_mse')} | {ms('grid_residual_rms')} | "
                     f"{ms('grid_ic_mse')} | {ms('grid_bc_mse')} |")
    return "\n".join(lines) + "\n"


def fmt_table(out: Path) -> str:
    """Markdown table mean ± std from summary.json."""
    s = json.loads((out / "summary.json").read_text())
    keys = [("grid_mse", "MSE"), ("grid_rel_l2", "rel. L2"), ("grid_residual_rms", "PDE residual RMS"),
            ("grid_ic_mse", "IC MSE"), ("grid_bc_mse", "BC MSE"), ("train_seconds", "train time [s]")]
    lines = ["| Variant | λ_pde | seeds | " + " | ".join(l for _, l in keys) + " |",
             "|---|---|---|" + "---|" * len(keys)]
    for v, d in s.items():
        cells = []
        for k, _ in keys:
            m, sd = d[k]["mean"], d[k]["std"]
            cells.append(f"{m:.1f} ± {sd:.1f}" if k == "train_seconds" else f"{m:.2e} ± {sd:.1e}")
        lines.append(f"| {v} | {d['lambda_pde']:g} | {d['n_seeds']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--data", type=Path, required=True)
    tr.add_argument("--out", type=Path, required=True)
    tr.add_argument("--variants", nargs="+", default=["data:0", "pinn_low:0.1", "pinn:1"])
    tr.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    tr.add_argument("--epochs", type=int, default=1500)
    tr.add_argument("--jobs", type=int, default=5)
    tr.add_argument("--threads", type=int, default=2)
    tr.add_argument("--resume-stopped", action="store_true",
                    help="continue runs that hit --max-minutes from last.pt, without the budget")
    tr.add_argument("extra", nargs=argparse.REMAINDER, help="after --: more train.py flags for every run")
    sm = sub.add_parser("summarize")
    sm.add_argument("--out", type=Path, required=True)
    fi = sub.add_parser("finalize", help="tables from all existing runs, complete or not")
    fi.add_argument("--out", type=Path, required=True)
    fi.add_argument("--data", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "train":
        extra = [x for x in a.extra if x != "--"]
        train_all(a.data, a.out, parse_variants(a.variants), a.seeds, a.epochs, a.jobs, a.threads, extra,
                  resume_stopped=a.resume_stopped)
        summarize(a.out)
    elif a.cmd == "finalize":
        finalize(a.out, a.data)
        print(fmt_final(a.out))
        return
    else:
        summarize(a.out)
    print(fmt_table(a.out))


if __name__ == "__main__":
    main()
