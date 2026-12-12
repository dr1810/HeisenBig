"""Stage 4 — energy-resolved sensitivity: what does "+0.5 % at energy E" do to k_inf?

For every reactor row r (U-235/U-238 σf, σc; H-1/O-16 σc), and for ν̄ of U-235/U-238,
and every log-uniform energy bin b, perturb the quantity by +``rel`` inside the bin only and
record

    S_r(b) = [ln k_inf(perturbed) − ln k_inf(nominal)] / rel        (≈ ∂ ln k / ∂ ln σ_r(b))

Methods:
* ``full``: the perturbation applied to the curve (the reference);
* ``<compressor>``: the perturbed curve is encoded and decoded, and the decoded change is
  added to the original curve (anchored, as in ``uq``). This shows what a localised
  perturbation looks like after it has passed through the latent space. ν̄ is not compressed,
  so it has only ``full``.

``S / Δu`` (Δu = ln(E_hi/E_lo), the bin width in lethargy) is the sensitivity profile per
unit lethargy, the usual way to plot it. Summing S over all bins gives the response to a
uniform +rel on the whole row, which is stored as a linearity check.

Works with either figure of merit (``--fom dilute|shielded``). With ``shielded`` the
perturbation also moves Σ_t and so the self-shielded flux.

Spark: one task per (row, chunk of bins). The compressors are broadcast; with a torch
model at most ``torch_partitions`` tasks run at once.

    python -m heisenbig.sensitivity --run data/processed/point2025-293.6K --fom shielded
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from heisenbig import uq

log = logging.getLogger(__name__)

NU = "nu"


@dataclass
class SensitivityConfig:
    n_bins: int = 300            # log-uniform bins over the grid
    rel: float = 0.005           # +0.5 %
    chunk: int = 25              # bins per Spark task
    torch_partitions: int = 4


def energy_bins(energies: np.ndarray, n_bins: int) -> list[tuple[int, int, float, float]]:
    """Log-uniform bins → [(i0, i1, E_lo, E_hi)] grid index ranges [i0, i1), non-empty only."""
    edges = np.logspace(np.log10(energies[0]), np.log10(energies[-1]) + 1e-12, n_bins + 1)
    idx = np.searchsorted(energies, edges)
    return [(int(a), int(b), float(edges[j]), float(edges[j + 1]))
            for j, (a, b) in enumerate(zip(idx[:-1], idx[1:])) if b > a]


def _lnk(ctx: dict, xs: np.ndarray, nu: dict | None = None) -> np.ndarray:
    return np.log(uq._fom_from_rows(xs, ctx, nu))


def response(ctx: dict, models: dict, target, bins: list, rel: float) -> list[dict]:
    """S for one target (row index or ("nu", nuclide)) over ``bins`` → records."""
    xs0 = ctx["xs_orig"]
    lnk0 = float(_lnk(ctx, xs0[None])[0])
    B = len(bins)
    mask = np.zeros((B, xs0.shape[1]))
    for j, (i0, i1, *_) in enumerate(bins):
        mask[j, i0:i1] = rel
    out = {}
    if isinstance(target, tuple):                       # ν̄ of one nuclide
        nu = {k: np.asarray(v, float) for k, v in ctx["nu"].items()}
        nu[target[1]] = nu[target[1]][None] * (1.0 + mask)
        out["full"] = _lnk(ctx, np.repeat(xs0[None], B, axis=0), nu)
    else:
        r = target
        xs = np.repeat(xs0[None], B, axis=0)
        xs[:, r, :] *= 1.0 + mask
        out["full"] = _lnk(ctx, xs)
        for name, model in models.items():
            if hasattr(model, "net"):
                import torch
                torch.set_num_threads(1)
            rec = model.decode(model.encode(xs0[r][None]))
            dec = model.decode(model.encode(xs[:, r, :]))
            xl = np.repeat(xs0[None], B, axis=0)
            xl[:, r, :] = uq.anchor_to_original(dec, rec, xs0[r][None])
            out[name] = _lnk(ctx, xl)
    name = (f"{target[1]}/nu" if isinstance(target, tuple)
            else f"{ctx['rows'][target][0]}/MT{ctx['rows'][target][1]}")
    recs = []
    for method, lnk in out.items():
        for (i0, i1, lo, hi), v in zip(bins, lnk):
            s = (float(v) - lnk0) / rel
            recs.append({"param": name, "method": method, "e_lo": lo, "e_hi": hi,
                         "s": s, "s_per_lethargy": s / np.log(hi / lo)})
    return recs


def run_sensitivity(spark, ctx: dict, models: dict, energies: np.ndarray, out_path: str | Path,
                    cfg: SensitivityConfig = SensitivityConfig()) -> dict:
    bins = energy_bins(energies, cfg.n_bins)
    targets = list(range(len(ctx["rows"]))) + [(NU, n) for n in ctx["nu"]]
    tasks = [(t, bins[i:i + cfg.chunk]) for t in targets for i in range(0, len(bins), cfg.chunk)]
    heavy = any(hasattr(m, "net") for m in models.values())
    sc = spark.sparkContext
    n_parts = min(len(tasks), cfg.torch_partitions) if heavy else len(tasks)
    bc = sc.broadcast({"ctx": ctx, "models": models, "rel": cfg.rel})
    t0 = time.perf_counter()
    recs = (sc.parallelize(tasks, n_parts)
              .flatMap(lambda tb: response(bc.value["ctx"], bc.value["models"], tb[0], tb[1], bc.value["rel"]))
              .collect())
    seconds = time.perf_counter() - t0
    bc.unpersist()
    df = pd.DataFrame(recs)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path)

    # uniform +rel on a whole row: linearity check for the sum of the bin sensitivities
    lnk0 = float(_lnk(ctx, ctx["xs_orig"][None])[0])
    whole = {}
    for t in targets:
        if isinstance(t, tuple):
            nu = dict(ctx["nu"]) | {t[1]: np.asarray(ctx["nu"][t[1]]) * (1 + cfg.rel)}
            v = _lnk(ctx, ctx["xs_orig"][None], nu)[0]
            name = f"{t[1]}/nu"
        else:
            xs = ctx["xs_orig"].copy()
            xs[t] *= 1 + cfg.rel
            v = _lnk(ctx, xs[None])[0]
            name = f"{ctx['rows'][t][0]}/MT{ctx['rows'][t][1]}"
        whole[name] = (float(v) - lnk0) / cfg.rel
    return summarize(df, whole, list(models)) | {"seconds": round(seconds, 1), "tasks": len(tasks),
                                                  "bins": len(bins), "config": asdict(cfg),
                                                  "fom": ctx.get("fom", "dilute"),
                                                  "k_inf": float(np.exp(lnk0))}


def summarize(df: pd.DataFrame, whole: dict, names: list[str]) -> dict:
    out = {}
    for p, d in df.groupby("param"):
        f = d[d.method == "full"].sort_values("e_lo")
        row = {"sum_of_bins": float(f.s.sum()), "uniform_perturbation": whole[p],
               "peak_bin": {"e_lo": float(f.loc[f.s.abs().idxmax(), "e_lo"]),
                            "e_hi": float(f.loc[f.s.abs().idxmax(), "e_hi"]),
                            "s": float(f.loc[f.s.abs().idxmax(), "s"])}}
        for n in names:
            l = d[d.method == n].sort_values("e_lo")
            if not len(l):
                continue
            a, b = f.s.to_numpy(), l.s.to_numpy()
            row[n] = {"sum_of_bins": float(b.sum()),
                      "corr_over_bins": float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else None,
                      # how much of the energy-resolved profile is wrong, relative to its size
                      "rel_l1_error": float(np.abs(b - a).sum() / max(np.abs(a).sum(), 1e-300)),
                      "peak_bin_s": float(b[np.argmax(np.abs(a))])}
        out[p] = row
    return {"params": out}


def main(argv=None):
    from heisenbig import compress, grid
    from heisenbig.spark import get_spark

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="pipeline output dir")
    ap.add_argument("--raw-dir", default=None, help="for ν̄ (default: the run's raw_dir)")
    ap.add_argument("--fom", choices=["dilute", "shielded"], default="shielded")
    ap.add_argument("--compressors", nargs="*", default=["pca", "ae"])
    ap.add_argument("--n-bins", type=int, default=300)
    ap.add_argument("--rel", type=float, default=0.005)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    run = Path(a.run)
    rs = json.loads((run / "run_summary.json").read_text())
    spark = get_spark(hdfs=rs.get("hdfs", False))
    E = grid.Grid.load(run / "xs_wide_grid.json").energies
    meta, X = grid.load_wide(spark, rs["uris"]["xs_wide"])
    _, ctx, _, _ = uq.fom_context(meta, X, E, a.raw_dir or rs["raw_dir"], uq.UQConfig(fom=a.fom))
    models = {}
    for name in a.compressors:
        if name == "pca":
            models[name] = compress.PCACompressor.load(run / "models" / "pca.joblib")
        elif name == "ae":
            from heisenbig.autoencoder import AECompressor
            models[name] = AECompressor.load(run / "models" / "ae.pt")
        else:
            raise SystemExit(f"unknown compressor {name}")
    del X
    cfg = SensitivityConfig(n_bins=a.n_bins, rel=a.rel)
    s = run_sensitivity(spark, ctx, models, E, run / f"sensitivity_{a.fom}.parquet", cfg)
    (run / f"sensitivity_{a.fom}.json").write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
