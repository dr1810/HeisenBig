"""Scale-up: several POINT2025 temperatures in one run, and the Doppler coefficient of k∞.

* **Stage 1:** one Spark ETL job over all temperature directories (558 files each). The
  curves are told apart by ``temperature_k``.
* **Stage 2:** every (nuclide, MT, T) curve is bin-averaged onto the shared grid, in one
  ``applyInPandas`` job.
* **Analysis**, one temperature at a time (the driver never holds more than one slice):
  - k∞ for both figures of merit, with the **fuel at T and the moderator (H-1, O-16) at the
    reference temperature**. This makes the k∞(T) slope the fuel-temperature (Doppler)
    coefficient, the main prompt safety feedback of an LWR.
  - PCA reconstruction quality and k∞ from reconstructed curves, for two bases:
    - ``basis_ref``: fitted on the reference temperature only, so the other temperatures are
      out-of-sample;
    - ``basis_all``: fitted on a sample of rows from every temperature.

    python -m heisenbig.multitemp --temps 0K 293.6K 600K 900K 1200K --out data/processed/point2025-multiT
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import subprocess
import time
from pathlib import Path

import numpy as np

from heisenbig import compress, etl, grid, uq

log = logging.getLogger(__name__)

FUEL = ("U235", "U238")


def _dir_bytes(path: str | Path) -> int:
    out = subprocess.run(["du", "-sb", str(path)], capture_output=True, text=True)
    return int(out.stdout.split()[0]) if out.returncode == 0 else -1


def _reactor_slice(meta, X, nuclides) -> tuple:
    keep = meta["nuclide"].isin(list(nuclides)).to_numpy()
    return meta[keep].reset_index(drop=True), X[keep]


def kinf_at(meta_fuel, X_fuel, meta_mod, X_mod, energies, raw_dir, fom) -> float:
    """k∞ with the fuel rows from one table and the moderator rows from another."""
    import pandas as pd
    meta = pd.concat([meta_fuel, meta_mod], ignore_index=True)
    X = np.vstack([X_fuel, X_mod])
    _, ctx, _, _ = uq.fom_context(meta, X, energies, raw_dir, uq.UQConfig(fom=fom))
    return float(uq._fom_from_rows(ctx["xs_orig"][None], ctx)[0])


def analyse(spark, wide_uri: str, energies: np.ndarray, temps: list[float], raw_dirs: dict,
            ref_t: float, k: int = 64, sample_per_t: int = 700, seed: int = 0) -> dict:
    reactor = tuple(uq.DEFAULT_DENSITIES)
    moder = tuple(n for n in reactor if n not in FUEL)
    w = uq.collapse_weights(energies, uq.reference_flux(energies))

    # pass 1: a row sample from every temperature for the all-temperature basis
    rng = np.random.default_rng(seed)
    sample, ref = [], None
    for T in temps:
        meta, X = grid.load_wide(spark, wide_uri, f"temperature_k = {T}")
        keep = np.flatnonzero(meta["nuclide"].isin(list(reactor)).to_numpy())
        rest = np.setdiff1d(np.arange(len(meta)), keep)
        idx = np.concatenate([keep, rng.choice(rest, min(sample_per_t, len(rest)), replace=False)])
        sample.append(X[idx].copy())
        if T == ref_t:
            ref = (meta, X)
        else:
            del meta, X
        gc.collect()
    t0 = time.perf_counter()
    basis_all = compress.PCACompressor(k=k, k_max=k).fit(np.vstack(sample))
    basis_ref = compress.PCACompressor(k=k, k_max=k).fit(ref[1])
    fit_s = time.perf_counter() - t0
    del sample
    meta_mod, X_mod = _reactor_slice(*ref, moder)
    del ref
    gc.collect()

    # pass 2: per temperature
    rows = []
    for T in temps:
        meta, X = grid.load_wide(spark, wide_uri, f"temperature_k = {T}")
        mf, Xf = _reactor_slice(meta, X, FUEL)
        rec = {"temperature_k": T, "curves": int(len(meta)),
               "mean_points_per_curve": float(meta["n_points"].mean()),
               "u238_capture_points": int(meta[(meta.nuclide == "U238") & (meta.mt == 102)]["n_points"].iloc[0])}
        for fom in ("dilute", "shielded"):
            rec[f"k_{fom}"] = kinf_at(mf, Xf, meta_mod, X_mod, energies, raw_dirs[T], fom)
        for name, model in (("basis_ref", basis_ref), ("basis_all", basis_all)):
            Xr = model.decode(model.encode(X))
            l2 = compress.relative_errors(X, Xr)
            ce = compress.collapse_errors(X, Xr, w)
            rec[f"{name}_l2_median"] = float(np.median(l2))
            rec[f"{name}_collapse_median"] = float(np.median(ce))
            mfr, Xfr = _reactor_slice(meta, Xr, FUEL)
            for fom in ("dilute", "shielded"):
                rec[f"{name}_k_{fom}"] = kinf_at(mfr, Xfr, meta_mod, model.decode(model.encode(X_mod)),
                                                 energies, raw_dirs[T], fom)
        rows.append(rec)
        del meta, X, Xr, mf, Xf, mfr, Xfr     # one temperature slice in memory at a time
        gc.collect()
        log.info("T=%g K: %s", T, {k_: (round(v, 5) if isinstance(v, float) else v) for k_, v in rec.items()})

    # Doppler coefficient between neighbouring temperatures, in pcm/K: Δρ/ΔT with ρ = 1 − 1/k
    doppler = []
    for a, b in zip(rows[:-1], rows[1:]):
        d = {"from_k": a["temperature_k"], "to_k": b["temperature_k"]}
        dT = b["temperature_k"] - a["temperature_k"]
        for key in ("k_dilute", "k_shielded", "basis_ref_k_shielded", "basis_all_k_shielded"):
            d[key.replace("k_", "alpha_") + "_pcm_per_k"] = 1e5 * (1 / a[key] - 1 / b[key]) / dT
        doppler.append(d)
    return {"per_temperature": rows, "doppler": doppler, "k": k, "ref_temperature_k": ref_t,
            "basis_fit_seconds": round(fit_s, 1), "sample_per_t": sample_per_t}


def main(argv=None):
    from heisenbig.spark import get_spark

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--temps", nargs="+", default=["0K", "293.6K", "600K", "900K", "1200K"])
    ap.add_argument("--ref", default="293.6K", help="reference temperature (moderator, basis_ref)")
    ap.add_argument("--out", default="data/processed/point2025-multiT")
    ap.add_argument("--n-grid", type=int, default=20000)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--nuclides", nargs="*", help="limit stage 1 (testing)")
    ap.add_argument("--analysis-only", action="store_true", help="reuse xs_long/xs_wide in --out")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    temps = [t.removesuffix("K") + "K" for t in a.temps]
    dirs = [f"data/raw/point2025/{t}" for t in temps]
    uri = {n: str((out / n).resolve()) for n in ("xs_long", "xs_wide")}
    # wide rows are 20,000 doubles (160 kB): the default 4,096-row vectorized batch needs ~650 MB per task
    spark = get_spark("heisenbig-multitemp", **{"spark.sql.parquet.columnarReaderBatchSize": "256"})
    spark.sparkContext.setLogLevel("ERROR")
    summary_path = out / "multitemp_summary.json"
    summary = json.loads(summary_path.read_text()) if a.analysis_only and summary_path.exists() else {}
    summary |= {"temps": temps, "raw_dirs": dirs, "uris": uri,
                "spark": {"master": spark.sparkContext.master,
                          "default_parallelism": spark.sparkContext.defaultParallelism}}
    if not a.analysis_only:
        t = time.perf_counter()
        s1 = etl.run_etl(spark, dirs, uri["xs_long"], a.nuclides, error_log=out / "etl_errors.json")
        summary["etl"] = s1 | {"seconds": round(time.perf_counter() - t, 1),
                               "raw_bytes": sum(_dir_bytes(d) for d in dirs),
                               "parquet_bytes": _dir_bytes(uri["xs_long"])}
        summary["rows_per_temperature"] = {
            str(r["temperature_k"]): r["count"] for r in
            spark.read.parquet(uri["xs_long"]).groupBy("temperature_k").count().orderBy("temperature_k").collect()}
        t = time.perf_counter()
        s2 = grid.resample_long(spark, uri["xs_long"], uri["xs_wide"], grid.Grid(n=a.n_grid, mode="average"),
                                out / "xs_wide_grid.json")
        summary["grid"] = s2 | {"seconds": round(time.perf_counter() - t, 1),
                                "parquet_bytes": _dir_bytes(uri["xs_wide"])}
        summary_path.write_text(json.dumps(summary, indent=1))
        log.info("stages 1-2: %s", {k: summary[k] for k in ("etl", "grid")})
    E = grid.Grid.load(out / "xs_wide_grid.json").energies
    tk = sorted(r[0] for r in spark.read.parquet(uri["xs_wide"]).select("temperature_k").distinct().collect())
    raw_by_t = {T: dirs[0] for T in tk}              # only ν̄ is read from it: temperature independent
    ref_t = min(tk, key=lambda T: abs(T - float(a.ref.removesuffix("K"))))
    t = time.perf_counter()
    summary["analysis"] = analyse(spark, uri["xs_wide"], E, tk, raw_by_t, ref_t, a.k)
    summary["analysis"]["seconds"] = round(time.perf_counter() - t, 1)
    summary_path.write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in summary if k != "uris"}, indent=1))


if __name__ == "__main__":
    main()
