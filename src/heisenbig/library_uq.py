"""Stage 3c — library-wide UQ: every curve that has an ENDF covariance, full space vs latent.

The reactor k_inf is one scalar, and the evaluated covariances are already a coarse group
representation, so a single-QoI study cannot show whether a latent space is a useful UQ
representation. This stage tests it on the whole library instead:

* **QoIs**: for every curve (nuclide, MT ∈ {1, 2, 18, 102}) the flux-weighted 3-group
  cross sections, thermal (< 0.625 eV), resonance (0.625 eV–0.1 MeV) and fast (> 0.1 MeV),
  with the stage-3 reference flux. That makes 1,758 × 3 outputs on POINT2025.
* **Prior**: each nuclide's own MF=33 relative covariances for those MTs, including the
  cross-MT blocks within the material (``covariance.build_prior``). Cross-material blocks are
  not used. Rows without usable covariance data stay unperturbed and are reported as
  uncovered: no MF=33 section, only derived (NC) subsections, or only LB=0.
* **Methods** (paired: the same log-normal draws for every method):
  - ``full`` applies the group multipliers to the curve;
  - ``<compressor>`` encodes the perturbed curve, decodes it, and adds the decoded change
    to the original curve (anchored, as ``uq``'s ``latent_*_anchored``).
* **Verdict per QoI**: the compressor *reproduces* it when corr(ΔQ_latent, ΔQ_full) ≥
  ``corr_min`` and |std_latent / std_full − 1| ≤ ``std_tol``. QoIs whose full-space
  relative std is below ``min_rel_std`` are excluded as not uncertain.

The full-space QoIs are linear in the multipliers, and the log-normal draws reproduce
Cov(m) = C exactly. The MC std of ``full`` must therefore equal the sandwich std √(sᵀCs),
which is stored per QoI as a check.

Distribution: ``xs_wide`` is grouped by nuclide (``applyInPandas``). Each task reads that
nuclide's ENDF file, builds its prior, samples, and runs the broadcast compressors. A failing
nuclide produces an error row; the job continues.

    python -m heisenbig.library_uq --run data/processed/point2025-293.6K [--n-samples 300]
"""
from __future__ import annotations

import argparse
import json
import logging
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from heisenbig import covariance, uq

log = logging.getLogger(__name__)

QOI_EDGES = (0.0, 0.625, 1e5, np.inf)
QOI_NAMES = ("thermal", "resonance", "fast")
MTS = (1, 2, 18, 102)


@dataclass
class LibraryUQConfig:
    n_samples: int = 300
    batch: int = 50                  # samples per vectorised step inside a task
    seed: int = 42
    corr_min: float = 0.9
    std_tol: float = 0.10
    min_rel_std: float = 1e-4        # full-space rel. std below this → QoI not uncertain, excluded
    partitions: int = 16             # concurrent tasks (PCA only)
    torch_partitions: int = 4        # concurrent tasks when a torch model is broadcast (memory)


def qoi_weights(energies: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """W [G, N]: row g gives the flux-weighted average over group g (Q = σ @ W.T)."""
    base = phi * uq.trapz_weights(energies)
    W = np.zeros((len(QOI_NAMES), len(energies)))
    for g in range(len(QOI_NAMES)):
        m = (energies >= QOI_EDGES[g]) & (energies < QOI_EDGES[g + 1])
        W[g, m] = base[m] / base[m].sum()
    return W


def _sandwich_std(prior, gidx, xs_row: np.ndarray, W: np.ndarray, i: int, q0: np.ndarray) -> np.ndarray:
    """First-order relative std of each group QoI of parameter i (QoI linear in m)."""
    o = prior.offsets
    C = prior.cov[o[i]:o[i + 1], o[i]:o[i + 1]]
    out = np.full(len(q0), np.nan)
    ok = gidx >= 0
    for g in range(len(q0)):
        if q0[g] <= 0:
            continue
        s = np.zeros(o[i + 1] - o[i])
        np.add.at(s, gidx[ok] - o[i], xs_row[ok] * W[g, ok] / q0[g])
        out[g] = np.sqrt(max(s @ C @ s, 0.0))
    return out


def nuclide_task(nuclide: str, mts: list[int], rows: np.ndarray, ctx: dict) -> list[dict]:
    """One nuclide → stat records [(mt, qoi, method) …] (see module doc)."""
    t0 = time.perf_counter()
    W, cfg = ctx["W"], LibraryUQConfig(**ctx["cfg"])
    q0 = rows @ W.T                                                  # [R, G]
    base = [{"nuclide": nuclide, "mt": int(mt), "qoi": QOI_NAMES[g], "nominal": float(q0[r, g]),
             "in_train": bool(ctx["in_train"].get((nuclide, int(mt)), False))}
            for r, mt in enumerate(mts) for g in range(len(QOI_NAMES))]
    try:
        prior = covariance.build_prior(ctx["cov_dir"], [(nuclide, mt) for mt in mts], ())
    except Exception as exc:                                          # no file / unparseable
        return [b | {"method": "full", "has_cov": False, "cov_status": "error",
                     "error": f"{type(exc).__name__}: {exc}"[:300]} for b in base]
    o, d = prior.offsets, np.diag(prior.cov)
    has_cov = [bool(d[o[i]:o[i + 1]].max(initial=0.0) > 0) for i in range(len(mts))]
    bad = {x["param"] for x in prior.info["invalid"]}
    status = ["ok" if h else "invalid" if f"{nuclide}/MT{mt}" in bad else "none"
              for h, mt in zip(has_cov, mts)]
    if not any(has_cov):
        return [b | {"method": "full", "has_cov": False, "cov_status": status[i // len(QOI_NAMES)], "error": None}
                for i, b in enumerate(base)]

    mu, L = prior.lognormal()
    L = L[:, np.abs(L).max(axis=0) > 0]
    gidx = prior.grid_index(ctx["energies"])
    models = ctx["models"]
    if any(hasattr(m, "net") for m in models.values()):
        import torch
        torch.set_num_threads(1)
    recs = {name: m.decode(m.encode(rows)) for name, m in models.items()}
    rng = np.random.default_rng([cfg.seed, zlib.crc32(nuclide.encode())])
    Q = {name: [] for name in ["full", *models]}
    R = len(mts)
    for start in range(0, cfg.n_samples, cfg.batch):
        b = min(cfg.batch, cfg.n_samples - start)
        m = np.exp(mu + rng.standard_normal((b, L.shape[1])) @ L.T)  # [b, D]
        xs = np.repeat(rows[None], b, axis=0)
        for i in range(R):
            xs[:, i, :] *= np.where(gidx[i] >= 0, m[:, gidx[i]], 1.0)
        Q["full"].append(xs @ W.T)
        for name, model in models.items():
            dec = model.decode(model.encode(xs.reshape(b * R, -1))).reshape(b, R, -1)
            Q[name].append(uq.anchor_to_original(dec, recs[name], rows) @ W.T)
    Q = {k: np.concatenate(v) for k, v in Q.items()}                 # [S, R, G]
    sw = [_sandwich_std(prior, gidx[i], rows[i], W, i, q0[i]) for i in range(R)]
    seconds = time.perf_counter() - t0

    out = []
    for r in range(R):
        for g in range(len(QOI_NAMES)):
            rec = base[r * len(QOI_NAMES) + g] | {"has_cov": has_cov[r], "cov_status": status[r], "error": None}
            f = Q["full"][:, r, g]
            df = f - f.mean()
            out.append(rec | {"method": "full", "mean": float(f.mean()), "std": float(f.std(ddof=1)),
                              "sandwich_rel_std": float(sw[r][g]), "seconds": seconds})
            for name in models:
                x = Q[name][:, r, g]
                dx = x - x.mean()
                den = np.sqrt((dx @ dx) * (df @ df))
                out.append(rec | {"method": name, "mean": float(x.mean()), "std": float(x.std(ddof=1)),
                                  "corr": float(dx @ df / den) if den > 0 else np.nan,
                                  "slope": float(dx @ df / (df @ df)) if df @ df > 0 else np.nan})
    return out


SCHEMA = ("nuclide string, mt int, qoi string, method string, nominal double, mean double, std double, "
          "sandwich_rel_std double, corr double, slope double, has_cov boolean, cov_status string, in_train boolean, "
          "seconds double, error string")


def _to_frame(records: list[dict]) -> pd.DataFrame:
    cols = [c.split()[0] for c in SCHEMA.split(", ")]
    df = pd.DataFrame(records).reindex(columns=cols)
    for c in ("mean", "std", "sandwich_rel_std", "corr", "slope", "seconds"):
        df[c] = df[c].astype(float)
    df["error"] = df["error"].astype(object).where(df["error"].notna(), None)
    return df


def run_library_uq(spark, wide_uri: str, energies: np.ndarray, models: dict, cov_dir: str,
                   in_train: dict, out_uri: str, summary_path: str | Path,
                   cfg: LibraryUQConfig = LibraryUQConfig(), nuclides=None) -> dict:
    phi = uq.reference_flux(energies)
    ctx = {"W": qoi_weights(energies, phi), "energies": energies, "cov_dir": str(cov_dir),
           "models": models, "in_train": in_train,
           "cfg": asdict(cfg)}       # plain dict: the class may live in __main__ (python -m)
    heavy = any(hasattr(m, "net") for m in models.values())
    n_parts = cfg.torch_partitions if heavy else cfg.partitions
    bc = spark.sparkContext.broadcast(ctx)

    def per_nuclide(pdf: pd.DataFrame) -> pd.DataFrame:
        pdf = pdf.sort_values("mt")
        rows = np.vstack(pdf["xs"].to_numpy())
        return _to_frame(nuclide_task(pdf["nuclide"].iloc[0], pdf["mt"].tolist(), rows, bc.value))

    t0 = time.perf_counter()
    old = spark.conf.get("spark.sql.shuffle.partitions")
    spark.conf.set("spark.sql.shuffle.partitions", str(n_parts))   # bounds concurrent tasks
    try:
        df = spark.read.parquet(wide_uri).where(f"mt in ({','.join(map(str, MTS))})")
        if nuclides:
            df = df.where(df.nuclide.isin(list(nuclides)))
        (df.select("nuclide", "mt", "xs").groupBy("nuclide").applyInPandas(per_nuclide, SCHEMA)
              .write.mode("overwrite").parquet(out_uri))
    finally:
        spark.conf.set("spark.sql.shuffle.partitions", old)
        bc.unpersist()
    seconds = time.perf_counter() - t0
    stats = spark.read.parquet(out_uri).toPandas()
    summary = summarize(stats, cfg, list(models)) | {
        "seconds": round(seconds, 1), "config": asdict(cfg), "qoi_groups_ev": list(QOI_EDGES),
        "models": {n: int(m.k) for n, m in models.items()}, "n_grid": int(len(energies))}
    Path(summary_path).write_text(json.dumps(summary, indent=1, default=float))
    return summary


def verdicts(stats: pd.DataFrame, cfg: LibraryUQConfig) -> pd.DataFrame:
    """One row per uncertain QoI × compressor, with full-space std and pass/fail."""
    full = stats[stats.method == "full"].set_index(["nuclide", "mt", "qoi"])
    full = full[full.has_cov & (full.nominal > 0) & (full["std"] / full.nominal > cfg.min_rel_std)]
    lat = stats[stats.method != "full"].set_index(["nuclide", "mt", "qoi"])
    v = lat.join(full[["std", "sandwich_rel_std"]], rsuffix="_full", how="inner")
    v["std_ratio"] = v["std"] / v["std_full"]
    v["full_rel_std"] = v["std_full"] / full.loc[v.index, "nominal"].to_numpy()
    v["pass"] = (v["corr"] >= cfg.corr_min) & ((v["std_ratio"] - 1).abs() <= cfg.std_tol)
    return v.reset_index()


def summarize(stats: pd.DataFrame, cfg: LibraryUQConfig, names: list[str]) -> dict:
    full = stats[stats.method == "full"]
    curves = full.drop_duplicates(["nuclide", "mt"])
    cov = curves[curves.has_cov]
    v = verdicts(stats, cfg)
    unc = full[full.has_cov & (full.nominal > 0) & (full["std"] / full.nominal > cfg.min_rel_std)]
    mc_vs_sw = (unc["std"] / unc.nominal) / unc.sandwich_rel_std - 1
    out = {
        "curves": int(len(curves)), "nuclides": int(curves.nuclide.nunique()),
        "curves_with_cov": {"total": int(len(cov)), **{f"MT{mt}": int((cov.mt == mt).sum()) for mt in MTS}},
        "nuclides_with_cov": int(cov.nuclide.nunique()),
        "curves_by_cov_status": {k: int(v) for k, v in curves.cov_status.value_counts().items()},
        "invalid_examples": curves[curves.cov_status == "invalid"][["nuclide", "mt"]].head(10)
                            .apply(lambda r: f"{r.nuclide}/MT{r.mt}", axis=1).tolist(),
        "errors": int(full.error.notna().drop_duplicates().sum()),
        "error_examples": full[full.error.notna()].drop_duplicates("nuclide")[["nuclide", "error"]]
                          .head(5).to_dict("records"),
        "uncertain_qois": int(len(unc)),
        "full_mc_vs_sandwich": {"median_abs_rel_diff": float(mc_vs_sw.abs().median()),
                                "p95_abs_rel_diff": float(mc_vs_sw.abs().quantile(.95))},
        "full_rel_std_percentiles": {q: float(unc["std"].div(unc.nominal).quantile(q / 100)) for q in (5, 50, 95)},
        "criteria": {"corr_min": cfg.corr_min, "std_tol": cfg.std_tol, "min_rel_std": cfg.min_rel_std},
        "compressors": {},
    }
    for name in names:
        d = v[v.method == name]
        out["compressors"][name] = {
            "pass_fraction": float(d["pass"].mean()),
            "median_corr": float(d["corr"].median()), "median_std_ratio": float(d.std_ratio.median()),
            "by_mt": {f"MT{mt}": float(d[d.mt == mt]["pass"].mean()) for mt in MTS if (d.mt == mt).any()},
            "by_qoi": {q: float(d[d.qoi == q]["pass"].mean()) for q in QOI_NAMES if (d.qoi == q).any()},
            "by_split": {k: float(d[d.in_train == t]["pass"].mean())
                         for k, t in (("train", True), ("held_out", False)) if (d.in_train == t).any()},
        }
    return out


def main(argv=None):
    from heisenbig import compress, grid
    from heisenbig.spark import get_spark

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="pipeline output dir (with run_summary.json, models/)")
    ap.add_argument("--cov-dir", default="data/raw/endf-b8.1/neutrons")
    ap.add_argument("--n-samples", type=int, default=300)
    ap.add_argument("--compressors", nargs="*", default=["pca", "pca_split", "ae"],
                    help="pca = pipeline model (fit on all rows), pca_split = same k refit on the "
                         "training split only, ae = pipeline autoencoder (training split)")
    ap.add_argument("--nuclides", nargs="*", help="limit to these nuclides (testing)")
    ap.add_argument("--seed", type=int, default=42, help="MC seed")
    ap.add_argument("--split-seed", type=int, default=0,
                    help="train/held-out split for pca_split and the in_train flag (the pipeline AE used 0)")
    ap.add_argument("--tag", default="", help="suffix for the outputs (library_uq<tag>, library_uq_summary<tag>.json)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    run = Path(a.run)
    rs = json.loads((run / "run_summary.json").read_text())
    spark = get_spark(hdfs=rs.get("hdfs", False))
    wide_uri = rs["uris"]["xs_wide"]
    E = grid.Grid.load(run / "xs_wide_grid.json").energies
    meta, X = grid.load_wide(spark, wide_uri)
    tr, _ = compress.train_val_split(meta["nuclide"].to_numpy(), seed=a.split_seed,
                                     force_train=list(uq.DEFAULT_DENSITIES))
    if "ae" in a.compressors and a.split_seed != 0:
        log.warning("the pipeline AE was trained on split seed 0; its in_train flags use split %d", a.split_seed)
    in_train = {(n, int(mt)): False for n, mt in zip(meta.nuclide, meta.mt)}
    in_train.update({(meta.nuclide.iloc[i], int(meta.mt.iloc[i])): True for i in tr})
    pca = compress.PCACompressor.load(run / "models" / "pca.joblib")
    models = {}
    for name in a.compressors:
        if name == "pca":
            models[name] = pca
        elif name == "pca_split":
            models[name] = compress.PCACompressor(k=pca.k, k_max=pca.k).fit(X[tr])
        elif name == "ae":
            from heisenbig.autoencoder import AECompressor
            models[name] = AECompressor.load(run / "models" / "ae.pt")
        else:
            raise SystemExit(f"unknown compressor {name}")
    del X
    out_uri = rs["uris"]["xs_wide"].rsplit("/", 1)[0] + f"/library_uq{a.tag}"
    cfg = LibraryUQConfig(n_samples=a.n_samples, seed=a.seed)
    s = run_library_uq(spark, wide_uri, E, models, a.cov_dir, in_train, out_uri,
                       run / f"library_uq_summary{a.tag}.json", cfg, nuclides=a.nuclides)
    s["split_seed"] = a.split_seed
    (run / f"library_uq_summary{a.tag}.json").write_text(json.dumps(s, indent=1, default=float))
    print(json.dumps(s, indent=1, default=float))


if __name__ == "__main__":
    main()
