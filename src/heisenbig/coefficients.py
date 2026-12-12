"""How much do nuclear-data uncertainties move the reactivity coefficients?

Reactor safety rests less on k itself than on the *feedback coefficients*. This module
propagates the evaluated covariances (MF=33 σ, MF=31 ν̄; ``heisenbig.covariance``) to two of
them, using the homogenised 4 % UO₂ + water cell of ``uq``:

* Doppler (fuel-temperature) coefficient
  α_D = [ρ(fuel at T_hot) − ρ(fuel at T_ref)] / (T_hot − T_ref)  [pcm/K];
* moderator void coefficient
  α_V = [ρ(water density × (1 − v)) − ρ(nominal)] / (100 v)  [pcm per % void];

with ρ = 1 − 1/k∞. The moderator cross sections stay at ``moderator_t``. The fuel cross sections
come from the multi-temperature run (``heisenbig.multitemp``).

The default figure of merit is ``balance``. A fixed-spectrum FOM gets the *sign* of the void
coefficient wrong, because removing water then only removes H capture (see ``uq``).

Each Monte-Carlo sample applies one draw of group multipliers to every state (the relative
covariances do not depend on temperature), so the coefficients are computed per sample.
Methods:
* ``full``: the multipliers applied to the curves;
* ``pca``: each state's perturbed curve passes through the PCA latent space (encode → decode,
  anchored to that state's original curve).

ν̄ and the moderator elastic cross sections (H-1, O-16 MT2) are not passed through the latent
space. They get the same draw in both methods. Elastic scattering sets the moderating power
ξΣ_s, which drives the void coefficient. A perturbed elastic σ also moves σ_t.

The first-order check uses dρ = (dk/k)/k: the sensitivity of a coefficient is
(S_b/k_b − S_a/k_a)/Δ, with S from ``uq.fom_sensitivities``, and its variance is sᵀCs.

    python -m heisenbig.coefficients --multi data/processed/point2025-multiT \\
        --pca data/processed/point2025-293.6K/models/pca.joblib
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

from heisenbig import covariance, uq

log = logging.getLogger(__name__)

FUEL = ("U235", "U238")
MODERATOR = ("H1", "O16")


@dataclass
class CoefConfig:
    fom: str = "balance"
    fuel_ref: float = 600.0          # K
    fuel_hot: float = 900.0          # K
    moderator_t: float = 293.6       # K, moderator cross sections
    void: float = 0.10               # fractional water-density reduction for α_V
    n_samples: int = 2000
    batch: int = 50
    seed: int = 42
    nubar: bool = True
    scattering: bool = True          # also perturb moderator elastic (MT2) from MF=33


def water_densities(void: float) -> dict:
    """Atom densities with the water density reduced by ``void`` (UO₂ oxygen unchanged)."""
    d = dict(uq.DEFAULT_DENSITIES)
    fuel_o = uq._F_FUEL * 2 * uq._N_U
    d["H1"] *= 1 - void
    d["O16"] = fuel_o + (d["O16"] - fuel_o) * (1 - void)
    return d


def _combine(fuel_slice, mod_slice):
    (mf, Xf), (mm, Xm) = fuel_slice, mod_slice
    fu = mf["nuclide"].isin(FUEL).to_numpy()
    mo = mm["nuclide"].isin(MODERATOR).to_numpy()
    return pd.concat([mf[fu], mm[mo]], ignore_index=True), np.vstack([Xf[fu], Xm[mo]])


def build_states(slices: dict, energies: np.ndarray, raw_dir, cfg: CoefConfig) -> dict:
    """{"ref", "hot", "void"} → FOM contexts sharing the same rows."""
    spec = {"ref": (cfg.fuel_ref, 0.0), "hot": (cfg.fuel_hot, 0.0), "void": (cfg.fuel_ref, cfg.void)}
    states = {}
    for name, (tf, v) in spec.items():
        meta, X = _combine(slices[tf], slices[cfg.moderator_t])
        rows, ctx, _, _ = uq.fom_context(meta, X, energies, raw_dir,
                                         uq.UQConfig(fom=cfg.fom, densities=water_densities(v)))
        states[name] = ctx
    assert len({tuple(c["rows"]) for c in states.values()}) == 1
    return states


def coefficients(k: dict, cfg: CoefConfig) -> dict:
    """k: state → k_inf (scalars or arrays) → α_D [pcm/K], α_V [pcm/%void]."""
    rho = {s: 1.0 - 1.0 / np.asarray(v) for s, v in k.items()}
    return {"alpha_D": 1e5 * (rho["hot"] - rho["ref"]) / (cfg.fuel_hot - cfg.fuel_ref),
            "alpha_V": 1e5 * (rho["void"] - rho["ref"]) / (100 * cfg.void)}


def _draw(rng, prior_mu, prior_L, b):
    return np.exp(prior_mu + rng.standard_normal((b, prior_L.shape[1])) @ prior_L.T)


def _apply(ctx, m, pmap):
    """Group multipliers m [B, D] → (xs [B, R, N], ν̄, ctx with perturbed elastic/total)."""
    xs = np.repeat(ctx["xs_orig"][None], len(m), axis=0)
    nu = {k: np.asarray(v, float) for k, v in ctx["nu"].items()}
    ctx = dict(ctx)
    for target, gi in pmap:
        mult = np.where(gi >= 0, m[:, gi], 1.0)
        if isinstance(target, (int, np.integer)):
            xs[:, target, :] *= mult
        elif target[0] == "nu":
            nu[target[1]] = nu[target[1]][None] * mult
        else:                                            # ("el", nuclide): elastic, and σ_t with it
            n = target[1]
            el = ctx["el_base"][n]
            ctx["el_base"] = ctx["el_base"] | {n: el[None] * mult}
            ctx["tot_base"] = ctx["tot_base"] | {n: ctx["tot_base"][n][None] + el[None] * (mult - 1.0)}
    return xs, nu, ctx


def _k(ctx, m, pmap):
    xs, nu, c = _apply(ctx, m, pmap)
    return uq._fom_from_rows(xs, c, nu)


def sensitivities(ctx, pmap, n_groups: int, eps: float = 1e-3, chunk: int = 64) -> np.ndarray:
    """∂ln k/∂x_d by central differences, for every kind of target (rows, ν̄, elastic)."""
    S = np.zeros(n_groups)
    for start in range(0, n_groups, chunk):
        ds = np.arange(start, min(start + chunk, n_groups))
        lnk = []
        for sign in (1.0, -1.0):
            m = np.ones((len(ds), n_groups))
            m[np.arange(len(ds)), ds] += sign * eps
            lnk.append(np.log(_k(ctx, m, pmap)))
        S[ds] = (lnk[0] - lnk[1]) / (2 * eps)
    return S


def mc_batch(batch_id: int, shared: dict) -> list[dict]:
    """One batch of paired samples → [{sample, method, k_ref, k_hot, k_void}]."""
    cfg = CoefConfig(**shared["cfg"])
    b = min(cfg.batch, cfg.n_samples - batch_id * cfg.batch)
    rng = np.random.default_rng([cfg.seed, 31, batch_id])
    m = _draw(rng, shared["mu"], shared["L"], b)
    out = {meth: {} for meth in ["full", *shared["models"]]}
    for s, ctx in shared["states"].items():
        xs, nu, pctx = _apply(ctx, m, shared["pmap"])
        out["full"][s] = uq._fom_from_rows(xs, pctx, nu)
        R = xs.shape[1]
        for name, model in shared["models"].items():
            rec = model.decode(model.encode(ctx["xs_orig"]))
            dec = model.decode(model.encode(xs.reshape(b * R, -1))).reshape(b, R, -1)
            out[name][s] = uq._fom_from_rows(uq.anchor_to_original(dec, rec, ctx["xs_orig"]), pctx, nu)
    recs = []
    for meth, ks in out.items():
        for i in range(b):
            recs.append({"sample": batch_id * cfg.batch + i, "method": meth,
                         **{f"k_{s}": float(ks[s][i]) for s in ks}})
    return recs


def run(spark, slices: dict, energies: np.ndarray, raw_dir, cov_dir, models: dict, cfg: CoefConfig,
        out_dir: Path) -> dict:
    t0 = time.perf_counter()
    states = build_states(slices, energies, raw_dir, cfg)
    rows = states["ref"]["rows"]
    nominal = {s: float(uq._fom_from_rows(c["xs_orig"][None], c)[0]) for s, c in states.items()}
    scat = [(n, 2) for n in MODERATOR] if cfg.scattering and cfg.fom == "balance" else []
    prior = covariance.build_prior(cov_dir, rows + scat, FUEL if cfg.nubar else ())
    mu, L = prior.lognormal()
    L = L[:, np.abs(L).max(axis=0) > 0]

    def target(p):
        if p[1] == covariance.NU:
            return ("nu", p[0])
        if p in scat:
            return ("el", p[0])
        return rows.index(p)
    pmap = [(target(p), gi) for p, gi in zip(prior.params, prior.grid_index(energies))]

    # first order
    S = {s: sensitivities(c, pmap, prior.offsets[-1]) for s, c in states.items()}
    sens = {"k_ref": S["ref"] * 1e5,     # pcm of Δk/k per unit relative perturbation
            "alpha_D": 1e5 * (S["hot"] / nominal["hot"] - S["ref"] / nominal["ref"]) / (cfg.fuel_hot - cfg.fuel_ref),
            "alpha_V": 1e5 * (S["void"] / nominal["void"] - S["ref"] / nominal["ref"]) / (100 * cfg.void)}
    first = {q: covariance.sandwich(prior, s) for q, s in sens.items()}
    setup_s = time.perf_counter() - t0

    # Monte Carlo on Spark, one task per batch
    t1 = time.perf_counter()
    sc = spark.sparkContext
    bc = sc.broadcast({"cfg": asdict(cfg), "mu": mu, "L": L, "pmap": pmap, "states": states, "models": models})
    n_batches = -(-cfg.n_samples // cfg.batch)
    recs = sc.parallelize(range(n_batches), n_batches).flatMap(lambda i: mc_batch(i, bc.value)).collect()
    bc.unpersist()
    mc_s = time.perf_counter() - t1
    df = pd.DataFrame(recs).sort_values(["method", "sample"])
    co = coefficients({s: df[f"k_{s}"].to_numpy() for s in ("ref", "hot", "void")}, cfg)
    df["alpha_D"], df["alpha_V"] = co["alpha_D"], co["alpha_V"]
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / f"coefficients_{cfg.fom}_samples.parquet")

    nom_c = coefficients(nominal, cfg)
    summary = {"config": asdict(cfg), "rows": [f"{n}/MT{mt}" for n, mt in rows],
               "nominal": {"k": nominal, **{q: float(v) for q, v in nom_c.items()}},
               "prior": {"params": prior.info["params"], "groups": int(prior.offsets[-1]), "rank": int(L.shape[1]),
                         "invalid": prior.info["invalid"]},
               "seconds": {"setup_and_first_order": round(setup_s, 1), "mc": round(mc_s, 1)}, "quantities": {}}
    full = df[df.method == "full"].set_index("sample")
    for q, unit in (("k_ref", "pcm (Δk/k)"), ("alpha_D", "pcm/K"), ("alpha_V", "pcm/%void")):
        f = full[q].to_numpy() if q != "k_ref" else 1e5 * np.log(full["k_ref"].to_numpy())
        fo = first[q]
        r = {"unit": unit, "nominal": float(nominal["ref"]) if q == "k_ref" else float(nom_c[q]),
             "mc_mean": float(np.mean(f)) if q != "k_ref" else float(full["k_ref"].mean()),
             "mc_std": float(np.std(f, ddof=1)), "first_order_std": fo["rel_std"],
             "contributions_var": {k: v for k, v in list(fo["contributions_rel_var"].items())[:8]}}
        for name in models:
            lat = df[df.method == name].set_index("sample").loc[full.index]
            x = lat[q].to_numpy() if q != "k_ref" else 1e5 * np.log(lat["k_ref"].to_numpy())
            dx, dfull = x - x.mean(), f - f.mean()
            r[name] = {"mc_mean": float(lat[q].mean()), "mc_std": float(np.std(x, ddof=1)),
                       "corr": float(np.corrcoef(x, f)[0, 1]), "slope": float(dx @ dfull / (dfull @ dfull)),
                       "std_ratio": float(np.std(x, ddof=1) / np.std(f, ddof=1))}
        summary["quantities"][q] = r
    (out_dir / f"coefficients_{cfg.fom}.json").write_text(json.dumps(summary, indent=1))
    return summary


def main(argv=None):
    from heisenbig import compress, grid
    from heisenbig.spark import get_spark

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--multi", default="data/processed/point2025-multiT", help="multitemp output dir")
    ap.add_argument("--pca", default="data/processed/point2025-293.6K/models/pca.joblib",
                    help="PCA model for the latent method ('' to skip)")
    ap.add_argument("--raw-dir", default="data/raw/point2025/293.6K", help="for ν̄")
    ap.add_argument("--cov-dir", default="data/raw/endf-b8.1/neutrons")
    ap.add_argument("--fom", choices=["balance", "shielded", "dilute"], default="balance")
    ap.add_argument("--n-samples", type=int, default=2000)
    ap.add_argument("--no-nubar", action="store_true")
    ap.add_argument("--no-scattering", action="store_true", help="do not perturb moderator elastic σ")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    cfg = CoefConfig(fom=a.fom, n_samples=a.n_samples, nubar=not a.no_nubar, scattering=not a.no_scattering)
    spark = get_spark("heisenbig-coefficients", **{"spark.sql.parquet.columnarReaderBatchSize": "256"})
    spark.sparkContext.setLogLevel("ERROR")
    multi = Path(a.multi)
    E = grid.Grid.load(multi / "xs_wide_grid.json").energies
    names = ",".join(f"'{n}'" for n in (*FUEL, *MODERATOR))
    slices = {}
    for T in {cfg.fuel_ref, cfg.fuel_hot, cfg.moderator_t}:
        m, X = grid.load_wide(spark, str(multi / "xs_wide"), f"temperature_k = {T} AND nuclide IN ({names})")
        if not len(m):
            raise SystemExit(f"no curves at {T} K in {multi}/xs_wide")
        slices[T] = (m.reset_index(drop=True), X)
    models = {"pca": compress.PCACompressor.load(a.pca)} if a.pca else {}
    tag = ("" if cfg.nubar else "_xs") + ("" if cfg.scattering else "_noscat")
    s = run(spark, slices, E, a.raw_dir, a.cov_dir, models, cfg, multi / f"coefficients{tag}")
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
