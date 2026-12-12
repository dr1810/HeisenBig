"""ENDF covariance prior (heisenbig.covariance) and its use in stage 3 (--prior mf33)."""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from heisenbig import compress, covariance as cv, grid, uq

DATA = Path(os.environ.get("HEISENBIG_DATA", "data"))
RAW = DATA / "raw/endf-b8.1/neutrons"
needs_endf = pytest.mark.skipif(not (RAW / "n-092_U_235.endf").exists(),
                                reason="run scripts/download_endf.sh first")


def test_expand_onto_refined_grid_is_exact():
    re_, ce = np.array([1.0, 10.0, 100.0]), np.array([1.0, 100.0])
    F = np.array([[0.01], [0.04]])
    tr, tc = np.array([1.0, 3.0, 10.0, 30.0, 100.0, 1e3]), np.array([1.0, 50.0, 100.0])
    B = cv._expand(re_, ce, F, tr, tc)
    assert B.shape == (5, 2)
    np.testing.assert_allclose(B, [[.01, .01], [.01, .01], [.04, .04], [.04, .04], [0, 0]])


def _toy_prior(cov):
    """Two parameters (U235 MT18, U235 MT102), two groups each, split at 1 eV."""
    e = np.array([1e-5, 1.0, 2e7])
    return cv.Prior([("U235", 18), ("U235", 102)], [e, e], np.asarray(cov, float),
                    {"params": ["U235/MT18", "U235/MT102"]})


def test_lb8_variance_scales_with_group_width():
    """ENDF-6 LB=8: a group of width ΔE_g inside interval k gets F_k·ΔE_k/ΔE_g, uncorrelated."""
    e, f = np.array([1.0, 3.0, 5.0]), np.array([0.01, 0.04])
    B = cv._expand_lb8(e, f, np.array([1.0, 2.0, 3.0, 5.0]))
    np.testing.assert_allclose(B, np.diag([0.01 * 2 / 1, 0.01 * 2 / 1, 0.04 * 2 / 2]))


def test_lognormal_sampling_reproduces_relative_covariance():
    C = np.array([[4e-4, 2e-4, 0, -1e-4], [2e-4, 9e-4, 0, 0], [0, 0, 1e-2, 0], [-1e-4, 0, 0, 2.5e-3]])
    mu, L = _toy_prior(C).lognormal()
    m = np.exp(mu + np.random.default_rng(0).standard_normal((400_000, L.shape[1])) @ L.T)
    np.testing.assert_allclose(m.mean(0), 1.0, atol=1e-3)            # unbiased multipliers
    np.testing.assert_allclose(np.cov(m.T), C, atol=2e-5)


def test_mf33_mc_matches_sandwich_rule():
    """Paired MC with a physical prior: full-space std equals the first-order SᵀCS, and
    a lossless compressor carries every sample (corr 1, slope 1)."""
    e = grid.Grid(n=80).energies
    xs = np.vstack([np.full(80, 2.0), np.full(80, 1.0)])
    xs[:, e < 1.0] *= 3.0
    C = np.array([[1e-4, 0, 3e-5, 0], [0, 4e-4, 0, 0], [3e-5, 0, 2.5e-3, 0], [0, 0, 0, 9e-4]])
    prior = _toy_prior(C)
    rows, nu, dens = [("U235", 18), ("U235", 102)], {"U235": np.full(80, 2.4)}, {"U235": 1.0}
    w = uq.collapse_weights(e, np.ones_like(e))
    S = cv.kinf_sensitivities(prior, e, xs, rows, nu, dens, w)
    sw = cv.sandwich(prior, S)
    mu, L = prior.lognormal()
    pmap = [(0, prior.grid_index(e)[0]), (1, prior.grid_index(e)[1])]
    train = np.vstack([xs * f for f in (1.0, 1.3, 0.8, 1.1)])
    train[:, e < 1.0] *= np.array([1.0, 0.7, 1.4, 1.2, 0.9, 1.1, 1.3, 0.6])[:, None]
    model = compress.PCACompressor(k=4, k_max=4).fit(train)
    z0 = model.encode(xs)
    ctx = {"rows": rows, "nu": nu, "densities": dens, "w": w, "batch_size": 500, "n_samples": 4000,
           "seed": 3, "xs_orig": xs, "prior_mu": mu, "prior_L": L, "prior_map": pmap,
           "model": model, "z0": z0, "xs_rec": model.decode(z0)}
    full = np.array([r[2] for b in range(8) for r in uq.run_batch(b, ctx, "full")])
    lat = np.array([r[2] for b in range(8) for r in uq.run_batch(b, ctx | {"anchor": True}, "latent_pca_anchored")])
    k0 = float(uq._fom_from_rows(xs[None], ctx)[0])
    assert full.std() / k0 == pytest.approx(sw["rel_std"], rel=0.05)
    assert abs(full.mean() - k0) < 4 * full.std() / np.sqrt(full.size)  # E[m] = 1 → centred on k0
    # piecewise-constant 2-group perturbations of 2 rows lie in the span of this PCA
    assert np.corrcoef(full, lat)[0, 1] > 0.999
    assert sw["contributions_rel_var"]["U235/MT102"] > sw["contributions_rel_var"]["U235/MT18"]


@needs_endf
def test_parser_reads_full_lb1_records():
    """endf 0.1.12 drops the last pairs of LB 0-4 records; ours keeps all NP pairs."""
    from heisenbig.etl import read_material

    mat = read_material(RAW / "n-092_U_235.endf")
    subs = cv._parse_section(mat.section_text[31, 456])
    lb1 = [b for s in subs for b in s["blocks"] if not b[3] and np.count_nonzero(b[2] - np.diag(np.diag(b[2]))) == 0
           and b[2].shape[0] > 2]
    assert lb1 and lb1[0][0].size == 30 and lb1[0][2].shape == (29, 29)


@needs_endf
def test_build_prior_for_reactor_rows():
    rows = [("U235", 18), ("U235", 102), ("U238", 18), ("U238", 102), ("H1", 102), ("O16", 102)]
    prior = cv.build_prior(RAW, rows)
    assert prior.info["missing"] == [] and prior.cov.shape[0] == sum(prior.info["groups"])
    assert "U235/18~U238/18" in prior.info["blocks"]                 # cross-material block used
    assert np.linalg.eigvalsh(prior.cov).min() > -1e-12              # PSD after repair
    e, s = prior.rel_std(("U235", 18))
    thermal = s[np.searchsorted(e, 0.0253, side="right") - 1]
    assert 0.002 < thermal < 0.01                                     # U-235 thermal σf known to ~0.5 %
    e, s = prior.rel_std(("U235", "nu"))
    assert 0.002 < s[np.searchsorted(e, 0.0253, side="right") - 1] < 0.01


@needs_endf
def test_quick_end_to_end_with_mf33_prior(tmp_path):
    from heisenbig import pipeline

    out = tmp_path / "out"
    cfg = uq.UQConfig(n_samples=60, batch_size=30, prior="mf33", cov_dir=str(RAW))
    s = pipeline.run(str(RAW), str(out), nuclides=["U235", "U238", "H1", "O16"], n_grid=200,
                     n_samples=60, uq_cfg=cfg)
    summ = json.loads((out / "uq_summary_mf33.json").read_text())
    assert (out / "uq/samples_mf33").exists() and not (out / "uq_summary.json").exists()
    assert set(s["stages"]["3_uq_mf33"]["mc"]) == {"full", "latent_pca", "latent_pca_anchored"}
    assert summ["prior"]["sandwich"]["rel_std"] > 0
    assert -1 <= summ["mc"]["latent_pca_anchored"]["paired_with_full"]["corr"] <= 1


# ---------------------------------------------------------------------------
# shape-sensitive figure of merit (fom="shielded")
# ---------------------------------------------------------------------------
def _shield_ctx(e, xs, tot, fom):
    phi = np.ones_like(e) / e
    return {"rows": [("U235", 18), ("U238", 102)], "nu": {"U235": 2.4}, "densities": {"U235": 1e-3, "U238": 2e-2, "H1": 4e-2},
            "w": uq.collapse_weights(e, phi), "fom": fom, "energies": e, "phi_dE": phi * uq.trapz_weights(e),
            "sigma_p": {"U235": 10.0, "U238": 10.0}, "tot_base": tot, "xs_base": xs}


def test_shielded_fom_sees_resonance_shape_not_only_integral():
    """Same flux-weighted ⟨σc⟩ for U-238, once as a narrow tall resonance and once smeared:
    infinite dilution cannot tell them apart, self-shielding can."""
    e = np.logspace(-2, 5, 4000)
    w = uq.collapse_weights(e, np.ones_like(e) / e)
    peak = np.where(np.abs(np.log(e / 30.0)) < 0.01, 5000.0, 0.0) + 0.5
    flat = np.where(np.abs(np.log(e / 30.0)) < 0.5, 1.0, 0.0)
    flat = 0.5 + flat * ((peak - 0.5) @ w) / (flat @ w)              # equal ⟨σc⟩ under dilute weights
    sf = np.full_like(e, 50.0)
    out = {}
    for name, sc in (("peak", peak), ("flat", flat)):
        xs = np.vstack([sf, sc])
        tot = {"U235": sf + 10.0, "U238": sc + 10.0, "H1": np.full_like(e, 20.0)}
        out[name] = {f: float(uq._fom_from_rows(xs[None], _shield_ctx(e, xs, tot, f))[0]) for f in ("dilute", "shielded")}
    assert out["peak"]["dilute"] == pytest.approx(out["flat"]["dilute"], rel=1e-9)
    assert out["peak"]["shielded"] > out["flat"]["shielded"] * 1.05     # the tall peak shields itself
    assert out["peak"]["shielded"] > out["peak"]["dilute"]


def test_shielding_factor_is_one_between_resonances():
    e = np.logspace(-3, 7, 500)
    dens, sp = {"U238": 1e-2, "H1": 4e-2}, {"U238": 10.0}
    tot = {"U238": np.full_like(e, 10.0), "H1": np.full_like(e, 20.0)}
    np.testing.assert_allclose(uq.shielding_factor(e, tot, dens, sp), 1.0)
    tot["U238"] = tot["U238"] + np.where(np.abs(e - 100) < 5, 1e4, 0.0)
    f = uq.shielding_factor(e, tot, dens, sp)
    assert f[np.abs(e - 100) < 5].max() < 0.01 and f[e < 0.6].min() == 1.0


def test_numeric_sensitivities_match_analytic_for_dilute_fom():
    e = grid.Grid(n=80).energies
    xs = np.vstack([np.full(80, 2.0), np.full(80, 1.0)])
    xs[:, e < 1.0] *= 3.0
    prior = _toy_prior(np.diag([1e-4, 4e-4, 2.5e-3, 9e-4]))
    rows, nu, dens = [("U235", 18), ("U235", 102)], {"U235": np.full(80, 2.4)}, {"U235": 1.0}
    w = uq.collapse_weights(e, np.ones_like(e))
    ctx = {"rows": rows, "nu": nu, "densities": dens, "w": w, "xs_orig": xs,
           "prior_map": [(0, prior.grid_index(e)[0]), (1, prior.grid_index(e)[1])]}
    np.testing.assert_allclose(uq.fom_sensitivities(ctx, 4),
                               cv.kinf_sensitivities(prior, e, xs, rows, nu, dens, w), rtol=1e-5, atol=1e-9)


@pytest.mark.skipif(not (DATA / "raw/point2025/293.6K/ZA092238").exists(), reason="run scripts/download_point2025.sh first")
def test_point2025_shielded_fom_with_mf33_prior(tmp_path):
    from heisenbig import pipeline

    out = tmp_path / "out"
    cfg = uq.UQConfig(n_samples=40, batch_size=20, prior="mf33", cov_dir=str(RAW), fom="shielded")
    s = pipeline.run(str(DATA / "raw/point2025/293.6K"), str(out), nuclides=["U235", "U238", "H1", "O16"],
                     n_grid=2000, n_samples=40, uq_cfg=cfg, grid_mode="average")
    summ = json.loads((out / "uq_summary_mf33_shielded.json").read_text())
    # self-shielding removes most U-238 resonance capture → k_inf rises well above infinite dilution
    assert summ["k_inf_nominal_original"] > summ["k_inf_nominal_original_dilute"] + 0.2
    assert 0 < summ["prior"]["sandwich"]["rel_std"] < 0.02
    assert s["stages"]["3_uq_mf33_shielded"]["fom"] == "shielded"


# ---------------------------------------------------------------------------
# library-wide UQ (heisenbig.library_uq)
# ---------------------------------------------------------------------------
class _IdentityCompressor:
    """Lossless 'compressor' (features in, features out) for checking the latent path."""
    k = 1

    def encode(self, xs):
        return compress.to_features(xs)

    def decode(self, z):
        return compress.from_features(z)


def test_qoi_weights_average_within_groups():
    from heisenbig import library_uq as lu

    e = grid.Grid(n=300).energies
    W = lu.qoi_weights(e, uq.reference_flux(e))
    np.testing.assert_allclose(W.sum(1), 1.0)
    np.testing.assert_allclose(np.full(300, 7.0) @ W.T, 7.0)          # constant σ → same in every group
    assert (W > 0).sum(0).max() == 1                                   # groups do not overlap


@needs_endf
def test_library_task_full_matches_sandwich_and_lossless_latent_is_exact():
    from heisenbig import library_uq as lu

    e = grid.Grid(n=400).energies
    rows = np.vstack([np.full(400, 20.0), np.full(400, 0.3) / np.sqrt(e / 0.0253)])   # H-1 MT2, MT102 (1/v)
    cfg = lu.LibraryUQConfig(n_samples=3000, batch=500)
    ctx = {"W": lu.qoi_weights(e, uq.reference_flux(e)), "energies": e, "cov_dir": str(RAW),
           "models": {"id": _IdentityCompressor()}, "in_train": {}, "cfg": asdict(cfg)}
    recs = lu.nuclide_task("H1", [2, 102], rows, ctx)
    df = pd.DataFrame(recs)
    full = df[df.method == "full"]
    assert full.cov_status.eq("ok").all()
    rel = full["std"] / full.nominal
    np.testing.assert_allclose(rel, full.sandwich_rel_std, rtol=0.08)    # 3000 samples: ~1.3 % noise
    lat = df[df.method == "id"]
    assert lat["corr"].min() > 0.999999 and np.allclose(lat["std"].to_numpy(), full["std"].to_numpy(), rtol=1e-6)


@needs_endf
def test_grossly_invalid_covariance_is_left_unperturbed():
    prior = cv.build_prior(RAW, [("O16", 2), ("O16", 102)], ())
    assert [x["param"] for x in prior.info["invalid"]] == ["O16/MT2"]
    e, s = prior.rel_std(("O16", 2))
    assert not s.any() and prior.rel_std(("O16", 102))[1].max() > 0


# ---------------------------------------------------------------------------
# energy-resolved sensitivity (heisenbig.sensitivity)
# ---------------------------------------------------------------------------
def _sens_ctx():
    e = grid.Grid(n=400).energies
    xs = np.vstack([np.full(400, 50.0) / np.sqrt(e / 0.0253) + 1.0, np.full(400, 2.0)])
    return e, {"rows": [("U235", 18), ("U238", 102)], "nu": {"U235": np.full(400, 2.43)},
               "densities": {"U235": 1e-3, "U238": 2e-2}, "w": uq.collapse_weights(e, uq.reference_flux(e)),
               "xs_orig": xs}


def test_energy_bins_cover_the_grid_once():
    from heisenbig import sensitivity as sn

    e = grid.Grid(n=400).energies
    bins = sn.energy_bins(e, 37)
    covered = np.concatenate([np.arange(i0, i1) for i0, i1, *_ in bins])
    np.testing.assert_array_equal(covered, np.arange(400))


def test_bin_sensitivities_add_up_and_lossless_latent_matches():
    from heisenbig import sensitivity as sn

    e, ctx = _sens_ctx()
    bins = sn.energy_bins(e, 40)
    recs = pd.DataFrame(sn.response(ctx, {"id": _IdentityCompressor()}, 0, bins, 0.005)
                        + sn.response(ctx, {}, ("nu", "U235"), bins, 0.005))
    full, lat = (recs[(recs.param == "U235/MT18") & (recs.method == m)].s.to_numpy() for m in ("full", "id"))
    np.testing.assert_allclose(lat, full, rtol=1e-6, atol=1e-9)
    # one-group k_inf: ln k = ln(νΣf) − ln(Σf + Σc) → whole-row sensitivities are analytic
    w = ctx["w"]; sf = ctx["xs_orig"][0] @ w; sc = ctx["xs_orig"][1] @ w
    a, b = 1e-3 * sf, 2e-2 * sc
    assert full.sum() == pytest.approx(1 - a / (a + b), rel=2e-3)
    assert recs[recs.param == "U235/nu"].s.sum() == pytest.approx(1.0, rel=3e-3)


# ---------------------------------------------------------------------------
# scale-up: several POINT2025 temperatures in one run (heisenbig.multitemp)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not (DATA / "raw/point2025/600K/ZA092238").exists()
                    or not (DATA / "raw/point2025/293.6K/ZA092238").exists(),
                    reason="run scripts/download_point2025.sh 293.6K 600K first")
def test_multitemp_keeps_temperatures_apart_and_doppler_is_negative(tmp_path):
    from heisenbig import multitemp

    out = tmp_path / "mt"
    multitemp.main(["--temps", "293.6K", "600K", "--out", str(out), "--n-grid", "2000", "--k", "8",
                    "--nuclides", "U235", "U238", "H1", "O16", "Fe56", "Pu239"])
    s = json.loads((out / "multitemp_summary.json").read_text())
    assert s["etl"]["failed"] == 0 and len(s["rows_per_temperature"]) == 2
    assert s["grid"]["rows"] == s["etl"]["curves"] == 2 * 21      # (nuclide, MT, T) curves, 21 per T
    t = s["analysis"]["per_temperature"]
    assert [r["temperature_k"] for r in t] == [293.6, 600.0]
    # Doppler broadening: same integrals (dilute k nearly flat), stronger U-238 absorption when shielded
    d = s["analysis"]["doppler"][0]
    assert d["alpha_shielded_pcm_per_k"] < 0
    assert abs(d["alpha_dilute_pcm_per_k"]) < abs(d["alpha_shielded_pcm_per_k"])


# ---------------------------------------------------------------------------
# slowing-down balance FOM and reactivity coefficients (heisenbig.coefficients)
# ---------------------------------------------------------------------------
def _balance_args(e, absorber_peak=0.0, moderator=4e-2):
    """Toy cell: fissile 1/v absorber + a capture resonance at 30 eV in a non-absorbing moderator."""
    dE = uq.trapz_weights(e)
    sf = 50.0 * np.sqrt(0.0253 / e)
    sc = np.where(np.abs(np.log(e / 30.0)) < 0.02, absorber_peak, 0.0) + 1e-3
    dens = {"U235": 1e-3, "U238": 2e-2, "H1": moderator}
    return dict(energies=e, sig_f={"U235": sf}, sig_c={"U238": sc},
                tot={"U235": sf + 10.0, "U238": sc + 10.0, "H1": np.full_like(e, 20.0)},
                el={"H1": np.full_like(e, 20.0)}, densities=dens, nu={"U235": 2.4},
                sigma_p={"U235": 10.0, "U238": 10.0}, chi=uq.watt(e) * dE, maxw=uq.maxwellian(e) * dE,
                du=np.gradient(np.log(e)))


def test_balance_kinf_without_epithermal_absorption_is_thermal_eta():
    e = grid.Grid(n=3000).energies
    args = _balance_args(e)
    args["sig_f"] = {"U235": np.where(e < uq.E_THERMAL, args["sig_f"]["U235"], 0.0)}
    k = float(uq.balance_kinf(**args))
    th = e < uq.E_THERMAL
    sf, sc, m = args["sig_f"]["U235"][th], args["sig_c"]["U238"][th], args["maxw"][th]
    eta_f = 2.4 * 1e-3 * (sf @ m) / (1e-3 * (sf @ m) + 2e-2 * (sc @ m))
    assert k == pytest.approx(eta_f, rel=1e-3)                  # every neutron reaches thermal


def test_balance_kinf_resonance_escape_depends_on_moderation():
    """A capture resonance costs reactivity; more moderator → better resonance escape."""
    e = grid.Grid(n=3000).energies
    k_none = float(uq.balance_kinf(**_balance_args(e)))
    k_res = float(uq.balance_kinf(**_balance_args(e, absorber_peak=5e3)))
    k_res_more_mod = float(uq.balance_kinf(**_balance_args(e, absorber_peak=5e3, moderator=8e-2)))
    assert k_res < k_none
    assert k_res_more_mod > k_res                                # undermoderated → negative void effect


def test_generic_sensitivities_match_uq_for_row_targets():
    from heisenbig import coefficients as co

    e, ctx = _sens_ctx()
    prior = _toy_prior(np.diag([1e-4, 4e-4, 2.5e-3, 9e-4]))
    prior.params = [("U235", 18), ("U238", 102)]
    pmap = [(0, prior.grid_index(e)[0]), (1, prior.grid_index(e)[1])]
    np.testing.assert_allclose(co.sensitivities(ctx, pmap, 4), uq.fom_sensitivities(ctx | {"prior_map": pmap}, 4),
                               rtol=1e-6, atol=1e-10)


@pytest.mark.skipif(not (DATA / "processed/point2025-multiT/xs_wide").exists(),
                    reason="run heisenbig.multitemp with 293.6K 600K 900K first")
def test_reactivity_coefficients_have_physical_signs(tmp_path):
    from heisenbig import coefficients as co, grid as g
    from heisenbig.spark import get_spark

    spark = get_spark(**{"spark.sql.parquet.columnarReaderBatchSize": "256"})
    multi = DATA / "processed/point2025-multiT"
    E = g.Grid.load(multi / "xs_wide_grid.json").energies
    names = ",".join(f"'{n}'" for n in (*co.FUEL, *co.MODERATOR))
    slices = {T: tuple(x.reset_index(drop=True) if hasattr(x, "reset_index") else x for x in
                       g.load_wide(spark, str(multi / "xs_wide"), f"temperature_k = {T} AND nuclide IN ({names})"))
              for T in (293.6, 600.0, 900.0)}
    cfg = co.CoefConfig(n_samples=40, batch=20, scattering=False)
    s = co.run(spark, slices, E, DATA / "raw/point2025/293.6K", RAW, {}, cfg, tmp_path)
    q = s["quantities"]
    assert q["alpha_D"]["nominal"] < 0 and q["alpha_V"]["nominal"] < 0
    assert 1.2 < s["nominal"]["k"]["ref"] < 1.6
    assert q["alpha_D"]["mc_std"] == pytest.approx(q["alpha_D"]["first_order_std"], rel=0.35)  # 40 samples
