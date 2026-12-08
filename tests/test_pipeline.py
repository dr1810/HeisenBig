"""Fast tests for the thin end-to-end pipeline.

    docker compose exec dev pytest -q tests/test_pipeline.py
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest

import endf
from heisenbig import compress, etl, grid, uq

DATA = Path(os.environ.get("HEISENBIG_DATA", "data"))
RAW = DATA / "raw/endf-b8.1/neutrons"
POINT = DATA / "raw/point2025/293.6K"


# --- stage 1/2: interpolation-preserving storage and resampling --------------

def _two_region_tab():
    # region 1 (points 1-3) lin-lin, region 2 (points 3-5) log-log
    return endf.Tabulated1D([1, 10, 100, 1e3, 1e4], [1, 2, 3, 30, 300], breakpoints=[3, 5], interpolation=[2, 5])


def test_tab_arrays_round_trip_preserves_interpolation():
    tab = _two_region_tab()
    back = etl.arrays_to_tab(*etl.tab_to_arrays(tab))
    xs = np.logspace(0, 4, 97)
    np.testing.assert_allclose(back(xs), tab(xs))
    assert list(back.breakpoints) == [3, 5] and list(back.interpolation) == [2, 5]


def test_resample_respects_law_and_zero_outside():
    tab = endf.Tabulated1D([1, 10, 100], [1, 2, 3], breakpoints=[3], interpolation=[5])  # log-log
    e = np.array([0.5, 10 ** 0.5, 100, 200])
    out = grid.resample(tab, e)
    assert out[0] == 0 and out[-1] == 0                  # below / above tabulated range
    assert out[1] == pytest.approx(np.sqrt(2))           # log-log, np.interp would give 1.5
    assert out[2] == pytest.approx(3)


def test_nuclide_name():
    assert etl.nuclide_name("n-092_U_235.endf") == "U235"
    assert etl.nuclide_name("/x/n-095_Am_242m1.endf") == "Am242_m1"
    assert etl.nuclide_name("n-006_C_000.endf") == "C0"


def test_point2025_names_and_source():
    assert etl.nuclide_name("ZA092235") == "U235"
    assert etl.nuclide_name("/x/293.6K/ZA095242.m1") == "Am242_m1"
    assert etl.nuclide_name("ZA001001") == "H1"
    assert etl.file_source("ZA092235") == "point" and etl.file_source("n-092_U_235.endf") == "endf"
    with pytest.raises(ValueError):
        etl.file_source("README")


def test_grid_save_load(tmp_path):
    for g in (grid.Grid(n=50), grid.Grid(n=50, mode="average")):
        g.save(tmp_path / "g.json")
        assert grid.Grid.load(tmp_path / "g.json") == g
    assert len(json.loads((tmp_path / "g.json").read_text())["energies"]) == 50
    e, ed = grid.Grid(n=50).energies, grid.Grid(n=50).edges
    assert len(ed) == 51 and np.all((ed[:-1] <= e) & (e <= ed[1:]))


def test_resample_average_is_exact_for_linlin():
    # lin-lin with a discontinuity at x=2 (3 → 0); bins partly outside [1, 7]
    tab = endf.Tabulated1D([1, 2, 2, 4, 7], [1, 3, 0, 5, 2], breakpoints=[5], interpolation=[2])
    edges = np.array([0.5, 1.5, 2, 3.3, 6.9, 8])
    fine = np.linspace(0.5, 8, 1_500_001)
    vals = grid.resample(tab, fine)
    brute = [vals[(fine >= a) & (fine <= b)].mean() for a, b in zip(edges[:-1], edges[1:])]
    np.testing.assert_allclose(grid.resample_average(tab, edges), brute, rtol=1e-4)
    # bin average of a narrow peak keeps its integral; point sampling between points misses it
    peak = endf.Tabulated1D([1, 4.99, 5, 5.01, 9], [0, 0, 100, 0, 0], breakpoints=[5], interpolation=[2])
    assert grid.resample_average(peak, np.array([1, 3, 7, 9])) == pytest.approx([0, 0.25, 0])
    assert grid.resample(peak, np.array([2, 5.5, 8])).max() == 0


def test_resample_average_falls_back_for_non_linlin():
    tab = endf.Tabulated1D([1, 10, 100], [1, 2, 3], breakpoints=[3], interpolation=[5])
    edges = np.array([1, 10, 100])
    np.testing.assert_allclose(grid.resample_average(tab, edges), grid.resample(tab, np.sqrt(edges[:-1] * edges[1:])))


# --- stage 2: compressor ------------------------------------------------------

def test_pca_encode_decode_round_trip():
    rng = np.random.default_rng(0)
    # exactly rank 3 in log space; values far above log10(EPS) = -10, so the clip never triggers
    feats = 0.3 * rng.normal(size=(40, 3)) @ rng.normal(size=(3, 120))
    assert feats.min() > -5
    xs = compress.from_features(feats)
    m = compress.PCACompressor(k=3, k_max=8).fit(xs)
    z = m.encode(xs)
    assert z.shape == (40, 3)
    np.testing.assert_allclose(m.decode(z), xs, rtol=1e-6)
    assert compress.relative_errors(xs, m.decode(z)).max() < 1e-6


def test_collapse_error_sees_what_l2_misses():
    e = np.linspace(1.0, 2.0, 200)          # uniform ΔE: moving a peak keeps its weight
    w = uq.collapse_weights(e, np.ones_like(e))
    xs = np.ones((1, 200))
    peaks = np.where(np.arange(200) % 20 == 10, 5.0, 1.0)[None]
    shifted = np.roll(peaks, 3)                                               # peaks moved: ~same integral
    ce = lambda ref, r: compress.collapse_errors(ref, r, w)[0]
    assert ce(xs, xs) == 0 and ce(xs, 0.5 * xs) == pytest.approx(0.5)         # right shape, half the size
    assert compress.relative_errors(peaks, shifted)[0] > 0.5 and ce(peaks, shifted) < 1e-9
    assert compress.collapse_errors(np.zeros((1, 200)), xs, w)[0] == 0          # <xs> = 0 → 0


@pytest.mark.parametrize("cls", ["HybridPCACompressor", "WindowMeanPCACompressor"])
def test_window_compressors_keep_window_mean(tmp_path, cls):
    """Both resonance-window compressors store the window mean exactly (coordinate 0),
    so a low-rank model cannot bias the window integral, unlike plain log-PCA."""
    e = grid.Grid(n=120).energies
    rng = np.random.default_rng(0)
    win = (e >= 1.0) & (e <= 2e4)
    X = np.vstack([np.where(win, 1 + 50 * (rng.random(120) > 0.9) * rng.random(120), 1.0) * rng.uniform(0.5, 5)
                   for _ in range(40)])                                    # random "resonance combs" in the window
    m = getattr(compress, cls)(e, k=4, window=(1.0, 2e4)).fit(X)
    rec = m.decode(m.encode(X))
    assert rec.shape == X.shape and np.all(rec >= 0) and m.encode(X).shape == (40, 4)
    log_pca = compress.PCACompressor(k=4, k_max=4).fit(X)
    r_log = log_pca.decode(log_pca.encode(X))
    ratio = lambda r: r[:, win].mean(1) / X[:, win].mean(1)
    assert np.median(ratio(r_log)) < 0.9                                  # geometric-mean bias of log-PCA
    if cls == "WindowMeanPCACompressor":                                   # exact up to float error
        np.testing.assert_allclose(ratio(rec), 1.0, rtol=1e-9)
    else:   # mean-free linear components keep the mean; clipping negatives biases it up a little
        assert np.median(np.abs(ratio(rec) - 1)) < np.median(np.abs(ratio(r_log) - 1))
        assert np.all(ratio(rec) >= 1 - 1e-9)
    m.save(tmp_path / "m.joblib")
    np.testing.assert_allclose(getattr(compress, cls).load(tmp_path / "m.joblib").decode(m.encode(X)), rec)


def test_choose_k():
    rows = [{"k": 2, "median_rel_err": 0.5}, {"k": 4, "median_rel_err": 0.009}, {"k": 8, "median_rel_err": 0.001}]
    assert compress.choose_k(rows) == 4
    assert compress.choose_k(rows[:1]) == 2  # none meets target → largest


# --- stage 3: figure of merit -------------------------------------------------

def test_k_inf_toy_known_answer():
    e = np.logspace(-5, 7, 100)
    w = uq.collapse_weights(e, np.ones_like(e))
    one = np.ones_like(e)
    # single fissile nuclide: k = ν σf / (σf + σc) = 2.5 · 1 / 2 = 1.25
    assert uq.k_inf({"A": one}, {"A": one}, {"A": 2.5}, {"A": 1.0}, w) == pytest.approx(1.25)
    # add a pure absorber with N σc = 2 → k = 2.5 / (2 + 2) = 0.625
    k = uq.k_inf({"A": one}, {"A": one, "B": 2 * one}, {"A": 2.5}, {"A": 1.0, "B": 1.0}, w)
    assert k == pytest.approx(0.625)


def test_reference_flux_weights():
    e = grid.Grid(n=400).energies
    w = uq.collapse_weights(e, uq.reference_flux(e))
    assert np.all(w >= 0) and w.sum() == pytest.approx(1.0)


def _toy_mc_ctx(model, xs, e):
    z0 = model.encode(xs)
    return {
        "rows": [("U235", 18), ("U235", 102)], "nu": {"U235": 2.4}, "densities": {"U235": 1.0},
        "w": uq.collapse_weights(e, np.ones_like(e)), "batch_size": 5, "n_samples": 12, "seed": 7,
        "model": model, "z0": z0, "code_std": np.ones(z0.shape[1]), "scale": 0.01,
        "xs_rec": model.decode(z0), "xs_orig": xs, "f0": compress.to_features(xs),
        "sigma_f": 0.003, "L": uq.corr_factor(np.log10(e), 0.5),
    }


def test_mc_batches_are_reproducible():
    e = grid.Grid(n=60).energies
    xs = np.vstack([np.full(60, 2.0), np.full(60, 1.0)])           # U235 MT18, MT102
    model = compress.PCACompressor(k=2, k_max=2).fit(np.vstack([xs, 1.5 * xs, 0.7 * xs]))
    ctx = _toy_mc_ctx(model, xs, e)
    for method in ("latent_pca", "full"):
        a, b = uq.run_batch(1, ctx, method), uq.run_batch(1, ctx, method)
        assert a == b and len(a) == 5 and a[0][1] == 5
        assert len(uq.run_batch(2, ctx, method)) == 2              # last, partial batch
        assert all(0.9 < r[2] / 1.6 < 1.1 for r in a)               # nominal k = 2.4·2/3 = 1.6


def test_full_mc_on_coarse_noise_grid():
    """N > full_corr_n: noise is drawn on a coarse grid and interpolated."""
    e = grid.Grid(n=300).energies
    le = np.log10(e)
    L, (i0, t) = uq.coarse_noise_plan(le, 40, 0.5)
    assert L.shape == (40, 40) and i0.max() <= 38 and np.all((t >= 0) & (t <= 1 + 1e-12))
    eps = np.random.default_rng(0).standard_normal((4000, 40)) @ L.T
    fine = eps[:, i0] * (1 - t) + eps[:, i0 + 1] * t
    assert fine.std(0).mean() == pytest.approx(1.0, abs=0.05)     # unit variance survives interpolation
    xs = np.vstack([np.full(300, 2.0), np.full(300, 1.0)])
    model = compress.PCACompressor(k=2, k_max=2).fit(np.vstack([xs, 1.5 * xs, 0.7 * xs]))
    ctx = _toy_mc_ctx(model, xs, e) | {"L": L, "interp": (i0, t)}
    a = uq.run_batch(0, ctx, "full")
    assert a == uq.run_batch(0, ctx, "full") and len(a) == 5
    assert all(0.9 < r[2] / 1.6 < 1.1 for r in a)


@pytest.mark.skipif(not (POINT / "ZA079197").exists(), reason="run scripts/download_point2025.sh first")
def test_read_material_skips_unparseable_mf2():
    # endf 0.1.12 cannot parse this file's MF=2 (unresolved region); MF=1/3 are what we need
    mat = etl.read_material(POINT / "ZA079197")
    assert (3, 102) in mat.section_data and not any(mf == 2 for mf, _ in mat.sections)
    assert mat.section_data[1, 451]["TEMP"] == pytest.approx(293.6)


def test_anchored_latent_mc_is_centred_on_original():
    e = grid.Grid(n=60).energies
    xs = np.vstack([np.full(60, 2.0), np.full(60, 1.0)])
    train = np.vstack([xs, 1.5 * xs, 0.7 * xs])
    train[:, :30] *= np.array([1, 3, 0.2, 5, 0.5, 2])[:, None]    # make the rank-1 PCA unable to fit xs
    model = compress.PCACompressor(k=1, k_max=1).fit(train)
    ctx = _toy_mc_ctx(model, xs, e) | {"scale": 1e-9}            # ~no perturbation
    plain = uq.run_batch(0, ctx, "latent_pca")
    anch = uq.run_batch(0, ctx | {"anchor": True}, "latent_pca_anchored")
    assert all(r[2] == pytest.approx(1.6, rel=1e-6) for r in anch)  # original nominal k = 2.4·2/3
    assert abs(plain[0][2] - 1.6) > 1e-3                            # plain one carries PCA's bias
    # same draws: identical perturbation pattern in log space
    ctx2 = ctx | {"scale": 0.5}
    a = uq.run_batch(0, ctx2 | {"anchor": True}, "latent_pca_anchored")
    b = uq.run_batch(0, ctx2 | {"anchor": True}, "latent_pca_anchored")
    assert a == b and len({r[2] for r in a}) > 1


def test_latent_scale_calibration_hits_target():
    rng = np.random.default_rng(1)
    xs = compress.from_features(0.3 * rng.normal(size=(30, 4)) @ rng.normal(size=(4, 80)))
    model = compress.PCACompressor(k=4, k_max=4).fit(xs)
    z0 = model.encode(xs[:2])
    c, measured = uq.calibrate_latent_scale(model, z0, model.encode(xs).std(0), model.decode(z0), 0.0075)
    assert c > 0 and measured == pytest.approx(0.0075, rel=0.05)


# --- stage 2: autoencoder option ------------------------------------------------

def _threshold_curves(n_rows=48, n=64, seed=0):
    """Toy 'cross sections': smooth power laws that are exactly 0 below a
    row-specific threshold — the structure PCA handles badly."""
    rng = np.random.default_rng(seed)
    e = np.linspace(0, 1, n)
    rows = []
    for _ in range(n_rows):
        thr, a, b = rng.uniform(0.1, 0.7), rng.uniform(0.5, 2), rng.uniform(-1, 1)
        rows.append(np.where(e >= thr, a * 10 ** (b * e), 0.0))
    return np.vstack(rows)


def test_autoencoder_learns_zero_mask_and_round_trips(tmp_path):
    import pickle

    from heisenbig.autoencoder import AECompressor, AEConfig

    X = _threshold_curves()
    m = AECompressor(X.shape[1], 4, AEConfig(hidden=(64, 32), epochs=300, batch_size=16, eval_every=50))
    info = m.fit(X[:40], X[40:], threads=1)
    rec = m.decode(m.encode(X))
    assert rec.shape == X.shape and np.all(rec >= 0)
    assert ((rec > 0) == (X > 0)).mean() > 0.95                     # presence mask learned
    assert np.any(rec == 0)                                          # true zeros, not ~EPS
    assert 1 <= info["best_epoch"] <= 300
    # persistence: torch file and pickle (how Spark ships it) decode identically
    m.save(tmp_path / "ae.pt")
    for clone in (AECompressor.load(tmp_path / "ae.pt"), pickle.loads(pickle.dumps(m))):
        np.testing.assert_allclose(clone.decode(clone.encode(X)), rec)


def test_autoencoder_init_is_seeded():
    from heisenbig.autoencoder import AECompressor, AEConfig

    import torch
    torch.manual_seed(123)   # perturb global state: must not matter
    a = AECompressor(16, 2, AEConfig(hidden=(8, 8)))
    torch.manual_seed(456)
    b = AECompressor(16, 2, AEConfig(hidden=(8, 8)))
    for (_, pa), (_, pb) in zip(a.net.state_dict().items(), b.net.state_dict().items()):
        assert torch.equal(pa, pb)


def test_autoencoder_can_be_used_by_mc_worker():
    from heisenbig.autoencoder import AECompressor, AEConfig

    e = grid.Grid(n=64).energies
    X = _threshold_curves(n=64)
    m = AECompressor(64, 3, AEConfig(hidden=(32, 16), epochs=20, batch_size=16))
    m.fit(X, threads=1)
    ctx = _toy_mc_ctx(m, X[:2], e)
    out = uq.run_batch(0, ctx, "latent_ae")
    assert out == uq.run_batch(0, ctx, "latent_ae") and len(out) == 5


def test_ray_sweep_runs_in_child_process():
    from heisenbig.autoencoder import AEConfig, train_sweep

    X = _threshold_curves()
    res = train_sweep(X[:40], X[40:], [2, 3], AEConfig(hidden=(32, 16), epochs=10, batch_size=16), num_cpus=2)
    assert sorted(res) == [2, 3]
    for k, (m, info) in res.items():
        assert m.k == k and m.decode(m.encode(X)).shape == X.shape


def test_choose_k_tolerance_and_split():
    rows = [{"k": 8, "v": 0.30}, {"k": 16, "v": 0.20}, {"k": 32, "v": 0.19}, {"k": 64, "v": 0.191}]
    assert compress.choose_k_tolerance(rows, "v") == 16             # within 10 % of best (0.19)
    assert compress.choose_k_tolerance(rows, "v", target=0.25) == 16
    nucs = np.array(["U235", "U235", "H1", "Fe56", "O16", "Zr90"] * 5)
    tr, va = compress.train_val_split(nucs, val_frac=0.2, force_train=["U235", "H1"])
    assert len(np.intersect1d(tr, va)) == 0 and len(tr) + len(va) == len(nucs)
    assert not np.isin(nucs[va], ["U235", "H1"]).any() and len(va) == 6


# --- end to end ---------------------------------------------------------------

@pytest.mark.skipif(not (RAW / "n-092_U_235.endf").exists(), reason="run scripts/download_endf.sh first")
@pytest.mark.parametrize("compressor", ["pca", "ae"])
def test_quick_end_to_end(tmp_path, compressor):
    from heisenbig import pipeline
    from heisenbig.autoencoder import AEConfig

    s = pipeline.run(str(RAW), str(tmp_path / "out"), nuclides=["U235", "U238", "H1", "O16"],
                     n_grid=200, n_samples=60, uq_cfg=uq.UQConfig(n_samples=60, batch_size=25),
                     compressor=compressor, ae_cfg=AEConfig(epochs=10), ae_ks=(2, 4))
    out = tmp_path / "out"
    expected = ["xs_long", "xs_wide", "uq/samples", "xs_wide_grid.json", "models/pca.joblib",
                "pca_errors.json", "uq_summary.json", "run_summary.json"]
    if compressor == "ae":
        expected += ["models/ae.pt", "compressor_comparison.json"]
    for p in expected:
        assert (out / p).exists(), p
    assert (out / "models/ae.pt").exists() == (compressor == "ae")
    assert s["stages"]["1_etl"]["failed"] == 0 and s["stages"]["1_etl"]["nuclides"] == 4
    assert s["stages"]["2_grid_compress"]["matrix_shape"][1] == 200
    mc = s["stages"]["3_uq"]["mc"]
    methods = {"latent_pca", "full"} | ({"latent_ae"} if compressor == "ae" else set())
    assert set(mc) == methods
    assert all(np.isfinite(mc[m]["std"]) and mc[m]["std"] > 0 for m in methods)


@pytest.mark.skipif(not (POINT / "ZA092235").exists(), reason="run scripts/download_point2025.sh first")
def test_point2025_end_to_end(tmp_path):
    from pyspark.sql import functions as F

    from heisenbig import pipeline
    from heisenbig.spark import get_spark

    out = tmp_path / "out"
    s = pipeline.run(str(POINT), str(out), nuclides=["U235", "U238", "H1", "O16"], n_grid=300,
                     n_samples=40, uq_cfg=uq.UQConfig(n_samples=40, batch_size=20, full_corr_n=100),
                     grid_mode="average")
    assert s["stages"]["1_etl"]["failed"] == 0
    assert s["stages"]["2_grid_compress"]["mode"] == "average"
    long_df = get_spark().read.parquet(str(out / "xs_long"))
    meta = long_df.agg(F.collect_set("source"), F.collect_set("temperature_k"), F.max("interp_law")).first()
    assert list(meta[0]) == ["point"] and list(meta[1]) == [293.6] and meta[2] == 2
    # dense data: far more points than MF=3 (U-238 capture alone has ~2e5)
    assert s["stages"]["1_etl"]["rows"] > 500_000
    # resonances present → thermal fission → k_inf near 1, not the ~0.66 of MF=3
    assert 0.9 < s["stages"]["3_uq"]["k_inf_original"] < 1.2
    assert all(np.isfinite(v["std"]) and v["std"] > 0 for v in s["stages"]["3_uq"]["mc"].values())
