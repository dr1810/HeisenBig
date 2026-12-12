"""ENDF covariance prior (heisenbig.covariance) and its use in stage 3 (--prior mf33)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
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
    lb1 = [b for s in subs for b in s["blocks"] if np.count_nonzero(b[2] - np.diag(np.diag(b[2]))) == 0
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
