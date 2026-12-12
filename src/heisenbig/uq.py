"""Stage 3 — Monte-Carlo uncertainty quantification of an infinite-medium k_inf.

Figure of merit (one-group, homogeneous mixture):

    k_inf = Σ_i N_i <ν σ_f>_i / Σ_i N_i <σ_f + σ_c>_i,   <g> = ∫ g φ dE / ∫ φ dE

with a fixed analytic reference flux φ(E) on the shared grid. Σ_a = capture
(MT102) + fission (MT18); scattering does not enter k_inf.

Two sampling schemes, both distributed with Spark (one task per batch of samples,
seeded per batch → reproducible regardless of partitioning):

* ``latent_<name>`` — for each compressor (PCA, optionally the autoencoder),
  perturb the latent vectors of the reactor nuclides' MT18/MT102 rows, decode,
  evaluate k_inf (centred on that compressor's reconstructed curves).
* ``full``   — perturb log10(xs) directly on all N grid points with correlated
  Gaussian noise (squared-exponential kernel in log10 E), evaluate k_inf
  (centred on the original curves). For N > ``full_corr_n`` the noise is drawn on
  a coarse log grid of ``full_corr_n`` points and linearly interpolated: an N×N
  ``eigh`` is O(N³) (hours and ~N²·8 bytes at N = 20 000), and the kernel is
  smooth on the coarse spacing anyway.

All noise levels are calibrated to the same RMS relative xs perturbation
(latent: empirically, since latent units are compressor-specific).

``latent_anchor=True`` adds ``latent_<name>_anchored`` methods (same random draws as
``latent_<name>``) that centre the samples on the *original* curves instead of the
reconstruction: log10 xs = f_orig + [g(z0 + δ) − g(z0)], g = the compressor's decode in
log10 space. The latent space still defines the perturbation directions, but the
compressor's nominal error no longer biases k_inf. This matters for dense data,
where log-space compressors smooth the resonances away (10^mean(log σ) is a
geometric mean, far below ∫σ dE).

``prior="mf33"`` replaces the synthetic noise by the evaluated covariances
(``heisenbig.covariance``: MF=33 for the σ rows, MF=31 for ν̄, log-normal sampling). Every
method then uses the *same* physical draws, so results are paired per sample:

* ``full`` applies the sampled group multipliers to the original curves (and to ν̄).
* ``latent_<name>`` encodes that perturbed curve and decodes it (what survives the
  compressor), ``latent_<name>_anchored`` adds the decoded change to the original curves.
  ν̄ is not compressed, so it gets the same perturbation in every method.

The summary then also holds the first-order (sandwich-rule) k_inf uncertainty with its
split by reaction, and per latent method the correlation and regression slope of its
per-sample Δk against ``full`` (slope 1, corr 1 = the latent space carries all of the
propagated uncertainty).

``fom="shielded"`` makes the figure of merit see resonance *shapes*: the flux is
self-shielded with the narrow-resonance (NR) approximation in the homogeneous mixture,

    φ(E) = φ_ref(E) · Σ_ref(E) / Σ_t(E)          for 0.625 eV < E < 1 MeV, else φ_ref(E),

where Σ_t uses the total cross sections (MT1) of all four nuclides and Σ_ref replaces the
uranium totals by constant potential scattering σ_p (median elastic σ over 1 eV–10 keV), so
the factor is ~1 between resonances and dips inside them. Perturbing σf/σc changes Σ_t by
the same amount. The weights are then per sample. This removes most of the U-238 resonance
capture that the infinite-dilution proxy counts (⟨σc⟩ 6.9 → 1.3 b on POINT2025), and a
compressor that keeps integrals but smears resonances no longer reproduces k_inf. It is still
a one-group proxy with a fixed spectrum shape, not a lattice calculation.

``fom="balance"`` replaces the fixed spectrum by an infinite-medium slowing-down balance
(homogeneous narrow-resonance theory, as in the textbook resonance-escape probability):

* fission neutrons are born with a Watt spectrum χ and slow down; in each energy bin above
  0.625 eV the fraction absorbed is 1 − exp(−a), with a = Σ_a Σ_p / (ξΣ_p Σ_t) · Δu
  (Δu = bin width in lethargy, ξΣ_p = moderating power, Σ_p = the potential scattering of
  the shielded FOM, Σ_t from the MT1 totals);
* the neutrons that reach 0.625 eV are absorbed in a Maxwellian thermal spectrum;
* each neutron is absorbed exactly once, so k_inf = Σ (absorbed in bin) · νΣ_f/Σ_a per
  source neutron.

The flux spectrum therefore responds to absorption and to the moderator density. That is
what reactivity *coefficients* need: with a fixed spectrum, removing water only removes H
capture and the void coefficient comes out positive.

CAVEAT: with ``--source endf`` (MF=3 only) the resolved resonance region holds
only a background, so absolute k_inf is not physical. ``--source point``
(POINT2025) has the resonances; k_inf is then infinite-dilution (no resonance
self-shielding), still a proxy.
"""
from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from heisenbig.compress import collapse_errors, from_features, relative_errors, to_features
from heisenbig.grid import resample

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Material: homogenised LWR-like pin cell, atom densities in atoms/(barn·cm).
# Assumptions (cold, clad ignored):
#   UO2 fuel, 10.4 g/cm3, M≈270 g/mol → N_U = 10.4·0.6022/270 = 2.320e-2
#   4.0 % enrichment (atom fraction ≈ weight fraction to 1 %, fine here)
#   water 1.0 g/cm3 → N_H2O = 0.6022/18.015 = 3.343e-2  (H = 2×, O = 1×)
#   volume fractions: fuel 0.35, water 0.65 (moderator/fuel ≈ 1.9, typical PWR)
# ---------------------------------------------------------------------------
_F_FUEL, _F_MOD, _ENR, _N_U, _N_H2O = 0.35, 0.65, 0.04, 2.320e-2, 3.343e-2
DEFAULT_DENSITIES = {
    "U235": _F_FUEL * _ENR * _N_U,                         # 3.25e-4
    "U238": _F_FUEL * (1 - _ENR) * _N_U,                   # 7.80e-3
    "H1": _F_MOD * 2 * _N_H2O,                             # 4.35e-2
    "O16": _F_FUEL * 2 * _N_U + _F_MOD * _N_H2O,           # 3.80e-2
}
# Fallback ν̄ if MF=1/MT=452 cannot be read (thermal / fast-fission typical values).
NU_FALLBACK = {"U235": 2.43, "U238": 2.8}
FOM_MTS = (18, 102)
SHIELD_RANGE = (0.625, 1e6)        # eV, where the NR self-shielding factor is applied
SHIELDED = ("U235", "U238")        # nuclides whose total is replaced by σ_p in Σ_ref
# mean logarithmic energy decrement per elastic collision, ξ = 1 + α ln α / (1 − α), α = ((A−1)/(A+1))²
XI = {"H1": 1.0, "O16": 0.1201, "U235": 0.008473, "U238": 0.008370}
E_THERMAL = 0.625                  # eV, thermal cut-off of the balance FOM


# ---------------------------------------------------------------------------
# Reference flux φ(E) per unit energy (illustrative LWR-like shape, NOT a
# transport solution):
#   thermal   : Maxwellian  M(E) = E/kT² · exp(-E/kT),  kT = 0.0253 eV (293.6 K)
#   slowing   : 1/E with a Westcott-style joining factor 1/(1+(5kT/E)^7) at the
#               thermal end and exp(-E/1 MeV) roll-off at the fast end
#   fission   : Watt spectrum χ(E) ∝ exp(-E/a)·sinh(√(bE)), a=0.988 MeV, b=2.249 /MeV
#               (U-235 thermal fission, ENDF/MCNP standard parameters)
# Each component is normalised on the grid, then mixed by flux fraction.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FluxSpec:
    kT: float = 0.0253
    frac_thermal: float = 0.25
    frac_slowing: float = 0.35
    frac_fission: float = 0.40
    watt_a: float = 0.988e6
    watt_b: float = 2.249e-6


def maxwellian(e: np.ndarray, kT: float = 0.0253) -> np.ndarray:
    x = e / kT
    return x / kT * np.exp(-np.minimum(x, 700))


def watt(e: np.ndarray, a: float = 0.988e6, b: float = 2.249e-6) -> np.ndarray:
    with np.errstate(over="ignore"):
        return np.exp(-e / a) * np.sinh(np.sqrt(b * e))


def trapz_weights(e: np.ndarray) -> np.ndarray:
    """Trapezoid quadrature weights for ∫ f dE on a sorted grid."""
    w = np.zeros_like(e)
    d = np.diff(e)
    w[:-1] += d / 2
    w[1:] += d / 2
    return w


def reference_flux(e: np.ndarray, spec: FluxSpec = FluxSpec()) -> np.ndarray:
    dE = trapz_weights(e)
    x = e / spec.kT
    thermal = x / spec.kT * np.exp(-np.minimum(x, 700))
    slowing = (1.0 / e) / (1.0 + (5.0 * spec.kT / e) ** 7) * np.exp(-e / 1e6)
    with np.errstate(over="ignore"):
        fission = np.exp(-e / spec.watt_a) * np.sinh(np.sqrt(spec.watt_b * e))
    parts = []
    for comp in (thermal, slowing, fission):
        parts.append(comp / (comp @ dE))
    phi = spec.frac_thermal * parts[0] + spec.frac_slowing * parts[1] + spec.frac_fission * parts[2]
    return phi


def collapse_weights(e: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """w such that <g> = g @ w  (flux-weighted one-group average)."""
    w = phi * trapz_weights(e)
    return w / w.sum()


def k_inf(sig_f: dict, sig_c: dict, nu: dict, densities: dict, w: np.ndarray) -> np.ndarray:
    """Infinite-medium multiplication factor.

    sig_f / sig_c: nuclide → xs array [..., N] (missing nuclide = 0). nu: nuclide →
    ν̄(E) array [N] or scalar. Leading dims (e.g. samples) broadcast through.
    """
    prod = 0.0
    absn = 0.0
    dot = (lambda x: x @ w) if np.ndim(w) == 1 else (lambda x: np.sum(x * w, axis=-1))  # w [N] or [B, N]
    for nuc, n in densities.items():
        sf = sig_f.get(nuc)
        sc = sig_c.get(nuc)
        if sf is not None:
            prod = prod + n * dot(np.asarray(nu.get(nuc, 0.0)) * sf)
            absn = absn + n * dot(sf)
        if sc is not None:
            absn = absn + n * dot(sc)
    return np.asarray(prod) / np.asarray(absn)


def balance_kinf(energies: np.ndarray, sig_f: dict, sig_c: dict, tot: dict, el: dict, densities: dict,
                 nu: dict, sigma_p: dict, chi: np.ndarray, maxw: np.ndarray, du: np.ndarray,
                 e_th: float = E_THERMAL) -> np.ndarray:
    """Slowing-down balance k_inf (module doc). Cross sections are nuclide → [..., N];
    ``el`` holds the elastic σ of the nuclides without a constant σ_p (the moderator);
    ``chi`` / ``maxw`` are source and thermal-flux weights per grid point (· ΔE)."""
    def mix(get):
        return sum(n * get(nuc) for nuc, n in densities.items())
    zero = np.zeros_like(energies)
    Sa = mix(lambda n: np.asarray(sig_f.get(n, zero)) + np.asarray(sig_c.get(n, zero)))
    nSf = mix(lambda n: np.asarray(nu.get(n, 0.0)) * np.asarray(sig_f.get(n, zero)))
    St = mix(lambda n: np.asarray(tot[n]))
    sp = {n: (sigma_p[n] if n in sigma_p else np.asarray(el[n])) for n in densities}
    Sp = sum(densities[n] * sp[n] for n in densities)
    M = sum(densities[n] * XI[n] * sp[n] for n in densities)
    Sa, nSf, St = np.broadcast_arrays(Sa, nSf, St)
    Sp, M = np.broadcast_to(Sp, Sa.shape), np.broadcast_to(M, Sa.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(Sa > 0, nSf / Sa, 0.0)
        a = np.where(St > 0, Sa * Sp / (M * St), 0.0) * du
    ep = energies >= e_th
    a_d, r_d, s_d = a[..., ep][..., ::-1], r[..., ep][..., ::-1], chi[ep][::-1]   # top → bottom
    L = np.cumsum(a_d, axis=-1) - a_d                                             # attenuation before a bin
    G = np.exp(-L) * np.cumsum(s_d * np.exp(L), axis=-1)                          # neutrons present in a bin
    absorbed = G * -np.expm1(-a_d)
    prod_fast = np.sum(absorbed * r_d, axis=-1)
    q_th = G[..., -1] * np.exp(-a_d[..., -1])
    th = ~ep
    R_th = np.sum(nSf[..., th] * maxw[th], axis=-1) / np.sum(Sa[..., th] * maxw[th], axis=-1)
    return (prod_fast + q_th * R_th) / s_d.sum()


def shielding_factor(energies: np.ndarray, tot: dict, densities: dict, sigma_p: dict,
                     erange: tuple = SHIELD_RANGE) -> np.ndarray:
    """NR self-shielding factor Σ_ref/Σ_t (module doc). tot: nuclide → σ_t [..., N]."""
    St = sum(densities[n] * tot[n] for n in densities)
    Sref = sum(densities[n] * (sigma_p[n] if n in sigma_p else tot[n]) for n in densities)
    inside = (energies > erange[0]) & (energies < erange[1])
    return np.where(inside, Sref / np.maximum(St, 1e-30), 1.0)


def read_nubar(raw_dir: str | Path, nuclide: str, energies: np.ndarray):
    """ν̄_total(E) from MF=1/MT=452 on the grid, or (constant, reason) fallback."""
    from heisenbig.etl import list_endf_files, read_material

    try:
        (path,) = list_endf_files(raw_dir, [nuclide])
        sec = read_material(path).section_data.get((1, 452))
        if sec is None or sec.get("LNU") != 2:
            raise ValueError(f"MF1/MT452 missing or not tabulated (LNU={sec and sec.get('LNU')})")
        return resample(sec["nu"], energies), "endf MF1/MT452"
    except Exception as exc:
        log.warning("ν̄ for %s: using constant %.2f (%s)", nuclide, NU_FALLBACK[nuclide], exc)
        return np.full_like(energies, NU_FALLBACK[nuclide]), f"constant fallback ({exc})"


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------
@dataclass
class UQConfig:
    n_samples: int = 2000
    batch_size: int = 250
    target_rel_pert: float = 0.0075      # RMS relative xs perturbation (0.75 %)
    corr_len_decades: float = 0.5        # full-space correlation length in log10(E)
    fom: str = "dilute"                  # "dilute" | "shielded" (NR self-shielding) | "balance" (slowing-down balance)
    full_corr_n: int = 2000              # max points for the full-space correlation factor
    max_batch_values: int = 4_000_000    # cap on samples·rows·N per Spark task (memory)
    torch_partitions: int = 4            # max concurrent tasks for torch-model methods (memory)
    latent_anchor: bool = False          # also run latent MC around the original curves (module doc)
    prior: str = "synthetic"             # "synthetic" (calibrated kernel) | "mf33" (ENDF covariances)
    cov_dir: str | None = None           # ENDF-6 files with MF=31/33 (default: raw_dir)
    prior_nubar: bool = True             # mf33: also perturb ν̄_total of U-235/U-238 (MF=31)
    seed: int = 42
    densities: dict = field(default_factory=lambda: dict(DEFAULT_DENSITIES))
    flux: FluxSpec = field(default_factory=FluxSpec)


def _fom_from_rows(xs_rows: np.ndarray, ctx: dict, nu: dict | None = None) -> np.ndarray:
    """xs_rows [B, R, N] in ctx['rows'] order → k_inf [B]. ``nu`` overrides ctx['nu']
    (e.g. per-sample ν̄ [B, N])."""
    sig_f, sig_c = {}, {}
    for r, (nuc, mt) in enumerate(ctx["rows"]):
        (sig_f if mt == 18 else sig_c)[nuc] = xs_rows[:, r, :]
    w = ctx["w"]
    fom = ctx.get("fom", "dilute")
    if fom in ("shielded", "balance"):
        # Σ_t moves with the σf/σc rows: σ_t = σ_t,base + (σ_row − σ_row,base)
        tot = {n: np.asarray(t) for n, t in ctx["tot_base"].items()}
        for r, (nuc, _) in enumerate(ctx["rows"]):
            tot[nuc] = tot[nuc] + (xs_rows[:, r, :] - ctx["xs_base"][r])
    if fom == "balance":
        return balance_kinf(ctx["energies"], sig_f, sig_c, tot, ctx["el_base"], ctx["densities"],
                            ctx["nu"] if nu is None else nu, ctx["sigma_p"], ctx["chi"], ctx["maxw"], ctx["du"])
    if fom == "shielded":
        f = shielding_factor(ctx["energies"], tot, ctx["densities"], ctx["sigma_p"])
        w = ctx["phi_dE"] * f
        w = w / w.sum(axis=-1, keepdims=True)
    return k_inf(sig_f, sig_c, ctx["nu"] if nu is None else nu, ctx["densities"], w)


def _rel_pert_rms(xs_pert: np.ndarray, xs_nom: np.ndarray) -> float:
    """RMS of xs_pert/xs_nom - 1 over points with a non-negligible nominal value
    (sub-threshold zeros decode to ~EPS, where a ratio is meaningless)."""
    mask = xs_nom > 1e-6
    rel = (xs_pert[mask] / xs_nom[mask]) - 1.0
    return float(np.sqrt(np.mean(rel ** 2)))


_METHOD_SEED = {"latent_pca": 0, "full": 1, "latent_ae": 2}
_PRIOR_SEED = 7          # mf33 prior: one code for all methods → paired draws


def _prior_draw(rng, ctx: dict, b: int):
    """b physical samples: (xs [b, R, N], nu {nuclide: [b, N]})."""
    y = ctx["prior_mu"] + rng.standard_normal((b, ctx["prior_L"].shape[1])) @ ctx["prior_L"].T
    m = np.exp(y)                                            # [b, D] group multipliers
    xs = np.repeat(ctx["xs_orig"][None], b, axis=0)
    nu = {k: np.asarray(v, dtype=float) for k, v in ctx["nu"].items()}
    for target, gi in ctx["prior_map"]:
        mult = np.where(gi >= 0, m[:, gi], 1.0)              # [b, N]
        if isinstance(target, int):
            xs[:, target, :] *= mult
        else:
            nu[target] = nu[target][None] * mult
    return xs, nu


def run_batch(batch_id: int, ctx: dict, method: str) -> list[tuple]:
    """Worker-side: one batch of MC samples → [(method, sample_id, k_inf, rel_pert_rms)].

    ``latent_*`` methods perturb z0 + c · s ∘ ε (s = per-dimension spread of the
    training codes, c = calibrated scalar) and decode with ctx['model'] — any
    Compressor. ``full`` perturbs log10(xs) with correlated noise on the grid."""
    n0 = batch_id * ctx["batch_size"]
    b = min(ctx["batch_size"], ctx["n_samples"] - n0)
    base_method = method.removesuffix("_anchored")          # anchored variants reuse the same draws
    code = _METHOD_SEED.get(base_method, sum(map(ord, base_method)))
    if "prior_L" in ctx:
        code = _PRIOR_SEED
    rng = np.random.default_rng([ctx["seed"], code, batch_id])
    R = len(ctx["rows"])
    nu = None
    if "prior_L" in ctx:
        xs, nu = _prior_draw(rng, ctx, b)
        nom = ctx["xs_orig"]
        if method.startswith("latent"):
            model = ctx["model"]
            if hasattr(model, "net"):
                import torch
                torch.set_num_threads(1)
            xs = model.decode(model.encode(xs.reshape(b * R, -1))).reshape(b, R, -1)
            nom = ctx["xs_rec"]
            if ctx.get("anchor"):
                xs, nom = anchor_to_original(xs, nom, ctx["xs_orig"]), ctx["xs_orig"]
    elif method.startswith("latent"):
        model = ctx["model"]
        if hasattr(model, "net"):          # torch model: one thread per Spark task, no oversubscription
            import torch
            torch.set_num_threads(1)
        z0 = ctx["z0"]                                       # [R, k]
        z = z0[None] + ctx["scale"] * ctx["code_std"] * rng.standard_normal((b, R, z0.shape[1]))
        xs = model.decode(z.reshape(b * R, -1)).reshape(b, R, -1)
        nom = ctx["xs_rec"]
        if ctx.get("anchor"):
            xs, nom = anchor_to_original(xs, nom, ctx["xs_orig"]), ctx["xs_orig"]
    else:
        f0 = ctx["f0"]                                       # [R, N]
        eps = rng.standard_normal((b * R, ctx["L"].shape[1])) @ ctx["L"].T
        if "interp" in ctx:                                  # coarse → fine grid
            i0, t = ctx["interp"]
            eps = eps[:, i0] * (1.0 - t) + eps[:, i0 + 1] * t
        xs = from_features(f0[None] + ctx["sigma_f"] * eps.reshape(b, R, -1))
        nom = ctx["xs_orig"]
    k = _fom_from_rows(xs, ctx, nu)
    rel = [_rel_pert_rms(xs[i], nom) for i in range(b)]
    return [(method, n0 + i, float(k[i]), rel[i]) for i in range(b)]


def fom_sensitivities(ctx: dict, n_groups: int, eps: float = 1e-3, chunk: int = 64) -> np.ndarray:
    """S[d] = ∂ln k_inf/∂x_d for a relative perturbation of joint prior group d, by central
    differences through ``_fom_from_rows`` (works for any FOM, e.g. the shielded one).
    ctx needs 'prior_map' [(row index | ν̄ nuclide, group index per grid point)]."""
    S = np.zeros(n_groups)
    xs0, nu0 = ctx["xs_orig"], ctx["nu"]
    for start in range(0, n_groups, chunk):
        ds = np.arange(start, min(start + chunk, n_groups))
        lnk = []
        for sign in (1.0, -1.0):
            m = np.zeros((len(ds), n_groups))
            m[np.arange(len(ds)), ds] = sign * eps
            xs = np.repeat(xs0[None], len(ds), axis=0)
            nu = {k: np.asarray(v, dtype=float) for k, v in nu0.items()}
            for target, gi in ctx["prior_map"]:
                mult = 1.0 + np.where(gi >= 0, m[:, gi], 0.0)
                if isinstance(target, (int, np.integer)):
                    xs[:, target, :] *= mult
                else:
                    nu[target] = nu[target][None] * mult
            lnk.append(np.log(_fom_from_rows(xs, ctx, nu)))
        S[ds] = (lnk[0] - lnk[1]) / (2 * eps)
    return S


def anchor_to_original(xs_dec: np.ndarray, xs_rec: np.ndarray, xs_orig: np.ndarray) -> np.ndarray:
    """Move decoded samples onto the original curves: log10 xs = f_orig + (f_dec − f_rec).
    Where the decoded or reconstructed value is exactly 0 (AE mask), the shift is 0."""
    shift = np.where((xs_dec > 0) & (xs_rec > 0), to_features(xs_dec) - to_features(xs_rec), 0.0)
    return from_features(to_features(xs_orig) + shift)


def corr_factor(log10_e: np.ndarray, corr_len: float) -> np.ndarray:
    """L with L Lᵀ = squared-exponential correlation matrix (via eigh, PSD-clipped)."""
    d = log10_e[:, None] - log10_e[None, :]
    C = np.exp(-0.5 * (d / corr_len) ** 2)
    lam, V = np.linalg.eigh(C)
    return V * np.sqrt(np.clip(lam, 0.0, None))


def coarse_noise_plan(log10_e: np.ndarray, n_coarse: int, corr_len: float):
    """Correlation factor on ``n_coarse`` log-uniform points spanning ``log10_e``, plus
    (i0, t) linear-interpolation indices/weights onto ``log10_e``."""
    c = np.linspace(log10_e[0], log10_e[-1], n_coarse)
    i0 = np.clip(np.searchsorted(c, log10_e, side="right") - 1, 0, n_coarse - 2)
    t = (log10_e - c[i0]) / (c[i0 + 1] - c[i0])
    return corr_factor(c, corr_len), (i0, t)


def calibrate_latent_scale(model, z0: np.ndarray, code_std: np.ndarray, xs_rec: np.ndarray,
                           target: float, seed: int = 0, n_cal: int = 32, iters: int = 5):
    """Scalar c so that decoding z0 + c·s∘ε gives ~``target`` RMS relative xs
    perturbation (fixed-point iteration on a fixed calibration draw). Works for any
    compressor, whose latent units are otherwise arbitrary."""
    rng = np.random.default_rng([seed, 99])
    eps = rng.standard_normal((n_cal,) + z0.shape)
    c, measured = 0.01, 0.0
    for _ in range(iters):
        xs = model.decode((z0[None] + c * code_std * eps).reshape(-1, z0.shape[1])).reshape(n_cal, *xs_rec.shape)
        measured = float(np.mean([_rel_pert_rms(x, xs_rec) for x in xs]))
        if measured <= 0:
            c *= 10
            continue
        c *= target / measured
    return c, measured


def fom_context(meta, X: np.ndarray, energies: np.ndarray, raw_dir: str | Path,
                cfg: UQConfig = UQConfig()) -> tuple[list, dict, dict | None, dict]:
    """Everything the figure of merit needs, from the wide table: (rows, ctx, MT1 totals or
    None, ν̄ sources). ctx holds the reactor rows ``xs_orig`` [R, N], ν̄, densities, flux
    ``phi`` and weights ``w``, plus the shielding inputs when ``cfg.fom == "shielded"``."""
    rows = [(n, mt) for n in cfg.densities for mt in FOM_MTS
            if ((meta["nuclide"] == n) & (meta["mt"] == mt)).any()]
    missing = [n for n in cfg.densities if n not in set(meta["nuclide"])]
    if missing:
        raise ValueError(f"reactor nuclides missing from wide table: {missing}")
    idx = [int(np.flatnonzero((meta["nuclide"] == n) & (meta["mt"] == mt))[0]) for n, mt in rows]
    xs_orig = X[idx]                                       # [R, N]

    nu, nu_src = {}, {}
    for n in cfg.densities:
        if n in NU_FALLBACK:
            nu[n], nu_src[n] = read_nubar(raw_dir, n, energies)

    phi = reference_flux(energies, cfg.flux)
    w = collapse_weights(energies, phi)
    base = {
        "rows": rows, "nu": nu, "densities": cfg.densities, "w": w, "phi": phi,
        "batch_size": cfg.batch_size, "n_samples": cfg.n_samples, "seed": cfg.seed,
        "xs_orig": xs_orig, "f0": to_features(xs_orig),
        # full space: d xs/xs ≈ ln10 · d log10 xs
        "sigma_f": cfg.target_rel_pert / math.log(10),
    }
    tot_orig = None
    if cfg.fom in ("shielded", "balance"):
        def row_of(n, mt):
            hit = np.flatnonzero((meta["nuclide"] == n) & (meta["mt"] == mt))
            if not len(hit):
                raise ValueError(f"fom={cfg.fom} needs {n} MT{mt} in the wide table")
            return X[int(hit[0])]
        tot_orig = {n: row_of(n, 1) for n in cfg.densities}
        win = (energies >= 1.0) & (energies <= 1e4)
        sigma_p = {n: float(np.median(row_of(n, 2)[win])) for n in SHIELDED if n in cfg.densities}
        base = base | {"fom": cfg.fom, "energies": energies, "phi_dE": phi * trapz_weights(energies),
                       "sigma_p": sigma_p, "tot_base": tot_orig, "xs_base": xs_orig}
        if cfg.fom == "balance":
            dE = trapz_weights(energies)
            base |= {"el_base": {n: row_of(n, 2) for n in cfg.densities if n not in sigma_p},
                     "chi": watt(energies, cfg.flux.watt_a, cfg.flux.watt_b) * dE,
                     "maxw": maxwellian(energies, cfg.flux.kT) * dE,
                     "du": np.gradient(np.log(energies))}
        log.info("%s FOM: σ_p %s", cfg.fom, {k: round(v, 2) for k, v in sigma_p.items()})
    elif cfg.fom != "dilute":
        raise ValueError(f"unknown fom {cfg.fom!r}")
    return rows, base, tot_orig, nu_src


def run_uq(spark, meta, X: np.ndarray, energies: np.ndarray, compressors, raw_dir: str | Path,
           out_uri: str, summary_path: str | Path, cfg: UQConfig = UQConfig(),
           code_std: dict | None = None) -> dict:
    """meta/X: wide table (from grid.load_wide).

    compressors: a fitted Compressor, or {name: Compressor} (e.g. {"pca": …, "ae": …}).
    code_std: {name: per-dimension std of training codes}; defaults to the std of
    the codes of all rows in X.
    """
    if not isinstance(compressors, dict):
        compressors = {"pca": compressors}
    rows, base, tot_orig, nu_src = fom_context(meta, X, energies, raw_dir, cfg)
    xs_orig, nu, w, phi = base["xs_orig"], base["nu"], base["w"], base["phi"]
    k_orig = float(_fom_from_rows(xs_orig[None], base)[0])
    k_orig_dilute = float(_fom_from_rows(xs_orig[None], base | {"fom": "dilute"})[0])
    log.info("nominal k_inf (original curves, %s): %.5f (dilute %.5f)", cfg.fom, k_orig, k_orig_dilute)

    prior_info = None
    if cfg.prior == "mf33":
        from heisenbig import covariance
        t0 = time.perf_counter()
        prior = covariance.build_prior(cfg.cov_dir or raw_dir, rows,
                                       [n for n in nu if cfg.prior_nubar])
        mu, L = prior.lognormal()
        L = L[:, np.abs(L).max(axis=0) > 0]                  # drop null directions
        gidx = prior.grid_index(energies)
        pmap = [(rows.index(p) if p[1] != covariance.NU else p[0], gi)
                for p, gi in zip(prior.params, gidx)]
        if cfg.fom == "dilute":
            S = covariance.kinf_sensitivities(prior, energies, xs_orig, rows, nu, cfg.densities, w)
        else:                       # flux depends on σ: finite differences
            S = fom_sensitivities(base | {"prior_map": pmap}, len(mu))
        prior_info = prior.info | {"sandwich": covariance.sandwich(prior, S),
                                   "build_seconds": round(time.perf_counter() - t0, 2),
                                   "rank": int(L.shape[1])}
        base = base | {"prior_mu": mu, "prior_L": L, "prior_map": pmap}
        log.info("mf33 prior: %d groups, rank %d, sandwich rel. std of k_inf %.4f",
                 len(mu), L.shape[1], prior_info["sandwich"]["rel_std"])

    method_ctx, k_rec, latent_info, recon = {}, {}, {}, {}
    for name, model in compressors.items():
        z0 = model.encode(xs_orig)
        xs_rec = model.decode(z0)
        s = (code_std or {}).get(name)
        if s is None:
            s = model.encode(X).std(axis=0)
        s = np.where(s > 0, s, 1.0)
        if prior_info is None:
            c, measured = calibrate_latent_scale(model, z0, s, xs_rec, cfg.target_rel_pert, cfg.seed)
        else:                       # mf33: latent samples are encoded physical samples
            c, measured = None, None
        rec_base = {}
        if tot_orig is not None:    # plain latent: Σ_t from the reconstructed totals too
            rec_base = {"tot_base": {n: model.decode(model.encode(t[None]))[0] for n, t in tot_orig.items()},
                        "xs_base": xs_rec}
        k_rec[name] = float(_fom_from_rows(xs_rec[None], base | rec_base)[0])
        latent_info[name] = {"k": int(model.k), "scale": c, "calibrated_rel_pert": measured}
        l2, ce = relative_errors(xs_orig, xs_rec), collapse_errors(xs_orig, xs_rec, w)
        recon[name] = {f"{n}/MT{mt}": {"rel_l2": float(l2[r]), "collapse_err": float(ce[r]),
                                       "collapsed_orig_b": float(xs_orig[r] @ w),
                                       "collapsed_rec_b": float(xs_rec[r] @ w)}
                       for r, (n, mt) in enumerate(rows)}
        method_ctx[f"latent_{name}"] = base | rec_base | {"model": model, "z0": z0, "xs_rec": xs_rec,
                                                          "code_std": s, "scale": c}
        if cfg.latent_anchor or prior_info is not None:
            method_ctx[f"latent_{name}_anchored"] = method_ctx[f"latent_{name}"] | {
                "anchor": True} | ({"tot_base": tot_orig, "xs_base": xs_orig} if tot_orig else {})
        log.info("nominal k_inf (%s, k=%d): %.5f | latent scale %s", name, model.k, k_rec[name], c)
    method_ctx["full"] = base  # L added inside the timed section below

    from pyspark.sql import types as T

    # cap batch size so one task's [batch, R, N] arrays stay small at large N
    batch_size = max(1, min(cfg.batch_size, cfg.max_batch_values // (len(rows) * X.shape[1])))
    if batch_size != cfg.batch_size:
        log.info("MC batch size %d → %d (N=%d)", cfg.batch_size, batch_size, X.shape[1])
        for m in method_ctx:
            method_ctx[m] = method_ctx[m] | {"batch_size": batch_size}
    sc = spark.sparkContext
    n_batches = math.ceil(cfg.n_samples / batch_size)
    results, dfs, samples = {}, [], {}
    schema = T.StructType([
        T.StructField("method", T.StringType()), T.StructField("sample_id", T.IntegerType()),
        T.StructField("k_inf", T.DoubleType()), T.StructField("rel_pert_rms", T.DoubleType()),
    ])
    for method, mctx in method_ctx.items():
        t0 = time.perf_counter()
        if method == "full" and prior_info is None:   # building the correlation factor is part of full-space cost
            le = np.log10(energies)
            if len(le) <= cfg.full_corr_n:
                mctx = mctx | {"L": corr_factor(le, cfg.corr_len_decades)}
            else:
                L, interp = coarse_noise_plan(le, cfg.full_corr_n, cfg.corr_len_decades)
                mctx = mctx | {"L": L, "interp": interp}
        bc = sc.broadcast(mctx)
        # a torch model costs ~0.5-1 GB per Python worker at N=20000; fewer partitions
        # bound concurrent copies (batches stay seeded by batch id → same results)
        heavy = hasattr(mctx.get("model"), "net")
        n_parts = min(n_batches, cfg.torch_partitions) if heavy else n_batches
        out = (sc.parallelize(range(n_batches), n_parts)
                 .flatMap(lambda b, m=method, bc=bc: run_batch(b, bc.value, m))
                 .collect())
        seconds = time.perf_counter() - t0
        bc.unpersist()
        ks = np.array([r[2] for r in out])
        results[method] = {
            "mean": float(ks.mean()), "std": float(ks.std(ddof=1)),
            "rel_pert_rms_mean": float(np.mean([r[3] for r in out])),
            "seconds": round(seconds, 2),
        }
        dfs.append(spark.createDataFrame(out, schema))
        samples[method] = out
        log.info("%s MC: %s", method, results[method])

    if prior_info is not None:      # paired draws: how much of full-space Δk each latent method carries
        by = {m: np.array([r[2] for r in sorted(o, key=lambda r: r[1])])
              for m, o in samples.items()}
        dk_full = by["full"] - by["full"].mean()
        for m in by:
            if m == "full":
                continue
            dk = by[m] - by[m].mean()
            results[m]["paired_with_full"] = {
                "corr": float(np.corrcoef(dk, dk_full)[0, 1]),
                "slope": float(dk @ dk_full / (dk_full @ dk_full)),
                "std_ratio": float(dk.std() / dk_full.std()),
                "rms_diff_over_full_std": float(np.sqrt(np.mean((dk - dk_full) ** 2)) / dk_full.std()),
            }

    union = dfs[0]
    for d in dfs[1:]:
        union = union.unionByName(d)
    union.write.mode("overwrite").partitionBy("method").parquet(out_uri)

    summary = {
        "fom": cfg.fom, "k_inf_nominal_original": k_orig, "k_inf_nominal_original_dilute": k_orig_dilute,
        "k_inf_nominal_reconstructed": k_rec,
        "sigma_p": base.get("sigma_p"),
        "latent": latent_info, "reactor_reconstruction": recon, "perturbed_rows": [f"{n}/MT{mt}" for n, mt in rows],
        "nu_source": nu_src, "sigma_log10_full": base["sigma_f"] if prior_info is None else None,
        "prior": prior_info or {"kind": "synthetic"},
        "config": asdict(cfg) | {"flux": asdict(cfg.flux), "effective_batch_size": batch_size},
        "mc": results,
    }
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    Path(summary_path).write_text(json.dumps(summary, indent=1))
    return summary
