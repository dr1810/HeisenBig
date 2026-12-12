"""Physical perturbation prior from ENDF covariance files (MF=33 σ, MF=31 ν̄).

The synthetic stage-3 prior (0.75 % RMS, squared-exponential kernel) gives a k_inf
spread that only reflects our own choice of noise. This module builds the prior the
evaluators published instead: relative group covariances of the reactor rows
(U-235/U-238 fission and capture, H-1/O-16 capture) and of ν̄_total, including the
cross-reaction (U-235 σf–σc) and cross-material (U-235 σf – U-238 σf/σc) blocks.

Representation
--------------
Each *parameter* p = (nuclide, quantity), quantity ∈ {18, 102, "nu"}, has a group
structure ``edges[p]``: the union of every energy boundary in any block that touches
that nuclide. Each source block (row grid × column grid, relative covariance, piecewise
constant per group, as in ENDF-6) is expanded onto the target grids exactly. The joint
relative covariance C over all parameter groups is the sum of all blocks, symmetrised.

Sampling (``Prior.sample``) is log-normal, the usual choice for relative covariances of
positive quantities: ln m ~ N(−diag(Σ)/2, Σ), Σ = ln(1 + C), so E[m] = 1 and
Cov(m) = C exactly. A grid point takes the multiplier of the group that contains it
(1 outside the covariance range).

Format notes (ENDF-6 manual §33)
--------------------------------
* LB=1: diagonal, F_k is the relative variance on [E_k, E_k+1).  LB=2: fully correlated, f_k f_l.
* LB=5: LS=1 symmetric (upper triangle, row-wise), LS=0 full (NE−1)² row-major.
* LB=6: rectangular (NER−1)×(NEC−1) between MT (rows) and MT1 (columns).
* endf 0.1.12 mis-reads LB 0–4 records (drops the last pairs), so sections are parsed
  here with its record readers. LB 0, 3, 4, 8, 9 do not occur for the reactor nuclides and
  are skipped with a warning.
* MF=31/MT452 is derived (NC: ν̄_total = ν̄_delayed + ν̄_prompt). Relative covariance of
  ν̄_total is taken as that of ν̄_prompt (MT456). The delayed fraction is < 1.6 %, so its
  contribution to the relative variance is < (0.016 · 5 %)² ≈ 1e-6.
* Cross-material blocks (MAT1 ≠ 0) are used when the partner material is also a
  parameter. NC-type (derived) subsections of MF=33 are ignored (none occur for these rows).
"""
from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

NU = "nu"


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------
def _parse_section(text: str) -> list[dict]:
    """MF=31/33 section text → subsections [{MAT1, MT1, blocks: [(row_e, col_e, F)]}]."""
    from endf.records import get_cont_record, get_head_record, get_list_record

    f = io.StringIO(text)
    _, _, _, _, _, nl = get_head_record(f)
    subs = []
    for _ in range(nl):
        _, _, mat1, mt1, nc, ni = get_cont_record(f)
        for _ in range(nc):                      # derived subsections: skip their records
            lty = get_cont_record(f)[3]
            get_list_record(f)
            log.debug("skipping NC subsection (LTY=%d)", lty)
        blocks, skipped = [], []
        for _ in range(ni):
            (_, _, l1, lb, nt, n2), v = get_list_record(f)
            v = np.asarray(v, dtype=float)
            if lb in (1, 2):
                npairs, lt = n2, l1
                k = v[: 2 * (npairs - lt)]
                e, fk = k[0::2], k[1::2][:-1]
                F = np.diag(fk) if lb == 1 else np.outer(fk, fk)
                blocks.append((e, e, F))
            elif lb == 5:
                ne, ls = n2, l1
                e, vals = v[:ne], v[ne:]
                g = ne - 1
                if ls == 1:
                    F = np.zeros((g, g))
                    F[np.triu_indices(g)] = vals
                    F = F + F.T - np.diag(np.diag(F))
                else:
                    F = vals.reshape(g, g)
                blocks.append((e, e, F))
            elif lb == 6:
                ner = n2
                nec = (nt - 1) // ner
                er, ec = v[:ner], v[ner:ner + nec]
                F = v[ner + nec:].reshape(ner - 1, nec - 1)
                blocks.append((er, ec, F))
            else:
                skipped.append(lb)
        if skipped:
            log.warning("MAT1=%d MT1=%d: skipped unsupported LB=%s", mat1, mt1, skipped)
        subs.append({"MAT1": int(mat1), "MT1": int(mt1), "blocks": blocks})
    return subs


def _expand(re_: np.ndarray, ce: np.ndarray, F: np.ndarray, tr: np.ndarray, tc: np.ndarray) -> np.ndarray:
    """Piecewise-constant block on (re_, ce) → values on target groups (tr, tc).
    Targets refine the sources (union grids), so a target group lies in one source group;
    the geometric midpoint picks it. Outside the source range → 0."""
    def idx(src, tgt):
        mid = np.sqrt(tgt[:-1] * tgt[1:]) if tgt[0] > 0 else 0.5 * (tgt[:-1] + tgt[1:])
        i = np.searchsorted(src, mid, side="right") - 1
        return np.where((mid > src[0]) & (mid < src[-1]), i, -1)
    ir, ic = idx(re_, tr), idx(ce, tc)
    out = np.zeros((len(tr) - 1, len(tc) - 1))
    vr, vc = ir >= 0, ic >= 0
    out[np.ix_(vr, vc)] = F[np.ix_(ir[vr], ic[vc])]
    return out


# ---------------------------------------------------------------------------
# prior
# ---------------------------------------------------------------------------
@dataclass
class Prior:
    params: list[tuple]                 # [(nuclide, 18 | 102 | "nu")]
    edges: list[np.ndarray]             # group boundaries per parameter (eV)
    cov: np.ndarray                     # joint relative covariance [D, D] (PSD-repaired)
    info: dict = field(default_factory=dict)

    @property
    def offsets(self) -> np.ndarray:
        return np.concatenate([[0], np.cumsum([len(e) - 1 for e in self.edges])])

    def rel_std(self, p) -> tuple[np.ndarray, np.ndarray]:
        """(edges, relative std per group) of parameter p."""
        i = self.params.index(p)
        o = self.offsets
        return self.edges[i], np.sqrt(np.diag(self.cov)[o[i]:o[i + 1]])

    def lognormal(self) -> tuple[np.ndarray, np.ndarray]:
        """(mu, L) with ln m = mu + L ε reproducing E[m] = 1 and Cov(m) = cov."""
        S = np.log1p(np.clip(self.cov, -0.99, None))
        lam, V = np.linalg.eigh(S)
        L = V * np.sqrt(np.clip(lam, 0.0, None))
        return -0.5 * np.diag(S), L

    def grid_index(self, energies: np.ndarray) -> list[np.ndarray]:
        """Per parameter: joint-vector index of the group containing each grid energy,
        or −1 outside the covariance range."""
        out, o = [], self.offsets
        for i, e in enumerate(self.edges):
            g = np.searchsorted(e, energies, side="right") - 1
            inside = (energies >= e[0]) & (energies < e[-1]) & (g >= 0) & (g < len(e) - 1)
            out.append(np.where(inside, o[i] + g, -1))
        return out


def build_prior(cov_dir: str | Path, rows: list[tuple], nubar_nuclides=("U235", "U238")) -> Prior:
    """Relative-covariance prior for ``rows`` [(nuclide, mt)] plus ν̄_total of
    ``nubar_nuclides`` (pass () to leave ν̄ unperturbed)."""
    from heisenbig.etl import list_endf_files, read_material

    params = [(n, int(mt)) for n, mt in rows] + [(n, NU) for n in nubar_nuclides]
    nuclides = sorted({p[0] for p in params})
    mats, raw = {}, {}
    for n in nuclides:
        (path,) = list_endf_files(cov_dir, [n])
        mat = read_material(path)
        mats[n] = mat.MAT
        raw[n] = mat.section_text
    by_mat = {m: n for n, m in mats.items()}

    # collect blocks keyed by ordered parameter pair
    blocks: dict[tuple, list] = {}
    missing = []
    for p in params:
        n, q = p
        mf, mt = (31, 456) if q == NU else (33, q)
        if (mf, mt) not in raw[n]:
            missing.append(f"{n}/MF{mf}/MT{mt}")
            continue
        for sub in _parse_section(raw[n][mf, mt]):
            n1 = n if sub["MAT1"] == 0 else by_mat.get(sub["MAT1"])
            q1 = NU if (q == NU and sub["MT1"] == 456) else sub["MT1"]
            p1 = (n1, q1)
            if n1 is None or p1 not in params:
                continue
            if (p1, p) in blocks and p1 != p:   # pair already given from the other side
                continue
            blocks.setdefault((p, p1), []).extend(sub["blocks"])
    if missing:
        log.warning("no covariance data for %s: left unperturbed", missing)

    # union group structure per nuclide
    pts: dict[str, set] = {n: set() for n in nuclides}
    for (p, p1), bl in blocks.items():
        for re_, ce, _ in bl:
            pts[p[0]].update(re_.tolist())
            pts[p1[0]].update(ce.tolist())
    edges = []
    for n, _ in params:
        e = np.array(sorted(pts[n])) if pts[n] else np.array([1e-5, 2e7])
        edges.append(e)

    prior = Prior(params, edges, np.zeros((1, 1)))
    o = prior.offsets
    C = np.zeros((o[-1], o[-1]))
    for (p, p1), bl in blocks.items():
        i, j = params.index(p), params.index(p1)
        for re_, ce, F in bl:
            B = _expand(re_, ce, F, edges[i], edges[j])
            C[o[i]:o[i + 1], o[j]:o[j + 1]] += B
            if i != j:
                C[o[j]:o[j + 1], o[i]:o[i + 1]] += B.T
    C = 0.5 * (C + C.T)

    lam, V = np.linalg.eigh(C)
    neg = lam < 0
    info = {
        "params": [f"{n}/{'nu' if q == NU else 'MT%d' % q}" for n, q in params],
        "groups": [len(e) - 1 for e in edges],
        "blocks": sorted(f"{a[0]}/{a[1]}~{b[0]}/{b[1]}" for a, b in blocks),
        "missing": missing,
        "neg_eig_count": int(neg.sum()),
        "neg_eig_frac_of_trace": float(-lam[neg].sum() / max(lam[~neg].sum(), 1e-300)),
    }
    if neg.any():
        C = (V * np.clip(lam, 0.0, None)) @ V.T
        log.info("covariance PSD repair: %d negative eigenvalues (%.2e of trace)",
                 info["neg_eig_count"], info["neg_eig_frac_of_trace"])
    prior.cov = C
    prior.info = info
    return prior


# ---------------------------------------------------------------------------
# linear (sandwich-rule) propagation to k_inf
# ---------------------------------------------------------------------------
def kinf_sensitivities(prior: Prior, energies: np.ndarray, xs_rows: np.ndarray, rows: list[tuple],
                       nu: dict, densities: dict, w: np.ndarray) -> np.ndarray:
    """S[d] = ∂ln k_inf / ∂x_d for a relative perturbation x_d of joint group d
    (k_inf = P/A, P = Σ N <ν σf>, A = Σ N <σf + σc>)."""
    rix = {r: i for i, r in enumerate(rows)}
    P = sum(densities[n] * (np.asarray(nu.get(n, 0.0)) * xs_rows[rix[(n, 18)]]) @ w
            for n in densities if (n, 18) in rix)
    A = sum(densities[n] * xs_rows[rix[(n, mt)]] @ w for n in densities for mt in (18, 102) if (n, mt) in rix)
    S = np.zeros(prior.offsets[-1])
    for p, gi in zip(prior.params, prior.grid_index(energies)):
        n, q = p
        if q == NU:
            if (n, 18) not in rix:
                continue
            contrib = densities[n] * np.asarray(nu[n]) * xs_rows[rix[(n, 18)]] * w / P
        elif q == 18:
            sf = xs_rows[rix[p]]
            contrib = densities[n] * (np.asarray(nu.get(n, 0.0)) * sf * w / P - sf * w / A)
        else:
            contrib = -densities[n] * xs_rows[rix[p]] * w / A
        ok = gi >= 0
        np.add.at(S, gi[ok], contrib[ok])
    return S


def sandwich(prior: Prior, S: np.ndarray) -> dict:
    """Relative k_inf variance SᵀCS and its split into parameter-pair contributions."""
    o, C = prior.offsets, prior.cov
    names = prior.info["params"]
    contrib = {}
    for i in range(len(names)):
        for j in range(i, len(names)):
            v = S[o[i]:o[i + 1]] @ C[o[i]:o[i + 1], o[j]:o[j + 1]] @ S[o[j]:o[j + 1]]
            v = v if i == j else 2 * v
            if abs(v) > 0:
                key = names[i] if i == j else f"{names[i]} x {names[j]}"
                contrib[key] = float(v)
    var = float(S @ C @ S)
    return {"rel_var": var, "rel_std": float(np.sqrt(max(var, 0.0))),
            "contributions_rel_var": dict(sorted(contrib.items(), key=lambda kv: -abs(kv[1])))}
