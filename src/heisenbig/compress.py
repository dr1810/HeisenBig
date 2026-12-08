"""Stage 2b — compress resampled curves into a low-dimensional latent space.

Features are ``log10(xs + EPS)`` (cross sections span ~10 decades). PCA is the
baseline compressor; anything implementing :class:`Compressor` (e.g. a PyTorch
autoencoder later) can replace it without touching the UQ stage, which only calls
``encode`` / ``decode`` and works in *linear* cross-section space.
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

EPS = 1e-10
K_CANDIDATES = (2, 4, 8, 16, 32, 64)


def to_features(xs: np.ndarray) -> np.ndarray:
    return np.log10(np.clip(xs, 0.0, None) + EPS)


def from_features(f: np.ndarray) -> np.ndarray:
    return np.clip(10.0 ** f - EPS, 0.0, None)


class Compressor(Protocol):
    k: int

    def fit(self, xs: np.ndarray) -> "Compressor": ...
    def encode(self, xs: np.ndarray) -> np.ndarray: ...   # linear xs [n, N] -> z [n, k]
    def decode(self, z: np.ndarray) -> np.ndarray: ...    # z [n, k] -> linear xs [n, N]
    def save(self, path: str | Path) -> None: ...


class PCACompressor:
    """PCA in log10 feature space. Fitted once with ``k_max`` components;
    ``with_k`` returns a view truncated to the first k (PCA bases are nested)."""

    def __init__(self, k: int = 16, k_max: int | None = None, random_state: int = 0):
        self.k = k
        self.k_max = max(k, k_max or k)
        self.random_state = random_state
        self.pca = None

    def fit(self, xs: np.ndarray) -> "PCACompressor":
        from sklearn.decomposition import PCA

        n_comp = min(self.k_max, *xs.shape)
        self.pca = PCA(n_components=n_comp, random_state=self.random_state).fit(to_features(xs))
        self.k = min(self.k, n_comp)
        return self

    def with_k(self, k: int) -> "PCACompressor":
        c = PCACompressor(k=min(k, self.pca.n_components_), k_max=self.k_max, random_state=self.random_state)
        c.pca = self.pca
        return c

    @property
    def components(self) -> np.ndarray:   # [k, N], orthonormal rows
        return self.pca.components_[: self.k]

    @property
    def mean(self) -> np.ndarray:         # [N]
        return self.pca.mean_

    def encode(self, xs: np.ndarray) -> np.ndarray:
        return (to_features(xs) - self.mean) @ self.components.T

    def decode(self, z: np.ndarray) -> np.ndarray:
        return from_features(z @ self.components + self.mean)

    def save(self, path: str | Path) -> None:
        import joblib

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"k": self.k, "k_max": self.k_max, "pca": self.pca}, path)

    @classmethod
    def load(cls, path: str | Path) -> "PCACompressor":
        import joblib

        d = joblib.load(path)
        c = cls(k=d["k"], k_max=d["k_max"])
        c.pca = d["pca"]
        return c


def relative_errors(xs: np.ndarray, xs_rec: np.ndarray) -> np.ndarray:
    """Per-row relative L2 error in linear xs space: ||rec - xs|| / ||xs||."""
    num = np.linalg.norm(xs_rec - xs, axis=1)
    den = np.linalg.norm(xs, axis=1)
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)


def collapse_errors(xs: np.ndarray, xs_rec: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Per-row relative error of the flux-collapsed one-group value |<rec> - <xs>| / <xs>,
    with <g> = g @ w (w from ``uq.collapse_weights``). This is what k_inf sees; a curve
    can have a large L2 error and a small collapse error (or vice versa). Rows with
    <xs> = 0 get 0."""
    a, b = xs @ w, xs_rec @ w
    return np.where(a > 0, np.abs(b - a) / np.where(a > 0, a, 1.0), 0.0)


def error_vs_k(model: PCACompressor, xs: np.ndarray, ks=K_CANDIDATES, w: np.ndarray | None = None) -> list[dict]:
    rows = []
    for k in ks:
        if k > model.pca.n_components_:
            continue
        m = model.with_k(k)
        rec = m.decode(m.encode(xs))
        err = relative_errors(xs, rec)
        row = {
            "k": k, "mean_rel_err": float(err.mean()), "median_rel_err": float(np.median(err)),
            "p90_rel_err": float(np.quantile(err, 0.9)), "max_rel_err": float(err.max()),
            "explained_var": float(m.pca.explained_variance_ratio_[:k].sum()),
        }
        if w is not None:
            ce = collapse_errors(xs, rec, w)
            row |= {"median_collapse_err": float(np.median(ce)), "p90_collapse_err": float(np.quantile(ce, 0.9))}
        rows.append(row)
    return rows


def choose_k(rows: list[dict], target_median: float = 0.01) -> int:
    """Smallest k whose *median* per-curve relative error ≤ target, else the largest k."""
    for r in rows:
        if r["median_rel_err"] <= target_median:
            return r["k"]
    return rows[-1]["k"]


def choose_k_tolerance(rows: list[dict], key: str = "median_rel_err",
                       target: float = 0.01, rel_tol: float = 0.10) -> int:
    """Smallest k that meets ``target``, or failing that is within ``rel_tol`` of the
    best k. Used when every k plateaus above the absolute target (e.g. the AE), where
    "largest k" would waste latent dimensions for no gain."""
    best = min(r[key] for r in rows)
    threshold = max(target, best * (1 + rel_tol))
    return min(r["k"] for r in rows if r[key] <= threshold)


def train_val_split(nuclides, val_frac: float = 0.2, seed: int = 0,
                    force_train=()) -> tuple[np.ndarray, np.ndarray]:
    """Random row split (indices). Rows of ``force_train`` nuclides always go to
    training, because stage 3 encodes exactly those rows."""
    nuclides = np.asarray(nuclides)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(nuclides))
    forced = np.isin(nuclides[idx], list(force_train))
    pool = idx[~forced]
    n_val = int(round(val_frac * len(nuclides)))
    val = np.sort(pool[:n_val])
    train = np.sort(np.setdiff1d(idx, val))
    return train, val


def heldout_row(name: str, k: int, model, xs_train: np.ndarray, xs_val: np.ndarray,
                w: np.ndarray | None = None, **extra) -> dict:
    """Reconstruction metrics for one (compressor, k) on the shared split. With flux
    weights ``w``, also the one-group collapse error (see :func:`collapse_errors`)."""
    rec_val = model.decode(model.encode(xs_val))
    ev = relative_errors(xs_val, rec_val)
    et = relative_errors(xs_train, model.decode(model.encode(xs_train)))
    row = {"compressor": name, "k": k,
           "val_median_rel_err": float(np.median(ev)), "val_mean_rel_err": float(ev.mean()),
           "val_p90_rel_err": float(np.quantile(ev, 0.9)),
           "train_median_rel_err": float(np.median(et))}
    if w is not None:
        ce = collapse_errors(xs_val, rec_val, w)
        row |= {"val_median_collapse_err": float(np.median(ce)), "val_p90_collapse_err": float(np.quantile(ce, 0.9))}
    return row | extra


class HybridPCACompressor:
    """PCA with linear features in a resonance window and log10 features elsewhere.

    Log-space compressors return roughly 10^mean(log σ) where they cannot follow the
    resonances: a geometric mean, far below the ∫σ dE that reaction rates need
    (POINT2025 U-238 capture: 6.94 b → 1.94 b). Inside ``window`` (eV) this model
    uses linear σ instead, so smoothing errors average out instead of biasing low.

    Features per curve:
        s      = mean σ over the window (row scale; kept exactly as latent coordinate 0)
        lin    = σ_window / s                      (linear, scale-free)
        lg     = log10(σ_outside + EPS)
    PCA (k − 1 components) runs on [lg / a_log, β · lin / a_lin], with a_* the global
    std of each block so neither dominates by units; β re-weights the window block.
    The latent vector is z = [log10(s + EPS), PCA codes], i.e. k numbers in total.
    """

    def __init__(self, energies: np.ndarray, k: int = 16, window=(1.0, 2.0e4), beta: float = 1.0,
                 random_state: int = 0):
        self.energies = np.asarray(energies, dtype=float)
        self.k, self.window, self.beta, self.random_state = k, tuple(window), beta, random_state
        self.win = (self.energies >= window[0]) & (self.energies <= window[1])
        if not self.win.any():
            raise ValueError(f"window {window} contains no grid energy")
        self.pca, self.a_log, self.a_lin = None, 1.0, 1.0

    def _split(self, xs: np.ndarray):
        xs = np.atleast_2d(xs)
        w = np.clip(xs[:, self.win], 0.0, None)
        s = w.mean(axis=1)
        lin = w / np.where(s > 0, s, 1.0)[:, None]
        return np.log10(s + EPS), lin, to_features(xs[:, ~self.win])

    def _stack(self, lin, lg):
        return np.hstack([lg / self.a_log, self.beta * lin / self.a_lin])

    def fit(self, xs: np.ndarray) -> "HybridPCACompressor":
        from sklearn.decomposition import PCA

        _, lin, lg = self._split(xs)
        self.a_log = float(lg.std() or 1.0)
        self.a_lin = float(lin.std() or 1.0)
        n_comp = min(self.k - 1, xs.shape[0], xs.shape[1])
        self.pca = PCA(n_components=max(n_comp, 1), random_state=self.random_state).fit(self._stack(lin, lg))
        return self

    def encode(self, xs: np.ndarray) -> np.ndarray:
        ls, lin, lg = self._split(xs)
        return np.hstack([ls[:, None], self.pca.transform(self._stack(lin, lg))])

    def decode(self, z: np.ndarray) -> np.ndarray:
        z = np.atleast_2d(z)
        f = self.pca.inverse_transform(z[:, 1:])
        n_out = int((~self.win).sum())
        out = np.empty((len(z), len(self.energies)))
        out[:, ~self.win] = from_features(f[:, :n_out] * self.a_log)
        lin = np.clip(f[:, n_out:] * self.a_lin / self.beta, 0.0, None)
        out[:, self.win] = lin * (10.0 ** z[:, :1])
        return out

    def save(self, path: str | Path) -> None:
        import joblib

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "HybridPCACompressor":
        import joblib

        return joblib.load(path)


class WindowMeanPCACompressor:
    """Log-space PCA plus one exact coordinate: the mean σ over an energy ``window``.

    Control for :class:`HybridPCACompressor`: same latent budget (k − 1 PCA codes +
    log10 window mean), but the shape stays in log space and only the decoded window
    is rescaled so its mean matches the stored one. On a log-uniform grid with a 1/E
    flux every window column has the same collapse weight, so this keeps the window's
    contribution to the one-group ⟨σ⟩ exact while leaving the log shape untouched.
    """

    def __init__(self, energies: np.ndarray, k: int = 16, window=(1.0, 2.0e4), random_state: int = 0):
        self.energies = np.asarray(energies, dtype=float)
        self.k, self.window = k, tuple(window)
        self.win = (self.energies >= window[0]) & (self.energies <= window[1])
        if not self.win.any():
            raise ValueError(f"window {window} contains no grid energy")
        self.pca = PCACompressor(k=max(k - 1, 1), k_max=max(k - 1, 1), random_state=random_state)

    def fit(self, xs: np.ndarray) -> "WindowMeanPCACompressor":
        self.pca.fit(xs)
        return self

    def encode(self, xs: np.ndarray) -> np.ndarray:
        xs = np.atleast_2d(xs)
        s = np.clip(xs[:, self.win], 0.0, None).mean(axis=1)
        return np.hstack([np.log10(s + EPS)[:, None], self.pca.encode(xs)])

    def decode(self, z: np.ndarray) -> np.ndarray:
        z = np.atleast_2d(z)
        out = self.pca.decode(z[:, 1:])
        m = out[:, self.win].mean(axis=1)
        target = np.clip(10.0 ** z[:, 0] - EPS, 0.0, None)
        out[:, self.win] *= np.where(m > 0, target / np.where(m > 0, m, 1.0), 0.0)[:, None]
        return out

    def save(self, path: str | Path) -> None:
        import joblib

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "WindowMeanPCACompressor":
        import joblib

        return joblib.load(path)
