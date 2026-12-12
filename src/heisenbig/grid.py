"""Stage 2a — resample every (nuclide, MT) curve onto one shared log-uniform grid.

Evaluation goes through ``endf.Tabulated1D`` so the ENDF interpolation laws are
respected (never plain ``np.interp``, AGENTS.md §5); values outside a curve's
tabulated range (e.g. below a threshold) are 0.

Two modes:

* ``point``   — σ evaluated at each grid energy. Right for smooth curves (ENDF MF=3).
* ``average`` — σ averaged over each grid bin (edges at the geometric midpoints
  between grid energies), computed exactly for lin-lin data. Used for dense
  POINT2025 curves: with ~10⁵ points per curve, narrow resonances fall *between*
  grid energies, so point sampling aliases (hits or misses peaks at random),
  while bin averages keep each bin's reaction-rate integral ∫σ dE.

Output: a "wide" Parquet table, one row per (nuclide, MT), with the resampled
values in an array column ``xs`` of length N (column j ↔ grid energy j), and the
grid definition as JSON next to it.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from heisenbig.etl import arrays_to_tab


@dataclass(frozen=True)
class Grid:
    emin: float = 1e-5   # eV
    emax: float = 2e7    # eV (20 MeV)
    n: int = 2000
    mode: str = "point"  # "point" | "average"

    def __post_init__(self):
        if self.mode not in ("point", "average"):
            raise ValueError(f"unknown grid mode: {self.mode}")

    @property
    def energies(self) -> np.ndarray:
        return np.logspace(np.log10(self.emin), np.log10(self.emax), self.n)

    @property
    def edges(self) -> np.ndarray:
        """n+1 bin edges: first energy, geometric midpoints between grid energies, last energy."""
        e = self.energies
        return np.concatenate([e[:1], np.sqrt(e[:-1] * e[1:]), e[-1:]])

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        d = asdict(self) | {"spacing": "log-uniform", "unit": "eV", "energies": self.energies.tolist()}
        Path(path).write_text(json.dumps(d))

    @classmethod
    def load(cls, path: str | Path) -> "Grid":
        d = json.loads(Path(path).read_text())
        return cls(d["emin"], d["emax"], d["n"], d.get("mode", "point"))


def resample(tab, energies: np.ndarray) -> np.ndarray:
    """Evaluate a Tabulated1D on ``energies``; exactly 0 outside [x0, x_last]."""
    energies = np.asarray(energies, dtype=float)
    out = np.zeros_like(energies)
    x = np.asarray(tab.x)
    inside = (energies >= x[0]) & (energies <= x[-1])
    if inside.any():
        out[inside] = np.asarray(tab(energies[inside]), dtype=float)
    return out


def _cum_integral_linlin(x: np.ndarray, y: np.ndarray, e: np.ndarray) -> np.ndarray:
    """∫_{x0}^{e} σ dE for piecewise-linear σ (0 outside [x0, x_last]), exact."""
    seg = np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))])
    ec = np.clip(e, x[0], x[-1])
    # interval i = [x_i, x_{i+1}] containing ec; side="right"-1 skips zero-width
    # discontinuity intervals (repeated energies), whose integral is 0 anyway
    i = np.clip(np.searchsorted(x, ec, side="right") - 1, 0, len(x) - 2)
    dx = np.diff(x)[i]
    d = ec - x[i]
    slope = np.where(dx > 0, (y[i + 1] - y[i]) / np.where(dx > 0, dx, 1.0), 0.0)
    return seg[i] + y[i] * d + 0.5 * slope * d * d


def resample_average(tab, edges: np.ndarray) -> np.ndarray:
    """Mean of a lin-lin Tabulated1D over each bin [edges[j], edges[j+1]] (σ = 0
    outside its tabulated range). Curves with any other interpolation law fall back
    to point values at the bin's geometric centre."""
    x = np.asarray(tab.x, dtype=float)
    y = np.asarray(tab.y, dtype=float)
    edges = np.asarray(edges, dtype=float)
    if len(x) < 2 or np.any(np.asarray(tab.interpolation) != 2):
        return resample(tab, np.sqrt(edges[:-1] * edges[1:]))
    c = _cum_integral_linlin(x, y, edges)
    return np.diff(c) / np.diff(edges)


def resample_long(spark, long_uri: str, wide_uri: str, grid: Grid, grid_path: str | Path) -> dict:
    """Group the long table by curve and resample each group with applyInPandas."""
    import pandas as pd
    from pyspark.sql import types as T

    energies, edges, mode = grid.energies, grid.edges, grid.mode
    key_cols = ["nuclide", "za", "mat", "mt", "reaction", "temperature_k"]

    def _resample_group(pdf: pd.DataFrame) -> pd.DataFrame:
        pdf = pdf.sort_values("idx")
        tab = arrays_to_tab(pdf["energy_ev"].to_numpy(), pdf["xs_barn"].to_numpy(),
                            pdf["interp_law"].to_numpy())
        row = {c: pdf[c].iloc[0] for c in key_cols}
        row["n_points"] = len(pdf)
        xs = resample_average(tab, edges) if mode == "average" else resample(tab, energies)
        row["xs"] = xs.tolist()
        return pd.DataFrame([row])

    schema = T.StructType([
        T.StructField("nuclide", T.StringType()), T.StructField("za", T.IntegerType()),
        T.StructField("mat", T.IntegerType()), T.StructField("mt", T.IntegerType()),
        T.StructField("reaction", T.StringType()), T.StructField("temperature_k", T.DoubleType()),
        T.StructField("n_points", T.IntegerType()),
        T.StructField("xs", T.ArrayType(T.DoubleType())),
    ])
    long_df = spark.read.parquet(long_uri)
    # temperature is part of the curve key: several POINT2025 temperatures can share a table
    wide = long_df.groupBy("nuclide", "mt", "temperature_k").applyInPandas(_resample_group, schema)
    wide.orderBy("nuclide", "mt", "temperature_k").write.mode("overwrite").parquet(wide_uri)
    grid.save(grid_path)
    n_rows = spark.read.parquet(wide_uri).count()
    return {"rows": n_rows, "grid_n": grid.n, "emin": grid.emin, "emax": grid.emax, "mode": grid.mode}


def load_wide(spark, wide_uri: str, where: str | None = None):
    """Wide table → (pandas metadata frame, X[rows, N] numpy matrix). ``where`` is an
    optional Spark SQL filter, e.g. "temperature_k = 600.0", to load one slice."""
    df = spark.read.parquet(wide_uri)
    if where:
        df = df.where(where)
    pdf = df.orderBy("nuclide", "mt", "temperature_k").toPandas()
    X = np.vstack(pdf["xs"].to_numpy()) if len(pdf) else np.zeros((0, 0))
    return pdf.drop(columns=["xs"]), X
