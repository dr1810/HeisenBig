"""Stage 1 — ETL: ENDF-6 files → long-format Parquet (AGENTS.md §7 schema).

Two inputs, both ENDF-6 text read with ``endf.Material``:

* ``source='endf'``  — the evaluated library (``n-092_U_235.endf``), 0 K; in the
  resolved resonance region MF=3 is only a background (resonances are MF=2 parameters).
* ``source='point'`` — NNDC POINT2025 (``ZA092235``, ``ZA095242.m1``): resonances
  reconstructed and Doppler-broadened, all lin-lin, one directory per temperature.
  The temperature is read from MF=1/MT=451.

Spark distributes the *file paths*; each worker parses its own file with the
``endf`` package and emits one record per (file, MT) curve with the points as
arrays. Spark then explodes the arrays into one row per energy point. The driver
never parses a material.

    python -m heisenbig.etl --nuclides U235 U238 H1 O16
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

# MF=3 reactions kept by the thin pipeline.
REACTIONS = {1: "total", 2: "elastic", 18: "fission", 102: "capture"}

_FNAME = re.compile(r"^n-(\d{3})_([A-Za-z]+)_(\d{3})(m\d+)?\.endf$")   # evaluated library
_FNAME_POINT = re.compile(r"^ZA(\d{3})(\d{3})(?:\.(m\d+))?$")          # POINT2025


def _symbol(z: int) -> str:
    from endf.data import ATOMIC_SYMBOL

    return ATOMIC_SYMBOL[z]


def file_source(path: str | Path) -> str:
    """'endf' or 'point', from the filename pattern."""
    name = Path(path).name
    if _FNAME.match(name):
        return "endf"
    if _FNAME_POINT.match(name):
        return "point"
    raise ValueError(f"unrecognised ENDF filename: {path}")


def nuclide_name(path: str | Path) -> str:
    """GNDS-style name from an NNDC filename: n-092_U_235.endf → 'U235',
    n-095_Am_242m1.endf → 'Am242_m1', n-006_C_000.endf → 'C0' (natural element).
    POINT2025 names map to the same strings: ZA092235 → 'U235', ZA095242.m1 → 'Am242_m1'."""
    name = Path(path).name
    if m := _FNAME.match(name):
        _, sym, a, meta = m.groups()
    elif m := _FNAME_POINT.match(name):
        z, a, meta = m.groups()
        sym = _symbol(int(z))
    else:
        raise ValueError(f"unrecognised ENDF filename: {path}")
    return f"{sym}{int(a)}" + (f"_{meta}" if meta else "")


def list_endf_files(raw_dir: str | Path, nuclides: list[str] | None = None) -> list[str]:
    """All recognised material files in ``raw_dir`` (``*.endf`` or POINT2025 ``ZA*``),
    sorted, optionally limited to ``nuclides``."""
    files = []
    for p in Path(raw_dir).iterdir():
        try:
            file_source(p)
        except ValueError:
            continue
        files.append(str(p))
    files.sort()
    if nuclides:
        wanted = set(nuclides)
        files = [f for f in files if nuclide_name(f) in wanted]
        missing = wanted - {nuclide_name(f) for f in files}
        if missing:
            raise FileNotFoundError(f"no ENDF file for: {sorted(missing)} in {raw_dir}")
    return files


# ---------------------------------------------------------------------------
# Tabulated1D <-> per-point arrays
#
# ENDF NBT/INT: region r covers 1-based points NBT[r-1]..NBT[r]; the interval
# ending at 1-based point p (p > NBT[r-1], p <= NBT[r]) uses INT[r]. We store, per
# point, the law of the interval that ENDS at that point (the first point copies
# the second), which is enough to rebuild an equivalent Tabulated1D.
# ---------------------------------------------------------------------------

def tab_to_arrays(tab) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(tab.x, dtype=float)
    y = np.asarray(tab.y, dtype=float)
    nbt = np.asarray(tab.breakpoints, dtype=int)
    laws = np.asarray(tab.interpolation, dtype=int)
    counts = np.diff(np.concatenate([[0], nbt]))
    law = np.repeat(laws, counts)
    if law.size != x.size:  # defensive: malformed NBT → single region
        law = np.full(x.size, laws[-1] if laws.size else 2)
    return x, y, law.astype(np.int32)


def arrays_to_tab(x, y, law):
    import endf

    x = np.asarray(x, dtype=float)
    law = np.asarray(law, dtype=int).copy()
    if law.size > 1:
        law[0] = law[1]
    # Each run of equal laws is one region; it ends (1-based NBT) at the run's last point.
    run_ends = np.nonzero(np.diff(law))[0]          # 0-based last index of each run but the final one
    nbt = [int(i) + 1 for i in run_ends] + [len(x)]
    ints = [int(law[n - 1]) for n in nbt]
    return endf.Tabulated1D(x, np.asarray(y, dtype=float), nbt, ints)


def read_material(path: str | Path, skip_mf=(2,)):
    """``endf.Material`` without the files in ``skip_mf``.

    MF=2 (resonance parameters) is never used here, and endf 0.1.12 fails on the
    unresolved-region MF=2 records of 53 POINT2025 materials (float-formatted
    integer fields). Dropping those lines (MF in columns 71-72) avoids the parse."""
    import io
    import warnings

    import endf

    skip = {f"{mf:2d}" for mf in skip_mf}
    with open(path) as fh:
        text = "".join(line for line in fh if line[70:72] not in skip)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "MF=31 ... ignored" noise
        return endf.Material(io.StringIO(text))


def parse_endf_file(path: str) -> list[tuple]:
    """Worker-side: parse one file → [('ok', record) | ('err', path, message)]."""
    try:
        mat = read_material(path)
        name = nuclide_name(path)
        temperature = float(mat.section_data.get((1, 451), {}).get("TEMP", 0.0))
        out = []
        for mt, reaction in REACTIONS.items():
            sec = mat.section_data.get((3, mt))
            if sec is None:
                continue
            x, y, law = tab_to_arrays(sec["sigma"])
            out.append(("ok", {
                "za": int(sec["ZA"]), "nuclide": name, "mat": int(mat.MAT), "mt": mt,
                "reaction": reaction, "temperature_k": temperature, "source": file_source(path),
                "energy_ev": x.tolist(), "xs_barn": y.tolist(), "interp_law": law.tolist(),
            }))
        if not out:
            out.append(("err", path, "no MF=3 section among MT " + str(list(REACTIONS))))
        return out
    except Exception as exc:  # skip + log, never crash the job
        return [("err", path, f"{type(exc).__name__}: {exc}")]


def run_etl(spark, raw_dir: str | Path | list, out_uri: str, nuclides: list[str] | None = None,
            error_log: str | Path | None = None) -> dict:
    """Parse ENDF files in parallel and write long Parquet partitioned by nuclide.

    ``raw_dir`` may be a list of directories, e.g. several POINT2025 temperatures. Their
    files go through one Spark job; curves are told apart by ``temperature_k``."""
    from pyspark import StorageLevel
    from pyspark.sql import functions as F
    from pyspark.sql import types as T

    dirs = raw_dir if isinstance(raw_dir, (list, tuple)) else [raw_dir]
    files = [f for d in dirs for f in list_endf_files(d, nuclides)]
    log.info("ETL: %d ENDF files from %d dir(s)", len(files), len(dirs))
    sc = spark.sparkContext
    parsed = sc.parallelize(files, numSlices=max(1, len(files))).flatMap(parse_endf_file)
    parsed.persist(StorageLevel.MEMORY_AND_DISK)

    errors = parsed.filter(lambda r: r[0] == "err").map(lambda r: (r[1], r[2])).collect()
    for path, msg in errors:
        log.warning("ETL skipped %s: %s", path, msg)

    curve_schema = T.StructType([
        T.StructField("za", T.IntegerType()), T.StructField("nuclide", T.StringType()),
        T.StructField("mat", T.IntegerType()), T.StructField("mt", T.IntegerType()),
        T.StructField("reaction", T.StringType()), T.StructField("temperature_k", T.DoubleType()),
        T.StructField("source", T.StringType()),
        T.StructField("energy_ev", T.ArrayType(T.DoubleType())),
        T.StructField("xs_barn", T.ArrayType(T.DoubleType())),
        T.StructField("interp_law", T.ArrayType(T.IntegerType())),
    ])
    curves = spark.createDataFrame(parsed.filter(lambda r: r[0] == "ok").map(lambda r: r[1]), curve_schema)

    long_df = (
        curves.select(
            "za", "nuclide", "mat", "mt", "reaction", "temperature_k", "source",
            F.posexplode(F.arrays_zip("energy_ev", "xs_barn", "interp_law")).alias("idx", "p"),
        )
        .select(
            "za", "nuclide", "mat", "mt", "reaction", "temperature_k",
            F.col("p.energy_ev").alias("energy_ev"), F.col("p.xs_barn").alias("xs_barn"),
            F.col("p.interp_law").alias("interp_law"),
            "source",
            # point order within a curve; needed because ENDF repeats energies at
            # discontinuities, so sorting by energy alone is ambiguous.
            F.col("idx").cast("int").alias("idx"),
        )
    )
    long_df.write.mode("overwrite").partitionBy("nuclide").parquet(out_uri)
    parsed.unpersist()

    written = spark.read.parquet(out_uri)
    stats = {
        "files": len(files), "failed": len(errors),
        "rows": written.count(),
        "curves": written.select("nuclide", "mt", "temperature_k").distinct().count(),
        "nuclides": written.select("nuclide").distinct().count(),
    }
    if error_log:
        Path(error_log).parent.mkdir(parents=True, exist_ok=True)
        Path(error_log).write_text(json.dumps([{"path": p, "error": m} for p, m in errors], indent=1))
    log.info("ETL done: %s", stats)
    return stats


def main(argv=None):
    from heisenbig.spark import get_spark

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", nargs="+", default=["data/raw/endf-b8.1/neutrons"],
                    help="evaluated library, or POINT2025 temperature dir(s) (data/raw/point2025/293.6K …)")
    ap.add_argument("--out", default="data/processed/xs_long")
    ap.add_argument("--nuclides", nargs="*", help="limit to these nuclides, e.g. U235 H1 (default: all)")
    ap.add_argument("--hdfs", action="store_true", help="write to HDFS (out is then an HDFS path)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    spark = get_spark("heisenbig-etl", hdfs=a.hdfs)
    t0 = time.perf_counter()
    stats = run_etl(spark, a.raw_dir, a.out, a.nuclides)
    stats["seconds"] = round(time.perf_counter() - t0, 1)
    stats["spark_master"] = spark.sparkContext.master
    stats["default_parallelism"] = spark.sparkContext.defaultParallelism
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
