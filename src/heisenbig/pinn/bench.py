"""Scalability benchmarks: serial PyTorch inference vs Spark distributed evaluation.

    # whole suite (sizes, serial 1/all threads, Spark local[*]; core scaling at one size)
    docker compose exec dev python -m heisenbig.pinn.bench suite \
        --ckpt data/processed/pinn/runs/main/pinn/best.pt --out data/processed/pinn/bench \
        --sizes 10000 100000 1000000 10000000 --residual-sizes 10000 100000 1000000

    # one measurement (what the suite runs in a fresh subprocess per configuration)
    docker compose exec dev python -m heisenbig.pinn.bench one --engine spark --master 'local[4]' \
        --points data/processed/pinn/bench/points/n1000000 --ckpt .../best.pt

Every configuration runs in its **own process**, so Spark start-up (JVM, session) is measured
from a cold start and memory belongs to that run alone. Timing is split into phases:

serial : model_load, data_load (pyarrow → NumPy), compute_cold, compute_warm (best of repeats)
spark  : session_start, data_scan (``count()`` of the Parquet set), eval_cold (first evaluation:
         Python worker start-up + model load + compute), eval_warm (best of repeats; models are
         cached in the reused workers, the Parquet data is re-read each time)

Throughput is reported for the warm phase ("compute") and end-to-end (all phases once).
Memory is the peak summed RSS of the process tree (driver, JVM, Python workers), sampled
every 50 ms from /proc (Linux only), so short spikes can be missed; the serial run also
reports ``ru_maxrss`` (exact peak of that process).
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path

# --- memory sampling -----------------------------------------------------------------------


class TreeRSS:
    """Peak summed RSS (bytes) of this process and its descendants, sampled from /proc."""

    def __init__(self, interval: float = 0.05):
        self.interval, self.peak, self.ok = interval, 0, Path("/proc/self/status").exists()
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    @staticmethod
    def _tree_rss(root: int) -> int:
        children, rss = {}, {}
        for d in Path("/proc").iterdir():
            if not d.name.isdigit():
                continue
            try:
                stat = (d / "stat").read_text()
                ppid = int(stat.rsplit(")", 1)[1].split()[1])
                for line in (d / "status").read_text().splitlines():
                    if line.startswith("VmRSS:"):
                        rss[int(d.name)] = int(line.split()[1]) * 1024
                        break
                children.setdefault(ppid, []).append(int(d.name))
            except (OSError, ValueError, IndexError):
                continue
        total, stack = 0, [root]
        while stack:
            p = stack.pop()
            total += rss.get(p, 0)
            stack.extend(children.get(p, []))
        return total

    def _run(self):
        me = os.getpid()
        while not self._stop.is_set():
            self.peak = max(self.peak, self._tree_rss(me))
            self._stop.wait(self.interval)

    def __enter__(self):
        if self.ok:
            self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self.ok:
            self._t.join()

    @property
    def peak_mb(self):
        return round(self.peak / 2 ** 20, 1) if self.ok else None


# --- one measurement -------------------------------------------------------------------------

def run_one(engine: str, points: str, ckpt: str, residual: bool, master: str | None, threads: int | None,
            repeats: int, arrow_batch: int, target_partitions: int | None) -> dict:
    from heisenbig.pinn import distributed as D

    meta = json.loads(Path(points, "_points.json").read_text())
    n = meta["n"]
    rec = {"engine": engine, "n": n, "residual": residual, "points": str(points), "ckpt": str(ckpt),
           "parquet_bytes": meta["bytes"], "status": "ok"}
    with TreeRSS() as mem:
        if engine == "serial":
            t0 = time.perf_counter()
            r = D.evaluate_serial(points, {"m": ckpt}, residual=residual, threads=threads)
            phases = dict(r["timing"])
            phases["compute_cold"] = phases.pop("compute")
            warm = []
            for _ in range(repeats):
                warm.append(D.evaluate_serial(points, {"m": ckpt}, residual=residual, threads=threads)["timing"]["compute"])
            phases["compute_warm"] = min(warm)
            rec.update(threads=r["threads"], metrics=r["metrics"]["m"], phases=phases,
                       compute_seconds=phases["compute_warm"],
                       end_to_end_seconds=phases["model_load"] + phases["data_load"] + phases["compute_cold"])
            rec["ru_maxrss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        elif engine == "spark":
            if master:
                os.environ["SPARK_MASTER"] = master
            from heisenbig.spark import get_spark

            t0 = time.perf_counter()
            spark = get_spark("heisenbig-pinn-bench", **{"spark.sql.execution.arrow.maxRecordsPerBatch": str(arrow_batch)})
            spark.sparkContext.setLogLevel("ERROR")
            phases = {"session_start": time.perf_counter() - t0}
            t0 = time.perf_counter()
            count = spark.read.parquet(str(points)).count()
            phases["data_scan"] = time.perf_counter() - t0
            if count != n:
                raise RuntimeError(f"row count {count} != {n}")
            kw = dict(residual=residual, region_bins=0, target_partitions=target_partitions)
            r = D.evaluate_spark(spark, points, {"m": ckpt}, **kw)
            phases["eval_cold"] = r.seconds
            warm = [D.evaluate_spark(spark, points, {"m": ckpt}, **kw) for _ in range(repeats)]
            phases["eval_warm"] = min(w.seconds for w in warm)
            rec.update(metrics=r.metrics["m"], phases=phases, n_partitions=r.n_partitions,
                       model_loads_cold=r.model_loads, model_loads_warm=sum(w.model_loads for w in warm),
                       spark_conf=D.spark_conf_summary(spark), compute_seconds=phases["eval_warm"],
                       end_to_end_seconds=phases["session_start"] + phases["data_scan"] + phases["eval_cold"])
            spark.stop()
        else:
            raise ValueError(engine)
    rec["peak_rss_mb"] = mem.peak_mb
    rec["throughput_compute"] = n / rec["compute_seconds"]
    rec["throughput_end_to_end"] = n / rec["end_to_end_seconds"]
    return rec


# --- suite ----------------------------------------------------------------------------------

def _subprocess(args: list[str], timeout: float) -> dict:
    cmd = [sys.executable, "-m", "heisenbig.pinn.bench", "one", *args]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "cmd": " ".join(args), "timeout_s": timeout}
    line = next((l for l in reversed(p.stdout.splitlines()) if l.startswith("{")), None)
    if p.returncode != 0 or line is None:
        return {"status": "failed", "returncode": p.returncode, "cmd": " ".join(args), "stderr_tail": p.stderr[-2000:]}
    return json.loads(line)


def suite(a) -> list[dict]:
    from heisenbig.pinn import distributed as D
    from heisenbig.spark import get_spark

    out = Path(a.out)
    (out / "points").mkdir(parents=True, exist_ok=True)
    sizes = sorted(set(map(int, a.sizes)) | set(map(int, a.residual_sizes)))
    gen = {}
    spark = None
    for n in sizes:
        p = out / "points" / f"n{n}"
        if not (p / "_points.json").exists() or a.regenerate:
            spark = spark or get_spark("heisenbig-pinn-points")
            gen[n] = D.generate_points(spark, n, p, n_files=a.files)
            print(f"generated {n:,} points in {gen[n]['seconds']:.1f}s ({gen[n]['bytes'] / 2**20:.1f} MB)", flush=True)
    if spark is not None:
        spark.stop()
    (out / "points_generation.json").write_text(json.dumps({str(k): v for k, v in gen.items()}, indent=2))

    results_path = out / "results.jsonl"
    if a.fresh and results_path.exists():
        results_path.unlink()
    runs = []
    common = ["--ckpt", a.ckpt, "--repeats", str(a.repeats)]
    for residual, ns in ((False, a.sizes), (True, a.residual_sizes)):
        for n in map(int, ns):
            pts = str(out / "points" / f"n{n}")
            flag = ["--residual"] if residual else []
            runs.append(("size", ["--engine", "serial", "--threads", "1", "--points", pts, *flag, *common]))
            runs.append(("size", ["--engine", "serial", "--threads", str(os.cpu_count()), "--points", pts, *flag, *common]))
            runs.append(("size", ["--engine", "spark", "--master", "local[*]", "--points", pts,
                                  "--target-partitions", str(2 * os.cpu_count()), *flag, *common]))
    if a.scaling_size:
        pts = str(out / "points" / f"n{int(a.scaling_size)}")
        for k in a.scaling_cores:
            flag = ["--residual"] if a.scaling_residual else []
            runs.append(("scaling", ["--engine", "spark", "--master", f"local[{k}]", "--points", pts,
                                     "--target-partitions", str(2 * int(k)), *flag, *common]))
    results = []
    for kind, args in runs:
        t0 = time.perf_counter()
        rec = _subprocess(args, a.timeout)
        rec["suite"] = kind
        rec["wall_seconds"] = time.perf_counter() - t0
        results.append(rec)
        with open(results_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if rec["status"] == "ok":
            label = rec["engine"] + (f"[{rec.get('threads')}t]" if rec["engine"] == "serial" else
                                     f"[{rec['spark_conf']['spark.master']}, {rec['n_partitions']}p]")
            print(f"{kind:7s} n={rec['n']:>10,} res={rec['residual']!s:5} {label:28s} compute {rec['compute_seconds']:8.3f}s "
                  f"e2e {rec['end_to_end_seconds']:8.2f}s  {rec['throughput_compute']:12,.0f} pts/s  "
                  f"rel_l2 {rec['metrics']['rel_l2']:.4e}  rss {rec['peak_rss_mb']} MB", flush=True)
        else:
            print(f"{kind:7s} {rec['status'].upper()}: {' '.join(args)}", flush=True)
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    one = sub.add_parser("one", help="one measurement; prints a JSON line")
    one.add_argument("--engine", choices=["serial", "spark"], required=True)
    one.add_argument("--points", required=True)
    one.add_argument("--ckpt", required=True)
    one.add_argument("--residual", action="store_true")
    one.add_argument("--master")
    one.add_argument("--threads", type=int)
    one.add_argument("--repeats", type=int, default=2)
    one.add_argument("--arrow-batch", type=int, default=65536)
    one.add_argument("--target-partitions", type=int)
    st = sub.add_parser("suite", help="run every configuration in a fresh subprocess")
    st.add_argument("--ckpt", required=True)
    st.add_argument("--out", required=True)
    st.add_argument("--sizes", nargs="+", default=["10000", "100000", "1000000"])
    st.add_argument("--residual-sizes", nargs="*", default=["10000", "100000"])
    st.add_argument("--scaling-size", type=float)
    st.add_argument("--scaling-cores", nargs="*", default=["1", "2", "4", "8"])
    st.add_argument("--scaling-residual", action="store_true")
    st.add_argument("--files", type=int, default=20, help="Parquet files per point set")
    st.add_argument("--repeats", type=int, default=2)
    st.add_argument("--timeout", type=float, default=1800)
    st.add_argument("--regenerate", action="store_true")
    st.add_argument("--fresh", action="store_true", help="truncate results.jsonl first")
    a = ap.parse_args(argv)
    if a.cmd == "one":
        try:
            rec = run_one(a.engine, a.points, a.ckpt, a.residual, a.master, a.threads, a.repeats,
                          a.arrow_batch, a.target_partitions)
        except Exception as e:  # reported to the suite as a failed configuration
            print(json.dumps({"status": "failed", "error": f"{type(e).__name__}: {e}"}))
            raise
        print(json.dumps(rec))
    else:
        suite(a)


if __name__ == "__main__":
    main()
