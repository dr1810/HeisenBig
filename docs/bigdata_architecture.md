# HeisenBig — big-data architecture and lessons learned

This document describes how the pipeline is distributed and what broke along the way. For each problem it gives the symptom, the cause, the fix and the lesson. It complements `experiments_report.md`, which covers the scientific results. The numbers are from the reference setup: Docker Desktop VM with 10 vCPUs and ~11–12 GB RAM, Spark in local mode.

---

## 1. Architecture at a glance

```
 ENDF / POINT2025 text files (558 per temperature, up to 4.9 GB)
        │  stage 1: Spark RDD, one task per file → arrays per curve → explode
        ▼
 xs_long  (Parquet, partitioned by nuclide; 21 M rows per temperature, 152 M for five)
        │  stage 2: groupBy(nuclide, MT, T).applyInPandas → bin averages on a 20,000-point grid
        ▼
 xs_wide  (Parquet, one row per curve, σ as array<double>; 281 MB per temperature)
        │  driver: PCA fit (sklearn)          Ray (spawned child process): AE sweep over k
        ▼
 models/  (pca.joblib, ae.pt; local files, broadcast to workers)
        │  stage 3: Spark tasks per MC batch          (uq.py)
        │  stage 3c: groupBy(nuclide).applyInPandas  (library_uq.py, 558 tasks)
        │  stage 4: Spark tasks per (input, bin chunk) (sensitivity.py, 96 tasks)
        ▼
 summaries (JSON, local) + sample/stat Parquet  →  notebooks / report
```

| Where the work runs | What | Why there |
|---|---|---|
| Spark tasks (Python workers) | parsing, resampling, MC sampling, library UQ, sensitivities | embarrassingly parallel over files, curves, nuclides or sample batches |
| Spark driver | PCA fit, loading one temperature slice, summaries | the wide matrix is small (281 MB per temperature); distributed SVD is not needed yet |
| Ray, in a spawned child process | autoencoder training sweep | GPU-free data parallelism over k; must not share a process with Py4J (§3.3) |
| Parquet (local FS or HDFS) | `xs_long`, `xs_wide`, MC samples, library stats | columnar, partitioned, re-readable by every stage |
| Local files | JSON summaries, models, figures | small artifacts; also kept local in `--hdfs` mode |

---

## 2. Measured scale

| Quantity | Value |
|---|---|
| Input, one temperature (POINT2025 293.6 K) | 558 files, 0.7 GB text → 21.0 M rows; ETL 45–50 s |
| Input, five temperatures (0–1200 K) | 2,790 files, **4.93 GB** text → **151.8 M rows**, 2.99 GB Parquet; ETL **556 s**, resampling 264 s |
| Largest single curve | U-238 (n,γ) at 0 K: 1.79 M points |
| Wide matrix | 1,758 × 20,000 per temperature (281 MB); 8,790 × 20,000 for five (1.41 GB on disk) |
| Library-wide UQ | 558 Spark tasks: 90 s (PCA), 420 s (with the AE, 4-way) |
| Stage-1 strong scaling (293.6 K) | 1 → 2 → 4 → 8 → 10 cores: 156 → 83 → 49 → 36 → 35 s (speedup up to 4.4×) |

---

## 3. Lessons learned

### 3.1 Decomposing the work into tasks

| # | Symptom | Cause | Fix | Lesson |
|---|---|---|---|---|
| D1 | A first ETL design would have created millions of Python `Row` objects. | Emitting one row per (energy, σ) point from Python. | Each task parses one file and emits **one record per curve with arrays**. Spark `posexplode`s them on the JVM side. | Keep the Python→JVM boundary coarse. Let Spark do the fan-out. |
| D2 | Stage-1 scaling plateaus at **4.4× on 8–10 cores** (55 % efficiency at 8). | One task per file, and file sizes are very skewed: a few nuclides (U-238, Pu-239, …) hold 10⁵–10⁶ points. The longest tasks set the floor. | Measured and documented; not fixed yet. | The unit of parallelism should follow the **data volume**, not the file layout. Next step: one task per curve, or split large curves. |
| D3 | The 5-temperature ETL runs at 273 k rows/s, versus 597 k rows/s for one temperature at the same core count. | The 0 K files are on average 3.5× larger, so the skew is worse. | Same as D2. | Throughput measured on one dataset does not transfer when the size distribution changes. |
| D4 | One library-UQ task took 157 s while most took 2–6 s. | O-16's covariance grid (1,585 groups for elastic) was applied to *every* reaction of that nuclide, giving a 4,761 × 4,761 eigendecomposition. | Per-parameter group grids. All tasks now take 2–18 s. | Look at the **slowest task**, not the mean. A per-task cost that is cubic in a data-dependent size creates stragglers. |
| D5 | Grouping by (nuclide, MT) would have silently merged curves of different temperatures. | Temperature was not part of the key when stage 2 was single-temperature. | `groupBy("nuclide", "mt", "temperature_k")`, plus a test that two temperatures stay apart. | When a new dimension enters the data, audit every grouping key and sort order. |
| D6 | Splitting work with `mapInPandas` could split one nuclide across Arrow batches. | Arrow batches are sized by records and bytes, not by key. | `groupBy("nuclide").applyInPandas`. Concurrency is bounded with `spark.sql.shuffle.partitions`. | Use group-aware APIs whenever a task needs *all* rows of a key. |

### 3.2 Memory on a small VM

| # | Symptom | Cause | Fix | Lesson |
|---|---|---|---|---|
| M1 | Full-space MC at N = 20,000: an N × N `eigh` would take hours and 3.2 GB. | The correlation factor was built on the full grid. | Draw the noise on a 2,000-point grid and interpolate. Cap each task at 4 × 10⁶ values (samples × rows × N), i.e. 250 → 33 samples per task. | Size per-task arrays explicitly. Batch sizes chosen at N = 2,000 do not survive N = 20,000. |
| M2 | The JVM crashed during latent MC with the autoencoder. | 10 concurrent Python workers each unpickled the 41 M-parameter AE (~0.5–1 GB each). | At most 4 partitions for torch-model methods (`torch_partitions`), plus `torch.set_num_threads(1)` per task. | A broadcast model is copied per worker. Memory = model size × concurrency, so bound the concurrency, not only the data. |
| M3 | Multi-temperature analysis: *"Answer from Java side is empty"*, then the JVM was gone. | The driver held several 281 MB slices plus reconstructions and pandas copies, next to a 6 GB JVM, on an 11 GB VM. The OS killed the JVM. | Process one temperature slice at a time, `del` + `gc.collect()`; `grid.load_wide(..., where=…)` loads one slice. | Py4J errors are often **memory kills** in disguise. Keep the driver's working set to one slice. |
| M4 | Executors failed with `OutOfMemoryError` in the vectorized Parquet reader. | The default batch of 4,096 rows × 160 kB per wide row is ~650 MB per task, with 10 tasks at once. | `spark.sql.parquet.columnarReaderBatchSize=256`. | Spark's defaults assume narrow rows. Wide array rows need smaller reader batches. |
| M5 | Loading the wide table through `toPandas()` holds more than the raw 281 MB per slice. | Object-dtype columns of per-row arrays, plus a `vstack` copy into one matrix. | Load only the slice needed; free it after use. | Collecting to the driver is the most expensive step. Do it per slice, never for the whole multi-temperature table. |

### 3.3 Process boundaries and serialization

| # | Symptom | Cause | Fix | Lesson |
|---|---|---|---|---|
| S1 | `ConnectionResetError` on the next Spark call after a Ray sweep. | Starting Ray inside the Spark driver process breaks Py4J, even without `ray.shutdown()`. | Run the Ray sweep in a **spawned child process**. | Two distributed runtimes should not share one Python process. |
| S2 | Workers could not unpickle a broadcast value: *"Can't get attribute 'LibraryUQConfig' on pyspark.daemon"*. | Under `python -m`, the dataclass lives in `__main__`, which workers cannot import. | Broadcast a plain `dict` and rebuild the config on the worker. | Broadcast only plain data or classes from importable modules. |
| S3 | Design point: the AE has to be broadcast to Spark workers. | A torch model is not a plain data object. | `__getstate__` stores the weights as `torch.save` bytes, and the worker rebuilds the network. | Give every object that crosses to workers an explicit, small serialized form. |

### 3.4 Reproducibility and correctness at scale

| # | Symptom | Cause | Fix | Lesson |
|---|---|---|---|---|
| R1 | MC results changed when the partition count changed (planned for, not observed). | One RNG stream per partition depends on the partitioning. | Seed each batch by `(seed, method, batch_id)`. Results are identical on local FS and HDFS, and with 4 or 10 partitions. | Seed by the **logical unit of work**, never by partition or worker. |
| R2 | Paired comparisons need every method to use the same random draws. | Separate seeds per method decorrelate the samples. | Under the physical prior, all methods use one seed code, so their samples are paired. | Decide early which comparisons must be paired, and encode that in the seeding. |
| R3 | AE runs differed between identical invocations. | Weight initialisation depended on process RNG state. | Set the torch seed *before* building the network. | In spawned processes, set every seed explicitly. |
| R4 | A benchmark taken while another job runs is meaningless. | CPU contention on the same VM. | Scaling runs were done alone, after the 5-temperature job. | Record the environment (cores, master, other load) with every timing. `etl` now prints `spark_master` and `default_parallelism`. |

### 3.5 Robustness to real-world data

| # | Symptom | Cause | Fix | Lesson |
|---|---|---|---|---|
| Q1 | 53 POINT2025 files crashed the parser. | endf 0.1.12 fails on unresolved-resonance MF=2 records. | Drop MF=2 before parsing; we never use it. 558/558 files parse. | Parse only what the pipeline needs. Every extra section is a failure surface. |
| Q2 | One bad file must not stop a 2,790-file job. | — | Per-file `try/except`. Errors go to `etl_errors.json` and per-nuclide error rows; the job continues. | Treat failures as data: count them and report them. |
| Q3 | The library parser silently read wrong numbers for some records. | endf 0.1.12 drops the last pairs of LB=1 covariance records. | Our own reader built on the package's record functions, plus a test that counts the pairs. | Third-party parsers are code under test too. |
| Q4 | Covariance "repair" would have turned garbage into a plausible prior. | ENDF/B-VIII.1 O-16 and Li-6 elastic covariances have correlations up to 2 × 10⁶. | Blocks with > 1 % negative eigenvalue mass are marked **invalid** and reported, not repaired. | Validate inputs with explicit thresholds, and make the rejection visible in the outputs. |

### 3.6 Storage layout and I/O

| # | Symptom | Cause | Fix | Lesson |
|---|---|---|---|---|
| I1 | 20,000 separate columns per curve would make the wide table unwieldy. | — | One `array<double>` column per curve; the grid definition is stored once (`xs_wide_grid.json`). | Wide numeric vectors belong in array columns, with the schema metadata stored once. |
| I2 | ENDF repeats energies at discontinuities, so sorting by energy is ambiguous. | — | An `idx` column keeps the point order within a curve. | Keep the original order explicitly when the natural key is not unique. |
| I3 | Each per-temperature load scans the whole 1.4 GB wide table. | `temperature_k` is a regular column, not a partition column. | Accepted for five slices; recommended fix: `partitionBy("temperature_k")`. | Partition by the column you filter on. |
| I4 | Writes to HDFS failed right after start-up. | The namenode was still in safe mode. Datanodes are reached by container hostname. | `hdfs dfsadmin -safemode wait` before writing; `dfs.client.use.datanode.hostname=true`. | Container networking and service readiness are part of the pipeline. |
| I5 | Re-running stage 3 would have overwritten earlier results, or required retraining the AE (36 min). | All variants shared one output name. | `--uq-only` reuses stages 1–2. Outputs are suffixed by prior/FOM/tag (`uq_summary_mf33_shielded.json`, `library_uq_rep3`, …). | Make every stage restartable from its inputs, and name outputs by their configuration. |

### 3.7 Distributed ML vs simpler baselines

| # | Observation | Lesson |
|---|---|---|
| L1 | A 1-D conv AE took ~9 s/epoch on CPU vs ~1 s for an MLP, so it was dropped before any result. | Measure cost per epoch before committing to an architecture. |
| L2 | On dense data the MLP AE has 41 M parameters (input 2 × 20,000). Its Ray sweep takes 36 min, PCA < 1 s. PCA is more accurate (held-out L2 0.24 vs 0.33) and a better UQ space (library pass rate 92 % vs 29 %). | The distributed deep-learning path was the most expensive part of the system and lost to a linear baseline. Keep the cheap baseline in every comparison. |
| L3 | Model size drove the infrastructure limits: broadcast copies (M2) and concurrency caps. | The cost of a model is not only training time. It multiplies through every downstream distributed step. |

---

## 4. Moving to a real cluster (Dataproc / HPC)

Every stage already runs in Spark local mode with Parquet I/O and optional HDFS. On a cluster, change the following:

1. **Shared input storage.** Tasks open ENDF files by local path (`list_endf_files`, `build_prior`). Put the raw files on HDFS/GCS, or ship them with `--files`/`SparkFiles`. Alternatively, read the bytes with `binaryFiles` and parse from memory.
2. **Task granularity.** Replace one task per file with one task per curve, or split large curves, so the 4.4× plateau (D2) becomes a cluster-wide speedup.
3. **Partitioning.** Partition `xs_wide` by `temperature_k` (I3). Keep `xs_long` partitioned by nuclide.
4. **Driver memory.** Keep the driver's working set to one temperature slice (M3/M5). If the grid or the number of temperatures grows, fit PCA on a row sample or with a distributed SVD.
5. **Model broadcast.** PCA broadcasts are tiny. AE broadcasts need the concurrency cap (M2), or should be avoided entirely, now that the AE is not used.
6. **Configuration.** Set `spark.sql.parquet.columnarReaderBatchSize` (M4), executor memory and `spark.sql.shuffle.partitions` explicitly, since they no longer default to the laptop's values.

---

## 5. Slide-ready summary

- **Scale handled:** 2,790 files and 4.9 GB of text → 152 M rows in one 9-minute Spark job, on a laptop VM. 558-task library UQ runs in 90 s.
- **The limits were skew and memory, not CPU.**
  - One task per file caps stage 1 at 4.4× (D2).
  - Four out-of-memory failures came from wide rows, broadcast models and the driver (M1–M4). Each has an explicit fix: smaller batches, concurrency caps, one slice at a time.
- **Correctness at scale needs design:**
  - seeds per logical unit of work, so results do not depend on partitioning;
  - paired draws for method comparisons;
  - failures logged, not fatal;
  - invalid inputs rejected visibly.
- **Process boundaries matter:** Ray and Py4J in one process, `__main__` classes in broadcasts, and torch pickling each broke a job once.
- **The most expensive component (distributed AE training) was the one a linear baseline beat.**
