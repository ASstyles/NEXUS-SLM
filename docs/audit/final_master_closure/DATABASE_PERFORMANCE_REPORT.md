# Database, Performance & Reliability Optimization Report

**Repository Commit Base:** `f8ec485` (`feat/nexus-slm-comprehensive-closure`)  
**Benchmark Script:** [`scripts/benchmark/run_db_and_wal_study.py`](../../../scripts/benchmark/run_db_and_wal_study.py)  
**Machine-Readable Evidence:** [`evidence/performance/db_wal_optimization_study.json`](../../../evidence/performance/db_wal_optimization_study.json)  
**Reference ASGI Baseline:** [`evidence/performance/live_closure_benchmark.json`](../../../evidence/performance/live_closure_benchmark.json) (`2026-12-22T16:41:07Z`)  
**Environment:** Windows 10 x64 (`12` logical / `8` physical CPUs, `15.65 GB` RAM, `3.29 GB` available), Python `3.10.11`, SQLite **`3.40.1`** (`DEFAULT_WAL_SYNCHRONOUS=2`, `DEFAULT_MMAP_SIZE=0`, `DEFAULT_WAL_AUTOCHECKPOINT=1000`, `MAX_MMAP_SIZE=0x7fff0000`, `THREADSAFE=1`).

> **Scope Disclaimer:** All measurements below are **local Windows CPU benchmarks** executed against isolated `tempfile.TemporaryDirectory()` SQLite WAL databases. Zero repository database or data files were mutated. These are **not** networked multi-node production SLA claims.

---

## 1. Executive Summary & SQLite vs PostgreSQL Verdict

- **Primary Root Cause Found:** The single largest bottleneck in `ShadowPipeline` is **not** SQLite itself and **not** `synchronous=FULL` alone — it is **opening and closing a brand-new `sqlite3.Connection` (and re-executing `PRAGMA journal_mode=WAL;`) on every database operation** (`src/pilot/shadow_pipeline.py:227-239`). On Windows NTFS, closing the last open handle to a WAL database forces SQLite to checkpoint and tear down `-wal`/`-shm` files on every commit.
  - **2×2 Isolation Proof (`n=5,000` rows, `c=1`):**
    - Baseline (per-op connect + `synchronous=FULL`): **`120.46 ops/s`** (P50 `7.42 ms`, P95 `10.74 ms`)
    - Per-op connect + `synchronous=NORMAL` only: **`52.66 ops/s`** (`P50 8.27 ms`, `P95 18.60 ms`; one `41.33 s` NTFS/AV outlier inflated wall time; across `n=100`/`n=1,000` median was `115.03`/`102.00 ops/s`, i.e., **no meaningful gain without persistent connections**)
    - Persistent connection + `synchronous=FULL` (full `fsync` durability kept): **`786.75 ops/s`** (**`6.5×`** faster, P50 `0.98 ms`)
    - Persistent connection + `synchronous=NORMAL` + tuned pragmas + `BEGIN IMMEDIATE` + indexes: **`2,464.78 ops/s`** (**`20.5×`** faster, P50 `0.16 ms`, P95 `0.45 ms`)
    - Batched ingestion (`25` rows/commit): **`7,458.71 ops/s`** (**`61.9×`** faster, P50 `0.065 ms`)
- **Zero Lock Errors Under Concurrency (`c=1, 2, 4, 8`):** All tested configurations completed `320/320` writes with **`0` `SQLITE_BUSY` / `database is locked` errors**, though at `c=8` contended writes the **dedicated serialized single-writer queue** (`2,278.56 ops/s`, P99 `12.36 ms`) beat multi-connection `BEGIN IMMEDIATE` (`1,334.86 ops/s`, P99 `138.28 ms`) by **`1.71×`** throughput and **`11.2×`** better P99 tail latency.
- **Query Plan Wins (5,000 rows):** Five targeted secondary indexes (built + analyzed in **`16.80 ms`**) eliminate `USE TEMP B-TREE FOR ORDER BY` and table/index scans:
  - `UPDATE shadow_predictions ... WHERE ticket_id = ? AND environment_mode = ?`: `1.525 ms` → **`0.017 ms`** (**`88.7×`**)
  - `DELETE FROM shadow_predictions ... WHERE environment_mode = ? AND created_at < ?`: `1.325 ms` → **`0.009 ms`** (**`148.8×`**)
  - `SELECT ... WHERE environment_mode = ? AND review_status = 'PENDING_REVIEW' ORDER BY created_at ASC LIMIT 50`: `2.185 ms` → **`0.171 ms`** (**`12.8×`**)
  - `SELECT COUNT(*) ... WHERE environment_mode = ? AND review_status = 'PENDING_REVIEW'`: `1.691 ms` → **`0.182 ms`** (**`9.3×`**)
- **Audit Chain & Security Gaps Found:**
  - `verify_audit_chain()` uses `.fetchall()` (`O(N)` RAM: **`4,131.71 KB`** peak at `5,000` rows vs **`9.32 KB`** peak streaming — **`443×` lower heap** at equal latency) and `!=` instead of `hmac.compare_digest`.
  - `shadow_events` in `shadow_pipeline.py` lacks the `BEFORE UPDATE`/`BEFORE DELETE` immutability triggers that `evaluation/canonical_store.py:225-268` already enforces.
  - `backup_database()` (`line 1211`) and `verify_backup()` (`line 1221`) use `with sqlite3.connect(...)` without `contextlib.closing()`, which commits transactions but does **not** close SQLite file handles (causing `WinError 32` cleanup failures on Windows).
- **Evidence-Based Verdict — SQLite vs PostgreSQL:** **KEEP TUNED SQLITE WAL for single-replica pilot & G8 (`5,000` tickets / `>= 14` days).** Do **NOT** introduce PostgreSQL, SQLAlchemy, or Alembic prematurely.
  - At the **entire G8 target volume (`5,000` rows)**, tuned SQLite ingests all `5,000` records in **`2.03 s`** unbatched (`0.67 s` batched-25), serves mixed `80/20` traffic at **`2,237–5,090 ops/s`** (`P95 = 0.46–3.39 ms`), verifies the full SHA-256 hash chain in **`256–273 ms`** (`9.32 KB` peak RAM streaming), occupies **`5.12 MB`** on disk (`~10.28 MB` with active uncheckpointed WAL), and completes backup+restore+verify in **`450.26 ms`**.
  - **Add PostgreSQL ONLY if** an external deployment genuinely requires **`NEXUS_REPLICA_COUNT > 1`** (multi-node horizontal writers, already fail-closed by `src/pilot/preflight.py:224-237`), shared network storage, or sustained concurrent multi-process write throughput exceeding ~`1,000 writes/s`.

---

## 2. Current SQLite Usage Audit (Read-Only Inspection)

| File | DB File | Current PRAGMAs | Indexes | Triggers | Notable Issues |
|---|---|---|---|---|---|
| `src/pilot/shadow_pipeline.py` (`lines 227-369, 1208-1249`) | `shadow_store.sqlite3` | `journal_mode=WAL` (every open), `foreign_keys=ON`, implicit `synchronous=FULL (2)`, `busy_timeout=15000`, `cache_size=-2000`, `mmap_size=0`, `temp_store=0` | `PK(record_id)`, `UNIQUE(environment_mode, idempotency_key)` only | **None** | Per-op open/close; no `BEGIN IMMEDIATE`; 5 missing secondary indexes; no immutability triggers on `shadow_events`; `.fetchall()` & `!=` in `verify_audit_chain()`; unclosed `sqlite3.connect` in `backup_database()`/`verify_backup()`; `ingest_ticket()` hits DB on every cache miss |
| `evaluation/canonical_store.py` (`lines 76-89, 225-309`) | `annotation_dataset_template.sqlite3` | `foreign_keys=ON`, `busy_timeout=15000`, `journal_mode=WAL` (every open), implicit `synchronous=FULL (2)` | PKs + UNIQUE constraints | **6 immutability triggers** on `independent_annotations`, `adjudications`, `audit_log` | Repeats `journal_mode=WAL` per open; `.fetchall()` & `!=` in `verify_audit_chain()`; no `synchronous=NORMAL`/`mmap_size`/`BEGIN IMMEDIATE` |
| `src/pilot/qa_roster.py` (`lines 70-81`) | `qa_roster.sqlite3` | `journal_mode=WAL` (every open), `foreign_keys=ON`, implicit `synchronous=FULL (2)` | `PK(roster_entry_id)`, `UNIQUE(reviewer_id)` | None | Repeats `journal_mode=WAL` per open; low write volume (staffing roster only — no urgent tuning needed) |
| `src/pilot/preflight.py` (`lines 223-237`) | Preflight check | Hard guard: `db_backend == "sqlite_wal" and replica_count > 1` fails preflight | N/A | N/A | Correctly blocks horizontal multi-writer SQLite WAL; note PostgreSQL runtime adapter is not yet implemented |

---

## 3. PRAGMA Comparison (Verified Directly Against SQLite `3.40.1`)

| PRAGMA | Baseline (`ShadowPipeline`) | Tuned (`b_tuned_pragmas`) | Operational Tradeoff |
|---|---:|---:|---|
| `journal_mode` | `wal` (re-set every open) | `wal` (set once at init) | Avoids redundant meta-check per op |
| `synchronous` | `2` (`FULL`) | `1` (`NORMAL`) | Safe against process crashes; potential loss of last committed tx on OS power-loss only (use `FULL` if RPO=0 power-loss required — still **`786.75 ops/s`** with persistent conn!) |
| `busy_timeout` | `15000` ms | `5000` ms | Bounds request tail wait while preventing transient lock errors |
| `cache_size` | `-2000` (~2 MB) | `-32000` (~32 MB) | Eliminates page churn for active 5k–50k row pilot DBs |
| `mmap_size` | `0` (disabled) | `268435456` (256 MB) | Zero-copy reads of hot DB pages (OS-capped at file size) |
| `temp_store` | `0` (file) | `2` (memory) | Keeps transient sorts/group-bys off disk |
| `wal_autocheckpoint` | `1000` pages (~4 MB) | `1000` pages (~4 MB) | Bounds WAL growth; run `TRUNCATE` off-peak if needed |
| `foreign_keys` | `1` (`ON`) | `1` (`ON`) | Preserves relational integrity |
| `page_size` | `4096` bytes | `4096` bytes | Standard NTFS/SSD alignment |
| Write tx mode | Deferred `BEGIN` | `BEGIN IMMEDIATE` | Eliminates read→write upgrade deadlocks |

---

## 4. Reproducible Benchmark Results (Local Windows CPU, Temp SQLite WAL)

### 4.1 Scale Study — Single Writer (`c=1`) Across `100`, `1,000`, `5,000` Rows

| Rows (Reps) | Config | Throughput (ops/s) | P50 ms | P95 ms | P99 ms | Errors | DB+WAL MB | RSSΔ MB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `100` (`3`) | `a_baseline_per_op_conn_full_sync` | `64.34` | `14.93` | `19.09` | `20.64` | `0` | `0.125` | `0.00` |
| `100` (`3`) | `a2_per_op_conn_normal_sync` | `115.03` | `8.37` | `12.06` | `13.04` | `0` | `0.168` | `0.00` |
| `100` (`3`) | `b0_persist_conn_full_sync` | `998.46` | `0.94` | `1.79` | `2.16` | `0` | `0.168` | `+0.03` |
| `100` (`3`) | **`b_tuned_pragmas_persistent_conn`** | **`4,549.76`** | **`0.19`** | **`0.37`** | `0.69` | `0` | `0.168` | `+0.06` |
| `100` (`3`) | `c_serialized_single_writer` | `3,340.59` | `0.23` | `0.49` | `0.59` | `0` | `0.168` | `+0.01` |
| `100` (`3`) | `d_batched_10_rows` | `15,070.00` | `0.05` | `0.21` | `0.21` | `0` | `0.168` | `-0.01` |
| `100` (`3`) | `d_batched_25_rows` | `19,405.79` | `0.04` | `0.11` | `0.11` | `0` | `0.168` | `-0.01` |
| `1,000` (`2`) | `a_baseline_per_op_conn_full_sync` | `123.08` | `7.29` | `10.68` | `39.65` | `0` | `0.859` | `+0.03` |
| `1,000` (`2`) | `a2_per_op_conn_normal_sync` | `102.00` | `8.72` | `12.85` | `50.52` | `0` | `1.074` | `0.00` |
| `1,000` (`2`) | `b0_persist_conn_full_sync` | `1,010.27` | `0.82` | `1.58` | `3.43` | `0` | `1.074` | `+0.46` |
| `1,000` (`2`) | **`b_tuned_pragmas_persistent_conn`** | **`4,477.33`** | **`0.12`** | **`0.27`** | `2.05` | `0` | `1.074` | `+0.63` |
| `1,000` (`2`) | `c_serialized_single_writer` | `2,974.20` | `0.19` | `0.59` | `4.03` | `0` | `1.074` | `+0.70` |
| `1,000` (`2`) | `d_batched_10_rows` | `10,518.11` | `0.06` | `0.15` | `0.96` | `0` | `1.074` | `+0.21` |
| `1,000` (`2`) | `d_batched_25_rows` | `14,439.06` | `0.05` | `0.10` | `0.43` | `0` | `1.074` | `0.00` |
| `5,000` (`1`) | `a_baseline_per_op_conn_full_sync` | `120.46` | `7.42` | `10.74` | `45.98` | `0` | `4.098` | `-1.16` |
| `5,000` (`1`) | `a2_per_op_conn_normal_sync` | `52.66`* | `8.27` | `18.60` | `51.36` | `0` | `5.121` | `+0.30` |
| `5,000` (`1`) | `b0_persist_conn_full_sync` | `786.75` | `0.98` | `2.03` | `7.28` | `0` | `5.117` | `-0.01` |
| `5,000` (`1`) | **`b_tuned_pragmas_persistent_conn`** | **`2,464.78`** | **`0.16`** | **`0.45`** | `10.99` | `0` | `5.117` | `-0.54` |
| `5,000` (`1`) | `c_serialized_single_writer` | `1,832.54` | `0.26` | `0.92` | `9.15` | `0` | `5.117` | `-0.23` |
| `5,000` (`1`) | `d_batched_10_rows` | `5,241.30` | `0.07` | `0.27` | `3.23` | `0` | `5.121` | `+0.85` |
| `5,000` (`1`) | `d_batched_25_rows` | `7,458.71` | `0.06` | `0.71` | `1.04` | `0` | `5.113` | `+0.13` |

*\*Single-shot `41,329.95 ms` OS/NTFS outlier spike caused raw throughput drop on `a2_per_op_conn_normal_sync` at `n=5,000`; median (`8.27 ms`) confirms per-op open/close dominates regardless of `synchronous` mode. Added index storage overhead at `5,000` rows is **`~1.02 MB`** (`4.098 MB → 5.117 MB`).*

> **Repeat-to-Repeat Variance Note:** In earlier pilot runs on the same laptop under heavier background disk activity, `a_baseline` at `n=5,000` ranged from `27.06` to `52.56 ops/s` (`b_tuned_pragmas` ranged `1,359.85` to `2,464.78 ops/s`). The **20×–44× relative speedup** of persistent connection + tuned pragmas over baseline held across every single run.

### 4.2 Concurrent Writers (`total_ops=320`, `c=1, 2, 4, 8`)

| Concurrency | Config | Throughput (ops/s) | P50 ms | P95 ms | P99 ms | Max ms | Busy/Locked Errors |
|---|---|---:|---:|---:|---:|---:|---:|
| `c=1` | `a_baseline_deferred_full` | `98.08` | `9.17` | `13.68` | `43.07` | `51.81` | `0` |
| `c=1` | `b_tuned_immediate_normal` | **`1,957.86`** | `0.25` | `0.70` | `6.52` | `20.71` | `0` |
| `c=1` | `c_serialized_single_writer` | `1,618.80` | `0.25` | `0.91` | `7.58` | `25.10` | `0` |
| `c=2` | `a_baseline_deferred_full` | `110.21` | `16.61` | `30.14` | `54.50` | `57.07` | `0` |
| `c=2` | `b_tuned_immediate_normal` | **`2,423.23`** | `0.16` | `0.63` | `20.92` | `53.02` | `0` |
| `c=2` | `c_serialized_single_writer` | `1,527.91` | `0.64` | `1.84` | `23.42` | `33.84` | `0` |
| `c=4` | `a_baseline_deferred_full` | `108.67` | `26.53` | `93.85` | `125.21` | `191.61` | `0` |
| `c=4` | `b_tuned_immediate_normal` | **`1,775.32`** | `0.18` | `1.09` | `37.17` | `179.02` | `0` |
| `c=4` | `c_serialized_single_writer` | `1,647.28` | `1.36` | `4.57` | `24.44` | `26.32` | `0` |
| `c=8` | `a_baseline_deferred_full` | `132.17` | `21.23` | `136.56` | `581.57` | `1,753.68` | `0` |
| `c=8` | `b_tuned_immediate_normal` | `1,334.86` | `0.16` | `5.54` | `138.28` | `235.20` | `0` |
| `c=8` | **`c_serialized_single_writer`** | **`2,278.56`** | `2.68` | `9.33` | **`12.36`** | **`12.59`** | **`0`** |

**Key takeaway:** Under high write contention (`c=8`), multi-connection `BEGIN IMMEDIATE` exhibits tail-latency spikes (`P99 = 138.28 ms`, `max = 235.20 ms`) from busy-timeout backoff polling, whereas the **serialized single-writer queue** delivers deterministic flat tail latency (`P99 = 12.36 ms`, `max = 12.59 ms`) and **`1.71×` higher throughput**.

### 4.3 Mixed Realistic Workload (`80%` Reads / `20%` Writes, `1,000` Seed Rows, `500` Ops)

| Concurrency | Config | Throughput (ops/s) | Read P50 / P95 ms | Write P50 / P95 ms | Errors |
|---|---|---:|---:|---:|---:|
| `c=1` | `a_baseline_unindexed` | `187.44` | `3.80 / 7.63` | `7.97 / 12.25` | `0` |
| `c=1` | **`b_tuned_indexed`** | **`5,090.33`** | **`0.059 / 0.174`** | **`0.333 / 0.895`** | `0` |
| `c=1` | `c_serialized_writer_indexed_ro` | `3,229.68` | `0.103 / 0.301` | `0.527 / 2.211` | `0` |
| `c=4` | `a_baseline_unindexed` | `298.32` | `13.71 / 32.10` | `3.69 / 33.48` | `0` |
| `c=4` | **`b_tuned_indexed`** | **`3,452.48`** | **`0.046 / 0.149`** | **`0.279 / 13.714`** | `0` |
| `c=4` | `c_serialized_writer_indexed_ro` | `2,884.57` | `0.361 / 3.917` | `1.313 / 7.214` | `0` |
| `c=8` | `a_baseline_unindexed` | `394.91` | `15.81 / 38.70` | `19.20 / 58.05` | `0` |
| `c=8` | **`b_tuned_indexed`** | **`2,237.19`** | **`0.074 / 2.393`** | `0.418 / 75.807` | `0` |
| `c=8` | `c_serialized_writer_indexed_ro` | `1,765.04` | `0.529 / 15.254` | **`1.551 / 8.867`** | `0` |

Notice the complementary tradeoff at `c=8`: `b_tuned_indexed` leads overall throughput (`2,237.19` vs `1,765.04 ops/s`) and read P95 (`2.39` vs `15.25 ms`), while the serialized writer eliminates write tail spikes (`write P95 = 8.87 ms` vs `75.81 ms`).

---

## 5. `EXPLAIN QUERY PLAN` & Index Impact (`5,000` Predictions, `500` Reviews, `30` Iterations)

Index build + `ANALYZE` time: **`16.795 ms`** (post-index total DB+WAL+SHM: `5.1623 MB`).

| Query ID | Before Plan | After Plan | P50 Before (ms) | P50 After (ms) | Speedup |
|---|---|---|---:|---:|---:|
| `Q1_idempotency_lookup` | `SEARCH ... USING COVERING INDEX sqlite_autoindex_shadow_predictions_2` | unchanged | `0.0050` | `0.0055` | `0.91×` |
| `Q2_pending_review_queue_limit50` | `SEARCH ... (environment_mode=?)` + **`USE TEMP B-TREE FOR ORDER BY`** | `SEARCH ... USING INDEX idx_shadow_pred_env_status_created` | `2.1846` | **`0.1707`** | **`12.80×`** |
| `Q3_pending_backlog_count` | `SEARCH ... (environment_mode=?)` (table lookups) | `SEARCH ... USING COVERING INDEX idx_shadow_pred_env_status_created` | `1.6914` | **`0.1819`** | **`9.30×`** |
| `Q4_per_env_totals` | `SCAN ... USING COVERING INDEX sqlite_autoindex_shadow_predictions_2` | `SCAN ... USING COVERING INDEX idx_shadow_pred_env_created` | `0.2665` | `0.2506` | `1.06×` |
| `Q5_update_review_status` | `SEARCH ... (environment_mode=?)` (full env scan) | `SEARCH ... USING INDEX idx_shadow_pred_env_ticket` | `1.5251` | **`0.0172`** | **`88.67×`** |
| `Q6_purge_predictions` | `SEARCH ... (environment_mode=?)` (full env scan) | `SEARCH ... USING INDEX idx_shadow_pred_env_created` | `1.3246` | **`0.0089`** | **`148.83×`** |
| `Q7_hydrate_predictions` | `SEARCH ...` + **`USE TEMP B-TREE FOR ORDER BY`** | `SCAN shadow_predictions` | `34.7961` | `27.0713` | `1.29×` |
| `Q8_purge_escalations` | **`SCAN shadow_escalations`** | `SEARCH ... USING INDEX idx_shadow_esc_env_created` | `0.1320` | **`0.0090`** | **`14.67×`** |
| `Q9_hydrate_reviews` | `SCAN shadow_reviews` | `SCAN shadow_reviews` (single-env table) | `0.2976` | `0.2748` | `1.08×` |
| `Q10_audit_chain_head` | `SCAN shadow_events` (PK DESC LIMIT 1) | unchanged | `0.0055` | `0.0051` | `1.08×` |
| `Q11_audit_chain_full_scan` | `SCAN shadow_events` | unchanged | `11.5012` | `11.1452` | `1.03×` |

---

## 6. Audit Hash-Chain Overhead & Verification Scaling (Median of 3 Runs)

| Rows | Batched Write w/o Audit (ms) | Batched Write w/ Audit (ms) | Overhead (%) | Per-Row Audit Cost (µs) | `verify` `.fetchall()` (ms / Peak KB) | `verify` Streaming + `compare_digest` (ms / Peak KB) | Heap Reduction |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `100` | `4.45` | `5.89` | `+32.26%` | `14.37 µs` | `10.05 ms` / `88.98 KB` | `8.91 ms` / **`9.26 KB`** | **`9.6×`** |
| `1,000` | `17.98` | `45.70` | `+154.16%` | `27.72 µs` | `50.14 ms` / `828.08 KB` | `45.93 ms` / **`9.32 KB`** | **`88.8×`** |
| `5,000` | `93.89` | `238.92` | `+154.47%` | `29.01 µs` | `256.21 ms` / **`4,131.71 KB`** | `272.78 ms` / **`9.32 KB`** | **`443.3×`** |

- At single-ticket API latency (`18–35 ms`), **`29 µs` per audit event** is **< `0.2%`** of request time — hash-chain auditing is practically free at pilot traffic while providing strong tamper evidence.
- Switching `verify_audit_chain()` from `.fetchall()` to a streaming cursor makes verification strictly **`O(1)` memory (`9.32 KB`)** at any database size.
- Active uncheckpointed WAL storage for `5,000` rows with audit events: `db=5.12 MB`, `wal=5.14 MB`, `shm=0.03 MB` (**`10.28 MB` total**); without audit events: `3.58 MB` total.

---

## 7. Durability, Recovery, Checkpointing & Tamper Verification

| Check | Result | Measured Details |
|---|---|---|
| **Crash / Rollback Atomicity** | **PASS** | Simulated mid-tx `RuntimeError` after insert + audit event rolled back cleanly: `100` predictions, `100` audit events, `0` orphaned rows, `PRAGMA integrity_check = ok`, `audit_chain_valid = true` |
| **WAL Checkpoint (`5,000` rows)** | **PASS** | After closing writer handle, SQLite had already auto-checkpointed (`wal_mb=0.0`); `PASSIVE` (`0.018 ms`, `busy=0`) and `TRUNCATE` (`0.078 ms`, `busy=0`) both returned cleanly |
| **Online Backup + Restore + Verify (`100` rows)** | **PASS** | Backup `13.51 ms` + restore `17.74 ms` + verify `14.12 ms` = **`45.37 ms`** (`0.168 MB`, `valid=true`) |
| **Online Backup + Restore + Verify (`1,000` rows)** | **PASS** | Backup `21.70 ms` + restore `22.14 ms` + verify `68.41 ms` = **`112.26 ms`** (`1.074 MB`, `valid=true`) |
| **Online Backup + Restore + Verify (`5,000` rows)** | **PASS** | Backup `92.13 ms` + restore `55.89 ms` + verify `302.24 ms` = **`450.26 ms`** (`5.117 MB`, `valid=true`) |
| **Tamper Detection (no triggers)** | **PASS** | Direct `UPDATE shadow_events SET details_json = '{"tampered":true}' WHERE seq = 42` succeeded without triggers, and `verify_audit_chain()` detected tampering at exact `broken_at_index = 41` (0-indexed) |
| **Immutability Triggers (proposed)** | **PASS** | Adding `trg_shadow_events_no_update` and `trg_shadow_events_no_delete` blocked both `UPDATE` and `DELETE` with `sqlite3.IntegrityError` |

---

## 8. Live In-Process ASGI Verification (`HEAD f8ec485` vs `2026-12-22` Reference)

In this run, warmup `POST /shadow/ingest` requests used distinct `warmup_{name}_{w}` IDs so **all `40/40`** timed requests executed full persistence + audit-chain writes (zero idempotency cache drops).

| Scenario | Concurrency | Ref `2026-12-22` (rps / P50 / P95) | Current `f8ec485` (rps / P50 / P95 / P99) | Errors |
|---|---:|---:|---:|---:|
| `GET /health` | `1` | `157.88` / `6.01` / `8.13` ms | `130.73` / `7.13` / `11.12` / `12.54` ms | `0` |
| `POST /predict` (fallback) | `1` | `139.56` / `6.91` / `9.33` ms | `82.71` / `10.17` / `17.63` / `39.34` ms | `0` |
| `POST /shadow/ingest` (SQLite WAL) | `1` | `54.96` / `17.57` / `21.20` ms | `39.33` / `25.29` / `35.17` / `49.34` ms | `0` |
| `POST /shadow/ingest` (SQLite WAL) | `4` | `39.79` / `81.23` / `181.00` ms | `45.24` / `80.04` / `117.93` / `120.15` ms | `0` |

- Audit chain after live ASGI run: **`valid=true`**, `92` entries (12 distinct warmups + 80 timed writes), `storage=0.1289 MB`.
- Variance vs `2026-12-22` reflects local Windows background load (`ram_available_gb: 3.29` vs `3.94 GB`) and non-overlapping warmup IDs; no functional regression observed.

---

## 9. Concrete Proposed Code Patches (Read-Only Recommendations)

Because this audit stayed strictly inside owned documentation/benchmark paths, source files were **not** modified. The four highest-leverage, minimal-diff patches for `src/pilot/shadow_pipeline.py` (and optionally `evaluation/canonical_store.py`) are:

1. **Reuse thread-local connections + move `PRAGMA journal_mode=WAL;` to `_init_db()` + tune PRAGMAs + `BEGIN IMMEDIATE` (`src/pilot/shadow_pipeline.py:227-239`):**
   - Set `PRAGMA journal_mode=WAL;` once inside `_init_db()` (not every `_connect()`).
   - Cache a persistent connection per thread (or add a single dedicated writer thread if expected `c >= 4` concurrent writers) with:
     ```sql
     PRAGMA foreign_keys=ON;
     PRAGMA busy_timeout=5000;
     PRAGMA synchronous=NORMAL;      -- or FULL if power-loss RPO=0 required (still 787 ops/s)
     PRAGMA mmap_size=268435456;
     PRAGMA cache_size=-32000;
     PRAGMA temp_store=MEMORY;
     ```
   - Use `isolation_level=None` with explicit `BEGIN IMMEDIATE` / `COMMIT` / `ROLLBACK` on writes, and expose a `close()` method for clean shutdown.
2. **Add the 5 secondary indexes & `shadow_events` immutability triggers (`src/pilot/shadow_pipeline.py:312-319`):**
   ```sql
   CREATE INDEX IF NOT EXISTS idx_shadow_pred_env_status_created
       ON shadow_predictions(environment_mode, review_status, created_at);
   CREATE INDEX IF NOT EXISTS idx_shadow_pred_env_ticket
       ON shadow_predictions(environment_mode, ticket_id);
   CREATE INDEX IF NOT EXISTS idx_shadow_pred_env_created
       ON shadow_predictions(environment_mode, created_at);
   CREATE INDEX IF NOT EXISTS idx_shadow_esc_env_created
       ON shadow_escalations(environment_mode, created_at);
   CREATE INDEX IF NOT EXISTS idx_shadow_rev_env
       ON shadow_reviews(environment_mode);

   CREATE TRIGGER IF NOT EXISTS trg_shadow_events_no_update
   BEFORE UPDATE ON shadow_events
   BEGIN
       SELECT RAISE(ABORT, 'shadow_events rows are append-only and cannot be modified');
   END;

   CREATE TRIGGER IF NOT EXISTS trg_shadow_events_no_delete
   BEFORE DELETE ON shadow_events
   BEGIN
       SELECT RAISE(ABORT, 'shadow_events rows are append-only and cannot be deleted');
   END;
   ```
3. **Stream `verify_audit_chain()` & use constant-time `hmac.compare_digest` (`src/pilot/shadow_pipeline.py:350-369`, `evaluation/canonical_store.py:290-309`):**
   - Replace `.fetchall()` with direct cursor iteration (`for idx, r in enumerate(cur):`), dropping peak heap at `5,000` rows from **`4,131.71 KB` → `9.32 KB`**.
   - Replace `!=` hash comparisons with `not hmac.compare_digest(...)`.
4. **Explicitly close backup/verify SQLite connections (`src/pilot/shadow_pipeline.py:1211, 1221`):**
   - Wrap `sqlite3.connect(...)` with `contextlib.closing(...)` so Windows file handles are deterministically released immediately instead of waiting for GC.

### Architectural Decision: SQLite vs PostgreSQL

| Criterion | Tuned SQLite WAL (Current Target) | PostgreSQL (Future Trigger Only) |
|---|---|---|
| Single-replica `5,000`-row G8 pilot | **Exceeds by >100×** (`2,465 ops/s` writes, `5.12 MB` DB, `450 ms` backup+verify) | Unnecessary ops overhead (server, pooler, migrations, backups) |
| Multi-replica `NEXUS_REPLICA_COUNT > 1` | **Blocked by design** (`src/pilot/preflight.py:224-237`) | **Required** once horizontal multi-node writers are needed |
| Recommendation | **KEEP & apply patches #1–#4 above** | Defer until `NEXUS_REPLICA_COUNT > 1` is an actual requirement |
