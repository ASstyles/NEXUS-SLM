"""Reproducible SQLite WAL micro-benchmark reporting actual hardware, versions, and percentiles."""

from __future__ import annotations

import os
import platform
import sqlite3
import statistics
import tempfile
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _pct(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((p / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 4)


def run_database_benchmark(*, operations: int = 500, repetitions: int = 2) -> dict[str, Any]:
    """Run an isolated temp-dir SQLite WAL write/dedup/read benchmark (not a production SLA claim)."""
    peak_rss_mb = None
    run_summaries: list[dict[str, Any]] = []
    for rep in range(1, repetitions + 1):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "wal_bench.sqlite3"
            with closing(sqlite3.connect(str(db_path), timeout=15.0)) as conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute(
                    """
                    CREATE TABLE events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ticket_id TEXT UNIQUE NOT NULL,
                        payload TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    """
                )
                conn.execute("CREATE INDEX idx_events_created_at ON events(created_at);")
                conn.commit()

                write_ms: list[float] = []
                t_start = time.perf_counter()
                for i in range(operations):
                    t0 = time.perf_counter()
                    conn.execute(
                        "INSERT OR IGNORE INTO events (ticket_id, payload, created_at) VALUES (?, ?, ?)",
                        (f"t_{rep}_{i}", "synthetic benchmark payload", "2026-12-26T00:00:00Z"),
                    )
                    conn.commit()
                    write_ms.append((time.perf_counter() - t0) * 1000.0)
                total_s = max(time.perf_counter() - t_start, 1e-9)

                # Deduplication conflict check
                dup_before = int(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])
                conn.execute(
                    "INSERT OR IGNORE INTO events (ticket_id, payload, created_at) VALUES (?, ?, ?)",
                    (f"t_{rep}_0", "dup", "2026-12-26T00:00:00Z"),
                )
                conn.commit()
                dup_after = int(conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])

                write_ms.sort()
                run_summaries.append(
                    {
                        "repetition": rep,
                        "operations": operations,
                        "total_seconds": round(total_s, 4),
                        "throughput_ops_per_sec": round(operations / total_s, 2),
                        "p50_ms": _pct(write_ms, 50.0),
                        "p95_ms": _pct(write_ms, 95.0),
                        "p99_ms": _pct(write_ms, 99.0),
                        "mean_ms": round(statistics.mean(write_ms), 4),
                        "dedup_enforced": (dup_before == dup_after == operations),
                    }
                )

    try:
        import psutil

        peak_rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024**2), 2)
    except Exception:
        pass

    return {
        "schema_version": "database_benchmark_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "machine": platform.platform(),
        "python_version": platform.python_version(),
        "sqlite_version": sqlite3.sqlite_version,
        "dataset_size": operations,
        "concurrency": 1,
        "repetitions": repetitions,
        "peak_rss_mb": peak_rss_mb,
        "runs": run_summaries,
        "sla_disclaimer": "Local isolated micro-benchmark only; NOT a multi-host production SLA.",
    }
