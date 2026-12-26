# Database and Performance Report
**Generated (UTC):** `2026-12-26T14:17:51.745069+00:00`  
**Execution Environment:** `LOCAL_WORKSTATION` (is_kaggle=False)  
**Commit SHA:** `07406a2de3d7341a9ce9e0ee600526abce3c91ab`  
**Branch:** `feat/nexus-slm-ultimate-closure`

```json
{
  "schema_version": "database_benchmark_v1",
  "generated_at_utc": "2026-12-26T14:10:36.754269+00:00",
  "machine": "Windows-10-10.0.26300-SP0",
  "python_version": "3.10.11",
  "sqlite_version": "3.40.1",
  "dataset_size": 500,
  "concurrency": 1,
  "repetitions": 2,
  "peak_rss_mb": 361.48,
  "runs": [
    {
      "repetition": 1,
      "operations": 500,
      "total_seconds": 1.3994,
      "throughput_ops_per_sec": 357.3,
      "p50_ms": 0.1812,
      "p95_ms": 12.2005,
      "p99_ms": 73.6591,
      "mean_ms": 2.7971,
      "dedup_enforced": true
    },
    {
      "repetition": 2,
      "operations": 500,
      "total_seconds": 0.1635,
      "throughput_ops_per_sec": 3057.8,
      "p50_ms": 0.1104,
      "p95_ms": 0.8489,
      "p99_ms": 4.0534,
      "mean_ms": 0.3258,
      "dedup_enforced": true
    }
  ],
  "sla_disclaimer": "Local isolated micro-benchmark only; NOT a multi-host production SLA."
}
```