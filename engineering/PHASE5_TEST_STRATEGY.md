# NEXUS-SLM Categorized Testing Strategy

**Pytest Configuration:** `pyproject.toml` (`[tool.pytest.ini_options]`, `asyncio_mode = "auto"`)

---

## 1. Standardized Pytest Marker Taxonomy

| Marker | Scope | CPU Laptop Safe? | Ordinary CI Core Job? |
|---|---|---|---|
| `unit` | Isolated helper logic, math, schemas, registry lifecycle | **Yes** | **Yes** |
| `integration` | Multi-component stores, FastAPI + SQLite workflows | **Yes** | **Yes** (except `redis`) |
| `api` | FastAPI HTTP status/payload/middleware contracts | **Yes** | **Yes** |
| `data` | Streaming V5 dataset SHA-256, schema & zero-leakage checks | **Yes** | **Yes** |
| `inference` | Fallback rules, output parser, regression & gate reports | **Yes** | **Yes** |
| `security` | Bearer auth, fail-closed HMAC, PII redaction, RBAC | **Yes** | **Yes** |
| `redis` | Live atomic Lua rate-limiter concurrency (`redis://localhost:6379/0`) | Only with local Redis | Dedicated CI Redis step |
| `neural` | Optional `transformers`/`peft`/`accelerate` tests | Optional stack | `neural-compatibility` job |
| `onnx` / `llamacpp` | Optional quantized runtime tests in isolated venvs | Optional stack | `optional-inference-compatibility` job |
| `gpu` | CUDA training / GPU execution checks | **No** | Excluded from CPU CI |

---

## 2. Targeted Execution Commands

```bash
# Fast CPU MLOps, data, registry & governance verification (strict markers)
pytest --strict-markers tests/test_phase5_mlops.py tests/test_mlops_and_regression.py tests/test_phase2_reproducibility.py tests/test_rollback_and_governance.py -v

# Live Redis concurrency test (requires running Redis server)
REDIS_URL=redis://localhost:6379/0 pytest --strict-markers -m redis -v

# Non-GPU / non-optional CPU regression sweep
pytest --strict-markers -m "not neural and not onnx and not llamacpp and not redis and not gpu" -v
```

---

## 3. Integrity Rules

1. Never count `SKIPPED` tests as `PASSED`.
2. Never lower `MODEL_PROMOTION_POLICY.md` acceptance gates (`G1`–`G8`) inside regression tests; observed artifact floors and strict promotion gates remain explicitly separated in `tests/test_mlops_and_regression.py` and `nexus/mlops.py::build_model_regression_report`.
3. Never trigger model weight downloads or full model training inside CPU CI tests.
