# GAP-07 Mypy Baseline Reconciliation & Typing Audit

**Repository:** `ASstyles/NEXUS-SLM`  
**Audit Date (UTC):** `2026-12-14`  
**Mypy Version:** `2.4.1` (resolved in `.venv/Scripts/mypy.exe`)

---

## 1. Reconciliation of Phase 6 vs. GAP-08 Reports

Prior project reports appeared contradictory: Phase 6 logged **`15` pre-existing Mypy errors**, whereas GAP-08 logged **`0` errors in `38` files**. Re-running both exact commands on commit `7414f3f77997247b8a9c2531800211e4ca4d7f82` explained the discrepancy completely: **different file scopes**, not unrecorded intermediate fixes.

| Check Scope | Exact Command at Baseline (`7414f3f`) | Files Checked | Baseline Errors | Post-GAP-07 Errors |
|---|---|---:|---:|---:|
| **CI Scope (`.github/workflows/ci.yml` pre-GAP-07)** | `mypy nexus src/utils/{hashing,seeding,config}.py src/models/registry.py src/inference/{policy,rules}.py api/shadow.py src/pilot/{shadow_pipeline,privacy_redactor}.py evaluation/ api/reviewer_portal.py --ignore-missing-imports --follow-imports=silent` | `38` | `0` | **`0`** |
| **Phase 6 Targeted Scope** | `mypy api/main.py api/middleware.py monitoring/telemetry.py src/models/loader.py src/pilot/shadow_pipeline.py src/inference/engine.py --ignore-missing-imports --follow-imports=silent` | `6` | `15` | **`0`** |
| **Full Package Scope (Canonical GAP-07)** | `mypy src api nexus evaluation monitoring --explicit-package-bases --ignore-missing-imports --follow-imports=silent` | `80` | `33` | **`0`** |

### Why CI Missed the Errors
`.github/workflows/ci.yml` explicitly cherry-picked `38` already-clean files and omitted `api/main.py`, `api/middleware.py`, `src/models/loader.py`, `src/models/calibration.py`, `src/inference/engine.py`, `src/evaluation/`, `src/benchmarking/`, and `src/training/`. No `[tool.mypy]` section existed in `pyproject.toml`.

---

## 2. Complete Baseline Inventory (`33` Errors Across `10` Files)

| File | Baseline Errors | Phase 6 Included? | Root Typing Defects Identified |
|---|---:|---|---|
| `api/main.py` | `9` | Yes | Local variable reuse (`model` / `eng`) across GGUF `Llama`, ONNX `ORTModel`, PEFT `PeftModel`, and `ClassifierInferenceEngine`; unnarrowed `raw_conf` (`object`/`float`/`None`), optional `latency_ms`/`model_version`, unnarrowed `rl.get(...)` before `int(...)`. |
| `src/models/loader.py` | `4` | Yes | `model` variable reassigned across `llama_cpp.Llama`, `ORTModelForCausalLM`, and `AutoModelForCausalLM`/`PeftModel`. |
| `src/inference/engine.py` | `1` | Yes | Direct call to dynamically attached `.merge_and_unload()` on `nn.Module`. |
| `api/middleware.py` | `1` | Yes | Direct `int(st.get("strict_rejections", 0) or 0)` on `Dict[str, object]`. |
| `src/benchmarking/large_llm_adapter.py` | `6` | No | `Optional[str]` API key interpolated into `Dict[str, str]` `Authorization` header; `payload` inferred overly narrow for nested kwargs. |
| `src/evaluation/robustness.py` | `5` | No | `ROBUSTNESS_TEST_CASES` dict list inferred incompatible value types for `subsets` list comprehension (`List[object]`). |
| `src/evaluation/evaluator.py` | `4` | No | `parsed_ok` type narrowing before list append; unannotated `p_dict` and mixed prediction lists passed to `EvaluationMetrics`. |
| `src/training/trainer.py` | `1` | No | `model` reused between `AutoModelForCausalLM` and `PeftModel` returned by `get_peft_model`. |
| `src/training/experiments.py` | `1` | No | `metrics` dictionary inferred narrow type (`Dict[str, float]`) before assigning nested `Dict[str, Any]` values. |
| `src/models/calibration.py` | `1` | No | Empty `bins = [[] for _ in range(num_bins)]` lacked element type annotation (`List[List[Tuple[float, float]]]`). |
| **Total** | **`33`** | **`15` Phase 6 + `18` uncovered** | **Post-GAP-07: `0` errors across all `80` package files (`82` including CI helper & GAP-07 tests).** |

---

## 3. Canonical Configuration Established

Added `[tool.mypy]` to [`pyproject.toml`](../pyproject.toml):

```toml
[tool.mypy]
python_version = "3.10"
explicit_package_bases = true
ignore_missing_imports = true
follow_imports = "silent"
```

Updated [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) line 60 to type-check **all** `80` files (`mypy src api nexus evaluation monitoring --explicit-package-bases --ignore-missing-imports --follow-imports=silent`). No blanket `# type: ignore` or `ignore_errors = true` exclusions were added.

---

## 4. Verification Output

- [`evidence/reproducibility/gap07/mypy_full_post.txt`](../evidence/reproducibility/gap07/mypy_full_post.txt): `Success: no issues found in 82 source files` (`src`, `api`, `nexus`, `evaluation`, `monitoring`, `scripts/ci/run_security_and_typing_checks.py`, `tests/test_gap07_security_and_typing.py`).
- [`evidence/security/gap07/security_typing_summary.json`](../evidence/security/gap07/security_typing_summary.json): `"mypy": "Success: no issues found in 80 source files"`.
