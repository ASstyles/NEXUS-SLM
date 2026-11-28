# External Audit (Claude) Reproduction & Verification Report

**Branch:** `sprint/data-integrity-recovery` (branched from `2310be91878084ebf5da786bbe5388499c97fb15`)  
**Audited Baseline Commits:**
- `3e5a1ea` (Local `main`, PR #3 merge)
- `e290a69` (`origin/main`, PR #4 merge)
- `2310be9` (`sprint/final-independent-validation`, pre-recovery HEAD)  
**Test Environment:** Windows 11, Python 3.10.11 (`.venv`), `pytest 9.1.1`

---

## 1. Summary Scorecard (11 External Audit Findings)

| # | Audit Finding | Reported Value | Verified (`origin/main` @ `e290a69`) | Verified (HEAD @ `2310be9`) | Classification |
|---:|---|---:|---:|---:|---|
| 1 | Heuristic escalation recall | `84.7%` | **84.69%** (177/209, 32 FN) | **90.43%** (189/209, 20 FN) | **CONFIRMED** (on `origin/main`; improved but still 20 FN on `HEAD`) |
| 2 | Heuristic escalation rate | `70.6%` | **70.64%** (527/746) | **75.07%** (560/746) | **CONFIRMED** (on `origin/main`; `75.07%` on `HEAD`) |
| 3 | Heuristic priority accuracy | `36.5%` | **36.46%** (272/746) | **39.14%** (292/746) | **CONFIRMED** (both refs fail below 50.54% majority baseline) |
| 4 | Heuristic category accuracy | `57.5%` | **57.51%** (429/746) | **69.57%** (519/746) | **CONFIRMED** (on `origin/main`; improved to `69.57%` on `HEAD`) |
| 5 | Unique test texts | `291 / 746` | **291 / 746** (39.01%) | **291 / 746** (39.01%) | **CONFIRMED** |
| 6 | Unique training texts | `1,506 / 4,797` | **1,506 / 4,797** (31.39%) | **1,506 / 4,797** (31.39%) | **CONFIRMED** |
| 7 | Conflicting test priority labels | `41 / 291` | **41 / 291** (+30 `requires_human` conflicts) | **41 / 291** (+30 `requires_human` conflicts) | **CONFIRMED** |
| 8 | Always-medium priority baseline | `50.5%` | **50.54%** (377/746) | **50.54%** (377/746) | **CONFIRMED** |
| 9 | Missing neural adapter in public repo | Reported | **0** weight binaries tracked in Git | **0** weight binaries tracked in Git | **CONFIRMED** |
| 10 | Test count discrepancy | `215` vs `221` | `README.md` line 5: `221 passed` vs line 117: `215 passing` | `README.md` static badge `236 passed` vs `docs/RESULTS.md` `221` (collected: `237`) | **CONFIRMED** |
| 11 | Duplicate tokenizer files | 4 copies (~11 MB) | **4 identical copies** (`11,421,896` B, blob `1f5d3e1393...`) | **4 identical copies** (`11,421,896` B, blob `1f5d3e1393...`) | **CONFIRMED** |

Every single one of the 11 findings from the external audit was independently reproduced and **CONFIRMED** against Git history and locked datasets.

---

## 2. Dataset Hashes & Reproduction Evidence

### 2.1 Locked Dataset Checksums
Checked on Windows checkout (`CRLF`) and line-ending-normalized canonical `LF`:

| Dataset File | Rows ($N$) | Unique Raw Texts | Windows CRLF SHA-256 | Canonical LF SHA-256 |
|---|---:|---:|---|---|
| `data/v2_clean_template_grouped/train_clean.jsonl` | 4,797 | **1,506** | `f67b50c7724e8cd53d029058c688e712b99b9a3f1be3df0a92c756975220fe1c` | `8e042d18120ec5e7f87d023856b141bbfd8c3b62cdc0319f7b9b8df18040f3e0` |
| `data/v2_clean_template_grouped/val_clean.jsonl` | 449 | **163** | `faa98cf83cbe209736d8890a902f65fa382cb2ff31b96e55608d98d9e68fa29a` | `1bfd056bb5b7e57edf6509c91a5cf08f745f5216386416fcbdbfdf6642eed279` |
| `data/v2_clean_template_grouped/test_clean.jsonl` | 746 | **291** | `fc65071b1e9f3303facf64711e72f8bb0f31b450c7f6a3c381bd4a9f8408cf9b` | `7e32c5111284db5091caf7186f73ce09876980fddfc83aa540e142f1e1b6acd1` |

*Discrepancy Exposed:* `docs/RESULTS.md` Section 2.1 previously claimed `Exact Unique Texts: 4,797 (100%) | 449 (100%) | 746 (100%)`. That statement was factually false (`31.39%`, `36.30%`, `39.01%` unique respectively).

### 2.2 Direct Code Execution on `origin/main` (`e290a69`) vs `HEAD` (`2310be9`)

Extracted `src/inference/rules.py` and `src/inference/policy.py` directly from `git show origin/main:...` into an isolated temp package and evaluated against `data/v2_clean_template_grouped/test_clean.jsonl` ($N=746$):

```text
origin/main direct exec N=746:
  cat=429/746 (57.51%), prio=272/746 (36.46%), lang=606/746 (81.23%),
  esc_rate=527/746 (70.64%), hr_recall=177/209 (84.69%, FN=32), crit_recall=29/29 (100.00%)
```

And executing current `HEAD` (`2310be9`, Policy V3 hardened) on the identical file:

```text
Current HEAD (Policy V3) on test_clean N=746:
  cat_acc=69.57% (519/746), prio_acc=39.14% (292/746), lang_acc=85.79% (640/746),
  esc_rate=75.07% (560/746), hr_recall=90.43% (189/209, FN=20), crit_recall=100.00% (29/29)
```

Also cross-checked immutable JSON artifact `experiments/results/eval_synthetic_test_refined_v2.json` (`57.51%`, `36.46%`, `70.64%`, `84.69%`, `32 FN`) and `experiments/results/eval_synthetic_test_v3_hardened.json` (`69.57%`, `39.14%`, `75.07%`, `90.43%`, `20 FN`).

---

## 3. Root-Cause Findings for Duplicate & Conflicting Priority Labels

Inspection of `scripts/data/generate_dataset_v2.py` (lines 693–703) revealed the generative cause of the `41 / 291` conflicting test priority labels (and `292 / 1,506` in `train_clean`, `24 / 163` in `val_clean`):

```python
if cat in ["fraud_report", "payment_failure"]:
    priority = random.choices(["high", "critical", "medium"], weights=[0.5, 0.35, 0.15])[0]
    requires_human = priority in ["high", "critical"]
elif cat in ["account_closure", "order_cancel", "product_complaint"]:
    priority = random.choices(["high", "medium", "low"], weights=[0.4, 0.45, 0.15])[0]
    requires_human = priority == "high"
else:
    priority = random.choices(["medium", "low", "high"], weights=[0.6, 0.3, 0.1])[0]
    requires_human = priority == "high"
```

Because `priority` was sampled stochastically per generated instance *independent of text content* and `requires_human` was derived from that random priority draw, identical texts (e.g., `"Bhugtan viphal hua"` appearing 10+ times in `test_clean.jsonl`) received contradictory labels across `medium` (`requires_human=False`), `high` (`requires_human=True`), and `critical` (`requires_human=True`). Consequently:
- Always-medium majority baseline achieves `377 / 746 = 50.54%` on `test_clean.jsonl`.
- No deterministic text model can exceed the stochastic Bayes label-noise ceiling on `test_clean.jsonl` without repairing the dataset labels in a clean version (`data/v3/`).

---

## 4. Missing Neural Weights, Test Counts & Duplicate Tokenizers

### 4.1 Missing Neural Adapter in Public Repository
Command: `git ls-tree -r -l HEAD` shows **0 tracked files** matching `.safetensors`, `.gguf`, `.onnx`, or `.pt`. All neural weights (`models/qwen25_05b_lora_seed42/`, `experiments/artifacts/training_runs/`, `experiments/artifacts/v2_models/`) are excluded via `.gitignore`. A clean repository clone cannot run neural inference without an automated download & checksum verification script (addressed in Phase F).

### 4.2 Test Count Discrepancies & Side-Effect Bug
- At `3e5a1ea`: `README.md` reported `215 passed, 1 skipped` (22 test files).
- At `e290a69` (`origin/main`): `README.md` line 5 badge was updated to `tests-221%20passed%2C%201%20skipped` while line 117 in the same file still claimed `215 passing automated tests, 1 skipped`.
- At `2310be9`: `README.md` used a static badge `236 passed, 1 skipped` while `docs/RESULTS.md` line 224 still cited `221 passed, 1 skipped`.
- Running baseline `pytest -q` in `.venv` collected `237` tests and completed with **`236 passed, 1 skipped in 54.41s`** (`test_redis_rate_limiter_atomic_concurrency_cannot_exceed_limit` skipped because no Redis daemon runs on localhost).
- **Hidden test hygiene defect discovered:** Running `tests/test_extended.py` mutated three tracked files in the working tree (`experiments/artifacts/adversarial_report.json`, `experiments/artifacts/robustness_report.json`, `models/registry.json`).

### 4.3 Duplicate Tracked `tokenizer.json` Copies
Command: `git ls-tree -r -l HEAD` confirmed **4 identical tracked copies** of the `11,421,896`-byte Qwen `tokenizer.json` (identical Git blob SHA `1f5d3e1393e827d00e12de3753c1d60333d43476`, ~43.57 MB total across 4 files), alongside duplicate `vocab.json` (`2,776,833` B × 4) and `merges.txt` (~1.67–1.82 MB × 4):
1. `models/qwen25_05b_lora_seed42/tokenizer.json`
2. `models/qwen25_05b_lora_seed42_gguf_q4_k_m/tokenizer.json`
3. `models/qwen25_05b_lora_seed42_gguf_q8_0/tokenizer.json`
4. `models/qwen25_05b_lora_seed42_int8/tokenizer.json`

Plus 2 distinct SmolLM-135M tokenizers (`models/nexus_qlora_v1/tokenizer.json` and `models/nexus_qlora_v2/tokenizer.json`).

---

## 5. Additional Baseline Issues Verified Beyond Claude's Checklist

Inspection of the current `2310be9` codebase also verified the following open engineering defects to remediate in subsequent phases:
1. **No canonical `python -m nexus` CLI package:** Evaluation, audit, validation, and report generation remain scattered across 85 tracked scripts.
2. **Dockerfile & Docker Compose flaws:** `Dockerfile` uses unpinned `python:3.10-slim`, keeps `build-essential` in the single-stage runtime image, uses unquoted `llama-cpp-python>=0.2.80` (interpreted by `/bin/sh` as file redirection `>=0.2.80`), and copies `data/`, `experiments/`, `models/`, `scripts/`. `docker-compose.yml` has **no Redis service**.
3. **Cross-platform `.gitattributes` missing:** Windows CRLF vs POSIX LF line endings change raw dataset SHA-256 hashes across OSes.
4. **CI quality gaps:** `.github/workflows/ci.yml` only tests Python `3.10` and lacks `ruff`, formatting check, static type checking (`mypy`), coverage reporting, `pip-audit`/`bandit`, secret scanning, CodeQL, Dependabot, and real neural inference testing (existing GGUF/ONNX tests fall back to `MockLlamaModel`/`MockORTModel` when weights are absent).
5. **Repository hygiene gaps:** Missing `CONTRIBUTING.md`, `CHANGELOG.md`, `SECURITY.md`, `CITATION.cff`, `.gitattributes`; stale `file:///c:/Users/avira/...` paths in docs; self-graded `10/10` titles in `docs/`; mixed `nexus-v1.0` legacy schema records inside `monitoring/telemetry.jsonl`.
