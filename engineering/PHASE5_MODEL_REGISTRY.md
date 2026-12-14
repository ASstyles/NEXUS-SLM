# NEXUS-SLM Model Registry Lifecycle & Promotion Governance

**Registry File:** `models/registry.json`  
**Artifact Manifest:** `models/artifact_manifest.json`  
**Registry Implementation:** `src/models/registry.py::ModelRegistry`  
**Governing Policy:** `docs/MODEL_PROMOTION_POLICY.md` (`v5.0.0`)

---

## 1. Standardized Lifecycle States & Allowed Transitions

| State | Meaning | Allowed Outbound Transitions |
|---|---|---|
| `REGISTERED` | Metadata + artifact reference logged; unverified | `EXPERIMENTAL`, `EVALUATED`, `REJECTED`, `ARCHIVED` |
| `EXPERIMENTAL` | Active training/quantization iteration | `EVALUATED`, `REJECTED`, `ARCHIVED` |
| `EVALUATED` | Completed offline benchmark evaluation; pending promotion gates | `CANDIDATE`, `REJECTED`, `ARCHIVED` |
| `CANDIDATE` | Nominated for promotion review | `APPROVED`, `REJECTED`, `ARCHIVED` |
| `APPROVED` | Verified against all policy gates (`G1`–`G8`) & checksums | `ARCHIVED` |
| `REJECTED` | Failed accuracy, calibration, JSON validity, or safety gates | `ARCHIVED`, `EXPERIMENTAL` |
| `ARCHIVED` | Historical/legacy fallback reference (`nexus-qlora-v1`, `baseline-smollm-135m`) | `CANDIDATE` |

---

## 2. Hard Programmatic Promotion Gates

`ModelRegistry.transition_lifecycle_state(..., target_state="APPROVED")` enforces `evaluate_promotion_eligibility(...)` and raises `PermissionError` unless **all** requirements hold:
1. Valid existing `evaluation_results` and zero failed model-specific `promotion_gates`.
2. `checksums_verified=True` (artifact hashes verified against disk where locally present).
3. `all_five_seeds_complete=True` (**Gate G7**: all 5 canonical seeds `[7, 42, 99, 1337, 2026]`).
4. `human_eval_verified=True` (**Gate G8**: `>= 300` paired external annotations with Cohen's $\kappa \ge 0.80$).
5. `shadow_pilot_verified=True` (**Gate G8**: authorized staging & production shadow sign-off).

No V5 transformer candidate (`v5-muril-cls`, `v5-hing-roberta-cls`, `v5-dual-stream-gated-muril`, `v5-dual-stream-concat-muril`) is marked `APPROVED`; all remain `EVALUATED` (`EXPERIMENTAL_NOT_PROMOTED`) until remaining gates pass.

---

## 3. CLI Verification Command

```bash
python -m nexus.mlops verify-registry
python -m nexus.mlops regression-report
```
