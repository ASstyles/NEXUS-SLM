# NEXUS-SLM GAP-02 Inter-Annotator Agreement (IAA) Report

**IAA Gate Status:** `PENDING — INDEPENDENT HUMAN ANNOTATION REQUIRED` (`0 / 300` paired external annotations)  
**Target Acceptance Criterion:** `N >= 300` paired dual-blind annotations AND nominal Category Cohen's $\kappa \ge 0.80$ AND linear-weighted ordinal Priority Cohen's $\kappa \ge 0.80$ (preserved unchanged).

---

## 1. Current Overall IAA Measurements (`N = 0` Paired)

| Field | Scale | Paired `n` | Observed Agreement | Cohen's $\kappa$ (95% CI) | Fleiss' $\kappa$ | Krippendorff's $\alpha$ |
|---|---|---|---|---|---|---|
| `category` | Nominal (14 classes) | `0` | `PENDING` | `null` (`PENDING`) | `null` | `null` |
| `priority` | Ordinal linear-weighted | `0` | `PENDING` | `null` (`PENDING`) | `null` | `null` |
| `priority` | Ordinal quadratic-weighted | `0` | `N/A` | `null` (`PENDING`) | `N/A` | `N/A` |
| `language` | Nominal (4 classes) | `0` | `PENDING` | `null` (`PENDING`) | `null` | `null` |
| `sentiment` | Ordinal (4 classes, ground truth) | `0` | `PENDING` | `null` (`PENDING`) | `null` | `null` |
| `requires_human` | Binary escalation | `0` | `PENDING` | `null` (`PENDING`) | `null` | `null` |

---

## 2. Per-Language / Per-Cohort IAA Readiness

| Cohort | Paired Count | Category $\kappa$ | Priority $\kappa$ (linear) | Category $\alpha$ |
|---|---|---|---|---|
| `english` | `0 / 100` | `PENDING` | `PENDING` | `PENDING` |
| `hindi` | `0 / 100` | `PENDING` | `PENDING` | `PENDING` |
| `hinglish` | `0 / 100` | `PENDING` | `PENDING` | `PENDING` |

Per [`evaluation/inter_annotator_agreement.py`](file:///c:/Users/avira/Desktop/NEXUS-SLM/evaluation/inter_annotator_agreement.py):
- Incomplete single-annotator records are strictly excluded from all IAA denominators (`_compute_iaa_bundle`).
- Asymptotic 95% confidence intervals (`se`, `ci95_low`, `ci95_high`), Fleiss' $\kappa$, Krippendorff's $\alpha$, and per-label disagreement counts were verified against synthetic dual-blind fixtures across `english`, `hindi`, and `hinglish` cohorts in `tests/test_gap02_human_evaluation.py`.
- Model predictions (`hing_roberta_cls` and secondary finalists) are never used as a second rater.
