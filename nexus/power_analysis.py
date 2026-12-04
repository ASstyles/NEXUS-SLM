"""Formal statistical sample-size and power analysis utilities for NEXUS-SLM Dataset V5."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]


def sample_size_ci_proportion(p: float, half_width: float, alpha: float = 0.05) -> int:
    """Normal-approximation sample size for 2-sided (1-alpha) confidence interval half-width."""
    z = float(norm.ppf(1.0 - alpha / 2.0))
    return int(math.ceil((z ** 2) * p * (1.0 - p) / (half_width ** 2)))


def wilson_half_width(p: float, n: int, alpha: float = 0.05) -> float:
    """Expected Wilson 95% CI half-width at proportion p and sample size n."""
    if n <= 0:
        return 1.0
    z = float(norm.ppf(1.0 - alpha / 2.0))
    denom = 1.0 + (z ** 2) / n
    return float(z * math.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n)) / n) / denom)


def sample_size_mcnemar(
    delta: float,
    discordant_rate: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Two-sided paired McNemar sample size (Connor 1987 normal approximation)."""
    if delta <= 0 or discordant_rate <= delta:
        raise ValueError("Need 0 < delta < discordant_rate")
    z_alpha = float(norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(norm.ppf(power))
    psi = discordant_rate
    num = (z_alpha * math.sqrt(psi) + z_beta * math.sqrt(max(psi - delta ** 2, 1e-9))) ** 2
    return int(math.ceil(num / (delta ** 2)))


def achieved_power_mcnemar(
    n: int,
    delta: float,
    discordant_rate: float,
    alpha: float = 0.05,
) -> float:
    """Achieved statistical power for two-sided McNemar test given N, delta, and discordant rate."""
    if n <= 0 or discordant_rate <= delta:
        return 0.0
    z_alpha = float(norm.ppf(1.0 - alpha / 2.0))
    psi = discordant_rate
    se0 = math.sqrt(psi / n)
    se1 = math.sqrt(max(psi - delta ** 2, 1e-9) / n)
    # Rejection boundary in difference space: |p10 - p01| > z_alpha * se0
    z_crit_upper = (z_alpha * se0 - delta) / se1
    z_crit_lower = (-z_alpha * se0 - delta) / se1
    pwr = (1.0 - float(norm.cdf(z_crit_upper))) + float(norm.cdf(z_crit_lower))
    return round(min(max(pwr, 0.0), 1.0), 4)


def run_v5_power_analysis(out_path: Path | None = None) -> Dict[str, Any]:
    """Compute empirical V4 baseline distributions and formal V5 sample-size & power tables."""
    v4_man = json.loads((ROOT / "data/v4/dataset_v4_manifest.json").read_text(encoding="utf-8"))
    v4_test = v4_man["splits"]["test"]
    v4_n = v4_test["rows"]

    cat_dist = v4_test["categories"]
    lang_dist = v4_test["languages"]
    prio_dist = v4_test["priorities"]

    min_cat_prop = min(cat_dist.values()) / v4_n
    min_lang_prop = min(lang_dist.values()) / v4_n
    min_prio_prop = min(prio_dist.values()) / v4_n
    crit_prop = prio_dist.get("critical", 11) / v4_n
    hr_prop = v4_test["requires_human_count"] / v4_n

    ci_targets = [
        {"target": "Overall Accuracy / Macro-F1 proxy (p=0.85, E=+/-3.0 pp)", "p": 0.85, "half_width": 0.03, "required_n": sample_size_ci_proportion(0.85, 0.03)},
        {"target": "Overall Worst-Case Binomial (p=0.50, E=+/-3.0 pp)", "p": 0.50, "half_width": 0.03, "required_n": sample_size_ci_proportion(0.50, 0.03)},
        {"target": "Overall High Precision (p=0.85, E=+/-2.0 pp)", "p": 0.85, "half_width": 0.02, "required_n": sample_size_ci_proportion(0.85, 0.02)},
        {"target": "Per-Language Subgroup (p=0.85, E=+/-5.0 pp)", "p": 0.85, "half_width": 0.05, "required_n": sample_size_ci_proportion(0.85, 0.05)},
        {"target": "Per-Language Subgroup Tight (p=0.85, E=+/-4.0 pp)", "p": 0.85, "half_width": 0.04, "required_n": sample_size_ci_proportion(0.85, 0.04)},
        {"target": "Per-Category Support (p=0.85, E=+/-10.0 pp)", "p": 0.85, "half_width": 0.10, "required_n": sample_size_ci_proportion(0.85, 0.10)},
        {"target": "High-Risk Recall Gate (p=0.96, E=+/-3.5 pp)", "p": 0.96, "half_width": 0.035, "required_n": sample_size_ci_proportion(0.96, 0.035)},
        {"target": "Critical Recall Rule-of-Three (0 FN, lower 95% bound >= 0.95)", "p": 0.98, "half_width": 0.03, "required_n": 60},
    ]

    # Total test N implied by natural / V4 proportions for subgroup guarantees
    subgroup_implications = {
        "for_min_category_50_test_rows_at_v4_min_prop": int(math.ceil(50 / min_cat_prop)),
        "for_min_language_200_test_rows_at_v4_min_prop": int(math.ceil(200 / min_lang_prop)),
        "for_min_critical_60_test_rows_at_v4_crit_prop": int(math.ceil(60 / crit_prop)),
        "for_min_low_50_test_rows_at_v4_min_prio_prop": int(math.ceil(50 / min_prio_prop)),
        "for_min_hr_125_test_rows_at_v4_hr_prop": int(math.ceil(125 / hr_prop)),
    }

    mcnemar_grid: List[Dict[str, Any]] = []
    for delta in (0.02, 0.03, 0.04, 0.05):
        for psi in (0.06, 0.08, 0.10, 0.12, 0.15):
            if psi <= delta:
                continue
            n80 = sample_size_mcnemar(delta, psi, alpha=0.05, power=0.80)
            n90 = sample_size_mcnemar(delta, psi, alpha=0.05, power=0.90)
            mcnemar_grid.append({
                "delta_pp": round(delta * 100, 1),
                "discordant_rate": psi,
                "required_n_power_80": n80,
                "required_n_power_90": n90,
                "v4_test_n144_power": achieved_power_mcnemar(144, delta, psi),
                "v5_n400_power": achieved_power_mcnemar(400, delta, psi),
                "v5_n750_power": achieved_power_mcnemar(750, delta, psi),
                "v5_n1000_power": achieved_power_mcnemar(1000, delta, psi),
            })

    report = {
        "observed_v4_test_baseline": {
            "n": v4_n,
            "categories": cat_dist,
            "min_category_support": min(cat_dist.values()),
            "min_category_prop": round(min_cat_prop, 4),
            "languages": lang_dist,
            "min_language_prop": round(min_lang_prop, 4),
            "priorities": prio_dist,
            "critical_prop": round(crit_prop, 4),
            "high_risk_prop": round(hr_prop, 4),
            "v4_wilson_half_width_at_p85": round(wilson_half_width(0.85, v4_n), 4),
            "v4_per_class_n10_half_width_at_p85": round(wilson_half_width(0.85, 10), 4),
        },
        "ci_precision_requirements": ci_targets,
        "subgroup_total_n_implications": subgroup_implications,
        "mcnemar_paired_power_grid": mcnemar_grid,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_v5_power_analysis(ROOT / "experiments/artifacts/v5_statistical_power_analysis.json")
    print(json.dumps(res, indent=2))
