"""Inspect ml_train vs ml_test provenance, tokenization/truncation, and arm4 error patterns."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    sr1 = json.loads((ROOT / "experiments/artifacts/research_v5/final_promotion_study/study_results.json").read_text(encoding="utf-8"))
    ml_tr = load_jsonl(ROOT / "data/v5/multilingual/train.jsonl")
    ml_val = load_jsonl(ROOT / "data/v5/multilingual/val.jsonl")
    ml_test_rows = load_jsonl(ROOT / "data/v5/multilingual/test.jsonl")
    ml_test = {r["id"]: r for r in ml_test_rows}

    print("ml_train keys:", list(ml_tr[0].keys()))
    print("ml_train provenance x lang:", Counter((r.get("provenance"), r.get("language"), r.get("source")) for r in ml_tr))
    print("ml_val   provenance x lang:", Counter((r.get("provenance"), r.get("language"), r.get("source")) for r in ml_val))
    print("ml_test  provenance x lang:", Counter((r.get("provenance"), r.get("language"), r.get("source")) for r in ml_test_rows))

    # Check truncation / token length of ml_train, ml_val, ml_test
    for name, rows in [("ml_train", ml_tr), ("ml_val", ml_val), ("ml_test", ml_test_rows)]:
        w = [len(r["text"].split()) for r in rows]
        c = [len(r["text"]) for r in rows]
        print(f"{name:10s}: n={len(rows)} words_max={max(w)} words_p95={sorted(w)[int(0.95*len(w))]} chars_max={max(c)}")

    # Per provenance x category errors in arm4 across all 5 seeds
    err_prov = Counter()
    err_cat = Counter()
    for run in sr1["phase2_five_seed_runs"]:
        for p in run["splits"]["v5_multilingual_test"]["predictions"]:
            gt = ml_test[p["id"]]
            if p["pred_cat"] != gt["category"]:
                err_prov[(gt.get("provenance"), gt.get("source"))] += 1
                err_cat[(gt.get("provenance"), gt["category"], p["pred_cat"])] += 1

    print("\n5-seed errors by (provenance, source):", err_prov)
    print("\nTop 20 (provenance, gt -> pred) across 5 seeds:")
    for k, v in err_cat.most_common(20):
        print(f"  {k}: {v}")

    # Check real_public_only vs curated_stress per-seed macro-F1 in arm4
    for run in sr1["phase2_five_seed_runs"]:
        m = run["splits"]["v5_multilingual_test"]["metrics"]
        prov = m.get("per_provenance", {})
        print(
            f"arm4 seed={run['seed']:4d}: overall={m['category_macro_f1']:.4f} | "
            f"real_public={prov.get('real_public_only',{}).get('category_macro_f1')} | "
            f"curated_stress={prov.get('curated_stress',{}).get('category_macro_f1')}"
        )


if __name__ == "__main__":
    main()
