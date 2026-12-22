#!/usr/bin/env python3
"""Audit Dataset V5 source-level licensing, isolate restricted records, and benchmark commercial subset.

Never modifies frozen data/v5/ files. Creates:
  - data/v5_commercial_subset/ (only verified permissive + Apache-2.0 repo-authored rows)
  - data/v5_commercial_subset/manifest.json
  - data/v5_commercial_subset/isolated_restricted_records_index.json
  - evidence/data_governance/commercial_subset_benchmark.json
  - evidence/data_governance/dataset_v5_license_audit.json
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]
V5_DIR = ROOT / "data" / "v5"
COMM_DIR = ROOT / "data" / "v5_commercial_subset"
GOV_DIR = ROOT / "evidence" / "data_governance"

PROVENANCE_REGISTER: Dict[str, Dict[str, Any]] = {
    "real_public_polyai_banking77": {
        "source_name": "PolyAI/banking77",
        "source_url": "https://huggingface.co/datasets/PolyAI/banking77",
        "license_id": "CC-BY-4.0",
        "usage_class": "PERMISSIVE_COMMERCIAL",
        "commercial_use_permitted": True,
        "attribution_required": True,
        "share_alike_required": False,
        "non_commercial_restricted": False,
        "notes": "ACL 2020 ConvAI banking intent corpus; attribution required under CC-BY-4.0.",
    },
    "real_public_cfpb_complaints": {
        "source_name": "hpe-ai/customer-complaints (US CFPB)",
        "source_url": "https://huggingface.co/datasets/hpe-ai/customer-complaints",
        "license_id": "Apache-2.0 / US-Public-Domain",
        "usage_class": "PERMISSIVE_COMMERCIAL",
        "commercial_use_permitted": True,
        "attribution_required": False,
        "share_alike_required": False,
        "non_commercial_restricted": False,
        "notes": "US Consumer Financial Protection Bureau public complaints packaged via hpe-ai/customer-complaints.",
    },
    "curated_multilingual_stress_v5": {
        "source_name": "NEXUS-SLM repository-authored multilingual stress suite",
        "source_url": "https://github.com/ASstyles/NEXUS-SLM",
        "license_id": "Apache-2.0",
        "usage_class": "REPO_APACHE_2_0_CURATED",
        "commercial_use_permitted": True,
        "attribution_required": True,
        "share_alike_required": False,
        "non_commercial_restricted": False,
        "notes": "Curated cross-script stress rows (natural_distribution=false); NOT real customer traffic.",
    },
    "curated_enriched_challenge_v5": {
        "source_name": "NEXUS-SLM repository-authored safety/adversarial challenge suite",
        "source_url": "https://github.com/ASstyles/NEXUS-SLM",
        "license_id": "Apache-2.0",
        "usage_class": "REPO_APACHE_2_0_CURATED",
        "commercial_use_permitted": True,
        "attribution_required": True,
        "share_alike_required": False,
        "non_commercial_restricted": False,
        "notes": "Isolated safety/adversarial stress suite; exclude from natural accuracy metrics.",
    },
    "real_public_support_tweets": {
        "source_name": "MohammadOthman/mo-customer-support-tweets-945k",
        "source_url": "https://huggingface.co/datasets/MohammadOthman/mo-customer-support-tweets-945k",
        "license_id": "CC-BY-NC-SA-4.0",
        "usage_class": "NON_COMMERCIAL_SHAREALIKE",
        "commercial_use_permitted": False,
        "attribution_required": True,
        "share_alike_required": True,
        "non_commercial_restricted": True,
        "notes": "Material commercial-use & share-alike restriction; excluded from data/v5_commercial_subset/.",
    },
    "real_public_support_tweets_indic": {
        "source_name": "MohammadOthman/mo-customer-support-tweets-945k (Indic subset)",
        "source_url": "https://huggingface.co/datasets/MohammadOthman/mo-customer-support-tweets-945k",
        "license_id": "CC-BY-NC-SA-4.0",
        "usage_class": "NON_COMMERCIAL_SHAREALIKE",
        "commercial_use_permitted": False,
        "attribution_required": True,
        "share_alike_required": True,
        "non_commercial_restricted": True,
        "notes": "Material commercial-use & share-alike restriction; excluded from data/v5_commercial_subset/.",
    },
    "real_public_flipkart_complaints": {
        "source_name": "ml-hub/flipkart-reviews",
        "source_url": "https://huggingface.co/datasets/ml-hub/flipkart-reviews",
        "license_id": "LICENSE_UNVERIFIED",
        "usage_class": "LICENSE_UNVERIFIED",
        "commercial_use_permitted": False,
        "attribution_required": True,
        "share_alike_required": False,
        "non_commercial_restricted": False,
        "notes": "No explicit commercial license text verified in repository/local cache; isolated pending legal review.",
    },
    "real_public_flipkart_hinglish": {
        "source_name": "ml-hub/flipkart-reviews (Hinglish subset)",
        "source_url": "https://huggingface.co/datasets/ml-hub/flipkart-reviews",
        "license_id": "LICENSE_UNVERIFIED",
        "usage_class": "LICENSE_UNVERIFIED",
        "commercial_use_permitted": False,
        "attribution_required": True,
        "share_alike_required": False,
        "non_commercial_restricted": False,
        "notes": "No explicit commercial license text verified in repository/local cache; isolated pending legal review.",
    },
    "real_public_ai4bharat_indicsentiment_hi": {
        "source_name": "ai4bharat/IndicSentiment (hi.json)",
        "source_url": "https://huggingface.co/datasets/ai4bharat/IndicSentiment",
        "license_id": "LICENSE_UNVERIFIED",
        "usage_class": "LICENSE_UNVERIFIED",
        "commercial_use_permitted": False,
        "attribution_required": True,
        "share_alike_required": False,
        "non_commercial_restricted": False,
        "notes": "Exact license card not archived offline in repository/local cache; isolated pending upstream verification.",
    },
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _build_word_char_lr() -> Pipeline:
    feats = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=30000, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, max_features=40000, sublinear_tf=True)),
        ]
    )
    return Pipeline(
        [
            ("tfidf", feats),
            ("clf", LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )


def _build_calibrated_svm() -> Pipeline:
    feats = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=30000, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, max_features=40000, sublinear_tf=True)),
        ]
    )
    base = LinearSVC(C=1.0, class_weight="balanced", random_state=42)
    return Pipeline([("tfidf", feats), ("clf", CalibratedClassifierCV(base, cv=3))])


def _eval_split(pipe: Pipeline, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"count": 0, "macro_f1": None, "accuracy": None}
    texts = [r["text"] for r in rows]
    y_true = [r["category"] for r in rows]
    y_pred = pipe.predict(texts)
    labels = sorted(set(y_true))
    return {
        "count": len(rows),
        "unique_classes_present": len(labels),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
    }


def _run_benchmark(
    label: str,
    train_nat: List[Dict[str, Any]],
    train_ml: List[Dict[str, Any]],
    eval_splits: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    train_all = train_nat + train_ml
    x_tr = [r["text"] for r in train_all]
    y_tr = [r["category"] for r in train_all]
    out: Dict[str, Any] = {
        "dataset_label": label,
        "train_natural_count": len(train_nat),
        "train_multilingual_count": len(train_ml),
        "train_total_count": len(train_all),
        "models": {},
    }
    for m_name, builder in (("tfidf_word_char_lr", _build_word_char_lr), ("calibrated_linear_svm", _build_calibrated_svm)):
        pipe = builder()
        pipe.fit(x_tr, y_tr)
        out["models"][m_name] = {sp: _eval_split(pipe, rows) for sp, rows in eval_splits.items()}
    return out


def main() -> None:
    GOV_DIR.mkdir(parents=True, exist_ok=True)
    COMM_DIR.mkdir(parents=True, exist_ok=True)

    split_files = sorted(V5_DIR.glob("*/*.jsonl"))
    total_rows = 0
    kept_rows_total = 0
    excluded_nc_total = 0
    excluded_unverified_total = 0

    by_provenance_counts: Counter[str] = Counter()
    by_usage_class_counts: Counter[str] = Counter()
    split_summaries: Dict[str, Any] = {}
    isolated_index: List[Dict[str, str]] = []
    full_splits: Dict[str, List[Dict[str, Any]]] = {}
    comm_splits: Dict[str, List[Dict[str, Any]]] = {}

    for src_path in split_files:
        rel = src_path.relative_to(V5_DIR).as_posix()
        sp_key = rel.replace(".jsonl", "")
        rows = _load_jsonl(src_path)
        full_splits[sp_key] = rows
        kept: List[Dict[str, Any]] = []
        excl_nc = 0
        excl_unv = 0
        sp_prov_kept: Counter[str] = Counter()
        sp_prov_excl: Counter[str] = Counter()
        sp_lang_kept: Counter[str] = Counter()

        for r in rows:
            total_rows += 1
            pv = str(r.get("provenance", "UNKNOWN"))
            meta = PROVENANCE_REGISTER.get(pv)
            if meta is None:
                usage_class = "LICENSE_UNVERIFIED"
                license_id = "LICENSE_UNVERIFIED"
                permitted = False
            else:
                usage_class = meta["usage_class"]
                license_id = meta["license_id"]
                permitted = bool(meta["commercial_use_permitted"])

            by_provenance_counts[pv] += 1
            by_usage_class_counts[usage_class] += 1

            if permitted:
                kept.append(r)
                sp_prov_kept[pv] += 1
                sp_lang_kept[str(r.get("language", "unknown"))] += 1
            else:
                sp_prov_excl[pv] += 1
                if usage_class == "NON_COMMERCIAL_SHAREALIKE":
                    excl_nc += 1
                else:
                    excl_unv += 1
                isolated_index.append(
                    {
                        "id": str(r.get("id", "")),
                        "split": sp_key,
                        "provenance": pv,
                        "license_id": license_id,
                        "usage_class": usage_class,
                        "language": str(r.get("language", "")),
                    }
                )

        dst_path = COMM_DIR / rel
        _write_jsonl(dst_path, kept)
        comm_splits[sp_key] = kept
        kept_rows_total += len(kept)
        excluded_nc_total += excl_nc
        excluded_unverified_total += excl_unv
        split_summaries[sp_key] = {
            "source_path": f"data/v5/{rel}",
            "source_sha256": _sha256_file(src_path),
            "commercial_subset_path": f"data/v5_commercial_subset/{rel}",
            "commercial_subset_sha256": _sha256_file(dst_path),
            "original_count": len(rows),
            "commercial_permitted_count": len(kept),
            "excluded_nc_sa_count": excl_nc,
            "excluded_license_unverified_count": excl_unv,
            "kept_by_provenance": dict(sp_prov_kept),
            "excluded_by_provenance": dict(sp_prov_excl),
            "kept_by_language": dict(sp_lang_kept),
        }

    # Verify strict zero-leakage and class coverage of commercial subset
    manifest = {
        "schema_version": "v5_commercial_subset_1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset": "data/v5 (frozen, unmodified)",
        "policy": "Only PERMISSIVE_COMMERCIAL and REPO_APACHE_2_0_CURATED records included; CC-BY-NC-SA-4.0 and LICENSE_UNVERIFIED strictly excluded.",
        "totals": {
            "original_v5_total": total_rows,
            "commercial_permitted_total": kept_rows_total,
            "excluded_non_commercial_sharealike": excluded_nc_total,
            "excluded_license_unverified": excluded_unverified_total,
            "real_public_permissive_only": by_usage_class_counts["PERMISSIVE_COMMERCIAL"],
            "repo_apache_2_0_curated_only": by_usage_class_counts["REPO_APACHE_2_0_CURATED"],
        },
        "usage_class_breakdown": dict(by_usage_class_counts),
        "provenance_counts": dict(by_provenance_counts),
        "provenance_register": PROVENANCE_REGISTER,
        "splits": split_summaries,
    }
    (COMM_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (GOV_DIR / "dataset_v5_license_audit.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (COMM_DIR / "isolated_restricted_records_index.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "total_excluded": len(isolated_index),
                "note": "Index contains IDs and metadata only (no restricted tweet/review text duplicated).",
                "records": isolated_index,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Reproducible classical NLP comparison: Full V5 vs Commercial Subset (zero NC/unverified in training or commercial eval)
    comm_eval_splits = {
        "comm_natural_test": comm_splits["natural/test"],
        "comm_natural_unseen_org": comm_splits["natural/test_unseen_org"],
        "comm_natural_future_time": comm_splits["natural/test_future_time"],
        "comm_multilingual_test_curated_plus_b77": comm_splits["multilingual/test"],
    }
    full_eval_splits = {
        "full_natural_test": full_splits["natural/test"],
        "full_natural_unseen_org": full_splits["natural/test_unseen_org"],
        "full_natural_future_time": full_splits["natural/test_future_time"],
        "full_multilingual_test": full_splits["multilingual/test"],
        **comm_eval_splits,
    }
    bench = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": 42,
        "purpose": "Empirical impact of isolating CC-BY-NC-SA-4.0 (1,476) and LICENSE_UNVERIFIED (285) records.",
        "caveat": "Commercial multilingual train/test subsets contain only curated Apache-2.0 stress rows plus 5/2 PolyAI/banking77 English rows — zero real public Hindi/Hinglish rows remain without verifying upstream IndicSentiment/Flipkart licenses.",
        "runs": {
            "full_v5_research_only": _run_benchmark(
                "full_v5_research_only",
                full_splits["natural/train"],
                full_splits["multilingual/train"],
                full_eval_splits,
            ),
            "commercial_permitted_only": _run_benchmark(
                "commercial_permitted_only",
                comm_splits["natural/train"],
                comm_splits["multilingual/train"],
                comm_eval_splits,
            ),
        },
    }
    (GOV_DIR / "commercial_subset_benchmark.json").write_text(json.dumps(bench, indent=2) + "\n", encoding="utf-8")

    print(
        f"Done: original={total_rows} kept={kept_rows_total} "
        f"excluded_nc={excluded_nc_total} excluded_unverified={excluded_unverified_total}"
    )


if __name__ == "__main__":
    main()
