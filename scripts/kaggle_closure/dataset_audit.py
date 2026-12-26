"""Dataset V5 & commercial subset structural, checksum, language, and class audit."""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.kaggle_closure.paths import ClosurePaths
from src.utils.hashing import sha256_canonical_lf


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if raw:
                rows.append(json.loads(raw))
    return rows


def detect_unicode_script(text: str) -> str:
    """Detect Devanagari vs Latin vs mixed script using Unicode code-point ranges."""
    has_deva = False
    has_latin = False
    for ch in unicodedata.normalize("NFC", text or ""):
        cp = ord(ch)
        if 0x0900 <= cp <= 0x097F:
            has_deva = True
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            has_latin = True
        if has_deva and has_latin:
            return "mixed_devanagari_latin"
    if has_deva:
        return "devanagari_only"
    if has_latin:
        return "latin_only"
    return "other_or_empty"


def _audit_dir(base_dir: Path, manifest_splits: dict[str, Any] | None = None, is_commercial: bool = False) -> dict[str, Any]:
    split_files = sorted(base_dir.glob("*/*.jsonl"))
    splits: dict[str, Any] = {}
    lang_counter: Counter[str] = Counter()
    script_counter: Counter[str] = Counter()
    cat_counter: Counter[str] = Counter()
    pri_counter: Counter[str] = Counter()
    prov_counter: Counter[str] = Counter()
    total = 0
    sha_mismatches: list[str] = []

    for p in split_files:
        rel = p.relative_to(base_dir).as_posix()
        sp_key = rel.replace(".jsonl", "")
        rows = load_jsonl(p)
        sha = sha256_canonical_lf(p)
        expected_sha = None
        if manifest_splits:
            if is_commercial and sp_key in manifest_splits:
                expected_sha = manifest_splits[sp_key].get("commercial_subset_sha256")
            elif not is_commercial:
                alt = sp_key.replace("multilingual/", "ml_").replace("natural/", "natural_")
                if alt.startswith("challenge/"):
                    alt = "challenge"
                if alt in manifest_splits:
                    expected_sha = manifest_splits[alt].get("sha256")
        sha_ok = (expected_sha == sha) if expected_sha else None
        if sha_ok is False:
            sha_mismatches.append(sp_key)

        s_lang: Counter[str] = Counter()
        s_cat: Counter[str] = Counter()
        for r in rows:
            total += 1
            lg = str(r.get("language", "unknown"))
            ct = str(r.get("category", "unknown"))
            pr = str(r.get("priority", "unknown"))
            pv = str(r.get("provenance", "UNKNOWN"))
            sc = detect_unicode_script(str(r.get("text", "")))
            s_lang[lg] += 1
            s_cat[ct] += 1
            lang_counter[lg] += 1
            script_counter[sc] += 1
            cat_counter[ct] += 1
            pri_counter[pr] += 1
            prov_counter[pv] += 1

        splits[sp_key] = {
            "rows": len(rows),
            "sha256_canonical_lf": sha,
            "manifest_sha256_match": sha_ok,
            "languages": dict(sorted(s_lang.items())),
            "categories": dict(sorted(s_cat.items())),
        }

    return {
        "base_dir": str(base_dir),
        "total_rows": total,
        "split_count": len(splits),
        "sha_mismatches": sha_mismatches,
        "languages": dict(sorted(lang_counter.items())),
        "unicode_scripts": dict(sorted(script_counter.items())),
        "categories": dict(sorted(cat_counter.items())),
        "priorities": dict(sorted(pri_counter.items())),
        "provenances": dict(sorted(prov_counter.items())),
        "splits": splits,
    }


def run_dataset_audit(paths: ClosurePaths) -> dict[str, Any]:
    """Audit both frozen data/v5 and data/v5_commercial_subset directly from disk."""
    repo = paths.repo_root
    v5_manifest_path = repo / "data/v5/dataset_v5_manifest.json"
    comm_audit_path = repo / "evidence/data_governance/dataset_v5_license_audit.json"
    v5_manifest = json.loads(v5_manifest_path.read_text(encoding="utf-8")) if v5_manifest_path.exists() else {}
    comm_meta = json.loads(comm_audit_path.read_text(encoding="utf-8")) if comm_audit_path.exists() else {}

    v5_dir = repo / "data/v5"
    comm_dir = repo / "data/v5_commercial_subset"
    res = {
        "schema_version": "dataset_audit_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_v5": _audit_dir(v5_dir, v5_manifest.get("splits"), is_commercial=False) if v5_dir.exists() else {"missing": True},
        "data_v5_commercial_subset": _audit_dir(comm_dir, comm_meta.get("splits"), is_commercial=True) if comm_dir.exists() else {"missing": True},
    }
    return res
