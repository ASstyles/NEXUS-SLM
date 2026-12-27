"""Automated commercial corpus and artifact licensing guard (Phase 3.2).

Blocks any record or model artifact that has:
  - unresolved / missing license (`LICENSE_UNVERIFIED`, unknown provenance)
  - non-commercial restriction (`CC-BY-NC-*`, `NON_COMMERCIAL_SHAREALIKE`)
  - missing provenance metadata
  - unsupported redistribution claim while `legal_review_completed` is False
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

DISALLOWED_LICENSE_TOKENS = (
    "nc",
    "non-commercial",
    "noncommercial",
    "unverified",
    "unknown",
    "unspecified",
    "proprietary_restricted",
)


class LicenseComplianceError(ValueError):
    """Raised when a restricted, unverified, or provenance-free record enters a commercial pipeline."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_approved_license_register(
    ledger_path: Path | str = Path("evidence/data_quality/commercial_rights_ledger.json"),
) -> Tuple[Dict[str, Dict[str, Any]], bool]:
    """Load source register keyed by provenance_key and return (register, legal_review_completed)."""
    p = Path(ledger_path)
    if not p.exists():
        raise FileNotFoundError(f"License ledger missing: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    legal_done = bool(data.get("legal_review_completed", False))
    register: Dict[str, Dict[str, Any]] = {}
    for src in data.get("sources", []):
        key = str(src.get("provenance_key") or "").strip()
        if key:
            register[key] = dict(src)
    return register, legal_done


def _is_license_disallowed(license_id: str) -> bool:
    low = (license_id or "").strip().lower()
    if not low:
        return True
    # Match exact hyphen/underscore token 'nc' (avoid matching 'apache' or 'public')
    import re

    tokens = set(re.split(r"[^a-z0-9]+", low))
    if "nc" in tokens or "unverified" in tokens or "unknown" in tokens or "unspecified" in tokens:
        return True
    if "noncommercial" in tokens:
        return True
    return False


def validate_commercial_record(
    record: Dict[str, Any],
    register: Dict[str, Dict[str, Any]],
    *,
    require_legal_signoff: bool = False,
) -> Dict[str, Any]:
    """Validate one dataset record against the approved commercial license register."""
    rec_id = str(record.get("id") or "<missing-id>")
    pv = str(record.get("provenance") or "").strip()
    if not pv:
        raise LicenseComplianceError(f"Record '{rec_id}' lacks provenance metadata.")
    meta = register.get(pv)
    if meta is None:
        raise LicenseComplianceError(f"Record '{rec_id}' provenance '{pv}' is not in the approved license register.")
    lic = str(meta.get("license_id") or "")
    if _is_license_disallowed(lic):
        raise LicenseComplianceError(f"Record '{rec_id}' license '{lic}' ({pv}) is blocked from commercial corpus.")
    if bool(meta.get("non_commercial_restricted", False)):
        raise LicenseComplianceError(f"Record '{rec_id}' ({pv}) carries non-commercial restriction.")
    if not bool(meta.get("commercial_use_permitted", False)):
        raise LicenseComplianceError(f"Record '{rec_id}' ({pv}) is not marked commercial_use_permitted=true.")
    if require_legal_signoff and str(meta.get("legal_counsel_signoff", "")).upper() != "APPROVED":
        raise LicenseComplianceError(
            f"Record '{rec_id}' ({pv}) awaits external legal sign-off ({meta.get('legal_counsel_signoff')})."
        )
    return meta


def validate_commercial_corpus(
    subset_dir: Path | str = Path("data/v5_commercial_subset"),
    ledger_path: Path | str = Path("evidence/data_quality/commercial_rights_ledger.json"),
    *,
    require_legal_signoff: bool = False,
) -> Dict[str, Any]:
    """Verify every JSONL row in the commercial subset against the approved register."""
    sdir = Path(subset_dir)
    if not sdir.exists():
        raise FileNotFoundError(f"Commercial subset directory missing: {sdir}")
    register, legal_done = load_approved_license_register(ledger_path)
    total = 0
    files_checked = 0
    by_prov: Dict[str, int] = {}
    file_hashes: Dict[str, str] = {}

    for jsonl_path in sorted(sdir.rglob("*.jsonl")):
        files_checked += 1
        rel = jsonl_path.relative_to(sdir).as_posix()
        file_hashes[rel] = _sha256_file(jsonl_path)
        for line_no, raw in enumerate(jsonl_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise LicenseComplianceError(f"Malformed JSON in {rel}:{line_no}: {exc}") from exc
            validate_commercial_record(rec, register, require_legal_signoff=require_legal_signoff)
            pv = str(rec["provenance"])
            by_prov[pv] = by_prov.get(pv, 0) + 1
            total += 1

    return {
        "valid": True,
        "subset_dir": str(sdir.as_posix()),
        "files_checked": files_checked,
        "total_rows_verified": total,
        "legal_review_completed": legal_done,
        "provenance_counts": dict(sorted(by_prov.items())),
        "file_sha256": file_hashes,
    }


def filter_commercial_records(
    records: Iterable[Dict[str, Any]],
    register: Dict[str, Dict[str, Any]],
    *,
    fail_on_restricted: bool = False,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, str]]]:
    """Separate commercially eligible records from blocked records (or raise immediately)."""
    accepted: List[Dict[str, Any]] = []
    blocked: List[Dict[str, str]] = []
    for rec in records:
        try:
            validate_commercial_record(rec, register, require_legal_signoff=False)
            accepted.append(rec)
        except LicenseComplianceError as exc:
            if fail_on_restricted:
                raise
            blocked.append({"id": str(rec.get("id") or "<missing>"), "reason": str(exc)})
    return accepted, blocked


def verify_artifact_redistribution_allowed(
    artifact_entry: Dict[str, Any],
    *,
    legal_review_completed: bool,
) -> Tuple[bool, Optional[str]]:
    """Enforce hard block preventing redistribution of assets with unresolved rights."""
    if not legal_review_completed:
        return False, "BLOCKED: legal_review_completed is false (counsel sign-off pending)."
    if not bool(artifact_entry.get("commercial_redistribution_permitted", False)):
        return False, f"BLOCKED: artifact '{artifact_entry.get('artifact_id')}' is not cleared for commercial redistribution."
    if not bool(artifact_entry.get("training_data_cleared", False)):
        return False, f"BLOCKED: artifact '{artifact_entry.get('artifact_id')}' training corpus rights are not cleared."
    lic = str(artifact_entry.get("base_model_license") or "")
    if _is_license_disallowed(lic):
        return False, f"BLOCKED: base model license '{lic}' prohibits or does not clear commercial redistribution."
    if not str(artifact_entry.get("artifact_sha256") or "").strip():
        return False, "BLOCKED: missing immutable artifact SHA-256 digest."
    return True, None
