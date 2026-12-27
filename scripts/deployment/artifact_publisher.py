#!/usr/bin/env python3
"""Secure model artifact publication verifier, manifest signer & rollback controller (Phase 3.4).

Hard invariants:
  - SHA-256 checksum & immutable revision required for every artifact.
  - Publication is REFUSED whenever rights are uncertain, data is non-commercial/unverified,
    or `legal_review_completed` is False.
  - Supports HMAC-SHA256 manifest signing (when NEXUS_MANIFEST_SIGNING_KEY is provided),
    compatibility validation, download integrity verification, and audited rollback pointers.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.commercial_guard import verify_artifact_redistribution_allowed  # noqa: E402

DEFAULT_MANIFEST = ROOT / "models" / "commercial_artifact_manifest.json"
DEFAULT_LEDGER = ROOT / "evidence" / "data_quality" / "commercial_rights_ledger.json"


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sign_manifest(manifest_payload: Dict[str, Any], signing_key: str) -> str:
    if len(signing_key) < 32:
        raise ValueError("Manifest signing key must be >= 32 characters.")
    body = {k: v for k, v in manifest_payload.items() if k != "signature_hmac_sha256"}
    return hmac.new(signing_key.encode("utf-8"), _canonical_json(body).encode("utf-8"), hashlib.sha256).hexdigest()


def verify_manifest_signature(manifest_payload: Dict[str, Any], signing_key: str) -> bool:
    expected = str(manifest_payload.get("signature_hmac_sha256") or "")
    if not expected:
        return False
    actual = sign_manifest(manifest_payload, signing_key)
    return hmac.compare_digest(actual, expected)


def verify_downloaded_artifact(file_path: Path, expected_sha256: str) -> bool:
    if not file_path.is_file():
        raise FileNotFoundError(f"Artifact file missing: {file_path}")
    actual = sha256_file(file_path)
    if not hmac.compare_digest(actual, expected_sha256.strip().lower()):
        raise ValueError(f"Integrity failure for {file_path.name}: expected {expected_sha256}, got {actual}")
    return True


def check_version_compatibility(artifact_entry: Dict[str, Any], *, runtime_schema_version: str = "v5.0.0") -> bool:
    compat = artifact_entry.get("compatible_schema_versions") or []
    return runtime_schema_version in compat


def attempt_publish(
    manifest_path: Path,
    artifact_id: str,
    *,
    ledger_path: Path = DEFAULT_LEDGER,
    target_revision: Optional[str] = None,
    signing_key: Optional[str] = None,
    runtime_schema_version: str = "v5.0.0",
) -> Dict[str, Any]:
    """Validate rights, immutability, compatibility, and optional signature before permitting publish."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    legal_done = bool(ledger.get("legal_review_completed", False))

    if not bool(manifest.get("publication_enabled", False)):
        return {
            "published": False,
            "artifact_id": artifact_id,
            "reason": "BLOCKED: publication_enabled is false in commercial_artifact_manifest.json.",
        }

    entry = next((a for a in manifest.get("artifacts", []) if a.get("artifact_id") == artifact_id), None)
    if entry is None:
        return {"published": False, "artifact_id": artifact_id, "reason": f"Artifact '{artifact_id}' not found in manifest."}

    allowed, reason = verify_artifact_redistribution_allowed(entry, legal_review_completed=legal_done)
    if not allowed:
        return {"published": False, "artifact_id": artifact_id, "reason": reason}

    if target_revision and entry.get("immutable_revision") != target_revision:
        return {"published": False, "artifact_id": artifact_id, "reason": "Immutable revision mismatch."}

    if not check_version_compatibility(entry, runtime_schema_version=runtime_schema_version):
        return {
            "published": False,
            "artifact_id": artifact_id,
            "reason": f"Incompatible runtime schema version '{runtime_schema_version}'.",
        }

    eff_key = signing_key or os.getenv("NEXUS_MANIFEST_SIGNING_KEY", "")
    if eff_key and not verify_manifest_signature(manifest, eff_key):
        return {"published": False, "artifact_id": artifact_id, "reason": "Manifest HMAC-SHA256 signature invalid."}

    return {
        "published": True,
        "artifact_id": artifact_id,
        "immutable_revision": entry["immutable_revision"],
        "artifact_sha256": entry["artifact_sha256"],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def record_rollback_pointer(
    manifest_path: Path,
    *,
    previous_revision: str,
    target_revision: str,
    actor: str,
    reason: str,
) -> Dict[str, Any]:
    """Return an audited immutable rollback event record without silently deleting prior revisions."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    known_revs = {a.get("immutable_revision") for a in manifest.get("artifacts", [])}
    if target_revision not in known_revs:
        raise ValueError(f"Unknown rollback target_revision '{target_revision}'.")
    return {
        "event": "MODEL_ARTIFACT_ROLLBACK",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "actor": actor,
        "from_revision": previous_revision,
        "to_revision": target_revision,
        "reason": reason,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify commercial artifact publication eligibility.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--artifact-id", default="heuristic_fallback_v3")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    res = attempt_publish(args.manifest, args.artifact_id, ledger_path=args.ledger)
    print(json.dumps(res, indent=2))
    if args.verify_only:
        return 0
    return 0 if res["published"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
