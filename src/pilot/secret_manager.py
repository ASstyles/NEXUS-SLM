"""Vault secret resolution, KMS encryption verification, and TLS 1.3 ingress certificate validation."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from src.utils.config import KNOWN_INSECURE_KEYS

DEFAULT_VAULT_SECRETS_DIR = Path("/run/secrets")


@dataclass(frozen=True)
class SecretResolution:
    """Safe metadata about a resolved secret without exposing secret plaintext."""

    name: str
    present: bool
    source: str
    length: int
    entropy_ok: bool
    kms_key_id: Optional[str] = None

    def to_safe_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "present": self.present,
            "source": self.source,
            "length": self.length,
            "entropy_ok": self.entropy_ok,
            "kms_key_id": self.kms_key_id,
        }


def resolve_secret_value(
    name: str,
    *,
    env_vars: Optional[tuple[str, ...]] = None,
    vault_secrets_dir: Optional[Path | str] = None,
    kms_decrypt_fn: Optional[Callable[[bytes], bytes]] = None,
    min_length: int = 32,
) -> tuple[str, SecretResolution]:
    """Resolve a secret from Vault/Docker mounted secret files, env vars, or optional KMS envelope."""
    candidates = env_vars or (name,)
    vault_root_raw = vault_secrets_dir or os.getenv("NEXUS_VAULT_SECRETS_DIR")
    vault_root = Path(vault_root_raw) if vault_root_raw else DEFAULT_VAULT_SECRETS_DIR
    kms_key_id = (os.getenv("NEXUS_KMS_KEY_ID") or "").strip() or None

    raw_val = ""
    source = "missing"

    # 1. Check mounted Vault/Docker secret files first (/run/secrets/<var_lower> or <VAR>)
    if vault_root.exists() and vault_root.is_dir():
        for cname in candidates:
            for fname in (cname, cname.lower()):
                fpath = vault_root / fname
                if fpath.is_file():
                    content = fpath.read_text(encoding="utf-8").strip()
                    if content:
                        raw_val = content
                        source = f"vault_file:{fpath.name}"
                        break
            if raw_val:
                break

    # 2. Check optional KMS ciphertext blob if decryptor callable is supplied
    if not raw_val and kms_decrypt_fn is not None:
        for cname in candidates:
            b64_blob = (os.getenv(f"{cname}_CIPHERTEXT") or "").strip()
            if b64_blob:
                import base64

                decrypted = kms_decrypt_fn(base64.b64decode(b64_blob))
                raw_val = decrypted.decode("utf-8").strip()
                source = "kms_envelope_decrypt"
                break

    # 3. Standard environment variable lookup
    if not raw_val:
        for cname in candidates:
            env_v = (os.getenv(cname) or "").strip()
            if env_v:
                raw_val = env_v
                source = f"env:{cname}"
                break

    low = raw_val.lower()
    is_insecure = (
        not raw_val
        or low in KNOWN_INSECURE_KEYS
        or "change-in-prod" in low
        or low.startswith("replace_with")
    )
    entropy_ok = (len(raw_val) >= min_length) and not is_insecure

    meta = SecretResolution(
        name=name,
        present=bool(raw_val),
        source=source,
        length=len(raw_val),
        entropy_ok=entropy_ok,
        kms_key_id=kms_key_id,
    )
    return raw_val, meta


def validate_kms_configuration(
    *,
    kms_key_id: Optional[str] = None,
    kms_rotation_enabled: Optional[bool] = None,
    storage_encryption_at_rest: Optional[bool] = None,
    backup_encryption_enabled: Optional[bool] = None,
) -> Dict[str, Any]:
    """Validate KMS key ownership, rotation policy, and storage/backup encryption flags."""
    key_id = (kms_key_id if kms_key_id is not None else os.getenv("NEXUS_KMS_KEY_ID", "")).strip()
    rot = (
        kms_rotation_enabled
        if kms_rotation_enabled is not None
        else os.getenv("NEXUS_KMS_ROTATION_ENABLED", "false").strip().lower() in {"1", "true", "yes"}
    )
    stor_enc = (
        storage_encryption_at_rest
        if storage_encryption_at_rest is not None
        else os.getenv("NEXUS_STORAGE_ENCRYPTION_AT_REST", "false").strip().lower() in {"1", "true", "yes"}
    )
    bak_enc = (
        backup_encryption_enabled
        if backup_encryption_enabled is not None
        else os.getenv("NEXUS_BACKUP_ENCRYPTION_ENABLED", "false").strip().lower() in {"1", "true", "yes"}
    )

    # Accept AWS ARN, GCP KMS resource path, Azure Key Vault URI, or Vault Transit key URI
    valid_key_pattern = bool(
        key_id
        and (
            key_id.startswith("arn:aws:kms:")
            or key_id.startswith("projects/")
            or key_id.startswith("https://")
            or key_id.startswith("vault:transit/")
            or re.match(r"^[A-Za-z0-9_.:/-]{12,256}$", key_id) is not None
        )
    )
    issues: list[str] = []
    if not key_id:
        issues.append("NEXUS_KMS_KEY_ID is not configured.")
    elif not valid_key_pattern:
        issues.append("NEXUS_KMS_KEY_ID does not match a recognized KMS/Vault Transit identifier format.")
    if not rot:
        issues.append("NEXUS_KMS_ROTATION_ENABLED is not true.")
    if not stor_enc:
        issues.append("NEXUS_STORAGE_ENCRYPTION_AT_REST is not true.")
    if not bak_enc:
        issues.append("NEXUS_BACKUP_ENCRYPTION_ENABLED is not true.")

    status = "VERIFIED" if not issues else "BLOCKED_EXTERNAL_INFRASTRUCTURE"
    return {
        "status": status,
        "kms_key_configured": bool(key_id),
        "kms_key_valid_format": valid_key_pattern,
        "kms_rotation_enabled": rot,
        "storage_encryption_at_rest": stor_enc,
        "backup_encryption_enabled": bak_enc,
        "issues": issues,
    }


def validate_tls_certificate(
    *,
    cert_path: Optional[Path | str] = None,
    min_tls_version: Optional[str] = None,
    min_days_remaining: int = 14,
    nginx_conf_path: Optional[Path | str] = Path("deploy/nginx/staging_tls13.conf"),
) -> Dict[str, Any]:
    """Validate TLS 1.3 policy, nginx ingress configuration, and PEM certificate expiration."""
    tls_ver = (
        min_tls_version
        if min_tls_version is not None
        else os.getenv("NEXUS_INGRESS_TLS_MIN_VERSION", "1.3")
    ).strip()
    cpath_raw = str(cert_path) if cert_path is not None else (os.getenv("NEXUS_TLS_CERT_PATH") or "").strip()
    issues: list[str] = []

    if tls_ver != "1.3":
        issues.append(f"Minimum TLS version '{tls_ver}' must be strictly '1.3' at the ingress boundary.")

    nginx_tls13_only = False
    if nginx_conf_path is not None:
        ncp = Path(nginx_conf_path)
        if ncp.exists():
            txt = ncp.read_text(encoding="utf-8")
            has_13 = "ssl_protocols TLSv1.3;" in txt
            has_legacy = any(v in txt for v in ("TLSv1 ", "TLSv1.0", "TLSv1.1", "TLSv1.2"))
            nginx_tls13_only = has_13 and not has_legacy
            if not nginx_tls13_only:
                issues.append(f"NGINX config '{ncp}' does not enforce strict TLSv1.3-only protocols.")
        else:
            issues.append(f"Ingress TLS config missing: {ncp}")

    cert_valid = False
    days_remaining: Optional[int] = None
    not_after_utc: Optional[str] = None
    subject_cn: Optional[str] = None

    if not cpath_raw:
        issues.append("NEXUS_TLS_CERT_PATH is not configured (external CA/ingress certificate unavailable).")
    else:
        cp = Path(cpath_raw)
        if not cp.exists():
            issues.append(f"TLS certificate file not found: {cp}")
        else:
            try:
                from cryptography import x509

                cert_obj = x509.load_pem_x509_certificate(cp.read_bytes())
                now = datetime.now(timezone.utc)
                not_before = getattr(cert_obj, "not_valid_before_utc", None) or cert_obj.not_valid_before.replace(
                    tzinfo=timezone.utc
                )
                not_after = getattr(cert_obj, "not_valid_after_utc", None) or cert_obj.not_valid_after.replace(
                    tzinfo=timezone.utc
                )
                not_after_utc = not_after.isoformat()
                days_remaining = int((not_after - now).total_seconds() // 86400)
                subject_cn = cert_obj.subject.rfc4514_string()
                if now < not_before:
                    issues.append("TLS certificate is not yet valid.")
                elif now >= not_after:
                    issues.append(f"TLS certificate expired at {not_after_utc}.")
                elif days_remaining < min_days_remaining:
                    issues.append(
                        f"TLS certificate expires in {days_remaining} days (< {min_days_remaining}-day threshold)."
                    )
                else:
                    cert_valid = True
            except Exception as exc:
                issues.append(f"Failed parsing PEM certificate '{cp}': {exc}")

    return {
        "status": "VERIFIED" if not issues else "BLOCKED_EXTERNAL_INFRASTRUCTURE",
        "min_tls_version": tls_ver,
        "nginx_tls13_only_verified": nginx_tls13_only,
        "cert_configured": bool(cpath_raw),
        "cert_valid": cert_valid,
        "days_remaining": days_remaining,
        "not_after_utc": not_after_utc,
        "subject": subject_cn,
        "trust_boundary_note": "TLS 1.3 terminates at NGINX ingress; internal Docker/cluster hop stays isolated behind private bridge/network.",
        "issues": issues,
    }
