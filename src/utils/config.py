"""Configuration loading and validation utility."""

import os
import re
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml

# Known insecure, placeholder, and default keys that must never be permitted in production
KNOWN_INSECURE_KEYS = {
    "nexus-admin-secret-key-change-in-prod",
    "nexus-test-environment-key-min-32-chars-long",
    "nexus-dev-environment-key-min-32-chars-long",
    "nexus-pilot-hmac-salt-change-in-prod",
    "replace_with_secure_random_hmac_salt_min_32_chars",
    "replace_with_secure_random_secret_key_min_32_chars",
    "unit-test-salt",
    "admin",
    "secret",
    "password",
    "changeme",
    "12345678",
    "admin123",
    "default",
    "nexus",
    "root",
}

VALID_PILOT_ENVIRONMENTS = (
    "LOCAL_SIMULATION",
    "AUTHORIZED_STAGING",
    "AUTHORIZED_PRODUCTION_SHADOW",
)


def validate_hmac_secret(secret: Optional[str], *, context: str = "production") -> str:
    """Validate that a persistent HMAC secret meets minimum entropy and non-placeholder rules."""
    cleaned = (secret or "").strip()
    if not cleaned:
        raise ValueError(
            f"Security configuration error: Mandatory NEXUS_PILOT_HMAC_SALT is missing in {context}. "
            "Generate a persistent >= 32-character secret using src.utils.config.generate_secure_admin_key()."
        )
    low = cleaned.lower()
    if low in KNOWN_INSECURE_KEYS or "change-in-prod" in low or low.startswith("replace_with"):
        raise ValueError(
            f"Security configuration error: NEXUS_PILOT_HMAC_SALT in {context} matches a known insecure or placeholder default."
        )
    if len(cleaned) < 32:
        raise ValueError(
            f"Security configuration error: NEXUS_PILOT_HMAC_SALT in {context} is too short ({len(cleaned)} chars). "
            "Requires >= 32 characters of cryptographic entropy."
        )
    return cleaned


def generate_secure_admin_key() -> str:
    """Generates a cryptographically strong 256-bit URL-safe token using secrets module."""
    return secrets.token_urlsafe(32)


def _read_vault_file_fallback(names: tuple[str, ...]) -> str:
    """Resolve mounted Vault/Docker secret file values without logging plaintext."""
    root = Path(os.getenv("NEXUS_VAULT_SECRETS_DIR") or "/run/secrets")
    if not root.exists() or not root.is_dir():
        return ""
    for cname in names:
        for fname in (cname, cname.lower()):
            fpath = root / fname
            if fpath.is_file():
                val = fpath.read_text(encoding="utf-8").strip()
                if val:
                    return val
    return ""


def _expand_env_vars(obj: Any) -> Any:
    """Recursively replaces ${VAR_NAME} or $VAR_NAME in strings with environment variables."""
    if isinstance(obj, dict):
        return {k: _expand_env_vars(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_expand_env_vars(v) for v in obj]
    elif isinstance(obj, str):
        pattern = re.compile(r"\$\{(\w+)(?::([^}]*))?\}")

        def replacer(match):
            var_name = match.group(1)
            default = match.group(2) if match.group(2) is not None else ""
            return os.environ.get(var_name, default)

        return pattern.sub(replacer, obj)
    return obj


def load_yaml_config(path: str | Path) -> Dict[str, Any]:
    """Loads a YAML configuration file with environment variable expansion."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Configuration file not found: {p.resolve()}")

    with open(p, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    return _expand_env_vars(data)


@dataclass
class AppConfig:
    """Production application configuration with environment overrides and validation."""

    # Environment
    env: str = field(
        default_factory=lambda: (os.getenv("NEXUS_ENV") or os.getenv("ENVIRONMENT") or "production").lower()
    )
    debug: bool = field(default_factory=lambda: os.getenv("NEXUS_DEBUG", "false").lower() in ("true", "1", "yes"))

    # Active Model
    active_model_version: str = field(default_factory=lambda: os.getenv("ACTIVE_MODEL_VERSION", "nexus-qlora-v1"))
    adapter_path_override: Optional[str] = field(default_factory=lambda: os.getenv("NEXUS_ADAPTER_PATH"))

    # API & Networking (safe localhost default outside containers; Dockerfile/env overrides explicitly to 0.0.0.0)
    host: str = field(
        default_factory=lambda: os.getenv("NEXUS_HOST") or os.getenv("API_HOST") or os.getenv("HOST") or "127.0.0.1"
    )
    port: int = field(
        default_factory=lambda: int(os.getenv("NEXUS_PORT", os.getenv("API_PORT", "8000")))
    )
    allowed_origins: List[str] = field(
        default_factory=lambda: [
            o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()
        ]
    )
    trusted_proxies: List[str] = field(
        default_factory=lambda: [
            p.strip()
            for p in (os.getenv("NEXUS_TRUSTED_PROXIES") or os.getenv("TRUSTED_PROXIES") or "127.0.0.1,::1,localhost").split(",")
            if p.strip()
        ]
    )

    # Security & Administration
    vault_secrets_dir: str = field(
        default_factory=lambda: os.getenv("NEXUS_VAULT_SECRETS_DIR", "/run/secrets").strip() or "/run/secrets"
    )
    admin_api_key: str = field(
        default_factory=lambda: (
            os.getenv("NEXUS_ADMIN_KEY")
            or os.getenv("ADMIN_API_KEY")
            or _read_vault_file_fallback(("NEXUS_ADMIN_KEY", "ADMIN_API_KEY"))
            or ""
        )
    )
    enforce_admin_auth: bool = field(
        default_factory=lambda: os.getenv("NEXUS_ENFORCE_ADMIN_AUTH", "true").lower() in ("true", "1", "yes")
    )
    pii_redaction_enabled: bool = field(
        default_factory=lambda: os.getenv("NEXUS_PII_REDACTION", "true").lower() in ("true", "1", "yes")
    )
    prompt_injection_guard_enabled: bool = field(
        default_factory=lambda: os.getenv("NEXUS_PROMPT_INJECTION_GUARD", "true").lower() in ("true", "1", "yes")
    )

    # Traffic, Latency & Concurrency SLAs
    rate_limit_per_minute: int = field(
        default_factory=lambda: int(os.getenv("NEXUS_RATE_LIMIT_PER_MINUTE") or os.getenv("RATE_LIMIT_MAX_REQUESTS") or "120")
    )
    request_timeout_seconds: float = field(
        default_factory=lambda: float(os.getenv("NEXUS_REQUEST_TIMEOUT_SECONDS", "30.0"))
    )
    concurrency_limit: int = field(default_factory=lambda: int(os.getenv("NEXUS_CONCURRENCY_LIMIT", "25")))
    max_payload_length: int = field(default_factory=lambda: int(os.getenv("NEXUS_MAX_PAYLOAD_CHARS", "4000")))

    # Telemetry & Monitoring
    telemetry_file: str = field(default_factory=lambda: os.getenv("TELEMETRY_LOG_FILE", "monitoring/telemetry.jsonl"))

    # Distributed Rate Limiting & Persistence
    redis_url: Optional[str] = field(
        default_factory=lambda: os.getenv("REDIS_URL") or os.getenv("NEXUS_REDIS_URL")
    )
    rate_limiting_backend: str = field(
        default_factory=lambda: (
            os.getenv("NEXUS_RATE_LIMITING_BACKEND")
            or ("redis" if (os.getenv("REDIS_URL") or os.getenv("NEXUS_REDIS_URL")) else "memory")
        ).lower()
    )
    rate_limit_failure_mode: str = field(
        default_factory=lambda: (
            os.getenv("NEXUS_RATE_LIMIT_FAILURE_MODE")
            or ("strict_reject" if os.getenv("RATE_LIMIT_FAIL_CLOSED", "").lower() in ("true", "1", "yes") else "degraded_local")
        ).lower()
    )
    redis_recovery_cooldown_seconds: float = field(
        default_factory=lambda: float(os.getenv("NEXUS_REDIS_RECOVERY_COOLDOWN_SECONDS", "5.0"))
    )
    strict_neural_mode: bool = field(
        default_factory=lambda: os.getenv("NEXUS_STRICT_NEURAL_MODE", "false").lower() in ("true", "1", "yes")
    )

    # Shadow Pilot Security & Environment Configuration
    pilot_environment_mode: str = field(
        default_factory=lambda: os.getenv("NEXUS_PILOT_ENVIRONMENT_MODE", "LOCAL_SIMULATION").strip().upper()
    )
    pilot_authorized: bool = field(
        default_factory=lambda: os.getenv("NEXUS_PILOT_AUTHORIZED", "false").strip().lower() in ("true", "1", "yes")
    )
    pilot_hmac_salt: str = field(
        default_factory=lambda: (
            os.getenv("NEXUS_PILOT_HMAC_SALT")
            or _read_vault_file_fallback(("NEXUS_PILOT_HMAC_SALT",))
            or ""
        )
    )
    kms_key_id: str = field(default_factory=lambda: os.getenv("NEXUS_KMS_KEY_ID", "").strip())
    kms_rotation_enabled: bool = field(
        default_factory=lambda: os.getenv("NEXUS_KMS_ROTATION_ENABLED", "false").strip().lower() in ("true", "1", "yes")
    )
    storage_encryption_at_rest: bool = field(
        default_factory=lambda: os.getenv("NEXUS_STORAGE_ENCRYPTION_AT_REST", "false").strip().lower() in ("true", "1", "yes")
    )
    ingress_tls_min_version: str = field(
        default_factory=lambda: os.getenv("NEXUS_INGRESS_TLS_MIN_VERSION", "1.3").strip() or "1.3"
    )
    ingress_tls_cert_path: str = field(default_factory=lambda: os.getenv("NEXUS_TLS_CERT_PATH", "").strip())
    replica_count: int = field(default_factory=lambda: int(os.getenv("NEXUS_REPLICA_COUNT", "1")))
    partner_authorization_ref: str = field(default_factory=lambda: os.getenv("NEXUS_PARTNER_AUTH_REF", "").strip())
    dpa_approved: bool = field(
        default_factory=lambda: os.getenv("NEXUS_DPA_APPROVED", "false").strip().lower() in ("true", "1", "yes")
    )
    pilot_hmac_salt_previous: str = field(
        default_factory=lambda: os.getenv("NEXUS_PILOT_HMAC_SALT_PREVIOUS", "")
    )
    pilot_hmac_key_version: str = field(
        default_factory=lambda: os.getenv("NEXUS_PILOT_HMAC_KEY_VERSION", "v1").strip() or "v1"
    )
    pilot_require_signature: bool = field(
        default_factory=lambda: os.getenv("NEXUS_PILOT_REQUIRE_SIGNATURE", "false").strip().lower() in ("true", "1", "yes")
    )
    pilot_retention_days: int = field(
        default_factory=lambda: int(os.getenv("NEXUS_SHADOW_RETENTION_DAYS", "30"))
    )

    # CPU Inference Runtime Tuning (GAP-03)
    cpu_num_threads: int = field(
        default_factory=lambda: int(os.getenv("NEXUS_CPU_THREADS", "4"))
    )
    prefer_onnx_runtime: bool = field(
        default_factory=lambda: os.getenv("NEXUS_PREFER_ONNX_RUNTIME", "true").strip().lower() in ("true", "1", "yes")
    )

    def __post_init__(self):
        # Fail-closed CORS in production if ALLOWED_ORIGINS is not explicitly configured
        if not os.getenv("ALLOWED_ORIGINS") and self.is_production() and self.allowed_origins == ["*"]:
            self.allowed_origins = []

        # In test or development environments, provide a default isolated key if unspecified
        if not self.admin_api_key:
            if self.is_test():
                self.admin_api_key = "nexus-test-environment-key-min-32-chars-long"
            elif self.env in ("development", "dev", "local"):
                self.admin_api_key = "nexus-dev-environment-key-min-32-chars-long"

        self.validate()

    def validate(self) -> None:
        """Enforces strict production security constraints."""
        if self.pilot_environment_mode not in VALID_PILOT_ENVIRONMENTS:
            raise ValueError(
                f"Invalid NEXUS_PILOT_ENVIRONMENT_MODE='{self.pilot_environment_mode}'. "
                f"Must be one of {VALID_PILOT_ENVIRONMENTS}."
            )
        if self.pilot_retention_days < 1 or self.pilot_retention_days > 3650:
            raise ValueError(
                f"Invalid NEXUS_SHADOW_RETENTION_DAYS={self.pilot_retention_days}. Must be between 1 and 3650."
            )
        if self.cpu_num_threads < 1 or self.cpu_num_threads > 256:
            raise ValueError(
                f"Invalid NEXUS_CPU_THREADS={self.cpu_num_threads}. Must be between 1 and 256."
            )
        if self.rate_limit_failure_mode not in ("degraded_local", "strict_reject"):
            raise ValueError(
                f"Invalid NEXUS_RATE_LIMIT_FAILURE_MODE='{self.rate_limit_failure_mode}'. "
                "Must be 'degraded_local' or 'strict_reject'."
            )
        if self.pilot_environment_mode in ("AUTHORIZED_STAGING", "AUTHORIZED_PRODUCTION_SHADOW") or self.pilot_authorized:
            validate_hmac_secret(self.pilot_hmac_salt, context=self.pilot_environment_mode)
        if self.is_production():
            if not self.enforce_admin_auth:
                raise ValueError(
                    "Security configuration error: Administrator authentication cannot be disabled "
                    "in production mode (NEXUS_ENFORCE_ADMIN_AUTH must be true)."
                )
            if not self.admin_api_key or not self.admin_api_key.strip():
                raise ValueError(
                    "Security configuration error: Mandatory administrative secret (NEXUS_ADMIN_KEY) "
                    "is missing in production. Generate a strong random secret (min 32 characters) "
                    "using src.utils.config.generate_secure_admin_key()."
                )
            key_clean = self.admin_api_key.strip().lower()
            if key_clean in KNOWN_INSECURE_KEYS or "change-in-prod" in key_clean:
                raise ValueError(
                    "Security configuration error: NEXUS_ADMIN_KEY matches a known insecure or "
                    "placeholder default secret. Set a unique, securely generated random secret."
                )
            if len(self.admin_api_key.strip()) < 32:
                raise ValueError(
                    f"Security configuration error: NEXUS_ADMIN_KEY is too short ({len(self.admin_api_key.strip())} chars). "
                    "Production requires >= 32 characters of entropy."
                )

    def is_production(self) -> bool:
        return self.env == "production"

    def is_test(self) -> bool:
        return self.env == "test"


_config_instance: Optional[AppConfig] = None


def get_config() -> AppConfig:
    """Singleton getter for application configuration."""
    global _config_instance
    if _config_instance is None:
        _config_instance = AppConfig()
    return _config_instance


def reload_config() -> AppConfig:
    """Forces reloading of configuration from environment."""
    global _config_instance
    _config_instance = AppConfig()
    return _config_instance
