"""Authentication and authorization dependencies for administrative endpoints in NEXUS-SLM."""

import hmac
from typing import Optional

from fastapi import HTTPException, Request, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

security_bearer = HTTPBearer(auto_error=False)


def _shadow_error_headers(request: Optional[Request], base: Optional[dict[str, str]] = None) -> dict[str, str]:
    headers = dict(base or {})
    if request is not None and request.url.path.startswith("/shadow"):
        headers["X-Nexus-Shadow-Mode"] = "true"
        headers["X-Nexus-Ticket-Mutated"] = "false"
    return headers


async def verify_admin_access(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Security(security_bearer),
) -> bool:
    """
    Verifies that incoming administrative request has valid secret credentials.
    Production and staging authentication logic remains strict and fail-closed.
    No automatic bypasses based on test runner environment variables.
    """
    cfg = get_config()

    # Administrative authentication may only be disabled outside production/staging
    if not cfg.enforce_admin_auth and (cfg.env or "").strip().lower() not in {"production", "staging"}:
        return True

    if not credentials or not credentials.credentials:
        logger.warning("Administrative request rejected: Missing Bearer authorization token.")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Administrative endpoint requires authorization. Provide 'Authorization: Bearer <ADMIN_KEY>'.",
            headers=_shadow_error_headers(request, {"WWW-Authenticate": "Bearer"}),
        )

    token = credentials.credentials.strip()
    configured_key = (cfg.admin_api_key or "").strip()
    if not configured_key:
        logger.error("Administrative request rejected: Server admin API key is not configured.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Administrative credentials are not configured on the server.",
            headers=_shadow_error_headers(request),
        )

    # Constant-time comparison to prevent timing side-channel attacks
    is_valid = hmac.compare_digest(token, configured_key)
    if not is_valid:
        logger.warning("Administrative request rejected: Invalid admin key provided.")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Forbidden: Invalid administrative credentials.",
            headers=_shadow_error_headers(request),
        )

    return True
