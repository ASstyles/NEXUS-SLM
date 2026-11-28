"""Production acceptance tests for Redis distributed rate limiting, failover, recovery, and config aliasing."""

import asyncio
import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.middleware import (
    RateLimiterUnavailableError,
    RedisSlidingWindowRateLimiter,
)
from src.utils.config import AppConfig


class _InMemorySharedRedisMock:
    """Thread/async-safe atomic ZSET Redis simulator supporting failure injection and latency simulation."""

    def __init__(self, fail_with: Exception | None = None):
        self.zsets: dict[str, dict[str, float]] = {}
        self.fail_with = fail_with
        self.lock = asyncio.Lock()

    async def ping(self):
        if self.fail_with is not None:
            raise self.fail_with
        return True

    async def eval(self, script, numkeys, key, now_s, window_s, limit_s, member_id):
        async with self.lock:
            if self.fail_with is not None:
                raise self.fail_with
            now = float(now_s)
            win = float(window_s)
            lim = int(limit_s)
            z = self.zsets.setdefault(key, {})
            clear_before = now - win
            expired = [m for m, sc in z.items() if sc <= clear_before]
            for m in expired:
                del z[m]
            cur = len(z)
            if cur < lim:
                z[member_id] = now
                oldest = min(z.values()) if z else now
                return [1, lim - (cur + 1), max(0.1, oldest + win - now)]
            oldest = min(z.values()) if z else now
            return [0, 0, max(0.1, oldest + win - now)]


def test_app_config_compose_env_aliases_and_auto_redis(monkeypatch):
    """Verify Compose/CI env aliases map cleanly and REDIS_URL auto-selects distributed redis backend."""
    for var in (
        "NEXUS_ENV",
        "NEXUS_ADMIN_KEY",
        "NEXUS_TRUSTED_PROXIES",
        "NEXUS_RATE_LIMITING_BACKEND",
        "NEXUS_RATE_LIMIT_FAILURE_MODE",
        "NEXUS_RATE_LIMIT_PER_MINUTE",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setenv("ADMIN_API_KEY", "x" * 40)
    monkeypatch.setenv("REDIS_URL", "redis://redis:6379/0")
    monkeypatch.setenv("RATE_LIMIT_FAIL_CLOSED", "true")
    monkeypatch.setenv("RATE_LIMIT_MAX_REQUESTS", "45")
    monkeypatch.setenv("TRUSTED_PROXIES", "10.0.0.1,10.0.0.2")

    cfg = AppConfig()
    assert cfg.env == "production"
    assert cfg.rate_limiting_backend == "redis"
    assert cfg.rate_limit_failure_mode == "strict_reject"
    assert cfg.rate_limit_per_minute == 45
    assert cfg.trusted_proxies == ["10.0.0.1", "10.0.0.2"]


@pytest.mark.asyncio
async def test_redis_multi_worker_shared_global_quota_and_burst_atomicity():
    """Verify two independent API workers sharing Redis enforce the exact global limit without race overshoot."""
    store = _InMemorySharedRedisMock()
    w1 = RedisSlidingWindowRateLimiter("redis://localhost:6379/0", limit_per_minute=15, failure_mode="strict_reject")
    w2 = RedisSlidingWindowRateLimiter("redis://localhost:6379/0", limit_per_minute=15, failure_mode="strict_reject")
    w1.redis = store
    w2.redis = store

    outcomes = await asyncio.gather(
        *[(w1 if i % 2 == 0 else w2).check_rate_limit("203.0.113.5") for i in range(40)]
    )
    allowed = sum(1 for ok, _, _ in outcomes if ok)
    rejected = sum(1 for ok, _, _ in outcomes if not ok)
    assert allowed == 15
    assert rejected == 25
    assert w1.get_status()["mode"] == "redis_distributed"
    assert w1.get_status()["healthy"] is True


@pytest.mark.asyncio
async def test_redis_network_drop_restart_and_automatic_recovery():
    """Verify mid-traffic network drop, degraded/strict enforcement, restart, and automatic recovery probe."""
    store = _InMemorySharedRedisMock()
    lim_deg = RedisSlidingWindowRateLimiter(
        "redis://localhost:6379/0",
        limit_per_minute=10,
        failure_mode="degraded_local",
        recovery_cooldown_seconds=0.05,
    )
    lim_deg.redis = store
    ok0, _, _ = await lim_deg.check_rate_limit("ip-1")
    assert ok0 is True
    assert lim_deg.get_status()["mode"] == "redis_distributed"

    # Simulate network drop / Redis restart outage
    store.fail_with = TimeoutError("Simulated Redis TCP socket drop")
    ok1, _, _ = await lim_deg.check_rate_limit("ip-1")
    assert ok1 is True
    st_down = lim_deg.get_status()
    assert st_down["degraded"] is True
    assert st_down["healthy"] is False
    assert "Simulated Redis TCP socket drop" in str(st_down["last_error"])

    # Simulate Redis coming back online + cooldown elapsed
    store.fail_with = None
    await asyncio.sleep(0.07)
    ok2, _, _ = await lim_deg.check_rate_limit("ip-1")
    assert ok2 is True
    st_up = lim_deg.get_status()
    assert st_up["degraded"] is False
    assert st_up["mode"] == "redis_distributed"


@pytest.mark.asyncio
async def test_redis_strict_reject_never_silently_downgrades():
    """Verify strict_reject raises RateLimiterUnavailableError instead of downgrading to local memory."""
    store = _InMemorySharedRedisMock(fail_with=ConnectionError("Redis offline"))
    lim_strict = RedisSlidingWindowRateLimiter(
        "redis://localhost:6379/0",
        limit_per_minute=10,
        failure_mode="strict_reject",
        recovery_cooldown_seconds=0.05,
    )
    lim_strict.redis = store
    with pytest.raises(RateLimiterUnavailableError):
        await lim_strict.check_rate_limit("ip-strict")
    assert lim_strict.get_status()["degraded"] is True


def test_api_rejects_oversized_payload_with_413_and_sanitizes_response():
    """Verify MaxRequestBodySizeMiddleware rejects >64 KB request payloads cleanly with HTTP 413."""
    client = TestClient(app)
    huge_payload = {"ticket": "A" * 70000}
    resp = client.post("/predict", json=huge_payload)
    assert resp.status_code == 413
    assert resp.json()["error_code"] == "PAYLOAD_TOO_LARGE"
