"""End-to-end verification of compiled Next.js 16 production dashboard + live FastAPI backend."""

from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_DIR = ROOT / "dashboard"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_get(url: str, timeout: float = 5.0) -> tuple[int, str, dict[str, str]]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace"), dict(resp.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace"), dict(e.headers)


def _http_post_json(url: str, payload: dict, headers: dict[str, str] | None = None, timeout: float = 5.0) -> tuple[int, dict]:
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def _wait_ready(url: str, proc: subprocess.Popen, name: str, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=2)
            raise RuntimeError(f"{name} exited prematurely ({proc.returncode}):\n{out}\n{err}")
        try:
            status, _, _ = _http_get(url, timeout=2.0)
            if 200 <= status < 400:
                return
            last_err = RuntimeError(f"HTTP {status}")
        except Exception as exc:
            last_err = exc
        time.sleep(0.3)
    raise TimeoutError(f"{name} did not become ready at {url} within {timeout_s}s (last error: {last_err!r})")


def main() -> int:
    if not (DASHBOARD_DIR / ".next").exists():
        raise RuntimeError("dashboard/.next is missing; run `npm run build` in dashboard/ first.")

    api_port = _free_port()
    dash_port = _free_port()
    admin_key = secrets.token_urlsafe(32)

    api_env = os.environ.copy()
    api_env.update({
        "NEXUS_ENV": "test",
        "NEXUS_ADMIN_KEY": admin_key,
        "NEXUS_RATE_LIMITING_BACKEND": "memory",
        "NEXUS_FALLBACK_ONLY": "true",
        "PYTHONUNBUFFERED": "1",
    })
    dash_env = os.environ.copy()
    dash_env.update({
        "NODE_ENV": "production",
        "PORT": str(dash_port),
        "HOSTNAME": "127.0.0.1",
        "API_BACKEND_URL": f"http://127.0.0.1:{api_port}",
        "NEXT_TELEMETRY_DISABLED": "1",
    })

    api_log = tempfile.NamedTemporaryFile(mode="w+", suffix="_api.log", delete=False, encoding="utf-8")
    dash_log = tempfile.NamedTemporaryFile(mode="w+", suffix="_dash.log", delete=False, encoding="utf-8")
    api_log_path = Path(api_log.name)
    dash_log_path = Path(dash_log.name)

    api_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", str(api_port)],
        cwd=ROOT,
        env=api_env,
        stdout=api_log,
        stderr=subprocess.STDOUT,
        text=True,
    )
    dash_proc = None
    try:
        try:
            _wait_ready(f"http://127.0.0.1:{api_port}/ready", api_proc, "FastAPI backend", timeout_s=60.0)
        except Exception:
            api_log.flush()
            print("=== API LOG ===\n" + api_log_path.read_text(encoding="utf-8", errors="replace"))
            raise

        next_bin = DASHBOARD_DIR / "node_modules" / "next" / "dist" / "bin" / "next"
        dash_proc = subprocess.Popen(
            ["node", str(next_bin), "start"],
            cwd=DASHBOARD_DIR,
            env=dash_env,
            stdout=dash_log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            _wait_ready(f"http://127.0.0.1:{dash_port}/", dash_proc, "Next.js 16 production server", timeout_s=45.0)
        except Exception:
            dash_log.flush()
            print("=== DASHBOARD LOG ===\n" + dash_log_path.read_text(encoding="utf-8", errors="replace"))
            raise

        base = f"http://127.0.0.1:{dash_port}"

        # 1. Verify SSR home page & favicon & 404 route
        code, html, _ = _http_get(f"{base}/")
        assert code == 200, f"GET / returned {code}"
        assert "NEXUS-SLM" in html and "Overview" in html and "Model Registry" in html
        assert "Application error" not in html

        fav_code, _, _ = _http_get(f"{base}/favicon.ico")
        assert fav_code == 200, f"GET /favicon.ico returned {fav_code}"

        not_found_code, _, _ = _http_get(f"{base}/nonexistent-page-check")
        assert not_found_code == 404, f"Expected 404 for unknown route, got {not_found_code}"

        # 2. Verify backend /health directly and proxied GET endpoints through Next.js rewrites
        api_st, api_body, _ = _http_get(f"http://127.0.0.1:{api_port}/health")
        assert api_st == 200, f"Direct API GET /health returned {api_st}: {api_body[:200]}"

        for ep in [
            "/api/backend/health",
            "/api/backend/model",
            "/api/backend/evaluation/summary",
            "/api/backend/registry",
            "/api/backend/metrics",
            "/api/backend/experiments",
            "/api/backend/benchmark",
            "/api/backend/error-analysis",
            "/api/backend/scorecard",
        ]:
            st, body, _ = _http_get(f"{base}{ep}")
            assert st == 200, f"GET {ep} returned {st}: {body[:200]}"
            json.loads(body)

        _, health_raw, _ = _http_get(f"{base}/api/backend/health")
        health = json.loads(health_raw)
        assert health["status"] == "healthy"
        assert health["model_version"]

        _, eval_raw, _ = _http_get(f"{base}/api/backend/evaluation/summary")
        eval_data = json.loads(eval_raw)
        assert eval_data.get("canonical_v4_heuristic") is not None

        with urllib.request.urlopen(f"{base}/api/backend/artifacts/cost_comparison.png", timeout=5.0) as art_resp:
            art_bytes = art_resp.read()
            assert art_resp.status == 200
            assert "image/png" in art_resp.headers.get("Content-Type", "")
            assert art_bytes.startswith(b"\x89PNG"), "Artifact proxy did not return valid PNG bytes"

        # 3. Verify proxied POST /predict (valid + 422 validation error)
        pred_code, pred_json = _http_post_json(
            f"{base}/api/backend/predict",
            {"ticket": "Mera payment kat gaya but order confirm nahi hua."},
        )
        assert pred_code == 200, f"POST /predict returned {pred_code}: {pred_json}"
        assert pred_json["category"] == "payment_failure"
        assert pred_json["language"] == "hinglish"
        assert pred_json["requires_human"] is True

        err_code, err_json = _http_post_json(f"{base}/api/backend/predict", {"ticket": ""})
        assert err_code == 422, f"Expected 422 on empty ticket, got {err_code}"
        assert err_json["error_code"] == "INVALID_INPUT_SCHEMA"

        # 4. Verify protected rollback route through proxy (401 unauth, 200 auth)
        unauth_code, _ = _http_post_json(
            f"{base}/api/backend/model/rollback?target_version=baseline-smollm-135m",
            {},
        )
        assert unauth_code == 401, f"Expected 401 unauthorized rollback, got {unauth_code}"

        rb_code, rb_json = _http_post_json(
            f"{base}/api/backend/model/rollback?target_version=nexus-qlora-v1",
            {},
            headers={"Authorization": f"Bearer {admin_key}"},
        )
        assert rb_code == 200, f"Authorized rollback failed: {rb_code} {rb_json}"

        print(f"PASS: Next.js 16 production server (PORT={dash_port}) + FastAPI ({api_port}) E2E verification succeeded.")
        return 0
    except Exception:
        for label, log_file, log_path in (
            ("API LOG", api_log, api_log_path),
            ("DASHBOARD LOG", dash_log, dash_log_path),
        ):
            try:
                log_file.flush()
                print(f"=== {label} ===\n" + log_path.read_text(encoding="utf-8", errors="replace"))
            except Exception:
                pass
        raise
    finally:
        for p in (dash_proc, api_proc):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
        for f in (api_log, dash_log):
            try:
                f.close()
            except Exception:
                pass
        for lp in (api_log_path, dash_log_path):
            try:
                lp.unlink(missing_ok=True)
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
