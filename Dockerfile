# Production Multi-Stage Image for NEXUS-SLM FastAPI Service
# Base image pinned to maintained python:3.15-slim-trixie (Debian 13) digest
# containing patched sqlite3 (CVE-2025-7458) and zlib (CVE-2023-45853).
# Refresh digest via `docker buildx imagetools inspect python:3.15-slim-trixie` / Dependabot.

FROM python:3.15-slim-trixie@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && apt-get install -y --no-install-recommends build-essential git \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

RUN python -c "import pathlib, ensurepip; bd = pathlib.Path(ensurepip.__file__).resolve().parent / '_bundled'; print('ensurepip_bundled:', sorted(p.name for p in bd.glob('*')) if bd.exists() else 'missing')" \
    && python -m pip install --no-cache-dir --upgrade "pip>=25.3" "setuptools>=78.1.1" "wheel>=0.46.2" \
    && rm -rf /opt/venv \
    && python -m venv --without-pip /opt/venv \
    && /usr/local/bin/python -m pip --version \
    && /usr/local/bin/python -m pip --python /opt/venv install --no-cache-dir --upgrade "setuptools>=78.1.1"
ENV PATH="/opt/venv/bin:$PATH"

ARG INSTALL_NEURAL=false
ARG INSTALL_ONNX=false
ARG INSTALL_GGUF=false
COPY requirements-runtime.txt pyproject.toml ./
RUN /usr/local/bin/python -m pip --python /opt/venv install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.5.0,<2.16.0" \
    && /usr/local/bin/python -m pip --python /opt/venv install --no-cache-dir -r requirements-runtime.txt \
    && if [ "$INSTALL_NEURAL" = "true" ]; then /usr/local/bin/python -m pip --python /opt/venv install --no-cache-dir ".[neural]"; fi \
    && if [ "$INSTALL_ONNX" = "true" ]; then /usr/local/bin/python -m pip --python /opt/venv install --no-cache-dir ".[onnx]"; fi \
    && if [ "$INSTALL_GGUF" = "true" ]; then /usr/local/bin/python -m pip --python /opt/venv install --no-cache-dir --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu --prefer-binary ".[llamacpp]"; fi \
    && /usr/local/bin/python -m pip --python /opt/venv install --no-cache-dir --upgrade "setuptools>=78.1.1" \
    && /usr/local/bin/python -m pip --python /opt/venv check

COPY scripts/ci/verify_docker_image.py /tmp/verify_docker_image.py
RUN /opt/venv/bin/python /tmp/verify_docker_image.py --builder-venv /opt/venv \
    && rm -f /tmp/verify_docker_image.py


FROM python:3.15-slim-trixie@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e AS runtime

LABEL org.opencontainers.image.title="NEXUS-SLM API" \
      org.opencontainers.image.description="Multilingual Support Ticket Triage SLM Production Inference API" \
      org.opencontainers.image.source="https://github.com/ASstyles/NEXUS-SLM" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.base.name="python:3.15-slim-trixie" \
      org.opencontainers.image.base.digest="sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PATH="/opt/venv/bin:$PATH" \
    HOST=0.0.0.0 \
    PORT=8000 \
    NEXUS_LOG_FORMAT=json \
    NEXUS_FALLBACK_ONLY=true

WORKDIR /app

# Apply Debian security patches (perl-base, openssl/libssl3, zlib1g, etc.) in runtime stage,
# strip base-image bundled packaging wheels/duplicates, and create unprivileged runtime user.
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/* \
    && rm -rf \
        /usr/local/lib/python*/ensurepip \
        /usr/local/lib/python*/site-packages/pip* \
        /usr/local/lib/python*/site-packages/setuptools* \
        /usr/local/lib/python*/site-packages/pkg_resources* \
        /usr/local/lib/python*/site-packages/wheel* \
        /usr/local/lib/python*/site-packages/_distutils_hack* \
        /usr/local/lib/python*/site-packages/distutils-precedence.pth \
        /usr/local/bin/pip* \
    && groupadd --gid 10001 nexusgroup \
    && useradd --uid 10001 --gid 10001 --shell /usr/sbin/nologin --create-home nexususer

COPY --from=builder /opt/venv /opt/venv

# Copy runtime application code & lightweight manifests/results (exclude datasets, tests, raw weights)
COPY src/ ./src/
COPY api/ ./api/
COPY nexus/ ./nexus/
COPY monitoring/__init__.py monitoring/telemetry.py ./monitoring/
COPY configs/ ./configs/
COPY requirements-runtime.txt pyproject.toml ./
COPY models/registry.json models/artifact_manifest.json ./models/
COPY experiments/results/ ./experiments/results/
COPY data/demo_fixtures.json ./data/demo_fixtures.json

RUN mkdir -p /app/logs /app/experiments/artifacts \
    && chown -R nexususer:nexusgroup /app

USER nexususer

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/health', timeout=4).read()" || exit 1

CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
