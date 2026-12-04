# Production Multi-Stage Image for NEXUS-SLM FastAPI Service
# Base image pinned to maintained python:3.11-slim-bookworm digest (refresh via
# `docker buildx imagetools inspect python:3.11-slim-bookworm` / Dependabot).

FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1 AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && apt-get install -y --no-install-recommends build-essential git \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

RUN python -m pip install --no-cache-dir --upgrade "pip>=25.3" "setuptools>=78.1.1" "wheel>=0.46.2" \
    && python -m venv --upgrade-deps /opt/venv \
    && /opt/venv/bin/python -m pip install --no-cache-dir --upgrade "pip>=25.3" "setuptools>=78.1.1" "wheel>=0.46.2"
ENV PATH="/opt/venv/bin:$PATH"

ARG INSTALL_NEURAL=false
ARG INSTALL_ONNX=false
ARG INSTALL_GGUF=false
COPY requirements-runtime.txt pyproject.toml ./
RUN /opt/venv/bin/python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.5.0,<2.16.0" \
    && /opt/venv/bin/python -m pip install --no-cache-dir -r requirements-runtime.txt \
    && if [ "$INSTALL_NEURAL" = "true" ]; then /opt/venv/bin/python -m pip install --no-cache-dir ".[neural]"; fi \
    && if [ "$INSTALL_ONNX" = "true" ]; then /opt/venv/bin/python -m pip install --no-cache-dir ".[onnx]"; fi \
    && if [ "$INSTALL_GGUF" = "true" ]; then /opt/venv/bin/python -m pip install --no-cache-dir --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu --prefer-binary ".[llamacpp]"; fi \
    && /opt/venv/bin/python -m pip uninstall -y wheel \
    && /opt/venv/bin/python -m pip check


FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1 AS runtime

LABEL org.opencontainers.image.title="NEXUS-SLM API" \
      org.opencontainers.image.description="Multilingual Support Ticket Triage SLM Production Inference API" \
      org.opencontainers.image.source="https://github.com/ASstyles/NEXUS-SLM" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.base.name="python:3.11-slim-bookworm" \
      org.opencontainers.image.base.digest="sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1"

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

RUN mkdir -p /app/logs /app/experiments/artifacts \
    && chown -R nexususer:nexusgroup /app

USER nexususer

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/health', timeout=4).read()" || exit 1

CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
