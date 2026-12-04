# Production Multi-Stage Image for NEXUS-SLM FastAPI Service
# Note: Python 3.11-slim / 3.12-slim / 3.10 are all supported; 3.11.11-slim-bookworm
# gives broad prebuilt wheel support (torch, transformers, onnxruntime, llama-cpp-python)
# without compiler toolchains in the final runtime layer.

FROM python:3.11.11-slim-bookworm AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

ARG INSTALL_NEURAL=false
ARG INSTALL_ONNX=false
ARG INSTALL_GGUF=false
COPY requirements-runtime.txt pyproject.toml ./
RUN pip install --upgrade pip setuptools wheel \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.5.0,<2.16.0" \
    && pip install --no-cache-dir -r requirements-runtime.txt \
    && if [ "$INSTALL_NEURAL" = "true" ]; then pip install --no-cache-dir ".[neural]"; fi \
    && if [ "$INSTALL_ONNX" = "true" ]; then pip install --no-cache-dir ".[onnx]"; fi \
    && if [ "$INSTALL_GGUF" = "true" ]; then pip install --no-cache-dir --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu --prefer-binary ".[llamacpp]"; fi \
    && pip check


FROM python:3.11.11-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PATH="/opt/venv/bin:$PATH" \
    HOST=0.0.0.0 \
    PORT=8000 \
    NEXUS_LOG_FORMAT=json \
    NEXUS_FALLBACK_ONLY=true

WORKDIR /app

# Create non-root runtime user
RUN groupadd --gid 10001 nexusgroup \
    && useradd --uid 10001 --gid 10001 --shell /usr/sbin/nologin --create-home nexususer

COPY --from=builder /opt/venv /opt/venv

# Copy runtime application code & lightweight manifests/results (exclude datasets, tests, raw weights)
COPY src/ ./src/
COPY api/ ./api/
COPY nexus/ ./nexus/
COPY monitoring/__init__.py monitoring/telemetry.py ./monitoring/
COPY configs/ ./configs/
COPY requirements-runtime.txt requirements.txt pyproject.toml ./
COPY models/registry.json models/artifact_manifest.json ./models/
COPY experiments/results/ ./experiments/results/

RUN mkdir -p /app/logs /app/experiments/artifacts \
    && chown -R nexususer:nexusgroup /app

USER nexususer

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/health', timeout=4).read()" || exit 1

CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
