# syntax=docker/dockerfile:1.7
#
# Multi-stage image for the GenAI platform.
#   docker build --target api    -t genai-platform:api .
#   docker build --target worker -t genai-platform:worker .
#   docker build --build-arg EXTRAS="redis,postgres,pdf,docling" ...   # docling adds ~2 GB (torch)
#
# One image, two entrypoints is also fine: the `worker` target only changes the default command.

ARG PYTHON_VERSION=3.12
ARG UV_VERSION=0.5.11

FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

# --------------------------------------------------------------------------- builder
FROM python:${PYTHON_VERSION}-slim-bookworm AS builder
ARG EXTRAS="redis,postgres,pdf,otel"
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    VIRTUAL_ENV=/opt/venv
COPY --from=uv /uv /usr/local/bin/uv
RUN uv venv /opt/venv

WORKDIR /src
# Dependencies first (cached unless pyproject changes), then the package itself.
COPY pyproject.toml README.md* ./
RUN --mount=type=cache,target=/root/.cache/uv \
    mkdir -p src/genai_platform && touch src/genai_platform/__init__.py && \
    uv pip install --python /opt/venv/bin/python ".[${EXTRAS}]" && \
    rm -rf src
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --python /opt/venv/bin/python --no-deps --reinstall ".[${EXTRAS}]"

# --------------------------------------------------------------------------- runtime base
FROM python:${PYTHON_VERSION}-slim-bookworm AS runtime
ARG GIT_SHA=unknown
LABEL org.opencontainers.image.title="genai-platform" \
      org.opencontainers.image.revision="${GIT_SHA}"
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    GENAI_CONFIG_DIR=/app/configs \
    GENAI_ENV=prod \
    GIT_SHA=${GIT_SHA}
RUN apt-get update && apt-get upgrade -y --no-install-recommends && \
    apt-get install -y --no-install-recommends tini && \
    rm -rf /var/lib/apt/lists/* && \
    groupadd --system --gid 10001 app && \
    useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
# Code outside the wheel: config (read-only), workers, eval runner (for in-cluster gates).
COPY --chown=root:root configs ./configs
COPY --chown=root:root workers ./workers
COPY --chown=root:root evals ./evals
# Only writable path: /tmp (mounted as emptyDir in k8s with a read-only root filesystem).
USER 10001:10001
ENTRYPOINT ["/usr/bin/tini", "--"]

# --------------------------------------------------------------------------- api
FROM runtime AS api
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/livez', timeout=2).status == 200 else 1)"]
CMD ["uvicorn", "genai_platform.adapters.inbound.http.fastapi.app:create_default_app", "--factory", \
     "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*", \
     "--no-server-header", "--timeout-graceful-shutdown", "50", "--timeout-keep-alive", "75"]

# --------------------------------------------------------------------------- worker
FROM runtime AS worker
# Override with the worker module: workers.agent_worker | ingest_worker | retention_worker | reaper_worker | reconciliation_worker
CMD ["python", "-m", "workers.agent_worker"]
