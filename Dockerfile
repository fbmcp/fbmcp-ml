FROM ghcr.io/astral-sh/uv:0.9@sha256:538e0b39736e7feae937a65983e49d2ab75e1559d35041f9878b7b7e51de91e4 AS uv

FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FBMCP_ML_HOST=127.0.0.1 \
    FBMCP_ML_PORT=5250 \
    FBMCP_ML_MODELS_DIR=/app/data/models

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

# Exactly the packages of uv.lock, which are the ones the package scan checks. uv itself is not left in the image.
ENV PATH=/app/.venv/bin:$PATH
RUN --mount=from=uv,source=/uv,target=/usr/local/bin/uv \
    uv sync --frozen --no-dev --no-editable --no-cache --python /usr/local/bin/python && \
    mkdir -p /app/data/models && \
    groupadd --system fbmcp && \
    useradd --system --gid fbmcp --no-create-home fbmcp && \
    chown -R fbmcp:fbmcp /app

USER fbmcp

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$FBMCP_ML_PORT/healthz')" || exit 1

# It answers inside its own container network only, because it does not ask who calls.
CMD ["sh", "-c", "exec uvicorn fbmcp_ml.main:app --host \"$FBMCP_ML_HOST\" --port \"$FBMCP_ML_PORT\""]
