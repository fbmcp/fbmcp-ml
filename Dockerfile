FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FBMCP_ML_HOST=0.0.0.0 \
    FBMCP_ML_PORT=5250 \
    FBMCP_ML_MODELS_DIR=/app/data/models

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml README.md ./
COPY src ./src

RUN uv pip install --system --no-cache . && \
    mkdir -p /app/data/models && \
    groupadd --system fbmcp && \
    useradd --system --gid fbmcp --no-create-home fbmcp && \
    chown -R fbmcp:fbmcp /app

USER fbmcp

EXPOSE 5250

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5250/healthz')" || exit 1

CMD ["uvicorn", "fbmcp_ml.main:app", "--host", "0.0.0.0", "--port", "5250"]
