# fbmcp-ml

`fbmcp-ml` is the domain-agnostic classical machine learning HTTP service for the `fbmcp` suite. It exposes seven stateless and stateful ML capabilities over FastAPI (anomaly detection, dimension attribution, supervised binary risk scoring with drift checks, precursor sequence mining, time-series and pace forecasting, probabilistic record matching, and Drain-style log template clustering) using NumPy, SciPy, statsmodels, and scikit-learn.

In a `fbmcp-suite` deployment, `fbmcp-ml` runs only on the internal `app` network on port `5250` and is called exclusively by `fbmcp-c`.

## Prerequisites

- Python `>= 3.11` (Docker image uses `python:3.12-slim`)
- [`uv`](https://docs.astral.sh/uv/) for dependency management

## Install

```bash
uv sync
```

## Run Locally

```bash
uv run uvicorn fbmcp_ml.main:app --host 127.0.0.1 --port 5250
```

Configuration is loaded from environment variables prefixed with `FBMCP_ML_` (for example `FBMCP_ML_MODELS_DIR`). The service does not ask who calls, so it listens on `127.0.0.1` only.

Verify the service is running:

```bash
curl http://127.0.0.1:5250/healthz
curl http://127.0.0.1:5250/readyz
```

## Test and Lint

```bash
uv run pytest
scripts/lint.sh
```

## Docker

```bash
docker build -t fbmcp-ml .
docker run --rm --name fbmcp-ml \
  -v ml_data:/app/data \
  fbmcp-ml
```

It answers inside the container only. Another container reaches it with `--network container:fbmcp-ml`.

## Format and Lint

```bash
scripts/lint.sh                        # check every source file (needs uv)
scripts/lint.sh --fix                  # fix what the tools can fix
git config core.hooksPath .githooks    # once per clone: run the check before every commit
```

## Documentation

See [index.md](./index.md) for the complete documentation map, including internal architecture, suite integration, and detailed references for every ML capability.
