# Internal Architecture

`fbmcp-ml` is a Python FastAPI service (`pyproject.toml`, Python `>= 3.11`, package version `4.1.0`) organized into four layers: application bootstrap and cross-cutting concerns (`main.py`, `config.py`, `auth.py`), HTTP routers (`routers/`), Pydantic v2 schemas (`schemas/`), classical ML engines (`engines/`), and a filesystem-backed model registry (`registry/`).

## Application Entrypoint

`src/fbmcp_ml/main.py` defines `create_app() -> FastAPI` and exposes the module-level ASGI instance `app = create_app()`.

The app registers:

- Two unauthenticated operational endpoints under the `ops` OpenAPI tag:
  - `GET /healthz` returning `{"status": "ok", "version": __version__}`
  - `GET /readyz` returning `{"status": "ready", "version": __version__}`
- Seven versioned API routers, all under `/v1/`:
  - `/v1/anomaly` (`routers/anomaly.py`)
  - `/v1/attribution` (`routers/attribution.py`)
  - `/v1/forecast` (`routers/forecast.py`)
  - `/v1/matching` (`routers/matching.py`)
  - `/v1/models` (`routers/models.py`)
  - `/v1/patterns` (`routers/patterns.py`)
  - `/v1/precursors` (`routers/precursors.py`)

In the container (`Dockerfile`), `uvicorn` runs `fbmcp_ml.main:app` bound to `0.0.0.0:5250` as the non-root system user `fbmcp`. The image defines a Docker `HEALTHCHECK` that polls `http://127.0.0.1:5250/healthz` every 30 seconds (5s timeout, 10s start period, 3 retries).

## Configuration

`src/fbmcp_ml/config.py` defines `Settings(BaseSettings)` with `env_prefix="FBMCP_ML_"` and `extra="ignore"`. Settings are cached via `@lru_cache` on `get_settings()`.

| Environment Variable | Field | Default | Used For |
| --- | --- | --- | --- |
| `FBMCP_ML_HOST` | `host` | `"0.0.0.0"` | Bind host (also set in `Dockerfile`) |
| `FBMCP_ML_PORT` | `port` | `5250` | Bind port (also set in `Dockerfile`) |
| `FBMCP_ML_API_TOKEN` | `api_token` | `None` | Shared Bearer token required on `/v1/*` when set |
| `FBMCP_ML_MODELS_DIR` | `models_dir` | `"./data/models"` (`/app/data/models` in `Dockerfile`) | Root directory for persisted risk models |
| `FBMCP_ML_MAX_POINTS` | `max_points` | `50_000` | Row cap for `/v1/anomaly/detect`, `/v1/forecast/predict`, `/v1/forecast/pace`, `/v1/patterns/cluster`, `/v1/precursors/mine` |
| `FBMCP_ML_MAX_SLICES` | `max_slices` | `50_000` | Combined `len(baseline) + len(current)` cap for `/v1/attribution/explain` |
| `FBMCP_ML_MAX_TRAINING_ROWS` | `max_training_rows` | `100_000` | Row cap for `POST /v1/models` |
| `FBMCP_ML_MAX_SCORING_ROWS` | `max_scoring_rows` | `25_000` | Row cap for `POST /v1/models/{model_id}/score` |
| `FBMCP_ML_MAX_MATCHING_RECORDS` | `max_matching_records` | `50_000` | Record cap for `POST /v1/matching/link` |
| `FBMCP_ML_MAX_MATCHING_PAIRS` | `max_matching_pairs` | `5_000_000` | Candidate pair cap inside the blocking step of `POST /v1/matching/link` |

Note: `POST /v1/models/{model_id}/drift` does not check `max_scoring_rows` in `routers/models.py`; it loads the model and passes the request directly to `check_model_drift`.

## Authentication

`src/fbmcp_ml/auth.py` implements `require_service_token` as a FastAPI dependency attached to every `/v1/*` router (`dependencies=[Depends(require_service_token)]`).

- Uses `HTTPBearer(auto_error=False)`.
- If `settings.api_token` is `None` or empty, the dependency returns immediately without requiring an `Authorization` header.
- If `settings.api_token` is set, the dependency compares `credentials.credentials` against `settings.api_token` using `hmac.compare_digest`.
- Missing or non-matching tokens raise `HTTPException(status_code=401, detail="Invalid or missing service token", headers={"WWW-Authenticate": "Bearer"})`.
- `/healthz` and `/readyz` do not include this dependency so orchestrators and health checks can probe liveness without credentials.

## Layer Responsibilities

```text
HTTP Request
  -> FastAPI Router (auth check, payload size limit check)
  -> Pydantic Schema (type coercion, range/pattern/cross-field validation)
  -> Engine Function (NumPy / SciPy / statsmodels / scikit-learn computation)
  -> Optional ModelRegistry (for /v1/models* only)
  -> Pydantic Response Serialization
```

- **Routers (`src/fbmcp_ml/routers/`)**: Declare prefixes, OpenAPI tags, auth dependency, payload size checks (`HTTP 413`), and registry lookup/404 handling for `/v1/models*`. Routers contain no ML logic.
- **Schemas (`src/fbmcp_ml/schemas/`)**: Define request/response contracts with strict Pydantic v2 constraints (`min_length`, `ge`, `le`, `gt`, `lt`, regex `pattern`, and `@model_validator`). `schemas/common.py` defines `ResultStatus` (`"ok"` or `"insufficient_data"`).
- **Engines (`src/fbmcp_ml/engines/`)**: Stateless functions (except `engines/risk.py`, which reads/writes via `ModelRegistry`). All computations run on CPU using NumPy, SciPy, statsmodels, scikit-learn, and pandas (installed transitively via statsmodels and used in `engines/risk.py`).

## Model Persistence

Six of the seven primitives are fully stateless per HTTP request. Only supervised risk scoring (`/v1/models*`) persists state to disk via `ModelRegistry` (`src/fbmcp_ml/registry/store.py`).

### Directory Layout

`ModelRegistry(Path(settings.models_dir))` creates the root directory on initialization (`mkdir(parents=True, exist_ok=True)`) and stores each model version under:

```text
<FBMCP_ML_MODELS_DIR>/
  <model_id>/
    v1/
      artifact.joblib
      metadata.json
    v2/
      artifact.joblib
      metadata.json
```

- `model_id` is validated at training time by Pydantic regex `^[a-zA-Z0-9][a-zA-Z0-9._-]*$` (1 to 128 characters), preventing path traversal segments on training requests.
- `artifact.joblib` is serialized with `joblib.dump(..., compress=3)` and contains a dictionary with keys `pipeline` (fitted scikit-learn `Pipeline`), `baseline_row` (median numeric / mode categorical values for imputation and marginal impact masking), `numeric_features`, and `categorical_features`.
- `metadata.json` stores the pretty-printed `ModelSummary` JSON (algorithm used, UTC `trained_at`, 16-char SHA-256 `schema_hash`, feature list, validation metrics, per-feature baseline statistics, and caller metadata).

### Versioning and Lookup

- `next_version(model_id)` scans existing `v<N>` directories and returns `max(N, default=0) + 1`.
- `load(model_id, version=None)` and `get_summary(model_id, version=None)` resolve the exact `v<version>` directory when `version` is provided, or the highest numeric version when `version` is `None`.
- `list_latest()` iterates subdirectories of `root` sorted by name and returns the latest `ModelSummary` for each model.
- `delete(model_id)` removes the entire `<root>/<model_id>` directory tree with `shutil.rmtree`, deleting all versions of that model.

## Concurrency and Execution Model

- All FastAPI route handlers are defined as synchronous `def` functions (not `async def`). FastAPI executes them in Starlette's thread pool so blocking CPU-bound work does not block the ASGI event loop for `/healthz` or `/readyz`.
- The `Dockerfile` starts a single `uvicorn` worker process (`CMD ["uvicorn", "fbmcp_ml.main:app", "--host", "0.0.0.0", "--port", "5250"]`).
- `get_registry` constructs a lightweight `ModelRegistry` per request pointing at `settings.models_dir`. `ModelRegistry` does not use file locks around `next_version` / `save` or `delete`, so concurrent training or deletion requests for the same `model_id` are not serialized internally.
- `engines/matching.py` processes sparse trigram similarity in chunks of `200_000` unique text pairs (`_CHUNK = 200_000`) to bound peak memory during pairwise Jaccard calculation.

## Validation and Error Handling

`fbmcp-ml` separates transport/contract errors (non-2xx HTTP status codes) from statistical data-sufficiency outcomes (HTTP 200 with `status: "insufficient_data"`):

| Condition | HTTP Status | Source |
| --- | --- | --- |
| Missing or invalid Bearer token when `FBMCP_ML_API_TOKEN` is set | `401 Unauthorized` | `auth.py` (`require_service_token`) |
| Model ID or requested version not found on disk | `404 Not Found` | `routers/models.py` |
| Payload exceeds `max_points`, `max_slices`, `max_training_rows`, `max_scoring_rows`, `max_matching_records`, or `max_matching_pairs` (`TooManyPairsError`) | `413 Request Entity Too Large` | `routers/*.py` |
| Invalid JSON types, missing required fields, out-of-range parameters, or failed `@model_validator` checks | `422 Unprocessable Entity` | FastAPI / Pydantic v2 |
| Too few rows/points, missing required classes, validation ROC-AUC below `min_auc`, zero baseline/current totals, or too few candidate pairs to run EM | `200 OK` with `status: "insufficient_data"` and explanatory `reason` | `engines/*.py` |

## Releases

Pushing a tag `vX.Y.Z` starts `.github/workflows/release.yml`; branch pushes and pull requests start nothing.

1. `version` fails unless the tag equals the version in `pyproject.toml`.
2. `ci` (`.github/workflows/ci.yml`) runs `scripts/lint.sh`, and `pytest` with the dependencies in `uv.lock` on Linux x64 and arm64. It then builds the wheel `fbmcp_ml-X.Y.Z-py3-none-any.whl`, installs it in an empty environment, and checks that it starts and reports the release version.
3. `publish` checks the package names, writes `fbmcp-ml-X.Y.Z-SHA256SUMS.txt`, and creates the GitHub release with every package.

`pyproject.toml`, `src/fbmcp_ml/__init__.py`, and `uv.lock` all hold the version and change together.
