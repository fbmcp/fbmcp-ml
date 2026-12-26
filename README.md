# fbmcp-ml

The core, domain-agnostic classical ML engine of the `fbmcp` suite.

`fbmcp-ml` runs CPU-only, 100% locally/on-prem, and exposes mathematical primitives over an OpenAPI HTTP API.
It contains **no vertical-specific logic**—`fbmcp-c` maps workflows from any vertical (monitoring, hotels, real-estate,
schools, financial) onto generic inputs and caches the returned scores, bounds, and explanations for `daph`.

## Endpoints

| Method | Path | Purpose |
| ------ | ---- | ------- |
| `GET` | `/healthz` | Liveness probe |
| `GET` | `/readyz` | Readiness probe |
| `POST` | `/v1/anomaly/detect` | Seasonality-aware univariate (STL+MAD, EWMA) and multivariate (Isolation Forest) anomaly detection |
| `POST` | `/v1/attribution/explain` | Baseline vs. target dimension lift, delta share, and multi-dimension driver ranking |
| `GET` | `/v1/models` | List latest version of every trained model |
| `POST` | `/v1/models` | Chronologically train, validate, quality-gate, and version a supervised entity risk/propensity model |
| `GET` | `/v1/models/{model_id}` | Inspect model metadata, metrics, schema hash, and feature stats |
| `POST` | `/v1/models/{model_id}/score` | Score entities (`score`, `risk_band`) with per-entity feature impact explanations |
| `POST` | `/v1/models/{model_id}/drift` | Detect numeric and categorical feature drift against the training baseline |
| `DELETE` | `/v1/models/{model_id}` | Delete a model and all its versions |
| `POST` | `/v1/forecast/predict` | Time-series forecasting (auto-selected ETS / Theta / Linear) with `[p10, p50, p90]` intervals & backtest metrics |
| `POST` | `/v1/forecast/pace` | Generic `asof` pickup/pace projection from historical completion curves |
| `POST` | `/v1/precursors/mine` | Sequence & precursor early-warning mining (`A` and `A -> B` lift) + live entity warnings |
| `POST` | `/v1/matching/link` | Find the records of several sources that are the same real-world thing, with a self-learning score and a reason per field |

OpenAPI schema is served at `/openapi.json` and interactive docs at `/docs`.

## Record matching

`/v1/matching/link` needs no checked examples. It is a Fellegi-Sunter score whose weights are learned with EM.

```mermaid
flowchart LR
  R[Records] --> B[Block: only pairs that are close enough]
  B --> L[Agreement level per field]
  L --> M{Model sent?}
  M -- no --> E[Learn m and the match share]
  M -- yes --> S[Score]
  E --> S
  S --> C[Cautions: tie, same source, conflict, twins, differs]
  C --> G[same / possible, and groups]
```

- **Fields.** `number` compares with allowed differences, `category` with equality, `text` with Jaccard over letter triples, where common triples count less. The caller sends the levels and the other spellings (`aliases`). A missing value counts as zero.
- **Learning.** `u`, how often a level occurs by chance, is counted. `m`, how often it occurs in matches, is learned. The candidates of a record at one source share a single match; without that, the score learns "alike" instead of "the same".
- **Cautions.** A high score stays `possible` when another candidate is about as good (`tie`), when one source has both records at the same time (`same_source`), when a record does not fit all of a group (`conflict`), when it is one of many near copies and lacks proof (`twins`), or when a field that must agree does not (`differs`).
- **Near copies.** Flats of one new building have the same size, price, floor and year. `twins` names the number that tells such things (`year` from 2015 on) and the `proof` fields that must be equal. Without proof they stay `possible`.
- **Fields that must agree.** `must_agree` names the fields that must reach their best level for `same`, whatever the score. A missing value does not count as agreement.
- **Homes.** The standard for adverts of homes at several agencies, chosen from checked pairs. It prefers a missed match to a wrong one, and is not yet confirmed on new pairs:

  ```json
  {
    "same_probability": 0.98,
    "must_agree": ["size", "price", "floor", "year", "bathrooms", "energy"],
    "twins": {"field": "year", "at_least": 2015}
  }
  ```

  The first level of these number fields must be 0. The region and sale or rent belong in `block.equal`.
- **Repeatable.** The answer holds the learned `model`. Send it back to get the same weights again.

## Run locally

```sh
uv sync
uv run uvicorn fbmcp_ml.main:app --reload --port 5250
```

## Test

```sh
uv run pytest
```

## Configuration

| Environment variable | Default | Description |
| -------------------- | ------- | ----------- |
| `FBMCP_ML_HOST` | `0.0.0.0` | Bind host |
| `FBMCP_ML_PORT` | `5250` | Bind port |
| `FBMCP_ML_API_TOKEN` | _(empty)_ | Optional shared Bearer token required on `/v1/*` endpoints |
| `FBMCP_ML_MAX_POINTS` | `50000` | Maximum points per anomaly request |
| `FBMCP_ML_MAX_SLICES` | `50000` | Maximum aggregated rows per attribution request |
| `FBMCP_ML_MAX_MATCHING_RECORDS` | `50000` | Maximum records per matching request |
| `FBMCP_ML_MAX_MATCHING_PAIRS` | `5000000` | Maximum pairs that a matching request may compare |
