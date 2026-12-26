# Anomaly Detection

Seasonality-aware univariate and multivariate anomaly detection over timestamped observations, grouped by `entity_id`.

- **Router**: `src/fbmcp_ml/routers/anomaly.py`
- **Schemas**: `src/fbmcp_ml/schemas/anomaly.py`
- **Engine**: `src/fbmcp_ml/engines/anomaly.py`
- **Endpoint**: `POST /v1/anomaly/detect` (Bearer auth when `FBMCP_ML_API_TOKEN` is set)
- **Payload limit**: `len(points) <= settings.max_points` (default `50_000`; HTTP `413` if exceeded)

## Request Schema (`AnomalyDetectRequest`)

| Field | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `points` | `list[TimeSeriesPoint]` | required | `min_length=1` | Observations to score |
| `method` | `"auto" \| "stl_mad" \| "ewma" \| "isolation_forest"` | `"auto"` | enum | Detection algorithm |
| `seasonal_period` | `int \| null` | `null` | `>= 2` | Seasonal cycle length in samples |
| `sensitivity` | `float` | `3.5` | `> 0.5, <= 20.0` | Robust z-score threshold for `stl_mad` and `ewma` |
| `ewma_alpha` | `float` | `0.2` | `> 0.01, < 1.0` | EWMA smoothing factor |
| `contamination` | `float` | `0.05` | `> 0.0, <= 0.5` | Expected anomaly proportion for `isolation_forest` |
| `min_points` | `int \| null` | `null` | `>= 4` | Override minimum observations per entity |
| `evaluate_last_n` | `int \| null` | `null` | `>= 1` | Return only the last `N` scored points per entity after fitting on all points |

Each `TimeSeriesPoint` has:
- `ts` (`datetime`, required): ISO-8601 timestamp.
- `value` (`float | null`): Scalar metric for univariate methods.
- `metrics` (`dict[str, float] | null`): Named numeric metrics for multivariate `isolation_forest`.
- `entity_id` (`str | null`): Grouping key; points with `null` are grouped under `"_default"`.

Validation rule: every point must provide either `value` or a non-empty `metrics` map (otherwise HTTP `422`).

## Method Selection and Period Inference

Points are grouped by `entity_id` and sorted ascending by `ts`.

1. **Seasonal period inference** (`_infer_seasonal_period`): requires at least 14 points with strictly increasing timestamps. Uses the median positive timestamp delta:
   - `3000 <= median_step <= 4200` seconds (~hourly) and `len(points) >= 48` -> period `24`.
   - `79200 <= median_step <= 93600` seconds (~daily) and `len(points) >= 14` -> period `7`.
   - Otherwise `None`.
2. **`method = "auto"`**:
   - If any point has `metrics` and not all points have scalar `value` -> `isolation_forest`.
   - Else if a `seasonal_period` is given or inferred and `n >= max(2 * period, 14)` -> `stl_mad`.
   - Otherwise -> `ewma`.

## Algorithms

### `stl_mad`
- Requires scalar `value` on every point, a known or inferred `seasonal_period`, and at least `min_points` or `max(2 * period, 14)` observations.
- Fits `statsmodels.tsa.seasonal.STL(values, period=period, robust=True)`.
- Computes `expected = trend + seasonal`, `residuals = values - expected`, median residual `med_res`, and robust scale `MAD * 1.4826` (falling back to standard deviation if MAD is `<= 1e-9`).
- Robust z-score: `z = (residual - med_res) / scale` (if `scale == 0`, non-zero deviations get `(sensitivity + 1.0) * sign(diff)`).
- Flags `is_anomaly = abs(z) > sensitivity` with `lower`/`upper` bands at `expected + med_res ± sensitivity * scale`. Populates `seasonal` and `trend` per point.

### `ewma`
- Requires scalar `value` on every point and at least `min_points` or `8` observations.
- Warm-up window: `warmup = min(max(3, n // 5), 10)`. Warm-up points initialize `mean` and `var` and are always returned as `normal` (`score = 0.0`, `is_anomaly = False`).
- Subsequent points are evaluated one step ahead against the current `mean` and `sqrt(var)` before updating state.
- When a point is flagged as anomalous, state updates use a dampened smoothing factor `alpha * 0.1` so spikes do not corrupt the running baseline.

### `isolation_forest`
- Requires at least `min_points` or `20` observations.
- Builds a feature matrix from the sorted union of keys across `metrics` (missing keys default to `0.0`), or a single `["value"]` column if no `metrics` are present.
- Fits `sklearn.ensemble.IsolationForest(n_estimators=100, contamination=contamination, random_state=42)`.
- `is_anomaly` is `True` when `fit_predict` returns `-1`; `score` is `-decision_function(matrix)` (higher means more anomalous).
- Computes per-feature robust z-scores (`MAD * 1.4826`, fallback `std`, fallback `1.0`) and attaches up to 3 `top_features` sorted by `|z_score|` descending. `direction` uses the sign of the largest-magnitude feature deviation.

## Response Schema (`AnomalyDetectResponse`)

- `status`: `"ok"` if at least one entity succeeded, otherwise `"insufficient_data"`.
- `entities`: list of `EntityAnomalyResult` containing `entity_id`, `status`, optional `reason`, `method_used`, `seasonal_period_used`, `total_points`, `anomaly_count`, and `points` (`AnomalyPointResult` with `ts`, `value`, `expected`, `lower`, `upper`, `seasonal`, `trend`, `score`, `is_anomaly`, `direction` in `high | low | normal`, and `top_features`).
