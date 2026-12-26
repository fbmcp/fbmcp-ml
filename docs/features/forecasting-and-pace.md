# Time-Series Forecasting and Pace Projection

Provides univariate time-series forecasting with `p10`/`p50`/`p90` intervals and generic pace/pickup (`asof`) projection to completion (`lead_offset = 0`).

- **Router**: `src/fbmcp_ml/routers/forecast.py`
- **Schemas**: `src/fbmcp_ml/schemas/forecast.py`
- **Engine**: `src/fbmcp_ml/engines/forecast.py`
- **Endpoints** (Bearer auth when `FBMCP_ML_API_TOKEN` is set):
  - `POST /v1/forecast/predict` (`len(points) <= settings.max_points`, default `50_000`, HTTP `413` if exceeded)
  - `POST /v1/forecast/pace` (`len(history) <= settings.max_points`, default `50_000`, HTTP `413` if exceeded)

## Univariate Time-Series Forecasting (`POST /v1/forecast/predict`)

### Request (`ForecastPredictRequest`)

| Field | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `points` | `list[ForecastPointInput]` | required | `min_length=1` | Observations (`ts`, `value`, optional `entity_id`) |
| `horizon` | `int` | `7` | `1..365` | Number of future steps to forecast |
| `method` | `"auto" \| "ets" \| "theta" \| "linear"` | `"auto"` | enum | Forecasting algorithm |
| `seasonal_period` | `int \| null` | `null` | `>= 2` | Seasonal period override |
| `non_negative` | `bool` | `false` | — | Clamp `p10`, `p50`, and `p90` to `>= 0.0` |
| `min_points` | `int \| null` | `null` | `>= 4` | Override minimum history points per entity (default `10`) |

### Algorithm

Points are grouped by `entity_id` (defaulting to `"_default"`) and sorted by `ts`. Entities with fewer than `min_points` (default `10`) return `status: "insufficient_data"`.

1. **Step and period inference** (`_infer_step_and_period`):
   - Computes median positive timestamp spacing (`step_seconds`; defaults to `3600.0` if no positive deltas exist).
   - Infers `period = 24` when `3000 <= step <= 4200` seconds and `len(points) >= 48`, or `period = 7` when `79200 <= step <= 93600` seconds and `len(points) >= 14`.
2. **Candidate forecasters**:
   - `ets`: `statsmodels.tsa.holtwinters.ExponentialSmoothing` with additive damped trend, optional additive seasonality when `period` is set and `n >= 2 * period`, `initialization_method="estimated"`.
   - `theta`: `statsmodels.tsa.forecasting.theta.ThetaModel` with additive deseasonalization when `period` is set and `n >= 2 * period`. Residual dispersion is estimated as `std(diff(values)) / sqrt(2)`.
   - `linear`: Ordinary least squares linear trend (`np.polyfit(x, values, 1)`) plus optional per-phase mean seasonal offsets when `period` is set and `n >= 2 * period`.
3. **Chronological backtest and selection**:
   - Holdout length `bt_len = min(horizon, max(3, n // 5))`, executed when `n - bt_len >= max(6, 2 * period if period else 6)`.
   - Evaluates `[ets, theta, linear]` (for `method="auto"`) or `[method]` on the holdout window and selects the candidate with the lowest MAE, recording `backtest_mae`, `backtest_mape` (over non-zero actuals), and holdout residual standard deviation `bt_resid_std`.
4. **Refit and prediction intervals**:
   - Refits the winning method on the full history. If fitting raises `ValueError`, `RuntimeError`, or `LinAlgError` or produces non-finite predictions, falls back to `linear`.
   - Uncertainty scale `sigma = max(fit_std, bt_resid_std or 0.0)`.
   - For step `h` (`1..horizon`), timestamp is `last_ts + timedelta(seconds=step_seconds * h)` and interval half-width is `1.28155 * sigma * sqrt(h)` (80% normal interval giving `p10` and `p90`). Values are clamped to `>= 0.0` when `non_negative` is `true`.

### Response (`ForecastPredictResponse`)

- `status`: `"ok"` if at least one entity succeeded, otherwise `"insufficient_data"`.
- `entities`: List of `EntityForecastResult` (`entity_id`, `status`, `reason`, `method_used`, `seasonal_period_used`, `history_points`, `backtest_mae`, `backtest_mape`, and `forecast` list of `{ ts, p10, p50, p90 }`).

## Pace / Pickup Forecasting (`POST /v1/forecast/pace`)

Projects in-progress targets at `lead_offset >= 1` to their final value at `lead_offset = 0` using empirical completion curves from completed historical targets.

### Request (`PaceForecastRequest`)

- `history`: `list[HistoricalPacePoint]` (`target_id`, `lead_offset >= 0`, `value >= 0.0`), `min_length=1`.
- `current`: `list[CurrentPacePoint]` (`target_id`, `lead_offset >= 1`, `current_value >= 0.0`), `min_length=1`.
- `min_history_targets`: `int` (default `5`, `>= 3`).

### Algorithm

1. Groups `history` by `target_id` and keeps only completed targets that have a recorded `lead_offset == 0` value.
2. For each `current` target at `lead = cur.lead_offset`, collects all historical `(value_at_lead, final_value)` pairs.
3. If fewer than `min_history_targets` pairs exist, marks the target `status: "insufficient_data"`.
4. Computes `typical_completion_ratio = median(at_lead / final)` over pairs with `final > 1e-9`.
5. Projection distribution:
   - **Multiplicative pickup** when `current_value > 1e-9` and at least `min_history_targets` historical pairs have `at_lead > 1e-9`: `projected = current_value * (finals / at_lead)`.
   - **Additive pickup** otherwise: `projected = max(0.0, current_value + (finals - at_lead))`.
6. Computes `[projected_p10, projected_p50, projected_p90]` via `np.percentile(projected, [10, 50, 90])`.

### Response (`PaceForecastResponse`)

- `status`: `"ok"` if at least one target succeeded, otherwise `"insufficient_data"`.
- `targets`: List of `PaceTargetForecast` (`target_id`, `status`, `reason`, `lead_offset`, `current_value`, `projected_p10`, `projected_p50`, `projected_p90`, `typical_completion_ratio`, `matched_history_count`).
