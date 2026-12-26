# Dimension Attribution

Ranks single-dimension and multi-dimension slices that explain the net change in an aggregated metric between a baseline period and a current period.

- **Router**: `src/fbmcp_ml/routers/attribution.py`
- **Schemas**: `src/fbmcp_ml/schemas/attribution.py`
- **Engine**: `src/fbmcp_ml/engines/attribution.py`
- **Endpoint**: `POST /v1/attribution/explain` (Bearer auth when `FBMCP_ML_API_TOKEN` is set)
- **Payload limit**: `len(baseline) + len(current) <= settings.max_slices` (default `50_000`; HTTP `413` if exceeded)

## Request Schema (`AttributionExplainRequest`)

| Field | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `baseline` | `list[DimensionSlice]` | `[]` | — | Aggregated slices for the baseline period |
| `current` | `list[DimensionSlice]` | `[]` | — | Aggregated slices for the current period |
| `baseline_scale` | `float` | `1.0` | `> 0.0` | Multiplier applied to baseline values (for example `1/14` when comparing a 14-day baseline to a 1-day current period) |
| `max_combination_size` | `int` | `2` | `1..3` | Maximum number of dimensions combined per candidate driver |
| `min_support` | `float` | `5.0` | `>= 0.0` | Minimum `max(baseline_value, current_value)` required for a candidate slice |
| `top_k` | `int` | `10` | `1..100` | Maximum number of drivers returned |
| `deduplicate_redundant` | `bool` | `true` | — | Suppress higher-order combinations that add no lift over an already-selected parent slice |

Each `DimensionSlice` has:
- `dimensions` (`dict[str, str]`, `min_length=1`): Dimension key-value pairs.
- `value` (`float`, `>= 0.0`): Non-negative count or metric sum.

## Algorithm

1. **Totals and guards**:
   - `baseline_total = sum(s.value * baseline_scale)` and `current_total = sum(s.value)`.
   - `total_delta = current_total - baseline_total`, `relative_change = total_delta / baseline_total` (or `null` when `baseline_total <= 1e-9`).
   - If both totals are `<= 1e-9`, returns `status: "insufficient_data"`.
   - If `abs(total_delta) <= 1e-9`, returns `status: "ok"` with an empty `drivers` list and `reason: "No net change between baseline and current totals"`.
2. **Combination aggregation**:
   - For each slice with positive scaled value, generates all sorted key-value combinations of size `1..min(max_combination_size, len(dimensions))` and sums values per combination for baseline and current.
3. **Filtering and scoring**:
   - Drops slices where `max(b_val, c_val) < min_support`.
   - Computes `delta = c_val - b_val` and `delta_share = delta / total_delta`. Drops slices where `delta_share <= 0.0` (only slices moving in the same direction as `total_delta` are ranked).
   - Computes `baseline_share`, `current_share`, `lift = c_val / b_val` (`null` if `b_val <= 1e-9`), `share_lift = current_share / baseline_share` (`null` if `baseline_share <= 1e-9`), and `is_new = (b_val <= 1e-9 and c_val > 1e-9)`.
   - Composite score:
     - `shift_factor = 1.0 + abs(log(share_lift))` when `share_lift > 1e-9`; `2.0` when `is_new`; otherwise `1.0`.
     - `simplicity_weight = 1.0 - 0.03 * (combination_size - 1)`.
     - `score = delta_share * shift_factor * simplicity_weight`.
   - If no candidates remain, returns `status: "insufficient_data"`.
4. **Ranking and redundancy suppression**:
   - Sorts candidates by `(-score, combination_size)`.
   - When `deduplicate_redundant` is `true`, skips a higher-order combination if an already-accepted parent subset has `abs(delta - parent_delta) <= 0.05 * max(abs(parent_delta), 1e-9)` and does not exceed `parent_lift * 1.15`.
   - Returns up to `top_k` drivers.

## Response Schema (`AttributionExplainResponse`)

- `status`: `"ok"` or `"insufficient_data"`.
- `reason`: Optional explanation string.
- `baseline_total`, `current_total`, `total_delta`, `relative_change`.
- `drivers`: List of `AttributionDriver` objects (`dimensions`, `combination_size`, `baseline_value`, `current_value`, `delta`, `delta_share`, `baseline_share`, `current_share`, `lift`, `share_lift`, `is_new`, `score`).
