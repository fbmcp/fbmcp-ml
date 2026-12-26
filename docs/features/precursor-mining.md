# Precursor Sequence Mining

Mines single-event and ordered two-step precursor patterns that precede a target event type more often than in non-target control windows, and optionally scores recent entity events for early warning.

- **Router**: `src/fbmcp_ml/routers/precursors.py`
- **Schemas**: `src/fbmcp_ml/schemas/precursors.py`
- **Engine**: `src/fbmcp_ml/engines/precursors.py`
- **Endpoint**: `POST /v1/precursors/mine` (Bearer auth when `FBMCP_ML_API_TOKEN` is set)
- **Payload limit**: `len(events) <= settings.max_points` (default `50_000`; HTTP `413` if exceeded)

## Request Schema (`PrecursorMineRequest`)

| Field | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `events` | `list[SequenceEvent]` | required | `min_length=1` | Historical events (`entity_id`, `ts`, `event_type`) |
| `target_event_type` | `str` | required | `min_length=1` | Target event type to explain/predict |
| `lookback_seconds` | `float` | `14400.0` (4h) | `> 0.0` | Lookback window length before each target event |
| `max_sequence_length` | `int` | `2` | `1..2` | `1` = single events, `2` = single + ordered pairs `(A, B)` with `A != B` |
| `min_target_occurrences` | `int` | `5` | `>= 2` | Minimum target events required in history |
| `min_pattern_support` | `int` | `3` | `>= 2` | Minimum target windows containing a pattern |
| `min_lift` | `float` | `1.5` | `> 1.0` | Minimum lift required to report a pattern |
| `top_k` | `int` | `15` | `1..100` | Maximum patterns returned |
| `recent_events` | `list[SequenceEvent]` | `[]` | — | Optional live/recent events scored against discovered patterns |

## Algorithm

1. **Window construction** (per `entity_id`, events sorted ascending by `ts`):
   - **Target windows**: for every occurrence of `target_event_type` at `t_target`, collects non-target events in `[t_target - lookback, t_target)`.
   - **Baseline (control) windows**: walks non-overlapping buckets of length `lookback` from the entity's first non-target event to its last non-target event, skipping any bucket that overlaps any `[t_target - lookback, t_target]` interval and skipping empty buckets.
2. **Data guards**:
   - Returns `status: "insufficient_data"` if `target_windows < min_target_occurrences` or `baseline_windows == 0`.
3. **Pattern extraction** (`_extract_patterns`):
   - Extracts unique 1-step `(A,)` patterns and, when `max_sequence_length == 2`, unique ordered 2-step `(A, B)` patterns where `B` occurs after `A` and `A != B`.
   - For target windows, records the earliest lead time in seconds before `t_target` (from `ev_a` for 1-step patterns, from `ev_b` for 2-step patterns).
4. **Lift, confidence, and ranking**:
   - Filters to patterns with `target_occurrences >= min_pattern_support`.
   - `target_rate = t_occ / target_windows`, `baseline_rate = b_occ / baseline_windows`.
   - Uses a Laplace smoothing floor `baseline_floor = 1.0 / (baseline_windows + 1.0)` to prevent division by zero: `lift = target_rate / max(baseline_rate, baseline_floor)`. Filters to `lift >= min_lift`.
   - `confidence = t_occ / (t_occ + b_occ)`.
   - `median_lead_seconds = median(leads)`.
   - Sorts by `(-(lift * target_rate), len(sequence))` and truncates to `top_k`.
5. **Optional live entity scoring (`recent_events`)**:
   - Groups non-target `recent_events` by `entity_id`, takes events within `[latest_ts - lookback, latest_ts]`, and matches observed patterns against the returned `patterns`.
   - Aggregates matched pattern confidences using Noisy-OR (clamping each confidence to `[0.0, 0.99]`):
     `warning_score = 1.0 - prod(1.0 - confidence_i)`.
   - `estimated_lead_seconds` is the median of `median_lead_seconds` across matched patterns.
   - Returns `warnings` sorted by `warning_score` descending.

## Response Schema (`PrecursorMineResponse`)

- `status`: `"ok"` or `"insufficient_data"`.
- `reason`: Optional explanation string.
- `target_event_type`, `target_windows`, `baseline_windows`.
- `patterns`: List of `PrecursorPattern` (`sequence`, `target_occurrences`, `baseline_occurrences`, `target_rate`, `baseline_rate`, `lift`, `confidence`, `median_lead_seconds`).
- `warnings`: List of `EntityEarlyWarning` (`entity_id`, `warning_score`, `matched_patterns`, `estimated_lead_seconds`).
