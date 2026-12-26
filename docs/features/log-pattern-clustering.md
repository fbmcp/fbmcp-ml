# Log Pattern Clustering

CPU-only Drain-style log template extraction that normalizes variable tokens, clusters messages by token length and leading tokens, compares cluster prevalence against an optional baseline, and builds 12-bucket time sparklines.

- **Router**: `src/fbmcp_ml/routers/patterns.py`
- **Schemas**: `src/fbmcp_ml/schemas/patterns.py`
- **Engine**: `src/fbmcp_ml/engines/patterns.py`
- **Endpoint**: `POST /v1/patterns/cluster` (Bearer auth when `FBMCP_ML_API_TOKEN` is set)
- **Payload limit**: `len(lines) <= settings.max_points` (default `50_000`; HTTP `413` if exceeded)

## Request Schema (`PatternClusterRequest`)

| Field | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `lines` | `list[LogLineItem]` | `[]` | — | Current log lines to cluster (`message`, optional `ts` ISO-8601 string, optional `source`) |
| `baseline_lines` | `list[LogLineItem]` | `[]` | — | Optional baseline log lines matched against discovered templates for lift and novelty |
| `max_clusters` | `int` | `50` | `1..200` | Maximum number of top clusters returned |
| `similarity` | `float` | `0.5` | `0.1..1.0` | Minimum token similarity required to merge a line into an existing cluster |

## Algorithm

1. **Regex masking** (`mask_message`): strips surrounding whitespace and applies regex substitutions in order:
   - UUID -> `<UUID>`
   - ISO-8601 timestamp -> `<TS>`
   - IPv4 (with optional `:port`) -> `<IP>`
   - `0x...` hex or 16+ hex digits -> `<HEX>`
   - `http://` or `https://` URL -> `<URL>`
   - Multi-segment Unix-style paths (`/a/b...`) -> `<PATH>`
   - Signed integers/decimals with optional unit suffix (`ms`, `s`, `us`, `ns`, `kb`, `mb`, `gb`, `%`) -> `<NUM>`
2. **Tokenization and prefix-tree bucketing (`_DrainTree`)**:
   - Splits masked text on whitespace (empty messages become `["<EMPTY>"]`).
   - Buckets clusters by `(len(tokens), t0, t1)` where `t0` and `t1` are the first two tokens, or `<*>` when missing or already a `<...>` placeholder.
3. **Similarity and template merging**:
   - Within the bucket, computes `_token_similarity(template, tokens)` as the fraction of positions where `template[i] == tokens[i]` or `template[i] == "<*>"`.
   - Assigns the line to the highest-similarity cluster with `sim >= similarity` and replaces any differing positions in the cluster's template with `<*>`. If none match, creates a new cluster keeping the original message as `sample`.
4. **Baseline comparison**:
   - When `baseline_lines` is non-empty, each baseline line is matched against the learned tree via `match_template` (without creating new clusters) to count `baseline_count` per template.
   - `share = count / total_lines`.
   - `lift = round(share / (baseline_count / len(baseline_lines)), 2)` when baseline is present and `baseline_count > 0`, else `null`.
   - `is_new = has_baseline and baseline_count == 0`.
5. **Sparklines and output formatting**:
   - Sorts clusters by `count` descending and keeps the top `max_clusters`.
   - Deterministic cluster ID: `"p_" + sha256(template).hexdigest()[:10]`.
   - `sample` is truncated to 400 characters; `sources` is sorted and truncated to 10 distinct values.
   - `buckets` distributes parsed cluster timestamps across 12 equal-width bins spanning `[min(all_ts), max(all_ts)]` (empty list if timestamps are absent or span is zero).

## Response Schema (`PatternClusterResponse`)

- `total_lines`: Number of input lines in `lines`.
- `clusters`: List of `PatternClusterItem` (`id`, `template`, `count`, `share`, `baseline_count`, `lift`, `is_new`, `sample`, `sources`, `buckets`).
