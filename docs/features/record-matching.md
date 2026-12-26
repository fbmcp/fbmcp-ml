# Probabilistic Record Matching

Links records representing the same real-world entity across sources using Fellegi-Sunter scoring with Expectation-Maximization (EM) parameter learning, blocking, rare-value weighting, twin guards, and conflict-aware clustering.

- **Router**: `src/fbmcp_ml/routers/matching.py`
- **Schemas**: `src/fbmcp_ml/schemas/matching.py`
- **Engine**: `src/fbmcp_ml/engines/matching.py`
- **Endpoint**: `POST /v1/matching/link` (Bearer auth when `FBMCP_ML_API_TOKEN` is set)
- **Payload limits**:
  - `len(records) <= settings.max_matching_records` (default `50_000`; HTTP `413` if exceeded)
  - Candidate pairs after blocking `<= settings.max_matching_pairs` (default `5_000_000`; raises `TooManyPairsError` -> HTTP `413`)

## Request Schema (`MatchRequest`)

| Field | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `records` | `list[MatchRecord]` | required | `min_length=2`, unique `id` | Records with `id`, `source`, optional `first_seen`/`last_seen` (`date`), and `values` map |
| `fields` | `list[MatchField]` | required | `min_length=1`, unique `name` | Field comparison definitions |
| `block` | `MatchBlock` | required | — | Blocking rule (`equal: list[str]`, `near: str`, `near_tolerance: float` in `(0.0, 0.5]`, default `0.05`) |
| `must_agree` | `list[str]` | `[]` | names in `fields` | Fields that must reach level `0` for `same` (missing values fail this check) |
| `twins` | `MatchTwins \| null` | `null` | `field` must be `number` | Proof guard for near-identical copies (`field`, `at_least`, `proof: list[str]`, `needed >= 1`) |
| `model` | `MatchModel \| null` | `null` | matches field level counts | Pre-learned `{ match_share, m, u }`; if omitted, EM learns a model from candidate pairs |
| `same_probability` | `float` | `0.95` | `(0.5, 1.0)` | Threshold for `same` decision |
| `possible_probability` | `float` | `0.5` | `(0.0, 1.0)`, `<= same_probability` | Minimum probability for a pair to be returned |
| `tie_margin` | `float` | `3.0` | `>= 0.0` | Margin in bits within which a rival candidate at the same source triggers `tie` caution |
| `min_candidates` | `int` | `200` | `>= 10` | Minimum candidate pairs required when learning a model (`model is null`) |

### Field Kinds (`MatchField`)

All text normalization (`_plain`) applies Unicode NFKD decomposition, strips combining marks, lowercases, and collapses whitespace. `aliases` maps lowercased spellings to replacement values (or `null` to treat as missing).

- `category`: exact match on normalized string (level `0` = equal, level `1` = unequal).
- `number`: ascending non-negative `levels` (default `[0.0]`). Compares `|x - y|` (or `|x - y| / max(|x|, |y|, 1e-12)` when `relative=true`) against thresholds.
- `text`: descending `levels` in `(0, 1]` (default `[0.8, 0.5, 0.25]`). Computes IDF-weighted word-padded character trigram Jaccard similarity in sparse chunks of `200_000` unique pairs.
- `rare_values`: when `true` and a pair agrees at level `0` with identical codes, adds a clipped log2 rarity bonus (`[-4.0, +4.0]` bits) based on value frequency.

## Algorithm

1. **Blocking (`_candidates`)**:
   - Excludes records whose `block.near` value is missing or `<= 0` (counted in `skipped`).
   - Groups records by normalized `block.equal` values (list values expand to each element; missing values expand across all observed values for that blocking field).
   - Within each group, sorts by `block.near` and pairs records where `larger <= smaller / (1 - near_tolerance)`. Deduplicates pairs across groups.
2. **EM Learning (`_learn`)** (when `request.model` is `null`):
   - Learns on cross-source pairs if any exist, otherwise all candidate pairs. Returns `status: "insufficient_data"` if the learning set has fewer than `min_candidates` pairs.
   - Estimates `u` (chance agreement probabilities) once from candidate frequencies with Laplace smoothing (`0.5 / size`), clipped to `[1e-4, 1 - 1e-4]`.
   - Runs up to 300 EM iterations starting from `match_share = 1e-3` and geometric `m` priors (`0.2 ** level`), enforcing a one-to-one rivalry constraint per `(record, other_source)` so each record's candidates at a given source share at most one match. Stops when relative change in `match_share` is `< 1e-4`.
3. **Scoring**:
   - Per-field weight: `log2(m[level] / u[level])` plus optional rarity bonus (missing values contribute `0` bits).
   - Posterior probability: `1 / (1 + 2^(-(prior + sum_bits)))` where `prior = log2(match_share / (1 - match_share))`.
   - Keeps pairs with `probability >= possible_probability`, ordered by `bits` descending.
4. **Cautions and Grouping**:
   - High-probability pairs (`>= same_probability`) are downgraded from `same` to `possible` with a `caution` if any guard triggers (in priority order):
     - `same_source`: both records come from the same `source` and their `[first_seen, last_seen]` intervals do not strictly follow one another (`_follows`).
     - `tie`: either record has another candidate from the same source within `tie_margin` bits.
     - `twins`: `twins` is configured, at least one record has `twins.field >= at_least` (or missing), and fewer than `twins.needed` proof fields agree at level `0`.
     - `differs`: any `must_agree` field is not at level `0`.
   - `_group` greedily merges `same` pairs best-first. Two groups merge only if every cross-pair fits (is a candidate without `same_source` caution) and either comes from different sources or satisfies `_follows`. Pairs rejected by this transitive check are downgraded to `possible` with `caution: "conflict"`.

## Response Schema (`MatchResponse`)

- `status`: `"ok"` or `"insufficient_data"`.
- `reason`: Optional explanation string.
- `records`, `skipped`, `candidates`.
- `model`: Learned or supplied `MatchModel` (`match_share`, `m`, `u`) that callers can store and pass back on future runs.
- `pairs`: List of `MatchPair` (`a`, `b`, `decision` in `same | possible`, `probability`, `bits`, `caution`, `reasons` per field).
- `groups`: List of record ID lists (size `>= 2`) representing merged entities.
