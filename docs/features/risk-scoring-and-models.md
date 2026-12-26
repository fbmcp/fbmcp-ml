# Supervised Risk Scoring, Model Registry, and Drift Detection

Trains, versions, persists, scores, and monitors binary classification models for entity risk or propensity scoring.

- **Router**: `src/fbmcp_ml/routers/models.py`
- **Schemas**: `src/fbmcp_ml/schemas/models.py`
- **Engine**: `src/fbmcp_ml/engines/risk.py`
- **Registry**: `src/fbmcp_ml/registry/store.py`
- **Endpoints** (all require Bearer auth when `FBMCP_ML_API_TOKEN` is set):
  - `GET /v1/models` — List the latest version summary of every stored model.
  - `POST /v1/models` — Train and persist a new model version (`len(rows) <= settings.max_training_rows`, default `100_000`, HTTP `413` if exceeded).
  - `GET /v1/models/{model_id}?version=<N>` — Inspect latest or specific version summary (HTTP `404` if missing).
  - `POST /v1/models/{model_id}/score?version=<N>` — Score entities and return top feature impacts (`len(rows) <= settings.max_scoring_rows`, default `25_000`, HTTP `413` if exceeded; HTTP `404` if model missing).
  - `POST /v1/models/{model_id}/drift?version=<N>` — Compare recent feature distributions against training baselines (HTTP `404` if model missing).
  - `DELETE /v1/models/{model_id}` — Delete all versions of a model (HTTP `204` on success, HTTP `404` if missing).

## Training (`POST /v1/models`)

### Request (`ModelTrainRequest`)

| Field | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `model_id` | `str` | required | `1..128` chars, `^[a-zA-Z0-9][a-zA-Z0-9._-]*$` | Stable model identifier |
| `rows` | `list[TrainingRow]` | required | `min_length=1` | Historical rows (`entity_id`, `ts`, `features`, `label` in `{0, 1}`) |
| `algorithm` | `"auto" \| "logistic" \| "gbdt"` | `"auto"` | enum | Candidate estimator(s) |
| `validation_fraction` | `float` | `0.2` | `> 0.05, < 0.5` | Fraction of newest rows held out chronologically |
| `min_rows` | `int` | `60` | `>= 20` | Minimum total rows |
| `min_positives` | `int` | `10` | `>= 3` | Minimum positive and minimum negative labels |
| `min_auc` | `float` | `0.55` | `0.5..0.99` | Minimum validation ROC-AUC required to save the model |
| `metadata` | `dict[str, Any]` | `{}` | — | Opaque caller metadata saved with the model |

### Training Pipeline and Guards

1. Rows are sorted chronologically by `ts`.
2. Guards (returning HTTP `200` with `status: "insufficient_data"` and saving nothing):
   - `len(rows) < min_rows`
   - Fewer than `min_positives` positive (`1`) or negative (`0`) labels
   - Chronological split `val_size = max(round(n * validation_fraction), 10)` leaves fewer than 10 training rows
   - Either train or validation window contains only one class
   - Best validation ROC-AUC `< min_auc`
3. **Feature schema inference**: keys are sorted deterministically. A key is classified as `numeric` if all non-null values are `bool`, `int`, or `float` (booleans convert to `1.0`/`0.0`); any string or all-null key is classified as `categorical`. A 16-character SHA-256 `schema_hash` is computed from the numeric/categorical split.
4. **Preprocessing (`ColumnTransformer`)**:
   - Numeric: `SimpleImputer(strategy="median")`, followed by `StandardScaler()` for `logistic`.
   - Categorical: `SimpleImputer(strategy="constant", fill_value="__missing__")` followed by `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
5. **Estimators**:
   - `logistic`: `LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)`.
   - `gbdt`: `HistGradientBoostingClassifier(max_depth=5, max_iter=150, learning_rate=0.05, min_samples_leaf=10, class_weight="balanced", random_state=42)`.
   - When `algorithm == "auto"`, both are trained on the chronological training window and evaluated on the validation window (`roc_auc`, `pr_auc`, `brier_score`). `gbdt` is chosen only if its validation ROC-AUC exceeds `logistic` by more than `0.01`; otherwise `logistic` is selected.
6. **Global feature stats and refit**:
   - Marginal probability impacts on the validation set determine normalized global feature `importance`.
   - Training baselines are recorded per feature: `mean`, `std`, `median` for numeric features; top 20 category frequencies (`top_categories`) and mode for categorical features.
   - The winning pipeline is refit on the full dataset and persisted under `<FBMCP_ML_MODELS_DIR>/<model_id>/v<N>/` (`artifact.joblib` + `metadata.json`).

## Scoring (`POST /v1/models/{model_id}/score`)

### Request (`ModelScoreRequest`)

- `rows`: `list[ScoringRow]` (`entity_id`, `features`), `min_length=1`.
- `top_reasons`: `int` (default `3`, `0..10`).
- `high_threshold`: `float` (default `0.7`, `(0, 1)`).
- `medium_threshold`: `float` (default `0.4`, `(0, 1)`).

### Behavior

- Missing expected features are imputed using the pipeline imputer and reported in `schema_warnings`; unseen extra features are ignored and reported in `schema_warnings`.
- Predicts class-1 probability clipped to `[0.0, 1.0]` and assigns `risk_band`: `high` (`>= high_threshold`), `medium` (`>= medium_threshold`), or `low`.
- When `top_reasons > 0`, computes signed marginal impact per feature by stacking masked copies of the input dataframe (each replacing one feature with its training baseline median/mode) into a single vectorized `predict_proba` call: `impact = p(x) - p(x with feature set to baseline)`. Returns the top `top_reasons` features ordered by `|impact|` descending.

## Drift Detection (`POST /v1/models/{model_id}/drift`)

### Request (`DriftCheckRequest`)

- `rows`: `list[ScoringRow]`, `min_length=1`.
- `z_threshold`: `float` (default `0.5`, `> 0.0`) for numeric features.
- `tvd_threshold`: `float` (default `0.2`, `(0.0, 1.0]`) for categorical features.

### Behavior

- Requires at least `20` rows; otherwise returns `status: "insufficient_data"`.
- **Numeric features** (`metric_name: "mean_shift_std"`): `abs(recent_mean - train_mean) / (train_std if train_std > 1e-9 else 1.0)`. Flagged when `> z_threshold`.
- **Categorical features** (`metric_name: "total_variation_distance"`): `0.5 * sum(|recent_freq(c) - base_freq(c)|)` across the union of recent categories and stored `top_categories` (missing values mapped to `"__missing__"`). Flagged when `> tvd_threshold`.
- Sets `overall_drifted = drifted_feature_count > 0`.
