"""Primitive 3: Domain-agnostic supervised entity risk / propensity scoring & drift detection."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fbmcp_ml.registry.store import ModelRegistry, StoredModel
from fbmcp_ml.schemas.common import ResultStatus
from fbmcp_ml.schemas.models import (
    DriftCheckRequest,
    DriftCheckResponse,
    EntityScoreResult,
    FeatureContribution,
    FeatureDrift,
    FeatureStat,
    ModelAlgorithm,
    ModelMetrics,
    ModelScoreRequest,
    ModelScoreResponse,
    ModelSummary,
    ModelTrainRequest,
    ModelTrainResponse,
    RiskBand,
)

_EPS = 1e-9


def _infer_feature_schema(
    feature_dicts: list[dict[str, Any]],
) -> tuple[list[str], list[str]]:
    """Split feature names deterministically into numeric vs. categorical."""
    all_keys = sorted({k for row in feature_dicts for k in row})
    numeric: list[str] = []
    categorical: list[str] = []

    for key in all_keys:
        seen_str = False
        seen_num = False
        for row in feature_dicts:
            val = row.get(key)
            if val is None:
                continue
            if isinstance(val, (bool, int, float)):
                seen_num = True
            else:
                seen_str = True
                break
        if seen_str or not seen_num:
            categorical.append(key)
        else:
            numeric.append(key)

    return numeric, categorical


def _schema_fingerprint(numeric: list[str], categorical: list[str]) -> str:
    payload = json.dumps(
        {"numeric": numeric, "categorical": categorical},
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _to_dataframe(
    feature_dicts: list[dict[str, Any]],
    numeric: list[str],
    categorical: list[str],
) -> pd.DataFrame:
    columns: dict[str, list[Any]] = {}
    for col in numeric:
        vals: list[float] = []
        for row in feature_dicts:
            raw = row.get(col)
            if raw is None:
                vals.append(np.nan)
            elif isinstance(raw, bool):
                vals.append(1.0 if raw else 0.0)
            else:
                try:
                    vals.append(float(raw))
                except (TypeError, ValueError):
                    vals.append(np.nan)
        columns[col] = vals

    for col in categorical:
        cvals: list[str | None] = []
        for row in feature_dicts:
            raw = row.get(col)
            cvals.append(None if raw is None else str(raw))
        columns[col] = cvals

    return pd.DataFrame(columns)


def _build_pipeline(
    algorithm: ModelAlgorithm,
    numeric: list[str],
    categorical: list[str],
) -> Pipeline:
    transformers: list[tuple[str, Any, list[str]]] = []

    if numeric:
        num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
        if algorithm == ModelAlgorithm.LOGISTIC:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), numeric))

    if categorical:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    if algorithm == ModelAlgorithm.LOGISTIC:
        estimator: Any = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
    else:
        estimator = HistGradientBoostingClassifier(
            max_depth=5,
            max_iter=150,
            learning_rate=0.05,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42,
        )

    return Pipeline([("prep", preprocessor), ("clf", estimator)])


def _compute_baseline_and_stats(
    df: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
    importances: dict[str, float],
) -> tuple[dict[str, Any], list[FeatureStat]]:
    baseline_row: dict[str, Any] = {}
    stats: list[FeatureStat] = []

    for col in numeric:
        series = df[col].dropna()
        if len(series) == 0:
            mean_v, std_v, med_v = 0.0, 0.0, 0.0
        else:
            mean_v = float(series.mean())
            std_v = float(series.std(ddof=0))
            med_v = float(series.median())
        baseline_row[col] = med_v
        stats.append(
            FeatureStat(
                name=col,
                kind="numeric",
                importance=round(importances.get(col, 0.0), 4),
                mean=round(mean_v, 6),
                std=round(std_v, 6),
                median=round(med_v, 6),
            )
        )

    for col in categorical:
        filled = [str(v) if pd.notna(v) else "__missing__" for v in df[col].tolist()]
        counts = Counter(filled)
        total = max(len(filled), 1)
        top_cats = {k: round(v / total, 4) for k, v in counts.most_common(20)}
        mode_val = counts.most_common(1)[0][0] if counts else "__missing__"
        baseline_row[col] = mode_val
        stats.append(
            FeatureStat(
                name=col,
                kind="categorical",
                importance=round(importances.get(col, 0.0), 4),
                top_categories=top_cats,
            )
        )

    stats.sort(key=lambda s: -s.importance)
    return baseline_row, stats


def _compute_marginal_impacts(
    pipeline: Pipeline,
    df: pd.DataFrame,
    base_probs: np.ndarray,
    baseline_row: dict[str, Any],
    feature_names: list[str],
) -> np.ndarray:
    """Compute signed marginal probability impact per (row, feature) vs. training baseline."""
    n_rows = len(df)
    n_feats = len(feature_names)
    if n_rows == 0 or n_feats == 0:
        return np.zeros((n_rows, n_feats), dtype=np.float64)

    # Stack K masked copies of df into one vectorized predict_proba call
    masked_frames: list[pd.DataFrame] = []
    for feat in feature_names:
        copy_df = df.copy()
        copy_df[feat] = baseline_row[feat]
        masked_frames.append(copy_df)

    stacked = pd.concat(masked_frames, ignore_index=True)
    masked_probs = pipeline.predict_proba(stacked)[:, 1].reshape(n_feats, n_rows)

    # impact[i, j] = p(x_i) - p(x_i with feature j set to baseline)
    impacts = base_probs[np.newaxis, :] - masked_probs
    return impacts.T


def train_risk_model(
    request: ModelTrainRequest,
    registry: ModelRegistry,
) -> ModelTrainResponse:
    """Train, chronologically validate, quality-gate, and persist a supervised risk model."""
    rows = sorted(request.rows, key=lambda r: r.ts)
    n = len(rows)

    if n < request.min_rows:
        return ModelTrainResponse(
            status=ResultStatus.INSUFFICIENT_DATA,
            reason=f"Requires at least {request.min_rows} rows (got {n})",
        )

    labels = np.array([r.label for r in rows], dtype=np.int32)
    pos_total = int(labels.sum())
    neg_total = n - pos_total
    if pos_total < request.min_positives or neg_total < request.min_positives:
        return ModelTrainResponse(
            status=ResultStatus.INSUFFICIENT_DATA,
            reason=(
                f"Requires at least {request.min_positives} positive and negative labels "
                f"(got {pos_total} positive, {neg_total} negative)"
            ),
        )

    val_size = max(round(n * request.validation_fraction), 10)
    split_idx = n - val_size
    if split_idx < 10:
        return ModelTrainResponse(
            status=ResultStatus.INSUFFICIENT_DATA,
            reason="Not enough training rows after chronological validation split",
        )

    y_train = labels[:split_idx]
    y_val = labels[split_idx:]
    if len(np.unique(y_train)) < 2 or len(np.unique(y_val)) < 2:
        return ModelTrainResponse(
            status=ResultStatus.INSUFFICIENT_DATA,
            reason="Both chronological train and validation windows must contain both classes (0 and 1)",
        )

    feature_dicts = [r.features for r in rows]
    numeric, categorical = _infer_feature_schema(feature_dicts)
    feature_names = numeric + categorical
    if not feature_names:
        return ModelTrainResponse(
            status=ResultStatus.INSUFFICIENT_DATA,
            reason="No usable features found in training rows",
        )

    df_all = _to_dataframe(feature_dicts, numeric, categorical)
    df_train = df_all.iloc[:split_idx].reset_index(drop=True)
    df_val = df_all.iloc[split_idx:].reset_index(drop=True)

    candidates = (
        [ModelAlgorithm.LOGISTIC, ModelAlgorithm.GBDT]
        if request.algorithm == ModelAlgorithm.AUTO
        else [request.algorithm]
    )

    evaluated: list[tuple[ModelAlgorithm, float, float, float, Pipeline, np.ndarray]] = []
    for algo in candidates:
        pipe = _build_pipeline(algo, numeric, categorical)
        pipe.fit(df_train, y_train)
        val_probs = pipe.predict_proba(df_val)[:, 1]
        auc = float(roc_auc_score(y_val, val_probs))
        pr_auc = float(average_precision_score(y_val, val_probs))
        brier = float(brier_score_loss(y_val, val_probs))
        evaluated.append((algo, auc, pr_auc, brier, pipe, val_probs))

    # Select best; prefer simpler logistic when AUC is within 0.01
    if len(evaluated) == 2:
        log_entry, gbdt_entry = evaluated[0], evaluated[1]
        chosen = gbdt_entry if gbdt_entry[1] > log_entry[1] + 0.01 else log_entry
    else:
        chosen = evaluated[0]

    best_algo, best_auc, best_pr_auc, best_brier, val_pipe, val_probs = chosen

    if best_auc < request.min_auc:
        return ModelTrainResponse(
            status=ResultStatus.INSUFFICIENT_DATA,
            reason=(
                f"Best validation ROC-AUC ({best_auc:.3f}) is below minimum threshold "
                f"({request.min_auc:.3f}); model not activated"
            ),
        )

    # Compute baseline on all training data and global feature importances on validation window
    tmp_baseline, _ = _compute_baseline_and_stats(df_all, numeric, categorical, {})
    val_impacts = _compute_marginal_impacts(
        val_pipe, df_val, val_probs, tmp_baseline, feature_names
    )
    mean_abs = np.mean(np.abs(val_impacts), axis=0)
    total_imp = float(mean_abs.sum())
    importances = {
        feat: (float(mean_abs[i]) / total_imp if total_imp > _EPS else 1.0 / len(feature_names))
        for i, feat in enumerate(feature_names)
    }
    baseline_row, feature_stats = _compute_baseline_and_stats(
        df_all, numeric, categorical, importances
    )

    # Refit winning algorithm on full dataset for production scoring
    final_pipe = _build_pipeline(best_algo, numeric, categorical)
    final_pipe.fit(df_all, labels)

    version = registry.next_version(request.model_id)
    summary = ModelSummary(
        model_id=request.model_id,
        version=version,
        algorithm_used=best_algo,
        trained_at=datetime.now(UTC),
        schema_hash=_schema_fingerprint(numeric, categorical),
        feature_names=feature_names,
        metrics=ModelMetrics(
            roc_auc=round(best_auc, 4),
            pr_auc=round(best_pr_auc, 4),
            brier_score=round(best_brier, 4),
            positive_rate_train=round(float(y_train.mean()), 4),
            positive_rate_val=round(float(y_val.mean()), 4),
            train_rows=len(y_train),
            val_rows=len(y_val),
        ),
        feature_stats=feature_stats,
        metadata=request.metadata,
    )

    registry.save(
        StoredModel(
            summary=summary,
            pipeline=final_pipe,
            baseline_row=baseline_row,
            numeric_features=numeric,
            categorical_features=categorical,
        )
    )

    return ModelTrainResponse(status=ResultStatus.OK, model=summary)


def score_risk_model(
    stored: StoredModel,
    request: ModelScoreRequest,
) -> ModelScoreResponse:
    """Score entities with a stored model and attach per-entity top feature contributions."""
    feature_dicts = [r.features for r in request.rows]
    expected_set = set(stored.summary.feature_names)
    incoming_keys = {k for row in feature_dicts for k in row}

    warnings: list[str] = []
    missing = sorted(expected_set - incoming_keys)
    extra = sorted(incoming_keys - expected_set)
    if missing:
        warnings.append(f"Missing expected features (imputed with baseline): {', '.join(missing)}")
    if extra:
        warnings.append(f"Ignored unseen features: {', '.join(extra)}")

    df = _to_dataframe(feature_dicts, stored.numeric_features, stored.categorical_features)
    probs = stored.pipeline.predict_proba(df)[:, 1]

    feature_names = stored.numeric_features + stored.categorical_features
    impacts = (
        _compute_marginal_impacts(stored.pipeline, df, probs, stored.baseline_row, feature_names)
        if request.top_reasons > 0
        else np.zeros((len(df), 0), dtype=np.float64)
    )

    results: list[EntityScoreResult] = []
    for i, row in enumerate(request.rows):
        score = float(np.clip(probs[i], 0.0, 1.0))
        if score >= request.high_threshold:
            band = RiskBand.HIGH
        elif score >= request.medium_threshold:
            band = RiskBand.MEDIUM
        else:
            band = RiskBand.LOW

        reasons: list[FeatureContribution] = []
        if request.top_reasons > 0 and len(feature_names) > 0:
            order = np.argsort(np.abs(impacts[i]))[::-1][: request.top_reasons]
            for idx in order:
                fname = feature_names[int(idx)]
                reasons.append(
                    FeatureContribution(
                        feature=fname,
                        value=row.features.get(fname),
                        impact=round(float(impacts[i, int(idx)]), 4),
                    )
                )

        results.append(
            EntityScoreResult(
                entity_id=row.entity_id,
                score=round(score, 4),
                risk_band=band,
                reasons=reasons,
            )
        )

    return ModelScoreResponse(
        status=ResultStatus.OK,
        model_id=stored.summary.model_id,
        version=stored.summary.version,
        schema_warnings=warnings,
        scores=results,
    )


def check_model_drift(
    stored: StoredModel,
    request: DriftCheckRequest,
) -> DriftCheckResponse:
    """Compare recent scoring feature distributions against the training baseline."""
    n = len(request.rows)
    if n < 20:
        return DriftCheckResponse(
            status=ResultStatus.INSUFFICIENT_DATA,
            reason=f"Drift check requires at least 20 rows (got {n})",
            model_id=stored.summary.model_id,
            version=stored.summary.version,
            sample_size=n,
            drifted_feature_count=0,
            overall_drifted=False,
        )

    df = _to_dataframe(
        [r.features for r in request.rows],
        stored.numeric_features,
        stored.categorical_features,
    )

    drifts: list[FeatureDrift] = []
    for stat in stored.summary.feature_stats:
        if stat.kind == "numeric":
            series = df[stat.name].dropna()
            if len(series) == 0 or stat.mean is None:
                continue
            recent_mean = float(series.mean())
            denom = stat.std if (stat.std is not None and stat.std > _EPS) else 1.0
            shift = abs(recent_mean - stat.mean) / denom
            drifts.append(
                FeatureDrift(
                    feature=stat.name,
                    kind="numeric",
                    metric_name="mean_shift_std",
                    drift_value=round(shift, 4),
                    is_drifted=shift > request.z_threshold,
                )
            )
        else:
            filled = [str(v) if pd.notna(v) else "__missing__" for v in df[stat.name].tolist()]
            counts = Counter(filled)
            recent_dist = {k: v / len(filled) for k, v in counts.items()}
            base_dist = stat.top_categories or {}
            all_cats = set(recent_dist.keys()) | set(base_dist.keys())
            tvd = 0.5 * sum(abs(recent_dist.get(c, 0.0) - base_dist.get(c, 0.0)) for c in all_cats)
            drifts.append(
                FeatureDrift(
                    feature=stat.name,
                    kind="categorical",
                    metric_name="total_variation_distance",
                    drift_value=round(tvd, 4),
                    is_drifted=tvd > request.tvd_threshold,
                )
            )

    drifted_count = sum(1 for d in drifts if d.is_drifted)
    return DriftCheckResponse(
        status=ResultStatus.OK,
        model_id=stored.summary.model_id,
        version=stored.summary.version,
        sample_size=n,
        drifted_feature_count=drifted_count,
        overall_drifted=drifted_count > 0,
        features=drifts,
    )
