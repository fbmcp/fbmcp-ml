"""Primitive 1: Seasonality-aware univariate and multivariate anomaly detection."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.ensemble import IsolationForest
from statsmodels.tsa.seasonal import STL

from fbmcp_ml.schemas.anomaly import (
    AnomalyDetectRequest,
    AnomalyDetectResponse,
    AnomalyDirection,
    AnomalyMethod,
    AnomalyPointResult,
    EntityAnomalyResult,
    FeatureDeviation,
    TimeSeriesPoint,
)
from fbmcp_ml.schemas.common import ResultStatus

_MAD_TO_STD = 1.4826
_EPS = 1e-9


def _infer_seasonal_period(points: list[TimeSeriesPoint]) -> int | None:
    """Infer a sensible seasonal period from median timestamp spacing."""
    if len(points) < 14:
        return None
    deltas = [
        (points[i].ts - points[i - 1].ts).total_seconds()
        for i in range(1, len(points))
        if points[i].ts > points[i - 1].ts
    ]
    if not deltas:
        return None
    median_step = float(np.median(deltas))
    if median_step <= 0:
        return None

    # Hourly (or ~1h) -> daily cycle (24); Daily (or ~24h) -> weekly cycle (7)
    if 3000 <= median_step <= 4200 and len(points) >= 48:
        return 24
    if 79200 <= median_step <= 93600 and len(points) >= 14:
        return 7
    return None


def _robust_scale(residuals: np.ndarray) -> float:
    """Compute robust dispersion using MAD, falling back to std if MAD is zero."""
    median = float(np.median(residuals))
    mad = float(np.median(np.abs(residuals - median))) * _MAD_TO_STD
    if mad > _EPS:
        return mad
    std = float(np.std(residuals))
    if std > _EPS:
        return std
    return 0.0


def _detect_stl_mad(
    points: list[TimeSeriesPoint],
    period: int,
    sensitivity: float,
) -> list[AnomalyPointResult]:
    values = np.array([float(p.value) for p in points], dtype=np.float64)
    stl = STL(values, period=period, robust=True).fit()
    expected = stl.trend + stl.seasonal
    residuals = values - expected

    med_res = float(np.median(residuals))
    scale = _robust_scale(residuals)

    results: list[AnomalyPointResult] = []
    for i, pt in enumerate(points):
        val = float(values[i])
        exp = float(expected[i])
        diff = float(residuals[i] - med_res)
        if scale > _EPS:
            z = diff / scale
            half_band = sensitivity * scale
        else:
            z = 0.0 if abs(diff) <= _EPS else (sensitivity + 1.0) * np.sign(diff)
            half_band = 0.0

        is_anom = abs(z) > sensitivity
        direction = (
            AnomalyDirection.HIGH
            if is_anom and z > 0
            else AnomalyDirection.LOW
            if is_anom and z < 0
            else AnomalyDirection.NORMAL
        )
        results.append(
            AnomalyPointResult(
                ts=pt.ts,
                value=val,
                expected=round(exp + med_res, 6),
                lower=round(exp + med_res - half_band, 6),
                upper=round(exp + med_res + half_band, 6),
                seasonal=round(float(stl.seasonal[i]), 6),
                trend=round(float(stl.trend[i]), 6),
                score=round(float(z), 4),
                is_anomaly=is_anom,
                direction=direction,
            )
        )
    return results


def _detect_ewma(
    points: list[TimeSeriesPoint],
    alpha: float,
    sensitivity: float,
) -> list[AnomalyPointResult]:
    values = np.array([float(p.value) for p in points], dtype=np.float64)
    n = len(values)

    # Warm-up over initial window so the first observations don't false-fire
    warmup = min(max(3, n // 5), 10)
    mean = float(np.mean(values[:warmup]))
    var = float(np.var(values[:warmup]))

    results: list[AnomalyPointResult] = []
    for i, pt in enumerate(points):
        val = float(values[i])
        if i < warmup:
            std = float(np.sqrt(var)) if var > _EPS else 0.0
            half_band = sensitivity * std
            results.append(
                AnomalyPointResult(
                    ts=pt.ts,
                    value=val,
                    expected=round(mean, 6),
                    lower=round(mean - half_band, 6),
                    upper=round(mean + half_band, 6),
                    score=0.0,
                    is_anomaly=False,
                    direction=AnomalyDirection.NORMAL,
                )
            )
            continue

        # One-step-ahead evaluation before updating state
        std = float(np.sqrt(var)) if var > _EPS else 0.0
        diff = val - mean
        if std > _EPS:
            z = diff / std
            half_band = sensitivity * std
        else:
            z = 0.0 if abs(diff) <= _EPS else (sensitivity + 1.0) * float(np.sign(diff))
            half_band = 0.0

        is_anom = abs(z) > sensitivity
        direction = (
            AnomalyDirection.HIGH
            if is_anom and z > 0
            else AnomalyDirection.LOW
            if is_anom and z < 0
            else AnomalyDirection.NORMAL
        )
        results.append(
            AnomalyPointResult(
                ts=pt.ts,
                value=val,
                expected=round(mean, 6),
                lower=round(mean - half_band, 6),
                upper=round(mean + half_band, 6),
                score=round(float(z), 4),
                is_anomaly=is_anom,
                direction=direction,
            )
        )

        # Dampen state update on anomalous points so spikes don't corrupt the baseline
        effective_alpha = alpha * 0.1 if is_anom else alpha
        prev_mean = mean
        mean = effective_alpha * val + (1.0 - effective_alpha) * mean
        var = (1.0 - effective_alpha) * (var + effective_alpha * (val - prev_mean) ** 2)

    return results


def _detect_isolation_forest(
    points: list[TimeSeriesPoint],
    contamination: float,
) -> list[AnomalyPointResult]:
    feature_names = sorted({k for pt in points if pt.metrics for k in pt.metrics})
    if not feature_names:
        feature_names = ["value"]
        matrix = np.array([[float(pt.value)] for pt in points], dtype=np.float64)
    else:
        matrix = np.array(
            [[float((pt.metrics or {}).get(f, 0.0)) for f in feature_names] for pt in points],
            dtype=np.float64,
        )

    medians = np.median(matrix, axis=0)
    mads = np.median(np.abs(matrix - medians), axis=0) * _MAD_TO_STD
    stds = np.std(matrix, axis=0)
    scales = np.where(mads > _EPS, mads, np.where(stds > _EPS, stds, 1.0))

    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=42,
    )
    preds = model.fit_predict(matrix)
    # Invert decision_function so higher score = more anomalous
    raw_scores = -model.decision_function(matrix)

    results: list[AnomalyPointResult] = []
    for i, pt in enumerate(points):
        is_anom = bool(preds[i] == -1)
        z_vec = (matrix[i] - medians) / scales
        order = np.argsort(np.abs(z_vec))[::-1][:3]
        top_features = [
            FeatureDeviation(
                feature=feature_names[idx],
                value=round(float(matrix[i, idx]), 6),
                z_score=round(float(z_vec[idx]), 4),
            )
            for idx in order
        ]
        lead_z = float(z_vec[order[0]]) if len(order) else 0.0
        direction = (
            AnomalyDirection.HIGH
            if is_anom and lead_z >= 0
            else AnomalyDirection.LOW
            if is_anom and lead_z < 0
            else AnomalyDirection.NORMAL
        )
        results.append(
            AnomalyPointResult(
                ts=pt.ts,
                value=pt.value,
                score=round(float(raw_scores[i]), 4),
                is_anomaly=is_anom,
                direction=direction,
                top_features=top_features,
            )
        )
    return results


def run_anomaly_detection(request: AnomalyDetectRequest) -> AnomalyDetectResponse:
    """Group points by entity_id, select method, enforce data guards, and score."""
    grouped: dict[str, list[TimeSeriesPoint]] = defaultdict(list)
    for pt in request.points:
        grouped[pt.entity_id or "_default"].append(pt)

    entity_results: list[EntityAnomalyResult] = []

    for entity_id, raw_points in grouped.items():
        points = sorted(raw_points, key=lambda p: p.ts)
        n = len(points)
        has_metrics = any(p.metrics for p in points)
        all_have_value = all(p.value is not None for p in points)

        method = request.method
        period = request.seasonal_period

        if method == AnomalyMethod.AUTO:
            if has_metrics and not all_have_value:
                method = AnomalyMethod.ISOLATION_FOREST
            else:
                period = period or _infer_seasonal_period(points)
                if period is not None and n >= max(2 * period, 14):
                    method = AnomalyMethod.STL_MAD
                else:
                    method = AnomalyMethod.EWMA

        if method == AnomalyMethod.STL_MAD:
            if not all_have_value:
                entity_results.append(
                    EntityAnomalyResult(
                        entity_id=entity_id,
                        status=ResultStatus.INSUFFICIENT_DATA,
                        reason="stl_mad requires scalar 'value' on every point",
                        method_used=method,
                        total_points=n,
                    )
                )
                continue
            period = period or _infer_seasonal_period(points)
            if period is None:
                entity_results.append(
                    EntityAnomalyResult(
                        entity_id=entity_id,
                        status=ResultStatus.INSUFFICIENT_DATA,
                        reason="seasonal_period could not be inferred; provide seasonal_period >= 2",
                        method_used=method,
                        total_points=n,
                    )
                )
                continue
            min_req = request.min_points or max(2 * period, 14)
            if n < min_req:
                entity_results.append(
                    EntityAnomalyResult(
                        entity_id=entity_id,
                        status=ResultStatus.INSUFFICIENT_DATA,
                        reason=f"stl_mad requires at least {min_req} points (got {n})",
                        method_used=method,
                        seasonal_period_used=period,
                        total_points=n,
                    )
                )
                continue
            scored = _detect_stl_mad(points, period=period, sensitivity=request.sensitivity)

        elif method == AnomalyMethod.EWMA:
            if not all_have_value:
                entity_results.append(
                    EntityAnomalyResult(
                        entity_id=entity_id,
                        status=ResultStatus.INSUFFICIENT_DATA,
                        reason="ewma requires scalar 'value' on every point",
                        method_used=method,
                        total_points=n,
                    )
                )
                continue
            min_req = request.min_points or 8
            if n < min_req:
                entity_results.append(
                    EntityAnomalyResult(
                        entity_id=entity_id,
                        status=ResultStatus.INSUFFICIENT_DATA,
                        reason=f"ewma requires at least {min_req} points (got {n})",
                        method_used=method,
                        total_points=n,
                    )
                )
                continue
            scored = _detect_ewma(points, alpha=request.ewma_alpha, sensitivity=request.sensitivity)

        else:  # ISOLATION_FOREST
            min_req = request.min_points or 20
            if n < min_req:
                entity_results.append(
                    EntityAnomalyResult(
                        entity_id=entity_id,
                        status=ResultStatus.INSUFFICIENT_DATA,
                        reason=f"isolation_forest requires at least {min_req} points (got {n})",
                        method_used=method,
                        total_points=n,
                    )
                )
                continue
            scored = _detect_isolation_forest(points, contamination=request.contamination)

        if request.evaluate_last_n is not None:
            scored = scored[-request.evaluate_last_n :]

        entity_results.append(
            EntityAnomalyResult(
                entity_id=entity_id,
                status=ResultStatus.OK,
                method_used=method,
                seasonal_period_used=period if method == AnomalyMethod.STL_MAD else None,
                total_points=n,
                anomaly_count=sum(1 for pt in scored if pt.is_anomaly),
                points=scored,
            )
        )

    overall = (
        ResultStatus.OK
        if any(e.status == ResultStatus.OK for e in entity_results)
        else ResultStatus.INSUFFICIENT_DATA
    )
    return AnomalyDetectResponse(status=overall, entities=entity_results)
