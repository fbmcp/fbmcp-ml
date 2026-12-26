"""Primitive 5: Time-series forecasting (ETS, Theta, Linear) and generic pace/asof projection."""

from __future__ import annotations

import logging
import warnings
from collections import defaultdict
from datetime import timedelta

import numpy as np
from statsmodels.tsa.forecasting.theta import ThetaModel
from statsmodels.tsa.holtwinters import ExponentialSmoothing

logger = logging.getLogger(__name__)

from fbmcp_ml.schemas.common import ResultStatus
from fbmcp_ml.schemas.forecast import (
    EntityForecastResult,
    ForecastMethod,
    ForecastPointInput,
    ForecastPredictRequest,
    ForecastPredictResponse,
    ForecastStep,
    PaceForecastRequest,
    PaceForecastResponse,
    PaceTargetForecast,
)

_EPS = 1e-9
_Z_80 = 1.28155  # 10th / 90th percentile of standard normal


def _infer_step_and_period(points: list[ForecastPointInput]) -> tuple[float, int | None]:
    deltas = [
        (points[i].ts - points[i - 1].ts).total_seconds()
        for i in range(1, len(points))
        if points[i].ts > points[i - 1].ts
    ]
    if not deltas:
        return 3600.0, None
    step = float(np.median(deltas))
    period: int | None = None
    if 3000 <= step <= 4200 and len(points) >= 48:
        period = 24
    elif 79200 <= step <= 93600 and len(points) >= 14:
        period = 7
    return step, period


def _fit_forecast(
    values: np.ndarray,
    horizon: int,
    method: ForecastMethod,
    period: int | None,
) -> tuple[np.ndarray, float]:
    """Fit a univariate forecaster and return (point_forecast, residual_std)."""
    n = len(values)

    if method == ForecastMethod.ETS:
        use_seasonal = period is not None and n >= 2 * period
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ExponentialSmoothing(
                values,
                trend="add",
                damped_trend=True,
                seasonal="add" if use_seasonal else None,
                seasonal_periods=period if use_seasonal else None,
                initialization_method="estimated",
            ).fit(optimized=True)
        preds = np.asarray(model.forecast(horizon), dtype=np.float64)
        resid_std = float(np.std(model.resid)) if len(model.resid) > 1 else 0.0
        return preds, resid_std

    if method == ForecastMethod.THETA:
        theta_period = period if (period is not None and n >= 2 * period) else 1
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ThetaModel(
                values,
                period=theta_period,
                deseasonalize=theta_period > 1,
                method="additive",
            ).fit()
        preds = np.asarray(model.forecast(horizon), dtype=np.float64)
        # Estimate one-step residual dispersion via simple differences
        diffs = np.diff(values)
        resid_std = float(np.std(diffs)) / np.sqrt(2.0) if len(diffs) > 1 else 0.0
        return preds, resid_std

    # LINEAR fallback (with optional seasonal phase averages)
    x = np.arange(n, dtype=np.float64)
    slope, intercept = np.polyfit(x, values, 1)
    trend = intercept + slope * x
    detrended = values - trend

    seasonal_pattern = np.zeros(period, dtype=np.float64) if period else None
    if seasonal_pattern is not None and period is not None and n >= 2 * period:
        for phase in range(period):
            seasonal_pattern[phase] = float(np.mean(detrended[phase::period]))
        fitted = trend + np.array([seasonal_pattern[i % period] for i in range(n)])
    else:
        seasonal_pattern = None
        fitted = trend

    resid_std = float(np.std(values - fitted))
    future_x = np.arange(n, n + horizon, dtype=np.float64)
    preds = intercept + slope * future_x
    if seasonal_pattern is not None and period is not None:
        preds = preds + np.array([seasonal_pattern[int(i) % period] for i in future_x])
    return preds, resid_std


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    mask = np.abs(y_true) > _EPS
    if not np.any(mask):
        return None
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])))


def run_forecast_predict(request: ForecastPredictRequest) -> ForecastPredictResponse:
    """Group series by entity_id, backtest/select forecaster, and project p10/p50/p90 bands."""
    grouped: dict[str, list[ForecastPointInput]] = defaultdict(list)
    for pt in request.points:
        grouped[pt.entity_id or "_default"].append(pt)

    entity_results: list[EntityForecastResult] = []

    for entity_id, raw_points in grouped.items():
        points = sorted(raw_points, key=lambda p: p.ts)
        n = len(points)
        min_req = request.min_points or 10

        if n < min_req:
            entity_results.append(
                EntityForecastResult(
                    entity_id=entity_id,
                    status=ResultStatus.INSUFFICIENT_DATA,
                    reason=f"Forecast requires at least {min_req} history points (got {n})",
                    history_points=n,
                )
            )
            continue

        step_seconds, inferred_period = _infer_step_and_period(points)
        period = request.seasonal_period or inferred_period
        values = np.array([float(p.value) for p in points], dtype=np.float64)

        candidates = (
            [ForecastMethod.ETS, ForecastMethod.THETA, ForecastMethod.LINEAR]
            if request.method == ForecastMethod.AUTO
            else [request.method]
        )

        # Chronological holdout backtest for model selection & error calibration
        bt_len = min(request.horizon, max(3, n // 5))
        can_backtest = (n - bt_len) >= max(6, (2 * period) if period else 6)

        best_method = candidates[0]
        best_mae: float | None = None
        best_mape: float | None = None
        bt_resid_std: float | None = None

        if can_backtest:
            train_vals = values[:-bt_len]
            val_vals = values[-bt_len:]
            scored_candidates: list[tuple[ForecastMethod, float, float | None, float]] = []
            for cand in candidates:
                try:
                    bt_preds, _ = _fit_forecast(train_vals, bt_len, cand, period)
                    if not np.all(np.isfinite(bt_preds)):
                        continue
                    err_mae = _mae(val_vals, bt_preds)
                    err_mape = _mape(val_vals, bt_preds)
                    err_std = float(np.std(val_vals - bt_preds))
                    scored_candidates.append((cand, err_mae, err_mape, err_std))
                except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                    logger.debug("Forecast candidate %s failed during backtest: %s", cand, exc)
                    continue

            if scored_candidates:
                scored_candidates.sort(key=lambda item: item[1])
                best_method, best_mae, best_mape, bt_resid_std = scored_candidates[0]

        # Refit winning method on full history
        try:
            preds, fit_std = _fit_forecast(values, request.horizon, best_method, period)
            if not np.all(np.isfinite(preds)):
                raise ValueError("Non-finite forecast output")
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            logger.debug("Forecast method %s failed, falling back to linear: %s", best_method, exc)
            best_method = ForecastMethod.LINEAR
            preds, fit_std = _fit_forecast(values, request.horizon, best_method, period)

        sigma = max(fit_std, bt_resid_std or 0.0)
        last_ts = points[-1].ts
        steps: list[ForecastStep] = []
        for h in range(1, request.horizon + 1):
            p50 = float(preds[h - 1])
            half_width = _Z_80 * sigma * float(np.sqrt(h))
            p10 = p50 - half_width
            p90 = p50 + half_width
            if request.non_negative:
                p10 = max(0.0, p10)
                p50 = max(0.0, p50)
                p90 = max(0.0, p90)
            steps.append(
                ForecastStep(
                    ts=last_ts + timedelta(seconds=step_seconds * h),
                    p10=round(p10, 4),
                    p50=round(p50, 4),
                    p90=round(p90, 4),
                )
            )

        entity_results.append(
            EntityForecastResult(
                entity_id=entity_id,
                status=ResultStatus.OK,
                method_used=best_method,
                seasonal_period_used=period,
                history_points=n,
                backtest_mae=round(best_mae, 4) if best_mae is not None else None,
                backtest_mape=round(best_mape, 4) if best_mape is not None else None,
                forecast=steps,
            )
        )

    overall = (
        ResultStatus.OK
        if any(e.status == ResultStatus.OK for e in entity_results)
        else ResultStatus.INSUFFICIENT_DATA
    )
    return ForecastPredictResponse(status=overall, entities=entity_results)


def run_pace_forecast(request: PaceForecastRequest) -> PaceForecastResponse:
    """Project in-progress targets to lead_offset=0 using historical completion curves."""
    by_target: dict[str, dict[int, float]] = defaultdict(dict)
    for pt in request.history:
        by_target[pt.target_id][pt.lead_offset] = pt.value

    # Only completed targets (those with lead_offset == 0) can anchor pickup curves
    completed = {tid: offsets for tid, offsets in by_target.items() if 0 in offsets}

    results: list[PaceTargetForecast] = []
    for cur in request.current:
        lead = cur.lead_offset
        pairs = [
            (offsets[lead], offsets[0])
            for offsets in completed.values()
            if lead in offsets
        ]
        if len(pairs) < request.min_history_targets:
            results.append(
                PaceTargetForecast(
                    target_id=cur.target_id,
                    status=ResultStatus.INSUFFICIENT_DATA,
                    reason=(
                        f"Requires at least {request.min_history_targets} completed targets "
                        f"at lead_offset={lead} (got {len(pairs)})"
                    ),
                    lead_offset=lead,
                    current_value=cur.current_value,
                    matched_history_count=len(pairs),
                )
            )
            continue

        at_lead = np.array([p[0] for p in pairs], dtype=np.float64)
        finals = np.array([p[1] for p in pairs], dtype=np.float64)

        valid_ratios = [
            at_l / fin for at_l, fin in pairs if fin > _EPS
        ]
        typical_ratio = float(np.median(valid_ratios)) if valid_ratios else None

        # Use multiplicative pickup when current_value > 0 and historical at_lead > 0
        pos_mask = at_lead > _EPS
        if cur.current_value > _EPS and int(np.sum(pos_mask)) >= request.min_history_targets:
            multipliers = finals[pos_mask] / at_lead[pos_mask]
            projected = cur.current_value * multipliers
        else:
            additives = finals - at_lead
            projected = np.maximum(0.0, cur.current_value + additives)

        p10, p50, p90 = np.percentile(projected, [10, 50, 90])
        results.append(
            PaceTargetForecast(
                target_id=cur.target_id,
                status=ResultStatus.OK,
                lead_offset=lead,
                current_value=cur.current_value,
                projected_p10=round(float(p10), 4),
                projected_p50=round(float(p50), 4),
                projected_p90=round(float(p90), 4),
                typical_completion_ratio=round(typical_ratio, 4) if typical_ratio is not None else None,
                matched_history_count=len(pairs),
            )
        )

    overall = (
        ResultStatus.OK
        if any(t.status == ResultStatus.OK for t in results)
        else ResultStatus.INSUFFICIENT_DATA
    )
    return PaceForecastResponse(status=overall, targets=results)
