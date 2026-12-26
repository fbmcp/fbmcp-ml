"""Schemas for Primitive 5: Time-Series Forecasting & Pace (asof) Projection."""

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field

from fbmcp_ml.schemas.common import ResultStatus


class ForecastMethod(StrEnum):
    AUTO = "auto"
    ETS = "ets"
    THETA = "theta"
    LINEAR = "linear"


class ForecastPointInput(BaseModel):
    ts: datetime
    value: float
    entity_id: str | None = None


class ForecastPredictRequest(BaseModel):
    points: list[ForecastPointInput] = Field(..., min_length=1)
    horizon: int = Field(default=7, ge=1, le=365, description="Number of future steps to forecast")
    method: ForecastMethod = Field(default=ForecastMethod.AUTO)
    seasonal_period: int | None = Field(
        default=None,
        ge=2,
        description="Optional seasonal period (auto-inferred for hourly=24 / daily=7)",
    )
    non_negative: bool = Field(
        default=False,
        description="Clamp predicted point and interval bounds to >= 0 (useful for counts/revenue)",
    )
    min_points: int | None = Field(default=None, ge=4)


class ForecastStep(BaseModel):
    ts: datetime
    p10: float
    p50: float
    p90: float


class EntityForecastResult(BaseModel):
    entity_id: str
    status: ResultStatus
    reason: str | None = None
    method_used: ForecastMethod | None = None
    seasonal_period_used: int | None = None
    history_points: int
    backtest_mae: float | None = None
    backtest_mape: float | None = None
    forecast: list[ForecastStep] = Field(default_factory=list)


class ForecastPredictResponse(BaseModel):
    status: ResultStatus
    entities: list[EntityForecastResult]


# --- Generic Pace / Pickup (asof) Forecasting ---


class HistoricalPacePoint(BaseModel):
    target_id: str = Field(
        ..., description="Completed target identifier (e.g. stay date, cohort, period)"
    )
    lead_offset: int = Field(
        ..., ge=0, description="Steps remaining until target completion (0 = final value)"
    )
    value: float = Field(..., ge=0.0)


class CurrentPacePoint(BaseModel):
    target_id: str = Field(..., description="In-progress target identifier to project to lead 0")
    lead_offset: int = Field(..., ge=1, description="Current steps remaining until completion")
    current_value: float = Field(..., ge=0.0)


class PaceForecastRequest(BaseModel):
    history: list[HistoricalPacePoint] = Field(..., min_length=1)
    current: list[CurrentPacePoint] = Field(..., min_length=1)
    min_history_targets: int = Field(
        default=5,
        ge=3,
        description="Minimum completed historical targets required at a lead_offset",
    )


class PaceTargetForecast(BaseModel):
    target_id: str
    status: ResultStatus
    reason: str | None = None
    lead_offset: int
    current_value: float
    projected_p10: float | None = None
    projected_p50: float | None = None
    projected_p90: float | None = None
    typical_completion_ratio: float | None = None
    matched_history_count: int = 0


class PaceForecastResponse(BaseModel):
    status: ResultStatus
    targets: list[PaceTargetForecast]
