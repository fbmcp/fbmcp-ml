"""Schemas for Primitive 1: Seasonality-Aware Anomaly Detection."""

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field, model_validator

from fbmcp_ml.schemas.common import ResultStatus


class AnomalyMethod(StrEnum):
    AUTO = "auto"
    STL_MAD = "stl_mad"
    EWMA = "ewma"
    ISOLATION_FOREST = "isolation_forest"


class AnomalyDirection(StrEnum):
    HIGH = "high"
    LOW = "low"
    NORMAL = "normal"


class TimeSeriesPoint(BaseModel):
    ts: datetime = Field(..., description="Timestamp of the observation (ISO-8601)")
    value: float | None = Field(
        default=None, description="Scalar metric value for univariate methods (stl_mad, ewma)"
    )
    metrics: dict[str, float] | None = Field(
        default=None, description="Named numeric metrics for multivariate isolation_forest"
    )
    entity_id: str | None = Field(
        default=None,
        description="Optional entity identifier; points with the same entity_id are analyzed together",
    )

    @model_validator(mode="after")
    def _validate_payload(self) -> "TimeSeriesPoint":
        if self.value is None and not self.metrics:
            raise ValueError("Each point must provide either 'value' or non-empty 'metrics'")
        return self


class AnomalyDetectRequest(BaseModel):
    points: list[TimeSeriesPoint] = Field(..., min_length=1)
    method: AnomalyMethod = Field(
        default=AnomalyMethod.AUTO,
        description="Detection algorithm; 'auto' picks stl_mad, ewma, or isolation_forest",
    )
    seasonal_period: int | None = Field(
        default=None,
        ge=2,
        description="Seasonal cycle length in samples (e.g. 24 for hourly/day, 7 for daily/week)",
    )
    sensitivity: float = Field(
        default=3.5,
        gt=0.5,
        le=20.0,
        description="Threshold in robust z-score units for stl_mad/ewma (lower = more sensitive)",
    )
    ewma_alpha: float = Field(
        default=0.2, gt=0.01, lt=1.0, description="Smoothing factor for ewma"
    )
    contamination: float = Field(
        default=0.05,
        gt=0.0,
        le=0.5,
        description="Expected anomaly proportion for isolation_forest",
    )
    min_points: int | None = Field(
        default=None,
        ge=4,
        description="Override minimum observations required per entity",
    )
    evaluate_last_n: int | None = Field(
        default=None,
        ge=1,
        description="If set, return only the last N scored points per entity after fitting on all points",
    )


class FeatureDeviation(BaseModel):
    feature: str
    value: float
    z_score: float


class AnomalyPointResult(BaseModel):
    ts: datetime
    value: float | None = None
    expected: float | None = None
    lower: float | None = None
    upper: float | None = None
    seasonal: float | None = None
    trend: float | None = None
    score: float = Field(..., description="Anomaly score (robust z-score or normalized IF score)")
    is_anomaly: bool
    direction: AnomalyDirection
    top_features: list[FeatureDeviation] = Field(default_factory=list)


class EntityAnomalyResult(BaseModel):
    entity_id: str
    status: ResultStatus
    reason: str | None = None
    method_used: AnomalyMethod | None = None
    seasonal_period_used: int | None = None
    total_points: int
    anomaly_count: int = 0
    points: list[AnomalyPointResult] = Field(default_factory=list)


class AnomalyDetectResponse(BaseModel):
    status: ResultStatus
    entities: list[EntityAnomalyResult]
