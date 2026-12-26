"""Schemas for Primitive 3: Supervised Entity Risk / Propensity Scoring & Drift."""

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from fbmcp_ml.schemas.common import ResultStatus


class ModelAlgorithm(StrEnum):
    AUTO = "auto"
    LOGISTIC = "logistic"
    GBDT = "gbdt"


class RiskBand(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class TrainingRow(BaseModel):
    entity_id: str = Field(..., min_length=1, description="Entity identifier")
    ts: datetime = Field(
        ..., description="Observation timestamp used for chronological train/test splitting"
    )
    features: dict[str, float | int | str | bool | None] = Field(
        ..., min_length=1, description="Generic numeric, boolean, or categorical feature map"
    )
    label: int = Field(..., ge=0, le=1, description="Binary historical outcome (0 or 1)")


class ModelTrainRequest(BaseModel):
    model_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Caller-assigned stable identifier (e.g. 'monitoring.terminal-risk' or 'hotels.cancel-risk')",
    )
    rows: list[TrainingRow] = Field(..., min_length=1)
    algorithm: ModelAlgorithm = Field(
        default=ModelAlgorithm.AUTO,
        description="'auto' evaluates logistic and gbdt chronologically and selects the best",
    )
    validation_fraction: float = Field(
        default=0.2,
        gt=0.05,
        lt=0.5,
        description="Fraction of newest rows held out chronologically for validation",
    )
    min_rows: int = Field(default=60, ge=20, description="Minimum total rows required to train")
    min_positives: int = Field(
        default=10, ge=3, description="Minimum positive labels required to train"
    )
    min_auc: float = Field(
        default=0.55,
        ge=0.5,
        le=0.99,
        description="Minimum validation ROC-AUC required to activate the trained model",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional opaque caller metadata (e.g. workflow_id, vertical, preset)",
    )


class ModelMetrics(BaseModel):
    roc_auc: float
    pr_auc: float
    brier_score: float
    positive_rate_train: float
    positive_rate_val: float
    train_rows: int
    val_rows: int


class FeatureStat(BaseModel):
    name: str
    kind: str  # "numeric" | "categorical"
    importance: float
    # Numeric baseline stats (used for drift detection & imputation)
    mean: float | None = None
    std: float | None = None
    median: float | None = None
    # Categorical baseline stats
    top_categories: dict[str, float] | None = None


class ModelSummary(BaseModel):
    model_id: str
    version: int
    algorithm_used: ModelAlgorithm
    trained_at: datetime
    schema_hash: str
    feature_names: list[str]
    metrics: ModelMetrics
    feature_stats: list[FeatureStat]
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModelTrainResponse(BaseModel):
    status: ResultStatus
    reason: str | None = None
    model: ModelSummary | None = None


class ScoringRow(BaseModel):
    entity_id: str = Field(..., min_length=1)
    features: dict[str, float | int | str | bool | None] = Field(..., min_length=1)


class ModelScoreRequest(BaseModel):
    rows: list[ScoringRow] = Field(..., min_length=1)
    top_reasons: int = Field(
        default=3, ge=0, le=10, description="Number of top contributing features per entity"
    )
    high_threshold: float = Field(default=0.7, gt=0.0, lt=1.0)
    medium_threshold: float = Field(default=0.4, gt=0.0, lt=1.0)


class FeatureContribution(BaseModel):
    feature: str
    value: float | int | str | bool | None = None
    impact: float = Field(
        ...,
        description="Signed probability impact vs. baseline (+ increases risk, - decreases risk)",
    )


class EntityScoreResult(BaseModel):
    entity_id: str
    score: float = Field(..., ge=0.0, le=1.0)
    risk_band: RiskBand
    reasons: list[FeatureContribution] = Field(default_factory=list)


class ModelScoreResponse(BaseModel):
    status: ResultStatus
    model_id: str
    version: int
    schema_warnings: list[str] = Field(default_factory=list)
    scores: list[EntityScoreResult]


class DriftCheckRequest(BaseModel):
    rows: list[ScoringRow] = Field(..., min_length=1)
    z_threshold: float = Field(
        default=0.5,
        gt=0.0,
        description="Mean-shift threshold (in training std units) for flagging numeric feature drift",
    )
    tvd_threshold: float = Field(
        default=0.2,
        gt=0.0,
        le=1.0,
        description="Total variation distance threshold for flagging categorical feature drift",
    )


class FeatureDrift(BaseModel):
    feature: str
    kind: str
    metric_name: str  # "mean_shift_std" | "total_variation_distance"
    drift_value: float
    is_drifted: bool


class DriftCheckResponse(BaseModel):
    status: ResultStatus
    reason: str | None = None
    model_id: str
    version: int
    sample_size: int
    drifted_feature_count: int
    overall_drifted: bool
    features: list[FeatureDrift] = Field(default_factory=list)


class ModelListResponse(BaseModel):
    models: list[ModelSummary]
