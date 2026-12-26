"""Schemas for Primitive 4: Sequence & Precursor Early-Warning Mining."""

from datetime import datetime

from pydantic import BaseModel, Field

from fbmcp_ml.schemas.common import ResultStatus


class SequenceEvent(BaseModel):
    entity_id: str = Field(..., min_length=1)
    ts: datetime
    event_type: str = Field(..., min_length=1)


class PrecursorMineRequest(BaseModel):
    events: list[SequenceEvent] = Field(..., min_length=1)
    target_event_type: str = Field(
        ..., min_length=1, description="Event type to predict/explain (e.g. outage, cancel, fail)"
    )
    lookback_seconds: float = Field(
        default=14_400.0,
        gt=0.0,
        description="Lookback window before each target event (default: 4 hours = 14400s)",
    )
    max_sequence_length: int = Field(
        default=2,
        ge=1,
        le=2,
        description="1 = single precursor events, 2 = single + ordered 2-step sequences (A -> B)",
    )
    min_target_occurrences: int = Field(
        default=5, ge=2, description="Minimum target events required in history"
    )
    min_pattern_support: int = Field(
        default=3, ge=2, description="Minimum target windows containing a precursor pattern"
    )
    min_lift: float = Field(
        default=1.5, gt=1.0, description="Minimum lift (target_rate / baseline_rate) to report"
    )
    top_k: int = Field(default=15, ge=1, le=100)
    recent_events: list[SequenceEvent] = Field(
        default_factory=list,
        description="Optional live/recent entity events to score against discovered precursors",
    )


class PrecursorPattern(BaseModel):
    sequence: list[str] = Field(
        ..., description="Ordered event types preceding the target (length 1 or 2)"
    )
    target_occurrences: int
    baseline_occurrences: int
    target_rate: float
    baseline_rate: float
    lift: float
    confidence: float = Field(
        ..., description="Empirical P(target | pattern observed in window)"
    )
    median_lead_seconds: float


class EntityEarlyWarning(BaseModel):
    entity_id: str
    warning_score: float = Field(..., ge=0.0, le=1.0)
    matched_patterns: list[list[str]]
    estimated_lead_seconds: float | None = None


class PrecursorMineResponse(BaseModel):
    status: ResultStatus
    reason: str | None = None
    target_event_type: str
    target_windows: int
    baseline_windows: int
    patterns: list[PrecursorPattern] = Field(default_factory=list)
    warnings: list[EntityEarlyWarning] = Field(default_factory=list)
