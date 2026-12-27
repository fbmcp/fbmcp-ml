"""Schemas for Primitive 2: Dimension Attribution & Lift Analysis."""

from pydantic import BaseModel, Field

from fbmcp_ml.schemas.common import ResultStatus


class DimensionSlice(BaseModel):
    dimensions: dict[str, str] = Field(
        ..., min_length=1, description="Dimension key-value pairs for this aggregated slice"
    )
    value: float = Field(..., ge=0.0, description="Aggregated non-negative count or metric sum")


class AttributionExplainRequest(BaseModel):
    baseline: list[DimensionSlice] = Field(
        default_factory=list, description="Aggregated slices for the baseline period"
    )
    current: list[DimensionSlice] = Field(
        default_factory=list, description="Aggregated slices for the current/target period"
    )
    baseline_scale: float = Field(
        default=1.0,
        gt=0.0,
        description="Optional multiplier applied to baseline values (e.g. 1/14 for 14-day totals vs 1-day current)",
    )
    max_combination_size: int = Field(
        default=2,
        ge=1,
        le=3,
        description="Maximum number of dimensions combined in a single driver (1 = single dims, 2 = pairs, 3 = triples)",
    )
    min_support: float = Field(
        default=5.0,
        ge=0.0,
        description="Minimum max(baseline, current) value required for a slice to be reported as a driver",
    )
    top_k: int = Field(default=10, ge=1, le=100, description="Maximum number of drivers to return")
    deduplicate_redundant: bool = Field(
        default=True,
        description="Skip higher-order combinations that add no lift over a simpler parent slice",
    )


class AttributionDriver(BaseModel):
    dimensions: dict[str, str]
    combination_size: int
    baseline_value: float
    current_value: float
    delta: float
    delta_share: float = Field(
        ...,
        description="Fraction of total_delta explained by this slice (can exceed 1.0 if other slices offset)",
    )
    baseline_share: float
    current_share: float
    lift: float | None = Field(
        default=None, description="current_value / baseline_value (null when baseline_value == 0)"
    )
    share_lift: float | None = Field(
        default=None, description="current_share / baseline_share (null when baseline_share == 0)"
    )
    is_new: bool = Field(default=False, description="True when slice did not appear in baseline")
    score: float = Field(..., description="Composite ranking score combining delta_share and shift")


class AttributionExplainResponse(BaseModel):
    status: ResultStatus
    reason: str | None = None
    baseline_total: float
    current_total: float
    total_delta: float
    relative_change: float | None = None
    drivers: list[AttributionDriver] = Field(default_factory=list)
