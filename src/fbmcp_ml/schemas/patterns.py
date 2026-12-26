"""Pydantic schemas for /v1/patterns/cluster."""

from __future__ import annotations

from pydantic import BaseModel, Field


class LogLineItem(BaseModel):
    ts: str | None = None
    message: str
    source: str | None = None


class PatternClusterRequest(BaseModel):
    lines: list[LogLineItem] = Field(default_factory=list)
    baseline_lines: list[LogLineItem] = Field(default_factory=list)
    max_clusters: int = Field(default=50, ge=1, le=200)
    similarity: float = Field(default=0.5, ge=0.1, le=1.0)


class PatternClusterItem(BaseModel):
    id: str
    template: str
    count: int
    share: float
    baseline_count: int
    lift: float | None = None
    is_new: bool
    sample: str
    sources: list[str] = Field(default_factory=list)
    buckets: list[int] = Field(default_factory=list)


class PatternClusterResponse(BaseModel):
    total_lines: int
    clusters: list[PatternClusterItem] = Field(default_factory=list)
