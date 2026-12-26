"""Primitive 2: Dimension attribution, delta-share, and multi-dimension lift analysis."""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import combinations

from fbmcp_ml.schemas.attribution import (
    AttributionDriver,
    AttributionExplainRequest,
    AttributionExplainResponse,
    DimensionSlice,
)
from fbmcp_ml.schemas.common import ResultStatus

_EPS = 1e-9


def _aggregate_combinations(
    slices: list[DimensionSlice],
    max_size: int,
    scale: float = 1.0,
) -> dict[tuple[tuple[str, str], ...], float]:
    totals: dict[tuple[tuple[str, str], ...], float] = defaultdict(float)
    for row in slices:
        scaled = row.value * scale
        if scaled <= 0.0:
            continue
        items = sorted(row.dimensions.items())
        limit = min(max_size, len(items))
        for k in range(1, limit + 1):
            for combo in combinations(items, k):
                totals[combo] += scaled
    return totals


def _is_redundant(
    combo: tuple[tuple[str, str], ...],
    delta: float,
    lift: float | None,
    accepted: list[tuple[tuple[tuple[str, str], ...], float, float | None]],
) -> bool:
    """Suppress a higher-order combo if a simpler parent slice explains virtually the same delta with similar lift."""
    combo_set = set(combo)
    for parent_combo, parent_delta, parent_lift in accepted:
        if len(parent_combo) >= len(combo):
            continue
        if not set(parent_combo).issubset(combo_set):
            continue
        same_delta = abs(delta - parent_delta) <= 0.05 * max(abs(parent_delta), _EPS)
        if not same_delta:
            continue
        if lift is not None and parent_lift is not None and lift > parent_lift * 1.15:
            continue
        return True
    return False


def run_attribution_explain(request: AttributionExplainRequest) -> AttributionExplainResponse:
    """Rank single and multi-dimension slices that explain the change from baseline to current."""
    baseline_total = sum(s.value * request.baseline_scale for s in request.baseline)
    current_total = sum(s.value for s in request.current)
    total_delta = current_total - baseline_total
    relative_change = (total_delta / baseline_total) if baseline_total > _EPS else None

    if baseline_total <= _EPS and current_total <= _EPS:
        return AttributionExplainResponse(
            status=ResultStatus.INSUFFICIENT_DATA,
            reason="Both baseline and current totals are zero",
            baseline_total=0.0,
            current_total=0.0,
            total_delta=0.0,
            relative_change=None,
        )

    if abs(total_delta) <= _EPS:
        return AttributionExplainResponse(
            status=ResultStatus.OK,
            reason="No net change between baseline and current totals",
            baseline_total=round(baseline_total, 6),
            current_total=round(current_total, 6),
            total_delta=0.0,
            relative_change=0.0 if relative_change is not None else None,
            drivers=[],
        )

    base_map = _aggregate_combinations(
        request.baseline,
        max_size=request.max_combination_size,
        scale=request.baseline_scale,
    )
    curr_map = _aggregate_combinations(
        request.current,
        max_size=request.max_combination_size,
        scale=1.0,
    )

    all_keys = set(base_map.keys()) | set(curr_map.keys())
    candidates: list[tuple[tuple[tuple[str, str], ...], AttributionDriver]] = []

    for combo in all_keys:
        b_val = base_map.get(combo, 0.0)
        c_val = curr_map.get(combo, 0.0)
        if max(b_val, c_val) < request.min_support:
            continue

        delta = c_val - b_val
        delta_share = delta / total_delta
        # Only rank slices moving in the same direction as the overall change
        if delta_share <= 0.0:
            continue

        b_share = (b_val / baseline_total) if baseline_total > _EPS else 0.0
        c_share = (c_val / current_total) if current_total > _EPS else 0.0
        is_new = b_val <= _EPS and c_val > _EPS

        lift = (c_val / b_val) if b_val > _EPS else None
        share_lift = (c_share / b_share) if b_share > _EPS else None

        # Composite score: combines share of total delta with magnitude of disproportionate shift.
        # Slightly prefers simpler explanations when delta_share and lift are tied.
        if share_lift is not None and share_lift > _EPS:
            shift_factor = 1.0 + abs(math.log(share_lift))
        elif is_new:
            shift_factor = 2.0
        else:
            shift_factor = 1.0

        simplicity_weight = 1.0 - 0.03 * (len(combo) - 1)
        score = delta_share * shift_factor * simplicity_weight

        driver = AttributionDriver(
            dimensions=dict(combo),
            combination_size=len(combo),
            baseline_value=round(b_val, 6),
            current_value=round(c_val, 6),
            delta=round(delta, 6),
            delta_share=round(delta_share, 4),
            baseline_share=round(b_share, 4),
            current_share=round(c_share, 4),
            lift=round(lift, 4) if lift is not None else None,
            share_lift=round(share_lift, 4) if share_lift is not None else None,
            is_new=is_new,
            score=round(score, 4),
        )
        candidates.append((combo, driver))

    if not candidates:
        return AttributionExplainResponse(
            status=ResultStatus.INSUFFICIENT_DATA,
            reason=f"No dimension slices met min_support={request.min_support} in the direction of change",
            baseline_total=round(baseline_total, 6),
            current_total=round(current_total, 6),
            total_delta=round(total_delta, 6),
            relative_change=round(relative_change, 4) if relative_change is not None else None,
        )

    # Sort by score descending, then simpler combinations first
    candidates.sort(key=lambda item: (-item[1].score, item[1].combination_size))

    selected: list[AttributionDriver] = []
    accepted_meta: list[tuple[tuple[tuple[str, str], ...], float, float | None]] = []

    for combo, driver in candidates:
        if request.deduplicate_redundant and _is_redundant(
            combo, driver.delta, driver.lift, accepted_meta
        ):
            continue
        selected.append(driver)
        accepted_meta.append((combo, driver.delta, driver.lift))
        if len(selected) >= request.top_k:
            break

    return AttributionExplainResponse(
        status=ResultStatus.OK,
        baseline_total=round(baseline_total, 6),
        current_total=round(current_total, 6),
        total_delta=round(total_delta, 6),
        relative_change=round(relative_change, 4) if relative_change is not None else None,
        drivers=selected,
    )
