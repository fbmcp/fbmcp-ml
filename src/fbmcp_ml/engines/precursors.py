"""Primitive 4: Domain-agnostic sequence & precursor early-warning mining."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np

from fbmcp_ml.schemas.common import ResultStatus
from fbmcp_ml.schemas.precursors import (
    EntityEarlyWarning,
    PrecursorMineRequest,
    PrecursorMineResponse,
    PrecursorPattern,
    SequenceEvent,
)

_EPS = 1e-9


def _extract_patterns(
    window_events: list[SequenceEvent],
    max_len: int,
    anchor_ts: datetime | None = None,
) -> dict[tuple[str, ...], float | None]:
    """Extract unique 1-step and ordered 2-step patterns from a time-ordered window.

    Returns mapping pattern -> earliest lead time in seconds before anchor_ts (if anchor_ts is given).
    """
    found: dict[tuple[str, ...], float | None] = {}
    n = len(window_events)
    if n == 0:
        return found

    for i, ev_a in enumerate(window_events):
        key1 = (ev_a.event_type,)
        if key1 not in found:
            lead = (anchor_ts - ev_a.ts).total_seconds() if anchor_ts is not None else None
            found[key1] = lead

        if max_len >= 2:
            for j in range(i + 1, n):
                ev_b = window_events[j]
                if ev_b.event_type == ev_a.event_type:
                    continue
                key2 = (ev_a.event_type, ev_b.event_type)
                if key2 not in found:
                    lead = (anchor_ts - ev_b.ts).total_seconds() if anchor_ts is not None else None
                    found[key2] = lead

    return found


def run_precursor_mining(request: PrecursorMineRequest) -> PrecursorMineResponse:
    """Mine single & 2-step precursor patterns before target_event_type and optionally score live entities."""
    by_entity: dict[str, list[SequenceEvent]] = defaultdict(list)
    for ev in request.events:
        by_entity[ev.entity_id].append(ev)

    lookback = timedelta(seconds=request.lookback_seconds)
    target_type = request.target_event_type

    target_windows_count = 0
    baseline_windows_count = 0

    target_pattern_counts: dict[tuple[str, ...], int] = defaultdict(int)
    baseline_pattern_counts: dict[tuple[str, ...], int] = defaultdict(int)
    pattern_leads: dict[tuple[str, ...], list[float]] = defaultdict(list)

    for raw_events in by_entity.values():
        events = sorted(raw_events, key=lambda e: e.ts)
        target_times = [e.ts for e in events if e.event_type == target_type]
        non_target = [e for e in events if e.event_type != target_type]

        # 1. Positive windows: [t_target - lookback, t_target)
        for t_ts in target_times:
            target_windows_count += 1
            win_start = t_ts - lookback
            win_events = [e for e in non_target if win_start <= e.ts < t_ts]
            extracted = _extract_patterns(win_events, request.max_sequence_length, anchor_ts=t_ts)
            for pat, lead in extracted.items():
                target_pattern_counts[pat] += 1
                if lead is not None:
                    pattern_leads[pat].append(lead)

        # 2. Control (baseline) windows: non-overlapping buckets of length lookback outside any target window
        if not non_target:
            continue
        cursor = non_target[0].ts
        end_ts = non_target[-1].ts
        while cursor <= end_ts:
            win_end = cursor + lookback
            overlaps_target = any(
                (t_ts - lookback) < win_end and t_ts >= cursor for t_ts in target_times
            )
            if not overlaps_target:
                win_events = [e for e in non_target if cursor <= e.ts < win_end]
                if win_events:
                    baseline_windows_count += 1
                    extracted = _extract_patterns(win_events, request.max_sequence_length)
                    for pat in extracted:
                        baseline_pattern_counts[pat] += 1
            cursor = win_end

    if target_windows_count < request.min_target_occurrences:
        return PrecursorMineResponse(
            status=ResultStatus.INSUFFICIENT_DATA,
            reason=(
                f"Requires at least {request.min_target_occurrences} occurrences of "
                f"'{target_type}' (got {target_windows_count})"
            ),
            target_event_type=target_type,
            target_windows=target_windows_count,
            baseline_windows=baseline_windows_count,
        )

    if baseline_windows_count == 0:
        return PrecursorMineResponse(
            status=ResultStatus.INSUFFICIENT_DATA,
            reason="No baseline (non-target) windows available for lift comparison",
            target_event_type=target_type,
            target_windows=target_windows_count,
            baseline_windows=0,
        )

    patterns: list[PrecursorPattern] = []
    # Laplace smoothing floor for unseen baseline patterns prevents infinite lift
    baseline_floor = 1.0 / (baseline_windows_count + 1.0)

    for pat, t_occ in target_pattern_counts.items():
        if t_occ < request.min_pattern_support:
            continue
        b_occ = baseline_pattern_counts.get(pat, 0)
        t_rate = t_occ / target_windows_count
        b_rate = b_occ / baseline_windows_count
        lift = t_rate / max(b_rate, baseline_floor)
        if lift < request.min_lift:
            continue

        confidence = t_occ / (t_occ + b_occ)
        med_lead = float(np.median(pattern_leads[pat])) if pattern_leads[pat] else 0.0
        patterns.append(
            PrecursorPattern(
                sequence=list(pat),
                target_occurrences=t_occ,
                baseline_occurrences=b_occ,
                target_rate=round(t_rate, 4),
                baseline_rate=round(b_rate, 4),
                lift=round(lift, 4),
                confidence=round(confidence, 4),
                median_lead_seconds=round(med_lead, 2),
            )
        )

    patterns.sort(key=lambda p: (-(p.lift * p.target_rate), len(p.sequence)))
    patterns = patterns[: request.top_k]

    # 3. Optional live entity scoring against discovered precursors
    warnings_out: list[EntityEarlyWarning] = []
    if request.recent_events and patterns:
        pattern_lookup = {tuple(p.sequence): p for p in patterns}
        recent_by_entity: dict[str, list[SequenceEvent]] = defaultdict(list)
        for ev in request.recent_events:
            if ev.event_type != target_type:
                recent_by_entity[ev.entity_id].append(ev)

        for entity_id, raw_ev in sorted(recent_by_entity.items()):
            evs = sorted(raw_ev, key=lambda e: e.ts)
            latest_ts = evs[-1].ts
            active = [e for e in evs if (latest_ts - lookback) <= e.ts <= latest_ts]
            observed = _extract_patterns(active, request.max_sequence_length)

            matched = [pattern_lookup[pat] for pat in observed if pat in pattern_lookup]
            if not matched:
                continue

            # Noisy-OR aggregation of independent pattern confidences
            no_event_prob = 1.0
            for m in matched:
                no_event_prob *= 1.0 - min(max(m.confidence, 0.0), 0.99)
            score = 1.0 - no_event_prob
            est_lead = float(np.median([m.median_lead_seconds for m in matched]))

            warnings_out.append(
                EntityEarlyWarning(
                    entity_id=entity_id,
                    warning_score=round(score, 4),
                    matched_patterns=[m.sequence for m in matched],
                    estimated_lead_seconds=round(est_lead, 2),
                )
            )
        warnings_out.sort(key=lambda w: -w.warning_score)

    return PrecursorMineResponse(
        status=ResultStatus.OK,
        target_event_type=target_type,
        target_windows=target_windows_count,
        baseline_windows=baseline_windows_count,
        patterns=patterns,
        warnings=warnings_out,
    )
