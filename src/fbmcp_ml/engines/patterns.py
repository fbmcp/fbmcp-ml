"""CPU-only Drain-style log template clustering engine."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime

from fbmcp_ml.schemas.patterns import (
    LogLineItem,
    PatternClusterItem,
    PatternClusterRequest,
    PatternClusterResponse,
)

_MASK_RULES: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
        ),
        "<UUID>",
    ),
    (
        re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"),
        "<TS>",
    ),
    (re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b"), "<IP>"),
    (re.compile(r"\b0x[0-9a-fA-F]+\b"), "<HEX>"),
    (re.compile(r"\b[0-9a-fA-F]{16,}\b"), "<HEX>"),
    (re.compile(r"https?://\S+"), "<URL>"),
    (re.compile(r"(?<![A-Za-z0-9_])(?:/[A-Za-z0-9._-]+){2,}"), "<PATH>"),
    (re.compile(r"\b-?\d+(?:\.\d+)?(?:ms|s|us|ns|kb|mb|gb|%)?\b", re.IGNORECASE), "<NUM>"),
]

_WILDCARD = "<*>"
_SPARK_BUCKETS = 12


def mask_message(message: str) -> str:
    text = message.strip()
    for pattern, repl in _MASK_RULES:
        text = pattern.sub(repl, text)
    return text


def tokenize(masked: str) -> list[str]:
    return [tok for tok in masked.split() if tok]


def _is_placeholder(tok: str) -> bool:
    return tok.startswith("<") and tok.endswith(">")


def _parse_ts(raw: str | None) -> float | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw).timestamp()
    except ValueError:
        return None


@dataclass
class _Cluster:
    tokens: list[str]
    count: int = 0
    sample: str = ""
    sources: set[str] = field(default_factory=set)
    timestamps: list[float] = field(default_factory=list)


class _DrainTree:
    """Fixed-depth prefix tree grouping log token sequences by length and leading tokens."""

    def __init__(self, similarity: float = 0.5) -> None:
        self.similarity = similarity
        self._buckets: dict[tuple[int, str, str], list[_Cluster]] = {}

    def _key(self, tokens: list[str]) -> tuple[int, str, str]:
        t0 = _WILDCARD if not tokens or _is_placeholder(tokens[0]) else tokens[0]
        t1 = _WILDCARD if len(tokens) < 2 or _is_placeholder(tokens[1]) else tokens[1]
        return (len(tokens), t0, t1)

    def add(self, item: LogLineItem) -> _Cluster:
        masked = mask_message(item.message)
        tokens = tokenize(masked)
        if not tokens:
            tokens = ["<EMPTY>"]
        key = self._key(tokens)
        group = self._buckets.setdefault(key, [])

        best: _Cluster | None = None
        best_sim = -1.0
        for cl in group:
            sim = _token_similarity(cl.tokens, tokens)
            if sim >= self.similarity and sim > best_sim:
                best = cl
                best_sim = sim

        if best is None:
            best = _Cluster(tokens=list(tokens), sample=item.message.strip())
            group.append(best)
        else:
            for i, (a, b) in enumerate(zip(best.tokens, tokens, strict=False)):
                if a != b:
                    best.tokens[i] = _WILDCARD

        best.count += 1
        if item.source:
            best.sources.add(item.source)
        ts = _parse_ts(item.ts)
        if ts is not None:
            best.timestamps.append(ts)
        return best

    def match_template(self, message: str) -> str | None:
        tokens = tokenize(mask_message(message)) or ["<EMPTY>"]
        group = self._buckets.get(self._key(tokens))
        if not group:
            return None
        best: _Cluster | None = None
        best_sim = -1.0
        for cl in group:
            sim = _token_similarity(cl.tokens, tokens)
            if sim >= self.similarity and sim > best_sim:
                best = cl
                best_sim = sim
        return " ".join(best.tokens) if best is not None else None

    def clusters(self) -> list[_Cluster]:
        out: list[_Cluster] = []
        for group in self._buckets.values():
            out.extend(group)
        return out


def _token_similarity(template: list[str], tokens: list[str]) -> float:
    if not template:
        return 1.0
    matches = 0
    for a, b in zip(template, tokens, strict=False):
        if a == b or a == _WILDCARD:
            matches += 1
    return matches / len(template)


def _cluster_id(template: str) -> str:
    return "p_" + hashlib.sha256(template.encode("utf-8")).hexdigest()[:10]


def _sparkline(timestamps: list[float], t_min: float, t_max: float) -> list[int]:
    if not timestamps or t_max <= t_min:
        return []
    bins = [0] * _SPARK_BUCKETS
    span = t_max - t_min
    for ts in timestamps:
        idx = int(((ts - t_min) / span) * _SPARK_BUCKETS)
        if idx >= _SPARK_BUCKETS:
            idx = _SPARK_BUCKETS - 1
        elif idx < 0:
            idx = 0
        bins[idx] += 1
    return bins


def run_pattern_clustering(request: PatternClusterRequest) -> PatternClusterResponse:
    total = len(request.lines)
    if total == 0:
        return PatternClusterResponse(total_lines=0, clusters=[])

    tree = _DrainTree(similarity=request.similarity)
    all_ts: list[float] = []
    for line in request.lines:
        tree.add(line)
        ts = _parse_ts(line.ts)
        if ts is not None:
            all_ts.append(ts)

    t_min = min(all_ts) if all_ts else 0.0
    t_max = max(all_ts) if all_ts else 0.0

    baseline_counts: dict[str, int] = {}
    has_baseline = len(request.baseline_lines) > 0
    for bl in request.baseline_lines:
        tpl = tree.match_template(bl.message)
        if tpl is not None:
            baseline_counts[tpl] = baseline_counts.get(tpl, 0) + 1

    raw_clusters = sorted(tree.clusters(), key=lambda c: c.count, reverse=True)[
        : request.max_clusters
    ]
    items: list[PatternClusterItem] = []
    base_total = len(request.baseline_lines)
    for cl in raw_clusters:
        tpl = " ".join(cl.tokens)
        base_cnt = baseline_counts.get(tpl, 0)
        share = cl.count / total
        lift: float | None = None
        if has_baseline and base_cnt > 0 and base_total > 0:
            base_share = base_cnt / base_total
            lift = round(share / base_share, 2) if base_share > 0 else None
        is_new = has_baseline and base_cnt == 0
        items.append(
            PatternClusterItem(
                id=_cluster_id(tpl),
                template=tpl,
                count=cl.count,
                share=round(share, 4),
                baseline_count=base_cnt,
                lift=lift,
                is_new=is_new,
                sample=cl.sample[:400],
                sources=sorted(cl.sources)[:10],
                buckets=_sparkline(cl.timestamps, t_min, t_max),
            )
        )

    return PatternClusterResponse(total_lines=total, clusters=items)
