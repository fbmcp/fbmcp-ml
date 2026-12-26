"""Primitive 6: Record matching with a self-learning score (Fellegi-Sunter, EM).

Only pairs inside a block are compared. Each field of a pair gets an agreement level. ``u``, how often
a level occurs by chance, is counted on the candidates, which are nearly all different things. ``m``,
how often it occurs in true matches, is learned with EM. The score adds log2(m / u) over the fields.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from itertools import product

import numpy as np
from scipy import sparse

from fbmcp_ml.schemas.common import ResultStatus
from fbmcp_ml.schemas.matching import (
    FieldKind,
    MatchBlock,
    MatchCaution,
    MatchDecision,
    MatchField,
    MatchModel,
    MatchPair,
    MatchReason,
    MatchRecord,
    MatchRequest,
    MatchResponse,
)

_MISSING = -1
_FLOOR = 1e-4
_START_SHARE = 1e-3
_MAX_RARE_BITS = 4.0
_CHUNK = 200_000


class TooManyPairsError(ValueError):
    """The block lets too many pairs through."""


def _plain(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value)).lower()
    return " ".join("".join(c for c in text if not unicodedata.combining(c)).split())


def _values(records: list[MatchRecord], field: MatchField) -> list[object]:
    aliases = {_plain(k): v for k, v in field.aliases.items()}
    out: list[object] = []
    for r in records:
        value = r.values.get(field.name)
        if value is not None and not isinstance(value, list):
            value = aliases.get(_plain(value), value)
        if isinstance(value, list):
            value = " ".join(value)
        out.append(value)
    return out


def _number(value: object) -> float:
    try:
        number = float(value) if value is not None else np.nan  # type: ignore[arg-type]
    except ValueError:
        return np.nan
    return number if np.isfinite(number) else np.nan


def _codes(values: list[str]) -> tuple[np.ndarray, list[str]]:
    """A number per distinct text, -1 for an empty one."""
    index: dict[str, int] = {}
    codes = [index.setdefault(v, len(index)) if v else _MISSING for v in values]
    return np.asarray(codes, dtype=np.int64), list(index)


def _trigrams(text: str) -> set[str]:
    return {f" {w} "[i : i + 3] for w in re.findall(r"\w+", text) for i in range(len(w))}


class _Column:
    """One field of all records, ready to compare pairs."""

    def __init__(self, records: list[MatchRecord], field: MatchField) -> None:
        self.field = field
        raw = _values(records, field)
        if field.kind is FieldKind.NUMBER:
            self.numbers = np.asarray([_number(v) for v in raw])
            self.codes, _ = _codes(["" if np.isnan(v) else repr(v) for v in self.numbers])
        else:
            self.codes, texts = _codes(["" if v is None else _plain(v) for v in raw])
            if field.kind is FieldKind.TEXT:
                self._index(texts, self.codes)
        seen = np.bincount(self.codes[self.codes >= 0], minlength=1)
        share = seen / max(1, seen.sum())
        expected = float((share**2).sum())
        # Agreement by chance is likelier on a common value than on a rare one.
        self.rare = np.clip(
            np.log2(expected / np.maximum(share, 1e-12)) if expected > 0 else share * 0,
            -_MAX_RARE_BITS,
            _MAX_RARE_BITS,
        )

    def _index(self, texts: list[str], codes: np.ndarray) -> None:
        grams = [_trigrams(t) for t in texts]
        names = {g: i for i, g in enumerate(sorted(set().union(*grams)))} if grams else {}
        rows = [i for i, g in enumerate(grams) for _ in g]
        cols = [names[x] for g in grams for x in g]
        has = sparse.csr_matrix(
            (np.ones(len(rows)), (rows, cols)), shape=(len(texts), max(1, len(names)))
        )
        used = np.bincount(codes[codes >= 0], minlength=len(texts)).astype(float)
        records_with = has.T @ used
        weight = np.log1p(used.sum() / np.maximum(records_with, 1.0))
        # The square root on both sides gives the full weight in the product.
        self.grams = has.multiply(np.sqrt(weight)).tocsr()
        self.total = np.asarray(has @ weight).ravel()

    def levels(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """0 is the best agreement, len(levels) is disagreement, -1 is a missing value."""
        missing = (self.codes[a] < 0) | (self.codes[b] < 0)
        worst = len(self.field.levels)
        out = np.full(len(a), worst, dtype=np.int8)
        if self.field.kind is FieldKind.CATEGORY:
            out[self.codes[a] == self.codes[b]] = 0
        elif self.field.kind is FieldKind.NUMBER:
            x, y = self.numbers[a], self.numbers[b]
            gap = np.abs(x - y)
            if self.field.relative:
                gap = gap / np.maximum(np.maximum(np.abs(x), np.abs(y)), 1e-12)
            for level in range(worst - 1, -1, -1):
                out[gap <= self.field.levels[level] + 1e-9] = level
        else:
            similar = self._similar(np.maximum(self.codes[a], 0), np.maximum(self.codes[b], 0))
            for level in range(worst - 1, -1, -1):
                out[similar >= self.field.levels[level] - 1e-9] = level
        out[missing] = _MISSING
        return out

    def _similar(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Jaccard over letter triples, where common triples count less."""
        size = len(self.total)
        if size == 0:
            return np.zeros(len(a))
        keys, back = np.unique(a * size + b, return_inverse=True)
        x, y = keys // size, keys % size
        shared = np.concatenate(
            [
                np.asarray(
                    self.grams[x[i : i + _CHUNK]]
                    .multiply(self.grams[y[i : i + _CHUNK]])
                    .sum(axis=1)
                ).ravel()
                for i in range(0, len(keys), _CHUNK)
            ]
        )
        union = self.total[x] + self.total[y] - shared
        return (shared / np.maximum(union, 1e-12))[back]


def _candidates(
    records: list[MatchRecord], block: MatchBlock, max_pairs: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Every pair inside the block, once, and how many records have no number to compare by."""
    near = np.asarray([_number(r.values.get(block.near)) for r in records])
    usable = [i for i in range(len(records)) if near[i] > 0]
    options: list[list[list[str]]] = []
    every: list[set[str]] = [set() for _ in block.equal]
    for i in usable:
        row = []
        for k, name in enumerate(block.equal):
            value = records[i].values.get(name)
            parts = value if isinstance(value, list) else [] if value is None else [value]
            row.append([p for p in map(_plain, parts) if p])
            every[k].update(row[-1])
        options.append(row)
    groups: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i, row in zip(usable, options, strict=True):
        for key in product(*(parts or sorted(every[k]) or [""] for k, parts in enumerate(row))):
            groups[key].append(i)

    n, keys, total = len(records), [], 0
    for members in groups.values():
        rows = np.asarray(members)
        rows = rows[np.argsort(near[rows], kind="stable")]
        size = near[rows]
        # The larger value is at most the smaller one / (1 - tolerance).
        last = np.searchsorted(size, size / (1 - block.near_tolerance) + 1e-9, side="right")
        count = last - np.arange(len(rows)) - 1
        total += int(count.sum())
        if total > max_pairs:
            raise TooManyPairsError(
                f"The block gives more than {max_pairs} pairs; make it narrower"
            )
        first = np.repeat(np.arange(len(rows)), count)
        step = np.arange(len(first)) - np.repeat(np.cumsum(count) - count, count) + 1
        x, y = rows[first], rows[first + step]
        keys.append(np.minimum(x, y) * n + np.maximum(x, y))
    pairs = np.unique(np.concatenate(keys)) if keys else np.empty(0, dtype=np.int64)
    return pairs // n, pairs % n, len(records) - len(usable)


def _shares(levels: np.ndarray, weights: np.ndarray, size: int) -> np.ndarray:
    known = levels >= 0
    counts = np.bincount(levels[known], weights=weights[known], minlength=size) + 0.5 / size
    return np.clip(counts / counts.sum(), _FLOOR, 1 - _FLOOR)


def _learn(
    levels: np.ndarray,
    rare: np.ndarray,
    rivals: tuple[np.ndarray, np.ndarray],
    fields: list[MatchField],
) -> MatchModel:
    """u is counted once and stays. EM learns m and the share of matches.

    A record has at most one match at another source, so the candidates of a record share one match
    between them. Without this, EM learns "alike" instead of "the same": many alike pairs outweigh
    the few true ones.
    """
    sizes = [len(f.levels) + 1 for f in fields]
    once = np.ones(len(levels))
    u = [_shares(levels[:, k], once, size) for k, size in enumerate(sizes)]
    # Matches start as pairs that agree well: each level a fifth as likely as the one before.
    m = [0.2 ** np.arange(size) / (0.2 ** np.arange(size)).sum() for size in sizes]
    share = _START_SHARE
    for _ in range(300):
        bits = _bits(levels, m, u).sum(axis=1) + rare
        odds = share / (1 - share) * np.exp2(np.clip(bits, -200, 200))
        crowd = np.maximum(*(np.bincount(r, weights=odds)[r] for r in rivals))
        match = odds / (1 + crowd)
        new = float(np.clip(match.mean(), 1e-7, 0.5))
        m = [_shares(levels[:, k], match, size) for k, size in enumerate(sizes)]
        done = abs(new - share) < 1e-4 * share
        share = new
        if done:
            break
    return MatchModel(
        match_share=share,
        m={f.name: m[k].tolist() for k, f in enumerate(fields)},
        u={f.name: u[k].tolist() for k, f in enumerate(fields)},
    )


def _bits(levels: np.ndarray, m: list[np.ndarray], u: list[np.ndarray]) -> np.ndarray:
    """log2(m / u) per pair and field. A missing value says nothing."""
    out = np.zeros(levels.shape)
    for k in range(levels.shape[1]):
        known = levels[:, k] >= 0
        out[known, k] = np.log2(m[k] / u[k])[levels[known, k]]
    return out


def _follows(a: MatchRecord, b: MatchRecord) -> bool:
    """One record ended before the other began, so one source may have reported it again."""
    return bool(
        (a.last_seen and b.first_seen and a.last_seen < b.first_seen)
        or (b.last_seen and a.first_seen and b.last_seen < a.first_seen)
    )


def _ties(
    a: np.ndarray, b: np.ndarray, bits: np.ndarray, source: np.ndarray, margin: float
) -> np.ndarray:
    """Pairs where either record has another candidate at the same source that is about as good."""
    best: dict[tuple[int, int], list[float]] = defaultdict(list)
    for i, j, w in zip(a, b, bits, strict=True):
        best[i, source[j]].append(w)
        best[j, source[i]].append(w)
    out = np.zeros(len(a), dtype=bool)
    for k, (i, j, w) in enumerate(zip(a, b, bits, strict=True)):
        for others in (best[i, source[j]], best[j, source[i]]):
            out[k] |= sum(x >= w - margin for x in others) > 1
    return out


def _group(
    records: list[MatchRecord],
    same: list[tuple[int, int]],
    fits: set[tuple[int, int]],
) -> tuple[list[list[int]], set[tuple[int, int]]]:
    """Join pairs, best first. A record joins only when it fits every record in the group."""
    home: dict[int, list[int]] = {}
    refused: set[tuple[int, int]] = set()
    for i, j in same:
        x, y = home.get(i, [i]), home.get(j, [j])
        if x is y:
            continue
        ok = all(
            (min(p, q), max(p, q)) in fits
            and (records[p].source != records[q].source or _follows(records[p], records[q]))
            for p in x
            for q in y
        )
        if not ok:
            refused.add((i, j))
            continue
        merged = x + y
        for p in merged:
            home[p] = merged
    unique = {id(g): g for g in home.values()}
    return list(unique.values()), refused


def run_matching(request: MatchRequest, max_pairs: int) -> MatchResponse:
    """Find the records that are the same thing."""
    records, fields = request.records, request.fields
    a, b, skipped = _candidates(records, request.block, max_pairs)
    source_codes, _ = _codes([r.source for r in records])
    cross = source_codes[a] != source_codes[b]
    base = {"records": len(records), "skipped": skipped, "candidates": len(a)}
    # With one source there is nothing else to learn from.
    learn = cross if cross.any() else np.ones(len(a), dtype=bool)
    if request.model is None and int(learn.sum()) < request.min_candidates:
        return MatchResponse(
            status=ResultStatus.INSUFFICIENT_DATA,
            reason=f"{int(learn.sum())} pairs to learn from; {request.min_candidates} are needed",
            **base,
        )
    if len(a) == 0:
        return MatchResponse(status=ResultStatus.OK, model=request.model, **base)

    columns = [_Column(records, f) for f in fields]
    levels = np.column_stack([c.levels(a, b) for c in columns])
    rare = np.zeros(levels.shape)
    for k, column in enumerate(columns):
        if column.field.rare_values:
            equal = (levels[:, k] == 0) & (column.codes[a] == column.codes[b])
            rare[equal, k] = column.rare[column.codes[a[equal]]]
    model = request.model
    if model is None:
        n = int(source_codes.max()) + 1
        x, y = a[learn], b[learn]
        rivals = (x * n + source_codes[y], y * n + source_codes[x])
        model = _learn(levels[learn], rare[learn].sum(axis=1), rivals, fields)
    m = [np.asarray(model.m[f.name]) for f in fields]
    u = [np.asarray(model.u[f.name]) for f in fields]
    parts = _bits(levels, m, u) + rare
    prior = np.log2(model.match_share / (1 - model.match_share))
    total = parts.sum(axis=1)
    probability = 1 / (1 + np.exp2(np.clip(-(prior + total), -500, 500)))

    keep = np.flatnonzero(probability >= request.possible_probability)
    a, b, levels, parts = a[keep], b[keep], levels[keep], parts[keep]
    total, probability = total[keep], probability[keep]
    at = {f.name: k for k, f in enumerate(fields)}
    differs = (levels[:, [at[name] for name in request.must_agree]] != 0).any(axis=1)
    twins = np.zeros(len(a), dtype=bool)
    if request.twins is not None:
        numbers = columns[at[request.twins.field]].numbers
        # A missing value compares as false, so it needs proof too.
        old = (numbers[a] < request.twins.at_least) & (numbers[b] < request.twins.at_least)
        proven = (levels[:, [at[p] for p in request.twins.proof]] == 0).sum(axis=1)
        twins = ~old & (proven < request.twins.needed)
    tie = _ties(a, b, total, source_codes, request.tie_margin)
    caution: list[MatchCaution | None] = []
    for k, (i, j) in enumerate(zip(a.tolist(), b.tolist(), strict=True)):
        x, y = records[i], records[j]
        if x.source == y.source and not _follows(x, y):
            caution.append(MatchCaution.SAME_SOURCE)
        else:
            caution.append(
                MatchCaution.TIE
                if tie[k]
                else MatchCaution.TWINS
                if twins[k]
                else MatchCaution.DIFFERS
                if differs[k]
                else None
            )
    order = np.argsort(-total, kind="stable").tolist()
    same = [k for k in order if probability[k] >= request.same_probability and not caution[k]]
    fits = {
        (i, j)
        for i, j, c in zip(a.tolist(), b.tolist(), caution, strict=True)
        if c is not MatchCaution.SAME_SOURCE
    }
    groups, refused = _group(records, [(int(a[k]), int(b[k])) for k in same], fits)

    sure = set(same)
    pairs = []
    for k in order:
        i, j = int(a[k]), int(b[k])
        if (i, j) in refused:
            caution[k] = MatchCaution.CONFLICT
        pairs.append(
            MatchPair(
                a=records[i].id,
                b=records[j].id,
                decision=MatchDecision.SAME
                if k in sure and not caution[k]
                else MatchDecision.POSSIBLE,
                probability=round(float(probability[k]), 6),
                bits=round(float(total[k]), 3),
                caution=caution[k] if probability[k] >= request.same_probability else None,
                reasons=[
                    MatchReason(
                        field=f.name,
                        level=int(levels[k, n]) if levels[k, n] >= 0 else None,
                        bits=round(float(parts[k, n]), 3),
                    )
                    for n, f in enumerate(fields)
                ],
            )
        )
    return MatchResponse(
        status=ResultStatus.OK,
        model=model,
        pairs=pairs,
        groups=[[records[i].id for i in g] for g in groups],
        **base,
    )
