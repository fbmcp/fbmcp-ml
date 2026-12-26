"""Schemas for Primitive 6: Record matching (records of the same real-world thing)."""

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, Field, model_validator

from fbmcp_ml.schemas.common import ResultStatus

Value = str | float | int | list[str] | None


class FieldKind(StrEnum):
    NUMBER = "number"
    CATEGORY = "category"
    TEXT = "text"


class MatchRecord(BaseModel):
    id: str = Field(..., min_length=1)
    source: str = Field(..., min_length=1, description="Who reports the record")
    first_seen: date | None = None
    last_seen: date | None = None
    values: dict[str, Value] = Field(default_factory=dict)


class MatchField(BaseModel):
    name: str = Field(..., min_length=1)
    kind: FieldKind
    levels: list[float] = Field(
        default_factory=list,
        description=(
            "number: allowed differences, smallest first (0 = equal). "
            "text: least similarities, highest first. category: not used"
        ),
    )
    relative: bool = Field(
        default=False, description="number: differences are a share of the larger value"
    )
    rare_values: bool = Field(
        default=False, description="Agreement on a rare value counts more than on a common one"
    )
    aliases: dict[str, Value] = Field(
        default_factory=dict,
        description="Other spellings of a value, lower case. An alias of null is a missing value",
    )

    @model_validator(mode="after")
    def _check_levels(self) -> "MatchField":
        if self.kind is FieldKind.NUMBER:
            self.levels = self.levels or [0.0]
            if self.levels != sorted(set(self.levels)) or self.levels[0] < 0:
                raise ValueError(f"{self.name}: number levels must be positive and ascending")
        elif self.kind is FieldKind.TEXT:
            self.levels = self.levels or [0.8, 0.5, 0.25]
            if self.levels != sorted(set(self.levels), reverse=True) or not (
                0 < self.levels[-1] <= self.levels[0] <= 1
            ):
                raise ValueError(f"{self.name}: text levels must be in (0, 1] and descending")
        else:
            self.levels = [1.0]
        return self


class MatchBlock(BaseModel):
    """Which pairs are compared at all."""

    equal: list[str] = Field(
        default_factory=list,
        description="Values that must be equal. A list needs one value in common; missing fits all",
    )
    near: str = Field(
        ..., description="A number that must be close; records without it are left out"
    )
    near_tolerance: float = Field(default=0.05, gt=0.0, le=0.5, description="Share of the value")


class MatchTwins(BaseModel):
    """Things that come in near copies, such as flats of one new building or goods of one batch.

    For them equal facts are weak evidence, so a match also needs proof.
    """

    field: str = Field(..., min_length=1, description="The number that tells such things apart")
    at_least: float = Field(..., description="From this value on, or without one, proof is needed")
    proof: list[str] = Field(
        default_factory=list,
        description="Fields that prove a match when equal. Empty: these are never the same",
    )
    needed: int = Field(default=1, ge=1, description="How many proof fields must be equal")


class MatchModel(BaseModel):
    """What was learned: how often each level occurs in matches (m) and in other pairs (u)."""

    match_share: float = Field(..., gt=0.0, lt=1.0)
    m: dict[str, list[float]]
    u: dict[str, list[float]]


class MatchRequest(BaseModel):
    records: list[MatchRecord] = Field(..., min_length=2)
    fields: list[MatchField] = Field(..., min_length=1)
    block: MatchBlock
    must_agree: list[str] = Field(
        default_factory=list,
        description=(
            "Fields that must reach their best level for `same`, whatever the score. "
            "A missing value does not"
        ),
    )
    twins: MatchTwins | None = None
    model: MatchModel | None = Field(
        default=None, description="A model from an earlier answer. Without it, one is learned"
    )
    same_probability: float = Field(default=0.95, gt=0.5, lt=1.0)
    possible_probability: float = Field(default=0.5, gt=0.0, lt=1.0)
    tie_margin: float = Field(
        default=3.0,
        ge=0.0,
        description="A match is unsure when the next best candidate is within this many bits",
    )
    min_candidates: int = Field(default=200, ge=10, description="Pairs needed to learn a model")

    @model_validator(mode="after")
    def _check(self) -> "MatchRequest":
        names = [f.name for f in self.fields]
        if len(set(names)) != len(names):
            raise ValueError("field names must be unique")
        for name in self.must_agree:
            if name not in names:
                raise ValueError(f"must_agree: {name} is not one of the fields")
        if self.twins is not None:
            for name in (self.twins.field, *self.twins.proof):
                if name not in names:
                    raise ValueError(f"twins: {name} is not one of the fields")
            if next(f for f in self.fields if f.name == self.twins.field).kind != FieldKind.NUMBER:
                raise ValueError(f"twins: {self.twins.field} must be a number")
        if len({r.id for r in self.records}) != len(self.records):
            raise ValueError("record ids must be unique")
        if self.possible_probability > self.same_probability:
            raise ValueError("possible_probability must not be above same_probability")
        if self.model is not None:
            for f in self.fields:
                for side in (self.model.m, self.model.u):
                    values = side.get(f.name, [])
                    if len(values) != len(f.levels) + 1 or any(not 0 < v < 1 for v in values):
                        raise ValueError(f"the model does not fit the field {f.name}")
        return self


class MatchDecision(StrEnum):
    SAME = "same"
    POSSIBLE = "possible"


class MatchCaution(StrEnum):
    """Why a high score is still only possible."""

    SAME_SOURCE = "same_source"
    TIE = "tie"
    CONFLICT = "conflict"
    TWINS = "twins"
    DIFFERS = "differs"


class MatchReason(BaseModel):
    field: str
    level: int | None = Field(..., description="0 is the best agreement; null: a value is missing")
    bits: float = Field(..., description="Above 0 speaks for a match, below 0 against it")


class MatchPair(BaseModel):
    a: str
    b: str
    decision: MatchDecision
    probability: float
    bits: float
    caution: MatchCaution | None = None
    reasons: list[MatchReason]


class MatchResponse(BaseModel):
    status: ResultStatus
    reason: str | None = None
    records: int
    skipped: int = Field(default=0, description="Records without the number to compare by")
    candidates: int = 0
    model: MatchModel | None = None
    pairs: list[MatchPair] = Field(default_factory=list)
    groups: list[list[str]] = Field(
        default_factory=list, description="Records that are one thing, two or more in each"
    )
