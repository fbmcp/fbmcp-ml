"""Tests for Primitive 6: /v1/matching/link."""

import random

import pytest
from fastapi.testclient import TestClient

from fbmcp_ml.config import Settings, get_settings
from fbmcp_ml.main import create_app

client = TestClient(create_app())

PLACES = [
    "Oak Hill North", "Oak Hill South", "River Bend", "Mill Lane", "Station Road", "Castle View",
    "Harbour Side", "Green Park", "West End", "Kings Cross", "Lake Shore", "Pine Ridge",
]  # fmt: skip
FIELDS = [
    {"name": "place", "kind": "text", "rare_values": True},
    {
        "name": "size",
        "kind": "number",
        "relative": True,
        "levels": [0, 0.01, 0.03],
        "rare_values": True,
    },
    {"name": "price", "kind": "number", "relative": True, "levels": [0, 0.02, 0.05]},
    {"name": "rooms", "kind": "number", "levels": [0]},
    {"name": "floor", "kind": "number", "levels": [0, 1], "aliases": {"Ground floor": 0}},
    {"name": "year", "kind": "number", "levels": [0, 1], "rare_values": True},
    {"name": "type", "kind": "category", "aliases": {"flat": "apartment", "other": None}},
]
BLOCK = {"equal": ["purpose"], "near": "size", "near_tolerance": 0.05}


def _thing(rng: random.Random) -> dict:
    size = rng.randint(30, 220)
    return {
        "purpose": "sale",
        "place": rng.choice(PLACES),
        "size": size,
        "price": size * rng.randint(1500, 5000),
        "rooms": max(1, size // 40 + rng.choice([0, 0, 1])),
        "floor": rng.randint(0, 6),
        "year": rng.randint(1955, 2026),
        "type": rng.choice(["apartment", "house"]),
    }


def _again(rng: random.Random, thing: dict) -> dict:
    """The same thing as another source writes it."""
    out = dict(thing)
    out["size"] = thing["size"] + rng.choice([0, 0, 0, 1])
    out["price"] = round(thing["price"] * rng.choice([1, 1, 1, 0.98]))
    out["place"] = thing["place"].replace("Oak Hill", "Oak-Hill").upper()
    out["floor"] = "GROUND FLOOR" if thing["floor"] == 0 else thing["floor"]
    out["type"] = {"apartment": "Flat", "house": "House"}[thing["type"]]
    if rng.random() < 0.15:
        out["year"] = None
    return out


def _dataset(things: int = 900, shared: int = 150) -> tuple[list[dict], set[tuple[str, str]]]:
    rng = random.Random(7)
    records, truth = [], set()
    for i in range(things):
        thing = _thing(rng)
        records.append({"id": f"a{i}", "source": "a", "values": thing})
        if i < shared:
            records.append({"id": f"b{i}", "source": "b", "values": _again(rng, thing)})
            truth.add((f"a{i}", f"b{i}"))
        else:
            records.append({"id": f"b{i}", "source": "b", "values": _thing(rng)})
    return records, truth


def _link(records: list[dict], **more: object) -> dict:
    body = {"records": records, "fields": FIELDS, "block": BLOCK, **more}
    resp = client.post("/v1/matching/link", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()


@pytest.fixture(scope="module")
def learned() -> tuple[list[dict], set[tuple[str, str]], dict]:
    records, truth = _dataset()
    return records, truth, _link(records)


def _same(body: dict) -> set[tuple[str, str]]:
    return {tuple(sorted((p["a"], p["b"]))) for p in body["pairs"] if p["decision"] == "same"}


def test_finds_the_shared_things_without_examples(learned):
    _, truth, body = learned
    found = _same(body)
    assert body["status"] == "ok"
    assert len(found & truth) >= 0.85 * len(truth)
    assert len(found - truth) <= 0.03 * len(found)
    assert {tuple(sorted(g)) for g in body["groups"]} == found


def test_many_alike_things_are_not_learned_as_the_same():
    """Both sources sell flats of the same new buildings: alike, but rarely the same flat."""
    rng = random.Random(3)
    records, truth = [], set()
    for i in range(700):
        thing = _thing(rng)
        thing.update(place=rng.choice(PLACES[:3]), year=2026, type="apartment")
        thing["size"] = rng.randint(70, 110)
        thing["price"] = thing["size"] * rng.randint(2700, 3300)
        twin = _again(rng, thing) if i < 60 else dict(thing)
        if i < 60:
            truth.add((f"a{i}", f"b{i}"))
        else:
            size = rng.randint(70, 110)
            twin.update(size=size, price=size * rng.randint(2700, 3300), floor=rng.randint(0, 6))
        records.append({"id": f"a{i}", "source": "a", "values": thing})
        records.append({"id": f"b{i}", "source": "b", "values": twin})
    body = _link(records)
    found = _same(body)
    assert body["model"]["match_share"] * body["candidates"] < 3 * len(truth)
    assert len(found - truth) <= 0.1 * max(1, len(found))


def test_a_learned_model_gives_the_same_answer_again(learned):
    records, _, body = learned
    again = _link(records, model=body["model"])
    assert again["pairs"] == body["pairs"]
    assert again["model"] == body["model"]


def test_every_pair_explains_its_score(learned):
    _, _, body = learned
    for pair in body["pairs"][:20]:
        assert [r["field"] for r in pair["reasons"]] == [f["name"] for f in FIELDS]
        assert sum(r["bits"] for r in pair["reasons"]) == pytest.approx(pair["bits"], abs=0.01)
    missing = [r for p in body["pairs"] for r in p["reasons"] if r["level"] is None]
    assert missing and all(r["bits"] == 0 for r in missing)


UNIT = {
    "purpose": "sale", "place": "Mill Lane", "size": 83, "price": 251300, "rooms": 2, "floor": 3,
    "year": 1961, "type": "apartment",
}  # fmt: skip


def _record(id_: str, source: str, **more: object) -> dict:
    return {"id": id_, "source": source, "values": UNIT, **more}


def test_identical_units_are_only_possible(learned):
    _, _, body = learned
    out = _link(
        [_record("a1", "a"), _record("a2", "a"), _record("b1", "b"), _record("b2", "b")],
        model=body["model"],
    )
    assert out["groups"] == []
    assert {p["decision"] for p in out["pairs"]} == {"possible"}
    assert {p["caution"] for p in out["pairs"]} == {"tie", "same_source"}


def test_one_source_matches_itself_only_when_a_record_followed_another(learned):
    _, _, body = learned
    old = _record("a1", "a", first_seen="2026-10-01", last_seen="2026-11-01")
    new = _record("a2", "a", first_seen="2026-11-05", last_seen="2026-12-01")
    assert _link([old, new], model=body["model"])["groups"] == [["a1", "a2"]]
    new["first_seen"] = "2026-10-20"
    out = _link([old, new], model=body["model"])
    assert out["groups"] == []
    assert out["pairs"][0]["caution"] == "same_source"


def test_a_record_must_fit_the_whole_group(learned):
    _, _, body = learned
    # b1 is close to both, a1 and c1 are too far apart: no chain of small steps.
    ends = [dict(UNIT, size=80), dict(UNIT, size=83), dict(UNIT, size=86)]
    records = [
        {"id": i, "source": s, "values": v}
        for i, s, v in zip(("a1", "b1", "c1"), "abc", ends, strict=True)
    ]
    out = _link(records, model=body["model"])
    assert all(len(g) == 2 for g in out["groups"])
    assert [p["caution"] for p in out["pairs"] if p["decision"] == "possible"] == ["conflict"]
    assert not any({p["a"], p["b"]} == {"a1", "c1"} for p in out["pairs"])


def test_near_copies_need_proof(learned):
    _, _, body = learned
    records = [_record("a1", "a"), _record("b1", "b")]
    for year, floor, proof, groups in (
        (1961, 3, [], [["a1", "b1"]]),
        (2025, 3, [], []),
        (None, 3, [], []),
        (2025, 3, ["floor"], [["a1", "b1"]]),
        (2025, None, ["floor"], []),
    ):
        records[1]["values"] = dict(UNIT, floor=floor)
        records[0]["values"] = dict(UNIT, year=year)
        records[1]["values"]["year"] = year
        twins = {"field": "year", "at_least": 2015, "proof": proof}
        out = _link(records, model=body["model"], twins=twins, same_probability=0.6)
        assert out["groups"] == groups, (year, floor, proof)
        if not groups:
            assert [p["caution"] for p in out["pairs"]] == ["twins"]


def test_the_fields_that_must_agree_decide_over_the_score(learned):
    _, _, body = learned
    for change, must, same in (
        ({}, ["price", "year"], True),
        ({"price": UNIT["price"] * 1.01}, [], True),
        ({"price": UNIT["price"] * 1.01}, ["price", "year"], False),
        ({"year": None}, ["price", "year"], False),
        ({"floor": None}, ["price", "year"], True),
    ):
        records = [_record("a1", "a"), {"id": "b1", "source": "b", "values": dict(UNIT, **change)}]
        out = _link(records, model=body["model"], must_agree=must, same_probability=0.6)
        assert out["groups"] == ([["a1", "b1"]] if same else []), (change, must)
        assert [p["caution"] for p in out["pairs"]] == [None if same else "differs"]


def test_the_block_keeps_pairs_apart_and_a_missing_value_fits_all(learned):
    _, _, body = learned
    rent = {"id": "b1", "source": "b", "values": dict(UNIT, purpose="rent")}
    both = {"id": "c1", "source": "c", "values": dict(UNIT, purpose=["rent", "sale"])}
    none = {"id": "d1", "source": "d", "values": dict(UNIT, purpose=None)}
    nosize = {"id": "e1", "source": "e", "values": dict(UNIT, size=None)}
    a = _record("a1", "a")
    assert _link([a, rent], model=body["model"])["candidates"] == 0
    assert _link([a, both], model=body["model"])["candidates"] == 1
    assert _link([a, rent, none], model=body["model"])["candidates"] == 2
    assert _link([a, nosize], model=body["model"])["skipped"] == 1


def test_too_few_pairs_teach_nothing():
    out = _link([_record("a1", "a"), _record("b1", "b")])
    assert out["status"] == "insufficient_data"
    assert out["pairs"] == []


def test_a_wrong_request_is_refused(learned):
    records, _, body = learned
    model = {**body["model"], "m": {**body["model"]["m"], "size": [0.5, 0.5]}}
    for bad in (
        {"records": [records[0], records[0]]},
        {"model": model},
        {"fields": [{"name": "size", "kind": "number", "levels": [0.1, 0]}]},
        {"twins": {"field": "age", "at_least": 1}},
        {"must_agree": ["age"]},
        {"twins": {"field": "type", "at_least": 1}},
    ):
        request = {"records": records[:4], "fields": FIELDS, "block": BLOCK, **bad}
        assert client.post("/v1/matching/link", json=request).status_code == 422


@pytest.mark.parametrize("limit", ["max_matching_records", "max_matching_pairs"])
def test_too_much_at_once_is_refused(learned, limit):
    records, _, _ = learned
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: Settings(**{limit: 100})
    resp = TestClient(app).post(
        "/v1/matching/link", json={"records": records, "fields": FIELDS, "block": BLOCK}
    )
    assert resp.status_code == 413
