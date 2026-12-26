"""Tests for Primitive 2: /v1/attribution/explain."""

from fastapi.testclient import TestClient

from fbmcp_ml.main import create_app

client = TestClient(create_app())


def test_attribution_finds_dominant_spike_driver_and_pair():
    # Domain-agnostic slices (could be monitoring terminals+errors or hotel channels+rooms)
    baseline = [
        {"dimensions": {"group": "A", "code": "X"}, "value": 100},
        {"dimensions": {"group": "A", "code": "Y"}, "value": 100},
        {"dimensions": {"group": "B", "code": "X"}, "value": 100},
        {"dimensions": {"group": "B", "code": "Y"}, "value": 100},
    ]
    current = [
        {"dimensions": {"group": "A", "code": "X"}, "value": 500},  # +400 spike here
        {"dimensions": {"group": "A", "code": "Y"}, "value": 105},
        {"dimensions": {"group": "B", "code": "X"}, "value": 100},
        {"dimensions": {"group": "B", "code": "Y"}, "value": 95},
    ]

    resp = client.post(
        "/v1/attribution/explain",
        json={"baseline": baseline, "current": current, "max_combination_size": 2},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["baseline_total"] == 400.0
    assert body["current_total"] == 800.0
    assert body["total_delta"] == 400.0

    # The exact pair {group: A, code: X} has 5x lift vs 3x on single dims -> should be #1
    top = body["drivers"][0]
    assert top["dimensions"] == {"code": "X", "group": "A"}
    assert top["delta"] == 400.0
    assert top["delta_share"] == 1.0
    assert top["lift"] == 5.0


def test_attribution_baseline_scale_and_new_dimension_slice():
    # Baseline is a 14-day total; current is 1 day
    baseline = [
        {"dimensions": {"channel": "direct"}, "value": 1400},
        {"dimensions": {"channel": "ota"}, "value": 1400},
    ]
    current = [
        {"dimensions": {"channel": "direct"}, "value": 100},
        {"dimensions": {"channel": "ota"}, "value": 100},
        {"dimensions": {"channel": "promo_partner"}, "value": 80},
    ]

    resp = client.post(
        "/v1/attribution/explain",
        json={"baseline": baseline, "current": current, "baseline_scale": 1.0 / 14.0},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert round(body["baseline_total"], 2) == 200.0
    assert body["current_total"] == 280.0
    top = body["drivers"][0]
    assert top["dimensions"] == {"channel": "promo_partner"}
    assert top["is_new"] is True
    assert top["delta_share"] == 1.0


def test_attribution_handles_negative_drop_and_min_support_guard():
    baseline = [
        {"dimensions": {"cohort": "alpha"}, "value": 200},
        {"dimensions": {"cohort": "beta"}, "value": 200},
        {"dimensions": {"cohort": "tiny"}, "value": 2},
    ]
    current = [
        {"dimensions": {"cohort": "alpha"}, "value": 200},
        {"dimensions": {"cohort": "beta"}, "value": 80},  # -120 drop
        {"dimensions": {"cohort": "tiny"}, "value": 0},
    ]

    resp = client.post(
        "/v1/attribution/explain",
        json={"baseline": baseline, "current": current, "min_support": 10.0},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["total_delta"] == -122.0
    # Only 'beta' should be returned ('tiny' filtered by min_support, 'alpha' has 0 delta)
    assert len(body["drivers"]) == 1
    assert body["drivers"][0]["dimensions"] == {"cohort": "beta"}
    assert body["drivers"][0]["delta"] == -120.0
