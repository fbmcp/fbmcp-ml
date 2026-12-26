"""Tests for Primitive 1: /v1/anomaly/detect."""

import math
from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient

from fbmcp_ml.main import create_app

client = TestClient(create_app())


def _make_hourly_seasonal_series(
    hours: int = 24 * 5,
    spike_hour: int | None = None,
    spike_value: float = 250.0,
    entity_id: str = "entity-1",
) -> list[dict]:
    start = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    points = []
    for h in range(hours):
        ts = start + timedelta(hours=h)
        # Clean daily cycle: ~100 at peak, ~20 at trough
        val = 60.0 + 40.0 * math.sin(2.0 * math.pi * (h % 24) / 24.0)
        if spike_hour is not None and h == spike_hour:
            val = spike_value
        points.append({"ts": ts.isoformat(), "value": round(val, 4), "entity_id": entity_id})
    return points


def test_stl_mad_detects_seasonal_spike_without_false_positives():
    # 5 days of hourly data with a single real spike at hour 100
    points = _make_hourly_seasonal_series(hours=120, spike_hour=100, spike_value=240.0)
    resp = client.post(
        "/v1/anomaly/detect",
        json={"points": points, "method": "auto", "sensitivity": 3.5},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert len(body["entities"]) == 1

    ent = body["entities"][0]
    assert ent["method_used"] == "stl_mad"
    assert ent["seasonal_period_used"] == 24
    anomalies = [i for i, p in enumerate(ent["points"]) if p["is_anomaly"]]
    assert 100 in anomalies
    assert ent["points"][100]["direction"] == "high"
    # Normal seasonal peaks should not be flagged as anomalies
    assert len(anomalies) <= 2


def test_ewma_detects_sudden_drop_and_respects_evaluate_last_n():
    start = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    points = []
    for i in range(30):
        val = 50.0 + (i % 3) * 0.5
        if i == 28:
            val = 5.0
        points.append({"ts": (start + timedelta(minutes=15 * i)).isoformat(), "value": val})

    resp = client.post(
        "/v1/anomaly/detect",
        json={"points": points, "method": "ewma", "evaluate_last_n": 5},
    )
    assert resp.status_code == 200
    ent = resp.json()["entities"][0]
    assert ent["method_used"] == "ewma"
    assert len(ent["points"]) == 5
    # Index 28 is the 4th item in the last 5 (index 3)
    assert ent["points"][3]["is_anomaly"] is True
    assert ent["points"][3]["direction"] == "low"


def test_isolation_forest_multivariate_identifies_top_feature():
    start = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    points = []
    for i in range(40):
        metrics = {
            "latency_ms": 100.0 + (i % 5),
            "retry_count": 2.0 + (i % 2),
            "cpu_pct": 35.0 + (i % 4),
        }
        if i == 35:
            metrics["retry_count"] = 85.0
        points.append({"ts": (start + timedelta(hours=i)).isoformat(), "metrics": metrics})

    resp = client.post(
        "/v1/anomaly/detect",
        json={"points": points, "method": "auto", "contamination": 0.05},
    )
    assert resp.status_code == 200
    ent = resp.json()["entities"][0]
    assert ent["method_used"] == "isolation_forest"
    assert ent["points"][35]["is_anomaly"] is True
    assert ent["points"][35]["top_features"][0]["feature"] == "retry_count"


def test_insufficient_data_guard_and_multi_entity_batch():
    start = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    short_entity = [
        {"ts": (start + timedelta(hours=i)).isoformat(), "value": 10.0, "entity_id": "too-short"}
        for i in range(4)
    ]
    good_entity = _make_hourly_seasonal_series(hours=72, spike_hour=60, entity_id="healthy-len")

    resp = client.post("/v1/anomaly/detect", json={"points": short_entity + good_entity})
    assert resp.status_code == 200
    by_id = {e["entity_id"]: e for e in resp.json()["entities"]}
    assert by_id["too-short"]["status"] == "insufficient_data"
    assert by_id["healthy-len"]["status"] == "ok"
    assert by_id["healthy-len"]["anomaly_count"] >= 1
