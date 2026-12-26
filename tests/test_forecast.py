"""Tests for Primitive 5: /v1/forecast/predict and /v1/forecast/pace."""

import math
from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient

from fbmcp_ml.main import create_app

client = TestClient(create_app())


def test_forecast_predict_seasonal_daily_series():
    start = datetime(2026, 10, 1, 0, 0, tzinfo=UTC)
    points = []
    # 5 weeks of daily data with gentle upward trend + weekly seasonality
    for d in range(35):
        val = 100.0 + 1.5 * d + 20.0 * math.sin(2.0 * math.pi * (d % 7) / 7.0)
        points.append({"ts": (start + timedelta(days=d)).isoformat(), "value": round(val, 4)})

    resp = client.post(
        "/v1/forecast/predict",
        json={"points": points, "horizon": 7, "method": "auto", "non_negative": True},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    ent = body["entities"][0]
    assert ent["seasonal_period_used"] == 7
    assert ent["backtest_mae"] is not None
    assert len(ent["forecast"]) == 7
    for step in ent["forecast"]:
        assert 0.0 <= step["p10"] <= step["p50"] <= step["p90"]
        assert step["p50"] > 110.0


def test_forecast_predict_insufficient_data_guard():
    start = datetime(2026, 10, 1, 0, 0, tzinfo=UTC)
    points = [
        {"ts": (start + timedelta(days=d)).isoformat(), "value": 10.0 + d} for d in range(5)
    ]
    resp = client.post("/v1/forecast/predict", json={"points": points, "horizon": 3})
    assert resp.status_code == 200
    assert resp.json()["status"] == "insufficient_data"


def test_pace_forecast_projects_in_progress_targets():
    # Historical completed targets: at lead_offset=14 they are ~50% of final (lead_offset=0)
    history = []
    for i in range(10):
        final_val = 100.0 + i * 2.0
        at_14 = final_val * (0.48 + (i % 3) * 0.02)
        history.append({"target_id": f"past-{i}", "lead_offset": 14, "value": round(at_14, 2)})
        history.append({"target_id": f"past-{i}", "lead_offset": 0, "value": round(final_val, 2)})

    resp = client.post(
        "/v1/forecast/pace",
        json={
            "history": history,
            "current": [
                {"target_id": "upcoming-1", "lead_offset": 14, "current_value": 60.0},
                {"target_id": "upcoming-no-history", "lead_offset": 90, "current_value": 10.0},
            ],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    by_id = {t["target_id"]: t for t in body["targets"]}

    t1 = by_id["upcoming-1"]
    assert t1["status"] == "ok"
    assert t1["matched_history_count"] == 10
    assert 0.45 <= t1["typical_completion_ratio"] <= 0.55
    # 60 at ~50% completion should project around ~120
    assert 110.0 <= t1["projected_p50"] <= 130.0
    assert t1["projected_p10"] <= t1["projected_p50"] <= t1["projected_p90"]

    assert by_id["upcoming-no-history"]["status"] == "insufficient_data"
