"""Tests for Primitive 4: /v1/precursors/mine."""

from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient

from fbmcp_ml.main import create_app

client = TestClient(create_app())


def test_precursors_mines_sequence_and_scores_live_entity():
    start = datetime(2026, 11, 1, 0, 0, tzinfo=UTC)
    events = []

    # 8 target occurrences preceded by 'retry_spike' -> 'latency_warn'
    for i in range(8):
        base = start + timedelta(days=i * 3)
        events.extend(
            [
                {
                    "entity_id": f"e-{i % 4}",
                    "ts": (base + timedelta(hours=1)).isoformat(),
                    "event_type": "retry_spike",
                },
                {
                    "entity_id": f"e-{i % 4}",
                    "ts": (base + timedelta(hours=2)).isoformat(),
                    "event_type": "latency_warn",
                },
                {
                    "entity_id": f"e-{i % 4}",
                    "ts": (base + timedelta(hours=3)).isoformat(),
                    "event_type": "outage",
                },
            ]
        )

    # Plenty of quiet baseline windows with routine 'heartbeat' events (and rare isolated retry_spike)
    for d in range(30):
        t = start + timedelta(days=d, hours=12)
        events.append({"entity_id": "e-quiet", "ts": t.isoformat(), "event_type": "heartbeat"})
        if d % 10 == 0:
            events.append(
                {
                    "entity_id": "e-quiet",
                    "ts": (t + timedelta(minutes=30)).isoformat(),
                    "event_type": "retry_spike",
                }
            )

    # Live entity currently showing the exact precursor sequence
    now = datetime(2026, 12, 20, 10, 0, tzinfo=UTC)
    recent_events = [
        {
            "entity_id": "live-risky",
            "ts": (now - timedelta(hours=1)).isoformat(),
            "event_type": "retry_spike",
        },
        {"entity_id": "live-risky", "ts": now.isoformat(), "event_type": "latency_warn"},
        {"entity_id": "live-calm", "ts": now.isoformat(), "event_type": "heartbeat"},
    ]

    resp = client.post(
        "/v1/precursors/mine",
        json={
            "events": events,
            "target_event_type": "outage",
            "lookback_seconds": 14400,
            "recent_events": recent_events,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["target_windows"] == 8
    assert body["baseline_windows"] >= 10

    sequences = [p["sequence"] for p in body["patterns"]]
    assert ["retry_spike", "latency_warn"] in sequences
    assert ["latency_warn"] in sequences

    # Only live-risky should trigger an early warning
    assert len(body["warnings"]) == 1
    warn = body["warnings"][0]
    assert warn["entity_id"] == "live-risky"
    assert warn["warning_score"] >= 0.8
    assert ["retry_spike", "latency_warn"] in warn["matched_patterns"]


def test_precursors_insufficient_target_occurrences():
    now = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    resp = client.post(
        "/v1/precursors/mine",
        json={
            "events": [
                {"entity_id": "e1", "ts": now.isoformat(), "event_type": "outage"},
            ],
            "target_event_type": "outage",
            "min_target_occurrences": 5,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "insufficient_data"
