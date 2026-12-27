"""Cross-vertical tests for Primitive 3: /v1/models (Monitoring & Hotels)."""

import random
from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient

from fbmcp_ml.config import get_settings
from fbmcp_ml.main import create_app


def _client_with_tmp_models(monkeypatch, tmp_path) -> TestClient:
    monkeypatch.setenv("FBMCP_ML_MODELS_DIR", str(tmp_path / "models"))
    get_settings.cache_clear()
    return TestClient(create_app())


def _generate_monitoring_rows(n: int = 160, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    start = datetime(2026, 10, 1, 0, 0, tzinfo=UTC)
    rows = []
    for i in range(n):
        risky = rng.random() < 0.35
        retry_rate = rng.uniform(0.25, 0.70) if risky else rng.uniform(0.0, 0.08)
        latency_ms = rng.uniform(450, 950) if risky else rng.uniform(60, 180)
        firmware = "v3.2" if (risky and rng.random() < 0.8) else "v3.1"
        rows.append(
            {
                "entity_id": f"term-{i % 25}",
                "ts": (start + timedelta(hours=i * 6)).isoformat(),
                "features": {
                    "retry_rate": round(retry_rate, 4),
                    "p95_latency_ms": round(latency_ms, 2),
                    "firmware": firmware,
                },
                "label": 1 if risky else 0,
            }
        )
    return rows


def _generate_hotels_rows(n: int = 180, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    start = datetime(2026, 9, 1, 0, 0, tzinfo=UTC)
    rows = []
    for i in range(n):
        will_cancel = rng.random() < 0.3
        lead_days = rng.randint(45, 140) if will_cancel else rng.randint(1, 25)
        channel = "ota_free_cancel" if (will_cancel and rng.random() < 0.85) else "direct"
        refundable = True if will_cancel else (rng.random() < 0.25)
        adr = rng.uniform(90, 260)
        rows.append(
            {
                "entity_id": f"booking-{i}",
                "ts": (start + timedelta(hours=i * 8)).isoformat(),
                "features": {
                    "lead_days": lead_days,
                    "channel": channel,
                    "refundable": refundable,
                    "adr": round(adr, 2),
                },
                "label": 1 if will_cancel else 0,
            }
        )
    return rows


def test_monitoring_train_score_version_and_delete(monkeypatch, tmp_path):
    client = _client_with_tmp_models(monkeypatch, tmp_path)
    rows = _generate_monitoring_rows()

    train_resp = client.post(
        "/v1/models",
        json={
            "model_id": "monitoring.terminal-failure",
            "rows": rows,
            "algorithm": "auto",
            "metadata": {"vertical": "monitoring"},
        },
    )
    assert train_resp.status_code == 200
    body = train_resp.json()
    assert body["status"] == "ok"
    model = body["model"]
    assert model["version"] == 1
    assert model["metrics"]["roc_auc"] >= 0.9

    # List & inspect
    assert len(client.get("/v1/models").json()["models"]) == 1
    assert client.get("/v1/models/monitoring.terminal-failure").status_code == 200

    # Score one risky terminal and one healthy terminal
    score_resp = client.post(
        "/v1/models/monitoring.terminal-failure/score",
        json={
            "rows": [
                {
                    "entity_id": "term-bad",
                    "features": {"retry_rate": 0.62, "p95_latency_ms": 820, "firmware": "v3.2"},
                },
                {
                    "entity_id": "term-good",
                    "features": {"retry_rate": 0.01, "p95_latency_ms": 95, "firmware": "v3.1"},
                },
            ],
            "top_reasons": 2,
        },
    )
    assert score_resp.status_code == 200
    scores = {s["entity_id"]: s for s in score_resp.json()["scores"]}
    assert scores["term-bad"]["score"] > 0.75
    assert scores["term-bad"]["risk_band"] == "high"
    assert len(scores["term-bad"]["reasons"]) == 2
    assert scores["term-good"]["score"] < 0.25
    assert scores["term-good"]["risk_band"] == "low"

    # Retraining bumps version to 2
    retrain = client.post(
        "/v1/models",
        json={"model_id": "monitoring.terminal-failure", "rows": rows, "algorithm": "gbdt"},
    )
    assert retrain.status_code == 200
    assert retrain.json()["model"]["version"] == 2
    assert retrain.json()["model"]["algorithm_used"] == "gbdt"

    # Delete removes model
    assert client.delete("/v1/models/monitoring.terminal-failure").status_code == 204
    assert client.get("/v1/models/monitoring.terminal-failure").status_code == 404


def test_hotels_vertical_propensity_and_schema_warnings(monkeypatch, tmp_path):
    client = _client_with_tmp_models(monkeypatch, tmp_path)
    rows = _generate_hotels_rows()

    train_resp = client.post(
        "/v1/models",
        json={
            "model_id": "hotels.booking-cancel",
            "rows": rows,
            "algorithm": "auto",
            "metadata": {"vertical": "hotels"},
        },
    )
    assert train_resp.status_code == 200
    assert train_resp.json()["status"] == "ok"
    assert train_resp.json()["model"]["metrics"]["roc_auc"] >= 0.9

    # Score with one missing feature ('adr') and one unseen feature ('vip_code')
    score_resp = client.post(
        "/v1/models/hotels.booking-cancel/score",
        json={
            "rows": [
                {
                    "entity_id": "bk-likely-cancel",
                    "features": {
                        "lead_days": 110,
                        "channel": "ota_free_cancel",
                        "refundable": True,
                        "vip_code": "gold",
                    },
                },
                {
                    "entity_id": "bk-safe",
                    "features": {
                        "lead_days": 3,
                        "channel": "direct",
                        "refundable": False,
                        "vip_code": "none",
                    },
                },
            ]
        },
    )
    assert score_resp.status_code == 200
    body = score_resp.json()
    assert len(body["schema_warnings"]) == 2
    scores = {s["entity_id"]: s for s in body["scores"]}
    assert scores["bk-likely-cancel"]["score"] > scores["bk-safe"]["score"]
    assert scores["bk-likely-cancel"]["risk_band"] == "high"
    assert scores["bk-safe"]["risk_band"] == "low"


def test_quality_and_data_sufficiency_guards(monkeypatch, tmp_path):
    client = _client_with_tmp_models(monkeypatch, tmp_path)

    # Guard 1: too few rows
    short_resp = client.post(
        "/v1/models",
        json={"model_id": "too-small", "rows": _generate_monitoring_rows(n=25)},
    )
    assert short_resp.status_code == 200
    assert short_resp.json()["status"] == "insufficient_data"
    assert client.get("/v1/models/too-small").status_code == 404

    # Guard 2: pure random noise fails min_auc gate and is not saved
    rng = random.Random(99)
    start = datetime(2026, 10, 1, 0, 0, tzinfo=UTC)
    noise_rows = [
        {
            "entity_id": f"e-{i}",
            "ts": (start + timedelta(hours=i)).isoformat(),
            "features": {"x1": rng.random(), "x2": rng.random()},
            "label": rng.randint(0, 1),
        }
        for i in range(120)
    ]
    noise_resp = client.post(
        "/v1/models",
        json={"model_id": "pure-noise", "rows": noise_rows, "min_auc": 0.75},
    )
    assert noise_resp.status_code == 200
    assert noise_resp.json()["status"] == "insufficient_data"
    assert client.get("/v1/models/pure-noise").status_code == 404


def test_drift_detection_flags_shifted_distribution(monkeypatch, tmp_path):
    client = _client_with_tmp_models(monkeypatch, tmp_path)
    rows = _generate_monitoring_rows(n=160)
    assert (
        client.post("/v1/models", json={"model_id": "monitoring.drift-test", "rows": rows}).json()[
            "status"
        ]
        == "ok"
    )

    # Similar distribution -> no drift
    normal_batch = [{"entity_id": r["entity_id"], "features": r["features"]} for r in rows[-40:]]
    ok_drift = client.post(
        "/v1/models/monitoring.drift-test/drift",
        json={"rows": normal_batch},
    )
    assert ok_drift.status_code == 200
    assert ok_drift.json()["overall_drifted"] is False

    # Strongly shifted distribution -> drift flagged
    shifted_batch = [
        {
            "entity_id": f"term-{i}",
            "features": {"retry_rate": 0.95, "p95_latency_ms": 2500.0, "firmware": "v4.0"},
        }
        for i in range(30)
    ]
    bad_drift = client.post(
        "/v1/models/monitoring.drift-test/drift",
        json={"rows": shifted_batch},
    )
    assert bad_drift.status_code == 200
    body = bad_drift.json()
    assert body["overall_drifted"] is True
    assert body["drifted_feature_count"] >= 2
