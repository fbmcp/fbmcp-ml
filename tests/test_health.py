"""Health, OpenAPI, and optional token authentication tests."""

from fastapi.testclient import TestClient

from fbmcp_ml.config import get_settings
from fbmcp_ml.main import create_app


def test_health_and_openapi():
    client = TestClient(create_app())
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 200

    schema = client.get("/openapi.json")
    assert schema.status_code == 200
    paths = schema.json()["paths"]
    assert "/v1/anomaly/detect" in paths
    assert "/v1/attribution/explain" in paths
    assert "/v1/models" in paths
    assert "/v1/models/{model_id}/score" in paths
    assert "/v1/models/{model_id}/drift" in paths
    assert "/v1/forecast/predict" in paths
    assert "/v1/forecast/pace" in paths
    assert "/v1/precursors/mine" in paths


def test_service_token_enforcement(monkeypatch):
    monkeypatch.setenv("FBMCP_ML_API_TOKEN", "secret-test-token")
    get_settings.cache_clear()
    try:
        client = TestClient(create_app())
        payload = {"baseline": [], "current": []}

        # Missing token -> 401
        r_missing = client.post("/v1/attribution/explain", json=payload)
        assert r_missing.status_code == 401

        # Wrong token -> 401
        r_wrong = client.post(
            "/v1/attribution/explain",
            json=payload,
            headers={"Authorization": "Bearer wrong"},
        )
        assert r_wrong.status_code == 401

        # Valid token -> 200
        r_ok = client.post(
            "/v1/attribution/explain",
            json=payload,
            headers={"Authorization": "Bearer secret-test-token"},
        )
        assert r_ok.status_code == 200
    finally:
        monkeypatch.delenv("FBMCP_ML_API_TOKEN", raising=False)
        get_settings.cache_clear()
