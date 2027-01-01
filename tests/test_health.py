"""Health and OpenAPI tests."""

from fastapi.testclient import TestClient

from fbmcp_ml.config import Settings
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


def test_listens_inside_its_container_only():
    assert Settings.model_fields["host"].default == "127.0.0.1"
