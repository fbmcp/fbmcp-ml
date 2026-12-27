"""Tests for Drain log template clustering."""

from fastapi.testclient import TestClient

from fbmcp_ml.main import app


def test_cluster_patterns_groups_templates_and_detects_new_patterns() -> None:
    client = TestClient(app)
    payload = {
        "lines": [
            {
                "ts": "2026-12-26T10:00:00Z",
                "message": "Timeout connecting to 10.0.1.4 after 5012ms",
                "source": "term-01",
            },
            {
                "ts": "2026-12-26T10:05:00Z",
                "message": "Timeout connecting to 10.0.1.9 after 3020ms",
                "source": "term-02",
            },
            {
                "ts": "2026-12-26T10:10:00Z",
                "message": "Card reader firmware mismatch 9f2a1c00-1111-2222-3333-444455556666",
                "source": "term-01",
            },
        ],
        "baseline_lines": [
            {
                "ts": "2026-12-25T10:00:00Z",
                "message": "Timeout connecting to 10.0.1.4 after 1000ms",
                "source": "term-01",
            },
        ],
        "max_clusters": 10,
    }
    res = client.post("/v1/patterns/cluster", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["total_lines"] == 3
    assert len(body["clusters"]) == 2

    top = body["clusters"][0]
    assert top["count"] == 2
    assert "<IP>" in top["template"]
    assert "<NUM>" in top["template"]
    assert top["is_new"] is False
    assert top["baseline_count"] == 1

    novel = body["clusters"][1]
    assert novel["count"] == 1
    assert "<UUID>" in novel["template"]
    assert novel["is_new"] is True
