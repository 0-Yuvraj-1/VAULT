from fastapi.testclient import TestClient


def test_health_check(client: TestClient) -> None:
    """Verify the health endpoint returns an ok status."""
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert "service" in payload
