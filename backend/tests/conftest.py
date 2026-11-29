import pytest
from fastapi.testclient import TestClient

from vault.main import app


@pytest.fixture
def client() -> TestClient:
    """Provide a FastAPI test client for integration tests."""
    return TestClient(app)
