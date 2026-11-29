from fastapi import APIRouter

from vault.api.schemas import HealthResponse
from vault.config import settings

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health_check() -> HealthResponse:
    """Return service health status."""
    return HealthResponse(status="ok", service=settings.app_name)
