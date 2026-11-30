"""Pydantic request and response schemas for the VAULT API."""

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response payload."""

    status: str
    service: str


class ErrorResponse(BaseModel):
    """Structured error response."""

    detail: str
    code: str


class RegionSchema(BaseModel):
    """Rectangular region coordinates in pixels."""

    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class RegionRecommendationSchema(RegionSchema):
    """Ranked region recommendation returned by image analysis."""

    score: float
    capacity_bytes: int = Field(ge=0)
    reason: str | None = None


class ImageAnalyzeResponse(BaseModel):
    """Response from image analysis endpoint."""

    width: int
    height: int
    format: str
    total_capacity_bytes: int
    texture_score: float | None = None
    edge_density: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RegionRecommendResponse(BaseModel):
    """Response from region recommendation endpoint."""

    recommendations: list[RegionRecommendationSchema]


class EncryptRequest(BaseModel):
    """Request payload for standalone message encryption."""

    message: str = Field(min_length=1)
    password: str = Field(min_length=1)


class EncryptResponse(BaseModel):
    """Response payload for standalone message encryption."""

    salt: str
    nonce: str
    ciphertext: str


class DecryptRequest(BaseModel):
    """Request payload for standalone message decryption."""

    salt: str = Field(min_length=1)
    nonce: str = Field(min_length=1)
    ciphertext: str = Field(min_length=1)
    password: str = Field(min_length=1)


class DecryptResponse(BaseModel):
    """Response payload for standalone message decryption."""

    message: str


EmbedModeStr = Literal["adaptive", "manual_region", "recommended_region"]


class ExtractResponse(BaseModel):
    """Response payload for steganographic extraction and decryption."""

    message: str
    mode: EmbedModeStr
    region: RegionSchema | None = None
