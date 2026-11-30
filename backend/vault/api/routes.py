"""FastAPI routes for VAULT."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Response, UploadFile

from vault.api.schemas import (
    DecryptRequest,
    DecryptResponse,
    EmbedModeStr,
    EncryptRequest,
    EncryptResponse,
    ExtractResponse,
    HealthResponse,
    ImageAnalyzeResponse,
    RegionRecommendationSchema,
    RegionRecommendResponse,
    RegionSchema,
)
from vault.config import settings
from vault.core.crypto import EmbeddingMode, RegionBox
from vault.exceptions import InvalidRegionError, UploadTooLargeError
from vault.services import (
    ImageAnalyzerPort,
    decrypt_message,
    embed_message,
    encrypt_message,
    extract_message,
    get_image_analyzer,
)

router = APIRouter()

_MODE_MAP: dict[EmbedModeStr, EmbeddingMode] = {
    "adaptive": EmbeddingMode.ADAPTIVE,
    "manual_region": EmbeddingMode.MANUAL_REGION,
    "recommended_region": EmbeddingMode.RECOMMENDED_REGION,
}
_MODE_REVERSE_MAP: dict[EmbeddingMode, EmbedModeStr] = {v: k for k, v in _MODE_MAP.items()}


async def _read_bounded_upload(file: UploadFile) -> bytes:
    """Read an uploaded file while enforcing the configured maximum upload size."""
    max_bytes = settings.max_upload_size_bytes
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 64)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise UploadTooLargeError(
                f"Uploaded file exceeds maximum allowed size of {max_bytes} bytes."
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _parse_optional_region(
    region_x: int | None,
    region_y: int | None,
    region_width: int | None,
    region_height: int | None,
) -> RegionBox | None:
    """Parse optional rectangular region form fields into a RegionBox."""
    values = (region_x, region_y, region_width, region_height)
    if all(v is None for v in values):
        return None
    if any(v is None for v in values):
        raise InvalidRegionError(
            "All region coordinates (region_x, region_y, region_width, region_height) must be provided together."
        )
    assert region_x is not None and region_y is not None
    assert region_width is not None and region_height is not None
    return RegionBox(x=region_x, y=region_y, width=region_width, height=region_height)


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health_check() -> HealthResponse:
    """Return service health status."""
    return HealthResponse(status="ok", service=settings.app_name)


@router.post("/api/v1/image/analyze", response_model=ImageAnalyzeResponse, tags=["analysis"])
async def analyze_image_endpoint(
    file: Annotated[UploadFile, File(...)],
    analyzer: Annotated[ImageAnalyzerPort, Depends(get_image_analyzer)],
) -> ImageAnalyzeResponse:
    """Analyze an uploaded image using the integrated image-analysis module."""
    image_bytes = await _read_bounded_upload(file)
    report = analyzer.analyze_image(image_bytes)
    return ImageAnalyzeResponse(
        width=report.width,
        height=report.height,
        format=report.format,
        total_capacity_bytes=report.total_capacity_bytes,
        texture_score=report.texture_score,
        edge_density=report.edge_density,
        metadata=report.metadata,
    )


@router.post("/api/v1/regions/recommend", response_model=RegionRecommendResponse, tags=["analysis"])
async def recommend_regions_endpoint(
    file: Annotated[UploadFile, File(...)],
    analyzer: Annotated[ImageAnalyzerPort, Depends(get_image_analyzer)],
    payload_size_bytes: Annotated[int | None, Form(ge=1)] = None,
    max_regions: Annotated[int, Form(ge=1, le=20)] = 3,
) -> RegionRecommendResponse:
    """Recommend embedding regions using the integrated image-analysis module."""
    image_bytes = await _read_bounded_upload(file)
    recommendations = analyzer.recommend_regions(
        image_bytes,
        payload_size_bytes=payload_size_bytes,
        max_regions=max_regions,
    )
    return RegionRecommendResponse(
        recommendations=[
            RegionRecommendationSchema(
                x=r.x,
                y=r.y,
                width=r.width,
                height=r.height,
                score=r.score,
                capacity_bytes=r.capacity_bytes,
                reason=r.reason,
            )
            for r in recommendations
        ]
    )


@router.post("/api/v1/encrypt", response_model=EncryptResponse, tags=["crypto"])
def encrypt_endpoint(body: EncryptRequest) -> EncryptResponse:
    """Encrypt a plaintext message using Argon2id + AES-256-GCM."""
    result = encrypt_message(body.message, body.password)
    return EncryptResponse(
        salt=result.salt,
        nonce=result.nonce,
        ciphertext=result.ciphertext,
    )


@router.post("/api/v1/decrypt", response_model=DecryptResponse, tags=["crypto"])
def decrypt_endpoint(body: DecryptRequest) -> DecryptResponse:
    """Decrypt and authenticate a base64-encoded AES-256-GCM payload."""
    plaintext = decrypt_message(
        salt_b64=body.salt,
        nonce_b64=body.nonce,
        ciphertext_b64=body.ciphertext,
        password=body.password,
    )
    return DecryptResponse(message=plaintext)


@router.post("/api/v1/embed", tags=["steganography"])
async def embed_endpoint(
    file: Annotated[UploadFile, File(...)],
    message: Annotated[str, Form(min_length=1)],
    password: Annotated[str, Form(min_length=1)],
    analyzer: Annotated[ImageAnalyzerPort, Depends(get_image_analyzer)],
    mode: Annotated[EmbedModeStr, Form()] = "adaptive",
    region_x: Annotated[int | None, Form()] = None,
    region_y: Annotated[int | None, Form()] = None,
    region_width: Annotated[int | None, Form()] = None,
    region_height: Annotated[int | None, Form()] = None,
) -> Response:
    """Encrypt a message and embed it into an uploaded PNG image."""
    image_bytes = await _read_bounded_upload(file)
    region = _parse_optional_region(region_x, region_y, region_width, region_height)
    result = embed_message(
        image_bytes=image_bytes,
        message=message,
        password=password,
        mode=_MODE_MAP[mode],
        region=region,
        analyzer=analyzer,
    )
    return Response(
        content=result.stego_png,
        media_type="image/png",
        headers={
            "Content-Disposition": 'attachment; filename="vault_stego.png"',
            "X-Vault-Mode": _MODE_REVERSE_MAP[result.mode],
            "X-Vault-Capacity-Bytes": str(result.capacity_bytes),
            "X-Vault-Used-Bytes": str(result.used_bytes),
        },
    )


@router.post("/api/v1/extract", response_model=ExtractResponse, tags=["steganography"])
async def extract_endpoint(
    file: Annotated[UploadFile, File(...)],
    password: Annotated[str, Form(min_length=1)],
    region_x: Annotated[int | None, Form()] = None,
    region_y: Annotated[int | None, Form()] = None,
    region_width: Annotated[int | None, Form()] = None,
    region_height: Annotated[int | None, Form()] = None,
) -> ExtractResponse:
    """Extract and decrypt a hidden message from an uploaded stego PNG image."""
    image_bytes = await _read_bounded_upload(file)
    region = _parse_optional_region(region_x, region_y, region_width, region_height)
    result = extract_message(
        image_bytes=image_bytes,
        password=password,
        region=region,
    )
    region_schema = (
        RegionSchema(
            x=result.region.x,
            y=result.region.y,
            width=result.region.width,
            height=result.region.height,
        )
        if result.region is not None
        else None
    )
    return ExtractResponse(
        message=result.message,
        mode=_MODE_REVERSE_MAP[result.mode],
        region=region_schema,
    )
