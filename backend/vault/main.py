from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from vault.api.routes import router as api_router
from vault.config import settings
from vault.exceptions import (
    CapacityExceededError,
    DecryptionError,
    EncryptionError,
    ImageAnalysisUnavailableError,
    InvalidPayloadError,
    InvalidRegionError,
    UnsupportedImageFormatError,
    UploadTooLargeError,
    VaultError,
)

_EXCEPTION_STATUS_MAP: list[tuple[type[VaultError], int, str]] = [
    (UploadTooLargeError, 413, "upload_too_large"),
    (CapacityExceededError, 422, "capacity_exceeded"),
    (DecryptionError, 401, "decryption_failed"),
    (ImageAnalysisUnavailableError, 501, "image_analysis_unavailable"),
    (UnsupportedImageFormatError, 400, "unsupported_image_format"),
    (InvalidRegionError, 400, "invalid_region"),
    (InvalidPayloadError, 400, "invalid_payload"),
    (EncryptionError, 400, "encryption_failed"),
]


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        debug=settings.debug,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "Content-Disposition",
            "X-Vault-Mode",
            "X-Vault-Capacity-Bytes",
            "X-Vault-Used-Bytes",
        ],
    )

    @application.exception_handler(VaultError)
    async def vault_error_handler(_request: Request, exc: VaultError) -> JSONResponse:
        for exc_type, status_code, error_code in _EXCEPTION_STATUS_MAP:
            if isinstance(exc, exc_type):
                return JSONResponse(
                    status_code=status_code,
                    content={"detail": str(exc), "code": error_code},
                )
        return JSONResponse(
            status_code=400,
            content={"detail": "Request could not be processed.", "code": "vault_error"},
        )

    @application.exception_handler(Exception)
    async def unhandled_error_handler(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"detail": "An internal server error occurred.", "code": "internal_error"},
        )

    application.include_router(api_router)
    return application


app = create_app()
