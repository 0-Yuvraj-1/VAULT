"""Application service orchestrating cryptography and adaptive LSB steganography."""

import base64
import binascii
import os
from dataclasses import dataclass

from vault.core.crypto import (
    GCM_TAG_SIZE,
    HEADER_SIZE,
    NONCE_SIZE,
    PAYLOAD_VERSION,
    EmbeddingMode,
    PayloadHeader,
    RegionBox,
    decrypt_bytes,
    encrypt_bytes,
    generate_salt,
    serialize_payload,
)
from vault.core.crypto.payload import RESERVED_FLAGS
from vault.core.steganography import (
    EmbedResult,
    embed_payload_into_png,
    extract_payload_from_png,
)
from vault.exceptions import CapacityExceededError, InvalidPayloadError
from vault.services.interfaces import ImageAnalyzerPort


@dataclass(frozen=True, slots=True)
class EncryptTextResult:
    """Base64-encoded output of standalone message encryption."""

    salt: str
    nonce: str
    ciphertext: str


@dataclass(frozen=True, slots=True)
class ExtractTextResult:
    """Decrypted message and metadata recovered from a stego PNG."""

    message: str
    mode: EmbeddingMode
    region: RegionBox | None


def encrypt_message(message: str, password: str) -> EncryptTextResult:
    """Encrypt a UTF-8 message using Argon2id + AES-256-GCM."""
    plaintext = message.encode("utf-8")
    bundle = encrypt_bytes(plaintext, password)
    return EncryptTextResult(
        salt=base64.b64encode(bundle.salt).decode("ascii"),
        nonce=base64.b64encode(bundle.nonce).decode("ascii"),
        ciphertext=base64.b64encode(bundle.ciphertext).decode("ascii"),
    )


def decrypt_message(
    *,
    salt_b64: str,
    nonce_b64: str,
    ciphertext_b64: str,
    password: str,
) -> str:
    """Decrypt a base64-encoded AES-256-GCM payload into UTF-8 text."""
    try:
        salt = base64.b64decode(salt_b64, validate=True)
        nonce = base64.b64decode(nonce_b64, validate=True)
        ciphertext = base64.b64decode(ciphertext_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidPayloadError("Invalid base64 encoding in encrypted payload.") from exc

    plaintext = decrypt_bytes(
        ciphertext=ciphertext,
        password=password,
        salt=salt,
        nonce=nonce,
    )
    try:
        return plaintext.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidPayloadError("Decrypted payload is not valid UTF-8 text.") from exc


def embed_message(
    *,
    image_bytes: bytes,
    message: str,
    password: str,
    mode: EmbeddingMode = EmbeddingMode.ADAPTIVE,
    region: RegionBox | None = None,
    analyzer: ImageAnalyzerPort | None = None,
) -> EmbedResult:
    """Encrypt a message and embed it into a PNG image."""
    plaintext = message.encode("utf-8")
    expected_ct_len = len(plaintext) + GCM_TAG_SIZE

    resolved_region = region
    if mode == EmbeddingMode.RECOMMENDED_REGION and resolved_region is None:
        if analyzer is None:
            raise InvalidPayloadError("Image analyzer is required for recommended region mode.")
        recommendations = analyzer.recommend_regions(
            image_bytes,
            payload_size_bytes=HEADER_SIZE + expected_ct_len,
            max_regions=3,
        )
        if not recommendations:
            raise CapacityExceededError("No suitable region found for the requested payload size.")
        top = recommendations[0]
        resolved_region = RegionBox(x=top.x, y=top.y, width=top.width, height=top.height)

    salt = generate_salt()
    nonce = os.urandom(NONCE_SIZE)
    header = PayloadHeader(
        version=PAYLOAD_VERSION,
        mode=mode,
        flags=RESERVED_FLAGS,
        salt=salt,
        nonce=nonce,
        region=resolved_region if mode != EmbeddingMode.ADAPTIVE else None,
        ciphertext_length=expected_ct_len,
    )
    header_bytes = header.to_bytes()

    bundle = encrypt_bytes(
        plaintext=plaintext,
        password=password,
        associated_data=header_bytes,
        salt=salt,
        nonce=nonce,
    )
    serialized = serialize_payload(header, bundle.ciphertext)
    return embed_payload_into_png(
        image_bytes=image_bytes,
        payload_bytes=serialized,
        mode=mode,
        region=resolved_region,
    )


def extract_message(
    *,
    image_bytes: bytes,
    password: str,
    region: RegionBox | None = None,
) -> ExtractTextResult:
    """Extract and decrypt a hidden message from a stego PNG image."""
    payload = extract_payload_from_png(image_bytes=image_bytes, region=region)
    header_bytes = payload.header.to_bytes()
    plaintext = decrypt_bytes(
        ciphertext=payload.ciphertext,
        password=password,
        salt=payload.header.salt,
        nonce=payload.header.nonce,
        associated_data=header_bytes,
    )
    try:
        message = plaintext.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidPayloadError("Decrypted payload is not valid UTF-8 text.") from exc

    return ExtractTextResult(
        message=message,
        mode=payload.header.mode,
        region=payload.header.region,
    )
