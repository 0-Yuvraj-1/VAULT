"""Versioned, deterministic binary payload format for VAULT."""

import struct
from dataclasses import dataclass
from enum import IntEnum

from vault.core.crypto.cipher import GCM_TAG_SIZE, NONCE_SIZE
from vault.core.crypto.kdf import SALT_SIZE
from vault.exceptions import InvalidPayloadError

MAGIC: bytes = b"VLTP"
PAYLOAD_VERSION: int = 1
RESERVED_FLAGS: int = 0

# Header layout (big-endian):
#   magic (4s) | version (B) | mode (B) | flags (B) |
#   salt (16s) | nonce (12s) | region_x (I) | region_y (I) | region_w (I) | region_h (I) |
#   ciphertext_len (I)
HEADER_STRUCT = struct.Struct(">4sBBB16s12s5I")
HEADER_SIZE: int = HEADER_STRUCT.size  # 55 bytes


class EmbeddingMode(IntEnum):
    """Supported steganographic embedding modes."""

    ADAPTIVE = 1
    MANUAL_REGION = 2
    RECOMMENDED_REGION = 3


@dataclass(frozen=True, slots=True)
class RegionBox:
    """Rectangular region coordinates in pixels."""

    x: int
    y: int
    width: int
    height: int

    def validate(self) -> None:
        """Ensure region coordinates are non-negative with positive dimensions."""
        if self.x < 0 or self.y < 0 or self.width <= 0 or self.height <= 0:
            raise InvalidPayloadError("Region coordinates must have non-negative origin and positive size.")


@dataclass(frozen=True, slots=True)
class PayloadHeader:
    """Parsed metadata header of a VAULT steganographic payload."""

    version: int
    mode: EmbeddingMode
    flags: int
    salt: bytes
    nonce: bytes
    region: RegionBox | None
    ciphertext_length: int

    def to_bytes(self) -> bytes:
        """Serialize the header into deterministic 55-byte network-order bytes."""
        validate_header_fields(
            version=self.version,
            mode=self.mode,
            flags=self.flags,
            salt=self.salt,
            nonce=self.nonce,
            region=self.region,
            ciphertext_length=self.ciphertext_length,
        )
        rx, ry, rw, rh = (
            (self.region.x, self.region.y, self.region.width, self.region.height)
            if self.region is not None
            else (0, 0, 0, 0)
        )
        return HEADER_STRUCT.pack(
            MAGIC,
            self.version,
            int(self.mode),
            self.flags,
            self.salt,
            self.nonce,
            rx,
            ry,
            rw,
            rh,
            self.ciphertext_length,
        )


@dataclass(frozen=True, slots=True)
class SerializedPayload:
    """Complete parsed payload containing header and encrypted bytes."""

    header: PayloadHeader
    ciphertext: bytes


def validate_header_fields(
    *,
    version: int,
    mode: EmbeddingMode,
    flags: int,
    salt: bytes,
    nonce: bytes,
    region: RegionBox | None,
    ciphertext_length: int,
) -> None:
    """Validate all payload header fields before serialization or extraction."""
    if version != PAYLOAD_VERSION:
        raise InvalidPayloadError(f"Unsupported payload version: {version}.")
    if mode not in (EmbeddingMode.ADAPTIVE, EmbeddingMode.MANUAL_REGION, EmbeddingMode.RECOMMENDED_REGION):
        raise InvalidPayloadError(f"Unsupported embedding mode: {mode}.")
    if flags != RESERVED_FLAGS:
        raise InvalidPayloadError(f"Unsupported payload flags: {flags}.")
    if len(salt) != SALT_SIZE:
        raise InvalidPayloadError("Invalid salt length in payload header.")
    if len(nonce) != NONCE_SIZE:
        raise InvalidPayloadError("Invalid nonce length in payload header.")
    if ciphertext_length < GCM_TAG_SIZE:
        raise InvalidPayloadError("Invalid ciphertext length in payload header.")

    if mode in (EmbeddingMode.MANUAL_REGION, EmbeddingMode.RECOMMENDED_REGION):
        if region is None:
            raise InvalidPayloadError("Region metadata is required for region embedding modes.")
        region.validate()


def parse_header(raw_header: bytes) -> PayloadHeader:
    """Parse and validate a 55-byte payload header."""
    if len(raw_header) < HEADER_SIZE:
        raise InvalidPayloadError("Payload header is truncated.")

    magic, version, mode_val, flags, salt, nonce, rx, ry, rw, rh, ct_len = HEADER_STRUCT.unpack(
        raw_header[:HEADER_SIZE]
    )

    if magic != MAGIC:
        raise InvalidPayloadError("Invalid payload magic identifier; no VAULT payload found.")

    try:
        mode = EmbeddingMode(mode_val)
    except ValueError as exc:
        raise InvalidPayloadError(f"Unknown embedding mode: {mode_val}.") from exc

    region: RegionBox | None = None
    if mode in (EmbeddingMode.MANUAL_REGION, EmbeddingMode.RECOMMENDED_REGION):
        region = RegionBox(x=rx, y=ry, width=rw, height=rh)
    elif (rx, ry, rw, rh) != (0, 0, 0, 0):
        raise InvalidPayloadError("Unexpected region coordinates for adaptive mode.")

    validate_header_fields(
        version=version,
        mode=mode,
        flags=flags,
        salt=salt,
        nonce=nonce,
        region=region,
        ciphertext_length=ct_len,
    )

    return PayloadHeader(
        version=version,
        mode=mode,
        flags=flags,
        salt=salt,
        nonce=nonce,
        region=region,
        ciphertext_length=ct_len,
    )


def serialize_payload(header: PayloadHeader, ciphertext: bytes) -> bytes:
    """Serialize a validated header and ciphertext into a single byte stream."""
    if len(ciphertext) != header.ciphertext_length:
        raise InvalidPayloadError("Ciphertext length does not match header.")
    return header.to_bytes() + ciphertext


def deserialize_payload(raw_bytes: bytes) -> SerializedPayload:
    """Deserialize and validate a complete VAULT payload."""
    header = parse_header(raw_bytes)
    expected_total = HEADER_SIZE + header.ciphertext_length
    if len(raw_bytes) < expected_total:
        raise InvalidPayloadError("Payload is truncated.")
    if len(raw_bytes) > expected_total:
        raise InvalidPayloadError("Payload contains unexpected trailing bytes.")

    ciphertext = raw_bytes[HEADER_SIZE:expected_total]
    return SerializedPayload(header=header, ciphertext=ciphertext)
