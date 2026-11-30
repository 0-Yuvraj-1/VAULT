"""Unit tests for VAULT binary payload serialization and validation."""

import os

import pytest

from vault.core.crypto import (
    HEADER_SIZE,
    PAYLOAD_VERSION,
    EmbeddingMode,
    PayloadHeader,
    RegionBox,
    deserialize_payload,
    parse_header,
    serialize_payload,
)
from vault.exceptions import InvalidPayloadError


def test_payload_serialization_round_trip_adaptive() -> None:
    ciphertext = os.urandom(32)
    header = PayloadHeader(
        version=PAYLOAD_VERSION,
        mode=EmbeddingMode.ADAPTIVE,
        flags=0,
        salt=os.urandom(16),
        nonce=os.urandom(12),
        region=None,
        ciphertext_length=len(ciphertext),
    )

    raw = serialize_payload(header, ciphertext)
    assert len(raw) == HEADER_SIZE + len(ciphertext)

    parsed = deserialize_payload(raw)
    assert parsed.header == header
    assert parsed.ciphertext == ciphertext


def test_payload_serialization_round_trip_region() -> None:
    ciphertext = os.urandom(24)
    region = RegionBox(x=10, y=20, width=100, height=80)
    header = PayloadHeader(
        version=PAYLOAD_VERSION,
        mode=EmbeddingMode.MANUAL_REGION,
        flags=0,
        salt=os.urandom(16),
        nonce=os.urandom(12),
        region=region,
        ciphertext_length=len(ciphertext),
    )

    raw = serialize_payload(header, ciphertext)
    parsed = deserialize_payload(raw)
    assert parsed.header.mode == EmbeddingMode.MANUAL_REGION
    assert parsed.header.region == region
    assert parsed.ciphertext == ciphertext


def test_invalid_magic_rejected() -> None:
    bad_header = b"NOPE" + b"\x00" * (HEADER_SIZE - 4)
    with pytest.raises(InvalidPayloadError):
        parse_header(bad_header)


def test_truncated_payload_rejected() -> None:
    ciphertext = os.urandom(32)
    header = PayloadHeader(
        version=PAYLOAD_VERSION,
        mode=EmbeddingMode.ADAPTIVE,
        flags=0,
        salt=os.urandom(16),
        nonce=os.urandom(12),
        region=None,
        ciphertext_length=len(ciphertext),
    )
    raw = serialize_payload(header, ciphertext)
    with pytest.raises(InvalidPayloadError):
        deserialize_payload(raw[:-5])


def test_unsupported_version_rejected() -> None:
    ciphertext = os.urandom(32)
    header = PayloadHeader(
        version=PAYLOAD_VERSION,
        mode=EmbeddingMode.ADAPTIVE,
        flags=0,
        salt=os.urandom(16),
        nonce=os.urandom(12),
        region=None,
        ciphertext_length=len(ciphertext),
    )
    raw = bytearray(serialize_payload(header, ciphertext))
    raw[4] = 99  # unsupported version
    with pytest.raises(InvalidPayloadError):
        parse_header(bytes(raw[:HEADER_SIZE]))
