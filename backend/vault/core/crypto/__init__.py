"""Cryptography and payload serialization package for VAULT."""

from vault.core.crypto.cipher import (
    GCM_TAG_SIZE,
    NONCE_SIZE,
    EncryptedBundle,
    decrypt_bytes,
    encrypt_bytes,
)
from vault.core.crypto.kdf import SALT_SIZE, derive_key, generate_salt
from vault.core.crypto.payload import (
    HEADER_SIZE,
    MAGIC,
    PAYLOAD_VERSION,
    EmbeddingMode,
    PayloadHeader,
    RegionBox,
    SerializedPayload,
    deserialize_payload,
    parse_header,
    serialize_payload,
)

__all__ = [
    "GCM_TAG_SIZE",
    "HEADER_SIZE",
    "MAGIC",
    "NONCE_SIZE",
    "PAYLOAD_VERSION",
    "SALT_SIZE",
    "EmbeddingMode",
    "EncryptedBundle",
    "PayloadHeader",
    "RegionBox",
    "SerializedPayload",
    "decrypt_bytes",
    "derive_key",
    "deserialize_payload",
    "encrypt_bytes",
    "generate_salt",
    "parse_header",
    "serialize_payload",
]
