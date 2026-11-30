"""Unit tests for Argon2id + AES-256-GCM cryptography."""

import pytest

from vault.core.crypto import decrypt_bytes, encrypt_bytes
from vault.exceptions import DecryptionError, EncryptionError


def test_encrypt_decrypt_round_trip() -> None:
    plaintext = b"Top secret VAULT message with unicode: \xf0\x9f\x94\x90"
    password = "correct-horse-battery-staple"
    aad = b"vault-header-v1"

    bundle = encrypt_bytes(plaintext, password, associated_data=aad)
    assert len(bundle.salt) == 16
    assert len(bundle.nonce) == 12
    assert bundle.ciphertext != plaintext

    recovered = decrypt_bytes(
        ciphertext=bundle.ciphertext,
        password=password,
        salt=bundle.salt,
        nonce=bundle.nonce,
        associated_data=aad,
    )
    assert recovered == plaintext


def test_wrong_password_rejected() -> None:
    bundle = encrypt_bytes(b"sensitive payload", "right-password")

    with pytest.raises(DecryptionError):
        decrypt_bytes(
            ciphertext=bundle.ciphertext,
            password="wrong-password",
            salt=bundle.salt,
            nonce=bundle.nonce,
        )


def test_tampered_ciphertext_rejected() -> None:
    bundle = encrypt_bytes(b"authentic data", "strong-pass")
    tampered = bytearray(bundle.ciphertext)
    tampered[0] ^= 0xFF

    with pytest.raises(DecryptionError):
        decrypt_bytes(
            ciphertext=bytes(tampered),
            password="strong-pass",
            salt=bundle.salt,
            nonce=bundle.nonce,
        )


def test_tampered_aad_rejected() -> None:
    bundle = encrypt_bytes(b"authentic data", "strong-pass", associated_data=b"header-1")

    with pytest.raises(DecryptionError):
        decrypt_bytes(
            ciphertext=bundle.ciphertext,
            password="strong-pass",
            salt=bundle.salt,
            nonce=bundle.nonce,
            associated_data=b"header-2",
        )


def test_empty_password_rejected() -> None:
    with pytest.raises(EncryptionError):
        encrypt_bytes(b"data", "")
