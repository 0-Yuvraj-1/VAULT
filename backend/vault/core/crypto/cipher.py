"""AES-256-GCM authenticated encryption and decryption."""

import os
from dataclasses import dataclass

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from vault.core.crypto.kdf import SALT_SIZE, derive_key, generate_salt
from vault.exceptions import DecryptionError, EncryptionError

NONCE_SIZE: int = 12
GCM_TAG_SIZE: int = 16


@dataclass(frozen=True, slots=True)
class EncryptedBundle:
    """Container for authenticated ciphertext and its cryptographic parameters."""

    salt: bytes
    nonce: bytes
    ciphertext: bytes


def encrypt_bytes(
    plaintext: bytes,
    password: str,
    associated_data: bytes | None = None,
    salt: bytes | None = None,
    nonce: bytes | None = None,
) -> EncryptedBundle:
    """Encrypt plaintext bytes using Argon2id + AES-256-GCM.

    Generates a fresh random salt and 96-bit nonce unless explicitly provided.
    """
    if not isinstance(plaintext, (bytes, bytearray)):
        raise EncryptionError("Plaintext must be bytes.")
    if not password:
        raise EncryptionError("Password must not be empty.")

    actual_salt = generate_salt() if salt is None else salt
    actual_nonce = os.urandom(NONCE_SIZE) if nonce is None else nonce
    if len(actual_salt) != SALT_SIZE:
        raise EncryptionError(f"Salt must be exactly {SALT_SIZE} bytes.")
    if len(actual_nonce) != NONCE_SIZE:
        raise EncryptionError(f"Nonce must be exactly {NONCE_SIZE} bytes.")

    key = derive_key(password, actual_salt)

    try:
        aesgcm = AESGCM(key)
        ciphertext = aesgcm.encrypt(actual_nonce, bytes(plaintext), associated_data)
    except Exception as exc:
        raise EncryptionError("Encryption failed.") from exc

    return EncryptedBundle(salt=actual_salt, nonce=actual_nonce, ciphertext=ciphertext)


def decrypt_bytes(
    ciphertext: bytes,
    password: str,
    salt: bytes,
    nonce: bytes,
    associated_data: bytes | None = None,
) -> bytes:
    """Verify authentication tag and decrypt AES-256-GCM ciphertext.

    Rejects wrong passwords and tampered ciphertext without returning partial data.
    """
    if not password:
        raise DecryptionError("Password must not be empty.")
    if len(salt) != SALT_SIZE:
        raise DecryptionError("Invalid salt length.")
    if len(nonce) != NONCE_SIZE:
        raise DecryptionError("Invalid nonce length.")
    if len(ciphertext) < GCM_TAG_SIZE:
        raise DecryptionError("Ciphertext is truncated or invalid.")

    try:
        key = derive_key(password, salt)
        aesgcm = AESGCM(key)
        return aesgcm.decrypt(nonce, ciphertext, associated_data)
    except InvalidTag as exc:
        raise DecryptionError("Authentication failed: incorrect password or tampered data.") from exc
    except DecryptionError:
        raise
    except Exception as exc:
        raise DecryptionError("Decryption failed.") from exc
