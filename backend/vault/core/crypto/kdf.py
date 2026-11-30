"""Argon2id password-based key derivation."""

import os

from argon2.low_level import Type, hash_secret_raw

from vault.exceptions import EncryptionError

SALT_SIZE: int = 16
KEY_SIZE: int = 32
ARGON2_TIME_COST: int = 3
ARGON2_MEMORY_COST: int = 65536  # 64 MiB
ARGON2_PARALLELISM: int = 4


def generate_salt() -> bytes:
    """Generate a cryptographically secure random 128-bit salt."""
    return os.urandom(SALT_SIZE)


def derive_key(password: str, salt: bytes) -> bytes:
    """Derive a 256-bit encryption key from a password and salt using Argon2id.

    Never stores or logs the password or derived key.
    """
    if not password:
        raise EncryptionError("Password must not be empty.")
    if len(salt) != SALT_SIZE:
        raise EncryptionError(f"Salt must be exactly {SALT_SIZE} bytes.")

    return hash_secret_raw(
        secret=password.encode("utf-8"),
        salt=salt,
        time_cost=ARGON2_TIME_COST,
        memory_cost=ARGON2_MEMORY_COST,
        parallelism=ARGON2_PARALLELISM,
        hash_len=KEY_SIZE,
        type=Type.ID,
    )
