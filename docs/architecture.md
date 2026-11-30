# VAULT Architecture & Security Specification

## Overview

VAULT is structured as two independent applications—a Python/FastAPI backend and a React/Vite/TypeScript frontend—communicating over HTTP.

## Cryptographic Design

- **Key Derivation**: `Argon2id` (`argon2-cffi`) with a fresh 16-byte random salt (`os.urandom(16)`), `time_cost=3`, `memory_cost=65536` (64 MiB), `parallelism=4`, producing a 256-bit (32-byte) key.
- **Authenticated Encryption**: `AES-256-GCM` (`cryptography`) with a fresh 12-byte random nonce (`os.urandom(12)`) and 16-byte authentication tag.
- **Header Authentication (AAD)**: The 55-byte binary payload header is passed as Additional Authenticated Data (AAD) to AES-256-GCM so any tampering with version, mode, region coordinates, or length fails tag verification.
- **Secret Hygiene**: Passwords and derived keys are never stored, persisted, or logged. Decryption never returns partial plaintext on authentication failure.

## Deterministic Payload Format (v1)

All multi-byte integers use big-endian network byte order (`>4sBBB16s12s5I`, 55 bytes total):

| Offset | Size (bytes) | Field | Description |
| :--- | :--- | :--- | :--- |
| `0` | `4` | `magic` | `b"VLTP"` |
| `4` | `1` | `version` | `1` |
| `5` | `1` | `mode` | `1` = `adaptive`, `2` = `manual_region`, `3` = `recommended_region` |
| `6` | `1` | `flags` | `0` (reserved) |
| `7` | `16` | `salt` | Random Argon2id salt |
| `23` | `12` | `nonce` | Random AES-GCM nonce |
| `35` | `16` | `region` | `x, y, width, height` (`uint32` each; `0` for `adaptive`) |
| `51` | `4` | `ciphertext_len` | Byte length of ciphertext + 16-byte GCM tag |
| `55` | `ciphertext_len` | `ciphertext` | AES-256-GCM encrypted payload + tag |

## Adaptive LSB Embedding & Extraction Algorithm

1. **Format Enforcement**: Only lossless **PNG** images are accepted. Lossy formats (such as JPEG) are rejected because compression destroys LSB data.
2. **Channel Preservation**: Embedding uses 1 LSB per `R, G, B` channel (3 bits/pixel). Alpha channels in `RGBA` PNGs are preserved untouched, and image dimensions are always preserved.
3. **LSB-Invariant Ordering**: Local spatial complexity (horizontal + vertical L1 gradients) is computed strictly on the 7 MSBs (`pixel & 0xFE`). Because LSB modifications do not alter `pixel & 0xFE`, embedding and extraction deterministically visit pixels in the exact same descending-complexity order.
4. **Region Support**:
   - `adaptive`: Uses the entire image.
   - `manual_region`: Restricts embedding strictly to `(x, y, width, height)` without modifying outside pixels.
   - `recommended_region`: Queries `ImageAnalyzerPort.recommend_regions` (integrated from `vault.core.imaging`) and embeds in the top-ranked region.

## Image Analysis Integration Port

`vault/services/interfaces.py` defines `ImageAnalyzerPort` (`analyze_image`, `recommend_regions`), wired via `DefaultImageAnalyzerAdapter` in `vault/services/image_analysis.py`. Until `vault.core.imaging` exports `analyze_image` and `recommend_regions`, `/api/v1/image/analyze` and `/api/v1/regions/recommend` return HTTP `501 Not Implemented` without fabricating results.
