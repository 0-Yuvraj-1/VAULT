# Development & API Guide

## Environment Setup

1. **Backend**: Activate the virtual environment, install dependencies with `pip install -e ".[dev]"` inside `backend/`, and copy `backend/.env.example` to `backend/.env`.
2. **Frontend**: Install packages inside `frontend/` with `npm install` and copy `frontend/.env.example` to `frontend/.env`.

## Running Locally

- **Backend API**: From `backend/`, run `uvicorn vault.main:app --reload` (default: `http://localhost:8000`, interactive docs at `/docs`).
- **Frontend App**: From `frontend/`, run `npm run dev` (default: `http://localhost:5173`).

## Testing

- **Backend tests**: From `backend/`, run `pytest`.
  - `backend/tests/unit/`: Cryptography, payload serialization, and adaptive LSB steganography tests.
  - `backend/tests/integration/`: FastAPI endpoint and end-to-end workflow tests.

## Supported Image Formats & Limitations

- **Supported**: Lossless **PNG** (`RGB`, `RGBA`, and convertible PNG modes).
- **Unsupported**: **JPEG**, WebP, GIF, and other lossy formats are rejected because lossy compression destroys LSB payloads.
- **Upload Limit**: Configured via `MAX_UPLOAD_SIZE_BYTES` (default: 20 MiB; returns HTTP `413`).
- **Capacity**: `floor((width * height * 3) / 8)` bytes total; `71` bytes are used by the 55-byte payload header and 16-byte AES-GCM tag.

## API Reference & Frontend Integration

### `GET /health`
Returns `{ "status": "ok", "service": "VAULT API" }`.

### `POST /api/v1/encrypt` (JSON)
Request:
```json
{ "message": "Secret text", "password": "strong-password" }
```
Response (`200 OK`):
```json
{ "salt": "<base64>", "nonce": "<base64>", "ciphertext": "<base64>" }
```

### `POST /api/v1/decrypt` (JSON)
Request:
```json
{ "salt": "<base64>", "nonce": "<base64>", "ciphertext": "<base64>", "password": "strong-password" }
```
Response (`200 OK`):
```json
{ "message": "Secret text" }
```

### `POST /api/v1/embed` (`multipart/form-data`)
Form fields:
- `file`: PNG file
- `message`: Plaintext string
- `password`: Encryption password
- `mode`: `"adaptive"` (default), `"manual_region"`, or `"recommended_region"`
- `region_x`, `region_y`, `region_width`, `region_height` (required for `manual_region`)

Response (`200 OK`): Binary `image/png` download (`Content-Disposition: attachment; filename="vault_stego.png"`) with headers `X-Vault-Mode`, `X-Vault-Capacity-Bytes`, and `X-Vault-Used-Bytes`.

### `POST /api/v1/extract` (`multipart/form-data`)
Form fields:
- `file`: Stego PNG file
- `password`: Decryption password
- `region_x`, `region_y`, `region_width`, `region_height` (required when extracting from a region-embedded PNG)

Response (`200 OK`):
```json
{ "message": "Secret text", "mode": "adaptive", "region": null }
```

### `POST /api/v1/image/analyze` & `POST /api/v1/regions/recommend` (`multipart/form-data`)
Accepts `file` (and optional `payload_size_bytes`, `max_regions` on `/regions/recommend`). Returns structured JSON once `vault.core.imaging` is integrated, or `501 Not Implemented` prior to integration.
