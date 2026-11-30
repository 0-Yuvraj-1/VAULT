"""Integration tests for VAULT FastAPI endpoints."""

from io import BytesIO

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from vault.main import app
from vault.services import ImageAnalysisReport, RegionRecommendation, get_image_analyzer


def _generate_png(width: int = 128, height: int = 128) -> bytes:
    rng = np.random.default_rng(123)
    arr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


class _StubAnalyzer:
    """Test-only analyzer verifying clean integration port behavior."""

    def analyze_image(self, image_bytes: bytes) -> ImageAnalysisReport:
        return ImageAnalysisReport(
            width=128,
            height=128,
            format="PNG",
            total_capacity_bytes=(128 * 128 * 3) // 8,
            texture_score=0.85,
            edge_density=0.42,
        )

    def recommend_regions(
        self,
        image_bytes: bytes,
        payload_size_bytes: int | None = None,
        max_regions: int = 3,
    ) -> list[RegionRecommendation]:
        return [
            RegionRecommendation(
                x=16,
                y=16,
                width=64,
                height=64,
                score=0.91,
                capacity_bytes=(64 * 64 * 3) // 8,
                reason="High local variance",
            )
        ]


def test_encrypt_and_decrypt_endpoints(client: TestClient) -> None:
    enc_resp = client.post(
        "/api/v1/encrypt",
        json={"message": "Hello VAULT API", "password": "api-password"},
    )
    assert enc_resp.status_code == 200
    enc_data = enc_resp.json()
    assert {"salt", "nonce", "ciphertext"} <= enc_data.keys()

    dec_resp = client.post(
        "/api/v1/decrypt",
        json={
            "salt": enc_data["salt"],
            "nonce": enc_data["nonce"],
            "ciphertext": enc_data["ciphertext"],
            "password": "api-password",
        },
    )
    assert dec_resp.status_code == 200
    assert dec_resp.json()["message"] == "Hello VAULT API"

    bad_dec = client.post(
        "/api/v1/decrypt",
        json={
            "salt": enc_data["salt"],
            "nonce": enc_data["nonce"],
            "ciphertext": enc_data["ciphertext"],
            "password": "wrong-password",
        },
    )
    assert bad_dec.status_code == 401
    assert bad_dec.json()["code"] == "decryption_failed"


def test_embed_and_extract_workflow(client: TestClient) -> None:
    cover_png = _generate_png(128, 128)

    embed_resp = client.post(
        "/api/v1/embed",
        files={"file": ("cover.png", cover_png, "image/png")},
        data={
            "message": "End-to-end API steganography message",
            "password": "vault-password",
            "mode": "adaptive",
        },
    )
    assert embed_resp.status_code == 200
    assert embed_resp.headers["content-type"] == "image/png"
    assert embed_resp.headers["x-vault-mode"] == "adaptive"
    stego_png = embed_resp.content

    extract_resp = client.post(
        "/api/v1/extract",
        files={"file": ("stego.png", stego_png, "image/png")},
        data={"password": "vault-password"},
    )
    assert extract_resp.status_code == 200
    body = extract_resp.json()
    assert body["message"] == "End-to-end API steganography message"
    assert body["mode"] == "adaptive"
    assert body["region"] is None


def test_embed_and_extract_manual_region_workflow(client: TestClient) -> None:
    cover_png = _generate_png(128, 128)

    embed_resp = client.post(
        "/api/v1/embed",
        files={"file": ("cover.png", cover_png, "image/png")},
        data={
            "message": "Manual region API test",
            "password": "vault-password",
            "mode": "manual_region",
            "region_x": "10",
            "region_y": "10",
            "region_width": "80",
            "region_height": "80",
        },
    )
    assert embed_resp.status_code == 200
    stego_png = embed_resp.content

    extract_resp = client.post(
        "/api/v1/extract",
        files={"file": ("stego.png", stego_png, "image/png")},
        data={
            "password": "vault-password",
            "region_x": "10",
            "region_y": "10",
            "region_width": "80",
            "region_height": "80",
        },
    )
    assert extract_resp.status_code == 200
    body = extract_resp.json()
    assert body["message"] == "Manual region API test"
    assert body["mode"] == "manual_region"
    assert body["region"] == {"x": 10, "y": 10, "width": 80, "height": 80}


def test_analysis_endpoints_return_501_when_unintegrated(client: TestClient) -> None:
    cover_png = _generate_png(64, 64)

    analyze_resp = client.post(
        "/api/v1/image/analyze",
        files={"file": ("cover.png", cover_png, "image/png")},
    )
    assert analyze_resp.status_code == 501
    assert analyze_resp.json()["code"] == "image_analysis_unavailable"

    recommend_resp = client.post(
        "/api/v1/regions/recommend",
        files={"file": ("cover.png", cover_png, "image/png")},
    )
    assert recommend_resp.status_code == 501
    assert recommend_resp.json()["code"] == "image_analysis_unavailable"


def test_analysis_and_recommended_embed_with_injected_analyzer(client: TestClient) -> None:
    app.dependency_overrides[get_image_analyzer] = lambda: _StubAnalyzer()
    try:
        cover_png = _generate_png(128, 128)

        analyze_resp = client.post(
            "/api/v1/image/analyze",
            files={"file": ("cover.png", cover_png, "image/png")},
        )
        assert analyze_resp.status_code == 200
        assert analyze_resp.json()["texture_score"] == 0.85

        rec_resp = client.post(
            "/api/v1/regions/recommend",
            files={"file": ("cover.png", cover_png, "image/png")},
        )
        assert rec_resp.status_code == 200
        assert len(rec_resp.json()["recommendations"]) == 1

        embed_resp = client.post(
            "/api/v1/embed",
            files={"file": ("cover.png", cover_png, "image/png")},
            data={
                "message": "Recommended region payload",
                "password": "pw",
                "mode": "recommended_region",
            },
        )
        assert embed_resp.status_code == 200
        assert embed_resp.headers["x-vault-mode"] == "recommended_region"
    finally:
        app.dependency_overrides.clear()
