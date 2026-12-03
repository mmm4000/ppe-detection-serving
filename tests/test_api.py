from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from ppe_serving.api import app, MAX_BATCH_SIZE

SAMPLE_IMG = Path("data/sample_public/source-0e59077ef44d89df66fa8b340b15aca0.jpg")


@pytest.fixture(scope="module")
def client():
    # 使用 with 語法才會觸發 FastAPI 的 lifespan（模型載入與暖機）
    with TestClient(app) as c:
        yield c


def test_health_check(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "device" in data


def test_predict_valid_image(client: TestClient):
    assert SAMPLE_IMG.exists(), f"找不到公開測試圖片: {SAMPLE_IMG}"
    with open(SAMPLE_IMG, "rb") as f:
        resp = client.post("/predict", files={"file": (SAMPLE_IMG.name, f, "image/jpeg")})

    assert resp.status_code == 200
    data = resp.json()
    assert data["person_count"] == 3
    assert len(data["detections"]) == 3
    assert any(d["is_violation"] for d in data["detections"])


def test_predict_invalid_image_returns_400(client: TestClient):
    resp = client.post(
        "/predict",
        files={"file": ("corrupted.jpg", b"not-a-real-image", "image/jpeg")},
    )
    assert resp.status_code == 400


def test_predict_batch_exceeds_limit_returns_400(client: TestClient):
    dummy_files = [
        ("files", (f"img_{i}.jpg", b"fake", "image/jpeg"))
        for i in range(MAX_BATCH_SIZE + 1)
    ]
    resp = client.post("/predict/batch", files=dummy_files)
    assert resp.status_code == 400
    
def test_predict_batch_valid_images(client: TestClient):
    assert SAMPLE_IMG.exists(), f"找不到公開測試圖片: {SAMPLE_IMG}"
    img_bytes = SAMPLE_IMG.read_bytes()
    files = [
        ("files", ("img_1.jpg", img_bytes, "image/jpeg")),
        ("files", ("img_2.jpg", img_bytes, "image/jpeg")),
    ]
    resp = client.post("/predict/batch", files=files)
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_images"] == 2
    assert len(data["results"]) == 2
    assert data["results"][0]["frame_index"] == 0
    assert data["results"][1]["frame_index"] == 1
    assert data["results"][0]["person_count"] == 3