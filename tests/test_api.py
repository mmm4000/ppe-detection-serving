import os
import re
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from ppe_serving.api import MAX_BATCH_SIZE, app
from ppe_serving.schemas import (
    AttributePrediction,
    FrameInferenceResponse,
    PersonPPEDetection,
)

SAMPLE_IMG = Path("data/sample_public/source-0e59077ef44d89df66fa8b340b15aca0.jpg")
USE_REAL_MODEL = os.getenv("PPE_USE_REAL_MODEL") == "1"


class FakePPEPipelinePredictor:
    """無 GPU / 無權重環境用的輕量替身，嚴格遵守正式 Schema 契約。"""

    def __init__(
        self, config_path: str = "configs/config.yaml", use_half: bool = True
    ):
        self.config_path = config_path
        self.use_half = use_half

    def _build_response(self, frame_index: int = 0) -> FrameInferenceResponse:
        detections = [
            PersonPPEDetection(
                track_id=-1,
                bbox=(10, 20, 110, 220),
                helmet=AttributePrediction(label="hardhat", confidence=0.95),
                vest=AttributePrediction(label="vest", confidence=0.92),
                is_violation=False,
            ),
            PersonPPEDetection(
                track_id=-1,
                bbox=(150, 20, 250, 220),
                helmet=AttributePrediction(label="hardhat", confidence=0.91),
                vest=AttributePrediction(label="no-vest", confidence=0.88),
                is_violation=True,
            ),
            PersonPPEDetection(
                track_id=-1,
                bbox=(300, 20, 400, 220),
                helmet=AttributePrediction(label="hardhat", confidence=0.94),
                vest=AttributePrediction(label="vest", confidence=0.90),
                is_violation=False,
            ),
        ]
        return FrameInferenceResponse(
            frame_index=frame_index,
            inference_time_ms=12.5,
            person_count=len(detections),
            detections=detections,
        )

    def predict_image(self, frame: np.ndarray) -> FrameInferenceResponse:
        return self._build_response(frame_index=0)

    def predict_batch(self, frames: list[np.ndarray]) -> list[FrameInferenceResponse]:
        return [self._build_response(frame_index=i) for i in range(len(frames))]


def _get_sample_image_bytes() -> tuple[str, bytes]:
    if USE_REAL_MODEL:
        assert SAMPLE_IMG.exists(), f"找不到公開測試圖片: {SAMPLE_IMG}"
        return SAMPLE_IMG.name, SAMPLE_IMG.read_bytes()

    img = np.zeros((120, 160, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return "synthetic_test.jpg", buf.tobytes()


def _parse_metric(metrics_text: str, metric_key: str) -> float:
    pattern = rf"^{re.escape(metric_key)}\s+([0-9.eE+-]+)$"
    match = re.search(pattern, metrics_text, flags=re.MULTILINE)
    assert match is not None, f"在 /metrics 找不到指標: {metric_key}"
    return float(match.group(1))


@pytest.fixture(scope="module")
def client():
    if USE_REAL_MODEL:
        with TestClient(app) as c:
            yield c
    else:
        with (
            patch("ppe_serving.api.PPEPipelinePredictor", FakePPEPipelinePredictor),
            TestClient(app) as c,
        ):
            yield c


def test_health_check(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "device" in data


def test_predict_valid_image(client: TestClient):
    filename, img_bytes = _get_sample_image_bytes()
    resp = client.post("/predict", files={"file": (filename, img_bytes, "image/jpeg")})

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
    _, img_bytes = _get_sample_image_bytes()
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


def test_metrics_records_inference_and_violations(client: TestClient):
    before = client.get("/metrics")
    assert before.status_code == 200
    persons_before = _parse_metric(before.text, "ppe_detected_persons_total")
    no_vest_before = _parse_metric(
        before.text, 'ppe_violations_total{violation_type="no-vest"}'
    )
    no_hardhat_before = _parse_metric(
        before.text, 'ppe_violations_total{violation_type="no-hardhat"}'
    )

    filename, img_bytes = _get_sample_image_bytes()
    pred_resp = client.post(
        "/predict", files={"file": (filename, img_bytes, "image/jpeg")}
    )
    assert pred_resp.status_code == 200

    after = client.get("/metrics")
    assert after.status_code == 200
    assert "ppe_gpu_queue_waiting" in after.text
    assert 'ppe_inference_duration_seconds_count{endpoint="/predict"}' in after.text
    assert (
        _parse_metric(after.text, "ppe_detected_persons_total") - persons_before == 3.0
    )
    assert (
        _parse_metric(after.text, 'ppe_violations_total{violation_type="no-vest"}')
        - no_vest_before
        == 1.0
    )
    assert (
        _parse_metric(after.text, 'ppe_violations_total{violation_type="no-hardhat"}')
        - no_hardhat_before
        == 0.0
    )