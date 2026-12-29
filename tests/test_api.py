import os
import re
from collections.abc import Collection
from types import SimpleNamespace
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

USE_REAL_MODEL = os.getenv("USE_REAL_MODEL", "false").lower() in ("1", "true", "yes")


class FakeRegistry:
    """無 GPU 測試用假 CheckerRegistry，模擬動態項目查詢與合法性驗證。"""

    def __init__(self) -> None:
        self._items = [
            {
                "name": "helmet",
                "display_name": "安全帽",
                "backend": "fake",
                "positive_label": "hardhat",
                "negative_label": "no-hardhat",
            },
            {
                "name": "vest",
                "display_name": "反光背心",
                "backend": "fake",
                "positive_label": "vest",
                "negative_label": "no-vest",
            },
        ]
        self._names = [item["name"] for item in self._items]

    def list_metadata(self) -> list[dict[str, str]]:
        return list(self._items)

    def resolve_active(
        self, active_items: Collection[str] | None = None
    ) -> list[SimpleNamespace]:
        if active_items is None:
            return [SimpleNamespace(name=n) for n in self._names]
        requested = set(active_items)
        unknown = sorted(requested - set(self._names))
        if unknown:
            raise ValueError(
                f"不支援的檢查項目：{unknown}；目前可用：{self._names}"
            )
        return [SimpleNamespace(name=n) for n in self._names if n in requested]


class FakePPEPipelinePredictor:
    """無 GPU 測試用假推論引擎，回傳固定違規偵測結果並模擬 Stage 2 耗時。"""

    def __init__(
        self, config_path: str = "configs/config.yaml", use_half: bool = True
    ) -> None:
        self.use_half = False
        self.registry = FakeRegistry()
        self.available_items = ["helmet", "vest"]
        self.tracker_cfg = "configs/custom_bytetrack.yaml"

    def warmup_stage2(self) -> None:
        return None

    def _make_response(
        self,
        frame_index: int,
        active_items: Collection[str] | None = None,
        timings_out: dict[str, float] | None = None,
    ) -> FrameInferenceResponse:
        checked = [c.name for c in self.registry.resolve_active(active_items)]
        if timings_out is not None:
            for item in checked:
                timings_out[item] = timings_out.get(item, 0.0) + 0.005

        full_preds = {
            "helmet": AttributePrediction(label="no-hardhat", confidence=0.92),
            "vest": AttributePrediction(label="no-vest", confidence=0.88),
        }
        checks = {name: full_preds[name] for name in checked}
        violation_items = list(checked)
        unknown_pred = AttributePrediction(label="unknown", confidence=0.0)

        det = PersonPPEDetection(
            track_id=-1,
            bbox=(100, 120, 220, 420),
            helmet=checks.get("helmet", unknown_pred),
            vest=checks.get("vest", unknown_pred.model_copy()),
            checks=checks,
            violation_items=violation_items,
            is_violation=bool(violation_items),
        )
        return FrameInferenceResponse(
            frame_index=frame_index,
            inference_time_ms=12.5,
            person_count=1,
            checked_items=checked,
            detections=[det],
        )

    def predict_image(
        self,
        frame: np.ndarray,
        active_items: Collection[str] | None = None,
        timings_out: dict[str, float] | None = None,
    ) -> FrameInferenceResponse:
        return self._make_response(
            frame_index=0,
            active_items=active_items,
            timings_out=timings_out,
        )

    def predict_batch(
        self,
        frames: list[np.ndarray],
        active_items: Collection[str] | None = None,
        timings_out: dict[str, float] | None = None,
    ) -> list[FrameInferenceResponse]:
        return [
            self._make_response(
                frame_index=idx,
                active_items=active_items,
                timings_out=timings_out,
            )
            for idx in range(len(frames))
        ]


class FakeStreamManager:
    """無 GPU 測試用假串流管理器，避免啟動真實影片讀取執行緒。"""

    def __init__(
        self,
        predictor: FakePPEPipelinePredictor,
        gpu_lock,
        config_path: str = "configs/cameras.yaml",
    ) -> None:
        self.predictor = predictor
        self.sessions: dict[str, dict] = {
            "cam_01": {
                "camera_id": "cam_01",
                "name": "測試攝影機 A",
                "connected": True,
                "enabled_items": ["helmet", "vest"],
                "target_fps": 5.0,
                "current_fps": 5.0,
                "person_count": 1,
                "violation_count": 1,
                "last_inference_ms": 12.5,
                "last_error": None,
            }
        }

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    def list_statuses(self) -> list[dict]:
        return [dict(s) for s in self.sessions.values()]

    def get_session(self, camera_id: str):
        if camera_id not in self.sessions:
            raise KeyError(f"找不到攝影機 '{camera_id}'")
        return self.sessions[camera_id]

    def update_camera_items(
        self, camera_id: str, enabled_items: list[str]
    ) -> dict:
        if camera_id not in self.sessions:
            raise KeyError(f"找不到攝影機 '{camera_id}'")
        resolved = self.predictor.registry.resolve_active(enabled_items)
        canonical = [c.name for c in resolved]
        self.sessions[camera_id]["enabled_items"] = canonical
        return dict(self.sessions[camera_id])


def _make_jpeg_bytes(width: int = 320, height: int = 240) -> bytes:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _parse_metric_value(
    metrics_text: str, metric_name: str, expected_labels: dict[str, str]
) -> float:
    pattern = re.compile(rf"^{re.escape(metric_name)}\{{([^}}]*)\}}\s+([0-9.eE+-]+)$")
    for line in metrics_text.splitlines():
        match = pattern.match(line.strip())
        if not match:
            continue
        raw_labels = match.group(1)
        parsed = dict(re.findall(r'(\w+)="([^"]*)"', raw_labels))
        if parsed == expected_labels:
            return float(match.group(2))
    return 0.0


@pytest.fixture(scope="module")
def client():
    if USE_REAL_MODEL:
        with TestClient(app) as c:
            yield c
    else:
        with (
            patch("ppe_serving.api.PPEPipelinePredictor", FakePPEPipelinePredictor),
            patch("ppe_serving.api.StreamManager", FakeStreamManager),
            TestClient(app) as c,
        ):
            yield c


def test_health_check(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "device" in body
    assert isinstance(body["fp16_enabled"], bool)


def test_list_items(client: TestClient) -> None:
    resp = client.get("/items")
    assert resp.status_code == 200
    items = resp.json()["items"]
    names = [item["name"] for item in items]
    assert "helmet" in names
    assert "vest" in names


def test_predict_valid_image(client: TestClient) -> None:
    jpg = _make_jpeg_bytes()
    resp = client.post(
        "/predict",
        files={"file": ("test.jpg", jpg, "image/jpeg")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["person_count"] == len(body["detections"])
    if not USE_REAL_MODEL:
        assert body["person_count"] == 1
        assert body["checked_items"] == ["helmet", "vest"]
        det = body["detections"][0]
        assert det["checks"]["helmet"]["label"] == "no-hardhat"
        assert det["checks"]["vest"]["label"] == "no-vest"
        assert det["is_violation"] is True


def test_predict_with_items_filter_and_invalid_item(client: TestClient) -> None:
    jpg = _make_jpeg_bytes()

    # 僅啟用 helmet（含重複輸入，驗證會依 Registry 順序去重）
    resp_helmet = client.post(
        "/predict",
        files={"file": ("test.jpg", jpg, "image/jpeg")},
        data={"items": "helmet, helmet"},
    )
    assert resp_helmet.status_code == 200
    body = resp_helmet.json()
    assert body["checked_items"] == ["helmet"]
    if not USE_REAL_MODEL:
        det = body["detections"][0]
        assert "helmet" in det["checks"]
        assert "vest" not in det["checks"]
        assert det["vest"]["label"] == "unknown"

    # 留白表單視為未指定（預設全開）
    resp_blank = client.post(
        "/predict",
        files={"file": ("test.jpg", jpg, "image/jpeg")},
        data={"items": ""},
    )
    assert resp_blank.status_code == 200
    if not USE_REAL_MODEL:
        assert resp_blank.json()["checked_items"] == ["helmet", "vest"]

    # 明確傳 "none" 代表跳過全部 Stage 2
    resp_none = client.post(
        "/predict",
        files={"file": ("test.jpg", jpg, "image/jpeg")},
        data={"items": "none"},
    )
    assert resp_none.status_code == 200
    assert resp_none.json()["checked_items"] == []
    if not USE_REAL_MODEL:
        assert resp_none.json()["detections"][0]["is_violation"] is False

    # 未知檢查項目應回傳 400
    resp_bad = client.post(
        "/predict",
        files={"file": ("test.jpg", jpg, "image/jpeg")},
        data={"items": "goggles"},
    )
    assert resp_bad.status_code == 400


def test_predict_invalid_image_returns_400(client: TestClient) -> None:
    resp = client.post(
        "/predict",
        files={"file": ("fake.jpg", b"not-a-valid-image", "image/jpeg")},
    )
    assert resp.status_code == 400


def test_predict_batch_exceeds_limit_returns_400(client: TestClient) -> None:
    jpg = _make_jpeg_bytes()
    files = [
        ("files", (f"img_{i}.jpg", jpg, "image/jpeg"))
        for i in range(MAX_BATCH_SIZE + 1)
    ]
    resp = client.post("/predict/batch", files=files)
    assert resp.status_code == 400


def test_predict_batch_valid_images(client: TestClient) -> None:
    jpg = _make_jpeg_bytes()
    files = [
        ("files", ("a.jpg", jpg, "image/jpeg")),
        ("files", ("b.jpg", jpg, "image/jpeg")),
    ]
    resp = client.post("/predict/batch", files=files)
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_images"] == 2
    assert len(body["results"]) == 2
    if not USE_REAL_MODEL:
        assert body["results"][0]["checked_items"] == ["helmet", "vest"]


def test_cameras_list_and_update_items(client: TestClient) -> None:
    if USE_REAL_MODEL:
        pytest.skip("真實模型模式下攝影機設定依本機 cameras.yaml 為準")

    list_resp = client.get("/cameras")
    assert list_resp.status_code == 200
    cams = list_resp.json()["cameras"]
    assert len(cams) == 1
    assert cams[0]["camera_id"] == "cam_01"

    patch_ok = client.patch(
        "/cameras/cam_01/items",
        json={"enabled_items": ["helmet"]},
    )
    assert patch_ok.status_code == 200
    assert patch_ok.json()["enabled_items"] == ["helmet"]

    patch_bad_item = client.patch(
        "/cameras/cam_01/items",
        json={"enabled_items": ["nonexistent"]},
    )
    assert patch_bad_item.status_code == 400

    patch_missing_cam = client.patch(
        "/cameras/missing_cam/items",
        json={"enabled_items": ["helmet"]},
    )
    assert patch_missing_cam.status_code == 404

    stream_missing = client.get("/cameras/missing_cam/stream")
    assert stream_missing.status_code == 404


def test_metrics_records_inference_and_violations(client: TestClient) -> None:
    before = client.get("/metrics")
    assert before.status_code == 200
    before_text = before.text

    persons_before = _parse_metric_value(
        before_text, "ppe_detected_persons_total", {"camera_id": "api"}
    )
    hat_before = _parse_metric_value(
        before_text,
        "ppe_violations_total",
        {"camera_id": "api", "violation_type": "no-hardhat"},
    )
    vest_before = _parse_metric_value(
        before_text,
        "ppe_violations_total",
        {"camera_id": "api", "violation_type": "no-vest"},
    )
    s2_helmet_before = _parse_metric_value(
        before_text,
        "ppe_stage2_inference_duration_seconds_count",
        {"item": "helmet"},
    )

    jpg = _make_jpeg_bytes()
    pred_resp = client.post(
        "/predict",
        files={"file": ("metrics.jpg", jpg, "image/jpeg")},
    )
    assert pred_resp.status_code == 200

    after = client.get("/metrics")
    assert after.status_code == 200
    after_text = after.text

    persons_after = _parse_metric_value(
        after_text, "ppe_detected_persons_total", {"camera_id": "api"}
    )
    hat_after = _parse_metric_value(
        after_text,
        "ppe_violations_total",
        {"camera_id": "api", "violation_type": "no-hardhat"},
    )
    vest_after = _parse_metric_value(
        after_text,
        "ppe_violations_total",
        {"camera_id": "api", "violation_type": "no-vest"},
    )
    s2_helmet_after = _parse_metric_value(
        after_text,
        "ppe_stage2_inference_duration_seconds_count",
        {"item": "helmet"},
    )

    assert "ppe_gpu_queue_waiting" in after_text
    assert "ppe_inference_duration_seconds_bucket" in after_text
    if not USE_REAL_MODEL:
        assert persons_after - persons_before == pytest.approx(1.0)
        assert hat_after - hat_before == pytest.approx(1.0)
        assert vest_after - vest_before == pytest.approx(1.0)
        assert s2_helmet_after - s2_helmet_before == pytest.approx(1.0)
    else:
        assert persons_after >= persons_before