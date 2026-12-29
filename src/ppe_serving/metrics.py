from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Collection
from contextlib import asynccontextmanager

from prometheus_client import Counter, Gauge, Histogram

from ppe_serving.schemas import FrameInferenceResponse

# 1. GPU 鎖排隊壓力指標
GPU_QUEUE_WAITING = Gauge(
    "ppe_gpu_queue_waiting",
    "Number of requests currently waiting to acquire the GPU lock.",
)

GPU_QUEUE_WAIT_SECONDS = Histogram(
    "ppe_gpu_queue_wait_seconds",
    "Time spent waiting to acquire the GPU lock (seconds).",
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0, 2.5),
)

# 2. 鎖內純 GPU 推論延遲（endpoint 區分 /predict、/predict/batch、stream）
INFERENCE_DURATION_SECONDS = Histogram(
    "ppe_inference_duration_seconds",
    "Pure GPU inference execution time inside gpu_lock (seconds).",
    labelnames=("endpoint",),
    buckets=(0.02, 0.04, 0.06, 0.08, 0.1, 0.15, 0.25, 0.4, 0.75, 1.5, 3.0),
)

STAGE2_DURATION_SECONDS = Histogram(
    "ppe_stage2_inference_duration_seconds",
    "Stage 2 per-item classifier execution time (seconds).",
    labelnames=("item",),
    buckets=(0.002, 0.005, 0.01, 0.02, 0.04, 0.06, 0.1, 0.2, 0.4),
)

# 3. 業務與安全合規指標（以 camera_id 區分 api 與各路攝影機，維持低基數）
DETECTED_PERSONS_TOTAL = Counter(
    "ppe_detected_persons_total",
    "Total number of workers detected across all requests and streams.",
    labelnames=("camera_id",),
)

PPE_VIOLATIONS_TOTAL = Counter(
    "ppe_violations_total",
    "Total number of PPE safety violations detected.",
    labelnames=("camera_id", "violation_type"),
)

# 4. 多路串流狀態指標
CAMERA_STREAM_UP = Gauge(
    "ppe_camera_stream_up",
    "Whether a camera stream source is currently connected (1=up, 0=down).",
    labelnames=("camera_id",),
)

CAMERA_STREAM_FPS = Gauge(
    "ppe_camera_stream_fps",
    "Current processed inference FPS for a camera stream.",
    labelnames=("camera_id",),
)

CAMERA_ENABLED_ITEMS = Gauge(
    "ppe_camera_enabled_items",
    "Whether a Stage 2 PPE check item is enabled for a camera (1=on, 0=off).",
    labelnames=("camera_id", "item"),
)

# 預初始化預設 API 標籤，讓服務啟動即可在 /metrics 輸出 0.0
DETECTED_PERSONS_TOTAL.labels(camera_id="api")
PPE_VIOLATIONS_TOTAL.labels(camera_id="api", violation_type="no-hardhat")
PPE_VIOLATIONS_TOTAL.labels(camera_id="api", violation_type="no-vest")


def init_item_metrics(
    negative_labels: Collection[str],
    camera_ids: Collection[str],
    item_names: Collection[str],
) -> None:
    """服務啟動時預初始化已註冊檢查項目與攝影機的所有零值指標。"""
    for neg_label in negative_labels:
        PPE_VIOLATIONS_TOTAL.labels(camera_id="api", violation_type=neg_label)
    for cam_id in camera_ids:
        DETECTED_PERSONS_TOTAL.labels(camera_id=cam_id)
        CAMERA_STREAM_UP.labels(camera_id=cam_id).set(0.0)
        CAMERA_STREAM_FPS.labels(camera_id=cam_id).set(0.0)
        for neg_label in negative_labels:
            PPE_VIOLATIONS_TOTAL.labels(camera_id=cam_id, violation_type=neg_label)
        for item in item_names:
            CAMERA_ENABLED_ITEMS.labels(camera_id=cam_id, item=item).set(0.0)


@asynccontextmanager
async def track_gpu_lock(
    gpu_lock: asyncio.Lock, endpoint: str
) -> AsyncIterator[None]:
    """封裝 gpu_lock，自動記錄排隊深度、排隊耗時與鎖內純推論時間。"""
    GPU_QUEUE_WAITING.inc()
    wait_start = time.perf_counter()
    try:
        await gpu_lock.acquire()
    except BaseException:
        GPU_QUEUE_WAITING.dec()
        raise

    wait_elapsed = time.perf_counter() - wait_start
    GPU_QUEUE_WAITING.dec()
    GPU_QUEUE_WAIT_SECONDS.observe(wait_elapsed)

    infer_start = time.perf_counter()
    try:
        yield
    finally:
        infer_elapsed = time.perf_counter() - infer_start
        INFERENCE_DURATION_SECONDS.labels(endpoint=endpoint).observe(infer_elapsed)
        gpu_lock.release()


def record_stage2_timings(timings: dict[str, float]) -> None:
    """記錄各 Stage 2 檢查項目的單次推論耗時（秒）。"""
    for item_name, elapsed_sec in timings.items():
        if elapsed_sec >= 0.0:
            STAGE2_DURATION_SECONDS.labels(item=item_name).observe(elapsed_sec)


def record_prediction_metrics(
    result: FrameInferenceResponse, camera_id: str = "api"
) -> None:
    """從單張影格推論結果萃取人數與各類違規次數。"""
    DETECTED_PERSONS_TOTAL.labels(camera_id=camera_id).inc(len(result.detections))

    for person in result.detections:
        if person.checks:
            for item_name in person.violation_items:
                pred = person.checks.get(item_name)
                if pred is not None:
                    PPE_VIOLATIONS_TOTAL.labels(
                        camera_id=camera_id,
                        violation_type=pred.label,
                    ).inc()
        else:
            # 向下相容舊版僅填寫 helmet / vest 欄位的測試物件
            if person.helmet.label == "no-hardhat":
                PPE_VIOLATIONS_TOTAL.labels(
                    camera_id=camera_id, violation_type="no-hardhat"
                ).inc()
            if person.vest.label == "no-vest":
                PPE_VIOLATIONS_TOTAL.labels(
                    camera_id=camera_id, violation_type="no-vest"
                ).inc()