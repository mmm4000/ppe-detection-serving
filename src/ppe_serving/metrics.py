from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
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

# 2. 鎖內純 GPU 推論延遲（Bucket 依 1920x1920 實測 65ms ~ 300ms 範圍校準）
INFERENCE_DURATION_SECONDS = Histogram(
    "ppe_inference_duration_seconds",
    "Pure GPU inference execution time inside gpu_lock (seconds).",
    labelnames=("endpoint",),
    buckets=(0.02, 0.04, 0.06, 0.08, 0.1, 0.15, 0.25, 0.4, 0.75, 1.5, 3.0),
)

# 3. 業務與安全合規指標
DETECTED_PERSONS_TOTAL = Counter(
    "ppe_detected_persons_total",
    "Total number of workers detected across all requests.",
)

PPE_VIOLATIONS_TOTAL = Counter(
    "ppe_violations_total",
    "Total number of PPE safety violations detected.",
    labelnames=("violation_type",),
)

# 預初始化帶標籤的 Counter，讓服務一啟動就能在 /metrics 輸出 0.0（方便 Grafana 繪圖與告警）
PPE_VIOLATIONS_TOTAL.labels(violation_type="no-hardhat")
PPE_VIOLATIONS_TOTAL.labels(violation_type="no-vest")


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
        # 若請求在排隊時被客戶端中斷取消，務必扣回排隊計數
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


def record_prediction_metrics(result: FrameInferenceResponse) -> None:
    """從單張圖的推論結果萃取人數與各類違規次數。"""
    DETECTED_PERSONS_TOTAL.inc(len(result.detections))

    for person in result.detections:
        if person.helmet.label == "no-hardhat":
            PPE_VIOLATIONS_TOTAL.labels(violation_type="no-hardhat").inc()
        if person.vest.label == "no-vest":
            PPE_VIOLATIONS_TOTAL.labels(violation_type="no-vest").inc()