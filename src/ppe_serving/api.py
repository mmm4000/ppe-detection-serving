import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from prometheus_fastapi_instrumentator import Instrumentator

from ppe_serving.metrics import record_prediction_metrics, track_gpu_lock
from ppe_serving.pipeline import PPEPipelinePredictor
from ppe_serving.schemas import (
    BatchInferenceResponse,
    FrameInferenceResponse,
    HealthResponse,
)

# 設定結構化日誌
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("ppe_serving.api")

MAX_BATCH_SIZE = 8  # 配合 RTX 5070 Ti 12GB VRAM 的安全單次批次上限


def _decode_image_bytes(raw_bytes: bytes, filename: str) -> np.ndarray:
    """將上傳的位元組解碼為 OpenCV BGR 影像，失敗則拋出 400 錯誤"""
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"檔案 '{filename}' 內容為空。",
        )
    np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"無法解碼圖片 '{filename}'，請確認為有效的 JPG/PNG 格式。",
        )
    return img


@asynccontextmanager
async def lifespan(app: FastAPI):
    """伺服器生命週期管理：啟動時載入模型並暖機，關閉時釋放 VRAM"""
    logger.info("正在初始化 PPEPipelinePredictor (PyTorch FP16)...")
    predictor = PPEPipelinePredictor(config_path="configs/config.yaml", use_half=True)

    # GPU 暖機：以空白影格跑 3 次推論，預先觸發 CUDA / cuDNN 核心編譯
    logger.info("執行 GPU 暖機 (3 passes)...")
    dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for _ in range(3):
        predictor.predict_image(dummy_frame)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    app.state.predictor = predictor
    app.state.gpu_lock = asyncio.Lock()
    logger.info("模型載入與暖機完成，服務已就緒！")

    yield

    logger.info("正在關閉服務並釋放 GPU 記憶體...")
    del app.state.predictor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(
    title="PPE Detection Serving API",
    description="兩階段工地個人防護裝備（安全帽、反光背心）高併發 AI 推論微服務",
    version="1.0.0",
    lifespan=lifespan,
)

# 掛載 Prometheus HTTP 指標並暴露 /metrics（排除健康檢查與監控自身拉取）
Instrumentator(
    should_group_status_codes=False,
    excluded_handlers=["/health", "/metrics"],
).instrument(app).expose(app, endpoint="/metrics", include_in_schema=True)


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """檢查服務存活狀態與 GPU 裝置資訊"""
    predictor: PPEPipelinePredictor | None = getattr(app.state, "predictor", None)
    if predictor is None:
        return HealthResponse(status="loading", device="unknown", fp16_enabled=False)

    device_name = (
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    )
    return HealthResponse(
        status="ok",
        device=device_name,
        fp16_enabled=predictor.use_half,
    )


@app.post("/predict", response_model=FrameInferenceResponse, tags=["Inference"])
async def predict_single_image(
    file: Annotated[UploadFile, File(description="欲偵測的單張圖片 (JPG/PNG)")],
) -> FrameInferenceResponse:
    """單張圖片無狀態 PPE 推論"""
    raw_bytes = await file.read()
    img = _decode_image_bytes(raw_bytes, file.filename or "unknown")

    predictor: PPEPipelinePredictor = app.state.predictor
    gpu_lock: asyncio.Lock = app.state.gpu_lock

    async with track_gpu_lock(gpu_lock, endpoint="/predict"):
        result = await asyncio.to_thread(predictor.predict_image, img)

    record_prediction_metrics(result)

    logger.info(
        "單圖推論完成 | file=%s | persons=%d | latency=%.2f ms",
        file.filename,
        result.person_count,
        result.inference_time_ms,
    )
    return result


@app.post("/predict/batch", response_model=BatchInferenceResponse, tags=["Inference"])
async def predict_batch_images(
    files: Annotated[
        list[UploadFile],
        File(description=f"欲偵測的多張圖片（上限 {MAX_BATCH_SIZE} 張）"),
    ],
) -> BatchInferenceResponse:
    """多張圖片批次 PPE 推論（真 GPU 張量合批）"""
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="請至少上傳一張圖片。",
        )
    if len(files) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"單次批次上限為 {MAX_BATCH_SIZE} 張，目前收到 {len(files)} 張。",
        )

    # 先在 CPU 解碼所有圖片，避免佔用 GPU Lock 時間
    decoded_images: list[np.ndarray] = []
    for f in files:
        raw_bytes = await f.read()
        decoded_images.append(_decode_image_bytes(raw_bytes, f.filename or "unknown"))

    predictor: PPEPipelinePredictor = app.state.predictor
    gpu_lock: asyncio.Lock = app.state.gpu_lock

    t0 = time.perf_counter()
    async with track_gpu_lock(gpu_lock, endpoint="/predict/batch"):
        results = await asyncio.to_thread(predictor.predict_batch, decoded_images)
    total_ms = round((time.perf_counter() - t0) * 1000, 2)

    for res in results:
        record_prediction_metrics(res)

    logger.info(
        "批次推論完成 | images=%d | total_latency=%.2f ms",
        len(decoded_images),
        total_ms,
    )
    return BatchInferenceResponse(
        total_images=len(results),
        total_inference_time_ms=total_ms,
        results=results,
    )