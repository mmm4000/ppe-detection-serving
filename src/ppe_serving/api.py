import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, StreamingResponse
from prometheus_fastapi_instrumentator import Instrumentator

from ppe_serving.metrics import (
    record_prediction_metrics,
    record_stage2_timings,
    track_gpu_lock,
)
from ppe_serving.pipeline import PPEPipelinePredictor
from ppe_serving.schemas import (
    BatchInferenceResponse,
    CamerasListResponse,
    CameraStatusResponse,
    FrameInferenceResponse,
    HealthResponse,
    ItemsResponse,
    UpdateCameraItemsRequest,
)
from ppe_serving.streams import StreamManager

# 設定結構化日誌
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("ppe_serving.api")

MAX_BATCH_SIZE = 8  # 配合 RTX 5070 Ti 12GB VRAM 的安全單次批次上限
DEMO_HTML_PATH = Path(__file__).resolve().parent / "static" / "demo.html"


def _decode_image_bytes(raw_bytes: bytes, filename: str) -> np.ndarray:
    """將上傳的位元組解碼為 OpenCV BGR 影像，失敗則拋出 400 錯誤。"""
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


def _parse_items_param(
    items_raw: str | None, predictor: PPEPipelinePredictor
) -> list[str] | None:
    """解析選填 items 參數；未傳或留白回傳 None（全開），傳 'none' 回傳 []（跳過 Stage 2）。"""
    if items_raw is None or not items_raw.strip():
        return None
    if items_raw.strip().lower() == "none":
        return []
    parsed = [item.strip() for item in items_raw.split(",") if item.strip()]
    try:
        active_checkers = predictor.registry.resolve_active(parsed)
    except ValueError as err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(err),
        ) from err
    # 依 Registry 註冊順序去重回傳
    return [checker.name for checker in active_checkers]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """伺服器生命週期管理：載入模型、雙階段暖機、啟動多路串流，關閉時安全釋放。"""
    logger.info("正在初始化 PPEPipelinePredictor (PyTorch FP16)...")
    predictor = PPEPipelinePredictor(config_path="configs/config.yaml", use_half=True)

    # Stage 1 空白圖暖機 3 次 + Stage 2 主動暖機，避開首波有人請求的 CUDA 編譯尖峰
    logger.info("執行 GPU 暖機 (Stage 1 x3 + Stage 2 x1)...")
    dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    for _ in range(3):
        predictor.predict_image(dummy_frame, active_items=[])
    predictor.warmup_stage2()
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    gpu_lock = asyncio.Lock()
    stream_manager = StreamManager(
        predictor=predictor,
        gpu_lock=gpu_lock,
        config_path="configs/cameras.yaml",
    )

    app.state.predictor = predictor
    app.state.gpu_lock = gpu_lock
    app.state.stream_manager = stream_manager
    await stream_manager.start()

    logger.info(
        "模型載入、暖機與串流初始化完成 | 已註冊檢查項目=%s",
        predictor.available_items,
    )

    yield

    logger.info("正在關閉多路串流與釋放 GPU 記憶體...")
    await stream_manager.stop()
    del app.state.stream_manager
    del app.state.predictor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(
    title="PPE Detection Serving API",
    description="模組化兩階段工地個人防護裝備高併發 AI 推論微服務與多路監控平台",
    version="1.1.0",
    lifespan=lifespan,
)

# 掛載 Prometheus HTTP 指標並暴露 /metrics（排除健檢、拉取與長連線串流端點）
Instrumentator(
    should_group_status_codes=False,
    excluded_handlers=[
        "/health",
        "/metrics",
        "/cameras/events",
        r"/cameras/.+/stream",
    ],
).instrument(app).expose(app, endpoint="/metrics", include_in_schema=True)


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """檢查服務存活狀態與 GPU 裝置資訊。"""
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


@app.get("/items", response_model=ItemsResponse, tags=["Metadata"])
async def list_check_items() -> ItemsResponse:
    """回傳目前註冊的所有 Stage 2 檢查項目，供前端動態產生勾選清單。"""
    predictor: PPEPipelinePredictor = app.state.predictor
    return ItemsResponse(items=predictor.registry.list_metadata())


@app.get("/demo", include_in_schema=False)
async def demo_page() -> FileResponse:
    """回傳免建置的多路監控互動控制台頁面。"""
    if not DEMO_HTML_PATH.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="找不到前端頁面 src/ppe_serving/static/demo.html。",
        )
    return FileResponse(DEMO_HTML_PATH)


@app.post("/predict", response_model=FrameInferenceResponse, tags=["Inference"])
async def predict_single_image(
    file: Annotated[UploadFile, File(description="欲偵測的單張圖片 (JPG/PNG)")],
    items: Annotated[
        str | None,
        Form(
            description="選填，逗號分隔欲執行的檢查項目（例如 helmet,vest；傳 none 跳過 Stage 2）"
        ),
    ] = None,
) -> FrameInferenceResponse:
    """單張圖片無狀態 PPE 推論（未指定或留白時預設全開）。"""
    predictor: PPEPipelinePredictor = app.state.predictor
    active_items = _parse_items_param(items, predictor)

    # 先在鎖外完成圖片解碼，避免 CPU 前處理佔用 GPU Lock
    raw_bytes = await file.read()
    img = _decode_image_bytes(raw_bytes, file.filename or "unknown")

    gpu_lock: asyncio.Lock = app.state.gpu_lock
    stage2_timings: dict[str, float] = {}
    async with track_gpu_lock(gpu_lock, endpoint="/predict"):
        result = await asyncio.to_thread(
            predictor.predict_image, img, active_items, stage2_timings
        )

    record_prediction_metrics(result, camera_id="api")
    record_stage2_timings(stage2_timings)

    logger.info(
        "單圖推論完成 | file=%s | items=%s | persons=%d | latency=%.2f ms",
        file.filename,
        active_items if active_items is not None else "all",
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
    items: Annotated[
        str | None,
        Form(
            description="選填，逗號分隔欲執行的檢查項目（例如 helmet,vest；傳 none 跳過 Stage 2）"
        ),
    ] = None,
) -> BatchInferenceResponse:
    """多張圖片批次 PPE 推論（真 GPU 張量合批）。"""
    predictor: PPEPipelinePredictor = app.state.predictor
    active_items = _parse_items_param(items, predictor)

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

    gpu_lock: asyncio.Lock = app.state.gpu_lock
    stage2_timings: dict[str, float] = {}
    t0 = time.perf_counter()
    async with track_gpu_lock(gpu_lock, endpoint="/predict/batch"):
        results = await asyncio.to_thread(
            predictor.predict_batch, decoded_images, active_items, stage2_timings
        )
    total_ms = round((time.perf_counter() - t0) * 1000, 2)

    for res in results:
        record_prediction_metrics(res, camera_id="api")
    record_stage2_timings(stage2_timings)

    logger.info(
        "批次推論完成 | images=%d | items=%s | total_latency=%.2f ms",
        len(decoded_images),
        active_items if active_items is not None else "all",
        total_ms,
    )
    return BatchInferenceResponse(
        total_images=len(results),
        total_inference_time_ms=total_ms,
        results=results,
    )


@app.get("/cameras", response_model=CamerasListResponse, tags=["Streams"])
async def list_cameras() -> CamerasListResponse:
    """列出所有設定的攝影機路徑及其即時狀態。"""
    manager: StreamManager = app.state.stream_manager
    return CamerasListResponse(cameras=manager.list_statuses())


@app.get("/cameras/events", tags=["Streams"])
async def camera_events(request: Request) -> StreamingResponse:
    """每秒透過 SSE 推播各路攝影機狀態與違規計數。"""
    manager: StreamManager = app.state.stream_manager

    async def event_stream() -> AsyncIterator[str]:
        while not await request.is_disconnected():
            payload = json.dumps(
                {"cameras": manager.list_statuses()}, ensure_ascii=False
            )
            yield f"data: {payload}\n\n"
            await asyncio.sleep(1.0)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.patch(
    "/cameras/{camera_id}/items",
    response_model=CameraStatusResponse,
    tags=["Streams"],
)
async def update_camera_items(
    camera_id: str, body: UpdateCameraItemsRequest
) -> CameraStatusResponse:
    """即時切換單路攝影機要執行的 Stage 2 檢查項目。"""
    manager: StreamManager = app.state.stream_manager
    try:
        updated = manager.update_camera_items(camera_id, body.enabled_items)
    except KeyError as err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(err)
        ) from err
    except ValueError as err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(err)
        ) from err
    return CameraStatusResponse(**updated)


@app.get("/cameras/{camera_id}/stream", tags=["Streams"])
async def stream_camera_mjpeg(
    camera_id: str, request: Request
) -> StreamingResponse:
    """輸出已標註偵測框與動態標籤的 MJPEG 影像串流。"""
    manager: StreamManager = app.state.stream_manager
    try:
        session = manager.get_session(camera_id)
    except KeyError as err:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=str(err)
        ) from err

    async def frame_generator() -> AsyncIterator[bytes]:
        last_seq = -1
        while not await request.is_disconnected():
            seq, jpeg_bytes = session.get_latest_jpeg()
            if jpeg_bytes is not None and seq != last_seq:
                last_seq = seq
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n"
                )
            await asyncio.sleep(0.05)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )