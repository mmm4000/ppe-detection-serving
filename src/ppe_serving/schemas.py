from typing import Literal

from pydantic import BaseModel, Field

PPEStatus = Literal["hardhat", "no-hardhat", "vest", "no-vest", "unknown"]


def _unknown_prediction() -> "AttributePrediction":
    return AttributePrediction(label="unknown", confidence=0.0)


class AttributePrediction(BaseModel):
    label: str = Field(..., description="預測類別名稱")
    confidence: float = Field(..., ge=0.0, le=1.0, description="模型信心分數")


class PersonPPEDetection(BaseModel):
    track_id: int = Field(..., description="跨幀追蹤 ID（單張圖片推論時為 -1）")
    bbox: tuple[int, int, int, int] = Field(
        ..., description="行人邊界框 (x1, y1, x2, y2)"
    )
    helmet: AttributePrediction = Field(
        default_factory=_unknown_prediction,
        description="安全帽配戴狀態（向下相容舊版欄位）",
    )
    vest: AttributePrediction = Field(
        default_factory=_unknown_prediction,
        description="反光背心穿著狀態（向下相容舊版欄位）",
    )
    checks: dict[str, AttributePrediction] = Field(
        default_factory=dict,
        description="本次實際執行的所有 Stage 2 檢查項目結果（key 為項目名稱）",
    )
    violation_items: list[str] = Field(
        default_factory=list,
        description="觸發違規的檢查項目名稱清單",
    )
    is_violation: bool = Field(..., description="是否觸發安全違規警報")


class FrameInferenceResponse(BaseModel):
    frame_index: int = Field(default=0, description="影格編號")
    inference_time_ms: float = Field(..., description="單幀總推論耗時（毫秒）")
    person_count: int = Field(..., description="有效偵測人數")
    checked_items: list[str] = Field(
        default_factory=list,
        description="本次請求實際啟用的檢查項目名稱",
    )
    detections: list[PersonPPEDetection] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: Literal["ok", "loading"] = Field(..., description="服務健康狀態")
    device: str = Field(..., description="推論硬體裝置")
    fp16_enabled: bool = Field(..., description="是否啟用 FP16 半精度推論")


class BatchInferenceResponse(BaseModel):
    total_images: int = Field(..., description="本次批次處理圖片總數")
    total_inference_time_ms: float = Field(..., description="批次總推論耗時（毫秒）")
    results: list[FrameInferenceResponse] = Field(default_factory=list)


class CheckerItemMetadata(BaseModel):
    name: str
    display_name: str
    backend: str
    positive_label: str
    negative_label: str


class ItemsResponse(BaseModel):
    items: list[CheckerItemMetadata] = Field(default_factory=list)


class UpdateCameraItemsRequest(BaseModel):
    enabled_items: list[str] = Field(
        default_factory=list,
        description="該攝影機欲啟用的檢查項目名稱（允許空陣列代表僅偵測行人）",
    )


class CameraStatusResponse(BaseModel):
    camera_id: str
    name: str
    connected: bool
    enabled_items: list[str]
    target_fps: float
    current_fps: float
    person_count: int
    violation_count: int
    last_inference_ms: float
    last_error: str | None = None


class CamerasListResponse(BaseModel):
    cameras: list[CameraStatusResponse] = Field(default_factory=list)