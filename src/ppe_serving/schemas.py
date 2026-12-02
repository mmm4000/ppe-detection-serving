from typing import Tuple, List, Literal
from pydantic import BaseModel, Field

PPEStatus = Literal["hardhat", "no-hardhat", "vest", "no-vest", "unknown"]

class AttributePrediction(BaseModel):
    label: str = Field(..., description="預測類別名稱")
    confidence: float = Field(..., ge=0.0, le=1.0, description="模型信心分數")

class PersonPPEDetection(BaseModel):
    track_id: int = Field(..., description="跨幀追蹤 ID（單張圖片推論時為 -1）")
    bbox: Tuple[int, int, int, int] = Field(..., description="行人邊界框 (x1, y1, x2, y2)")
    helmet: AttributePrediction = Field(..., description="安全帽配戴狀態")
    vest: AttributePrediction = Field(..., description="反光背心穿著狀態")
    is_violation: bool = Field(..., description="是否觸發安全違規警報")

class FrameInferenceResponse(BaseModel):
    frame_index: int = Field(default=0, description="影格編號")
    inference_time_ms: float = Field(..., description="單幀總推論耗時（毫秒）")
    person_count: int = Field(..., description="有效偵測人數")
    detections: List[PersonPPEDetection] = Field(default_factory=list)
    
class HealthResponse(BaseModel):
    status: Literal["ok", "loading"] = Field(..., description="服務健康狀態")
    device: str = Field(..., description="推論硬體裝置")
    fp16_enabled: bool = Field(..., description="是否啟用 FP16 半精度推論")


class BatchInferenceResponse(BaseModel):
    total_images: int = Field(..., description="本次批次處理圖片總數")
    total_inference_time_ms: float = Field(..., description="批次總推論耗時（毫秒）")
    results: List[FrameInferenceResponse] = Field(default_factory=list)