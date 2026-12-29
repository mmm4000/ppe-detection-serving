from typing import Any

import numpy as np
from ultralytics import YOLO

from ppe_serving.checkers.base import ClassifierBackend


class UltralyticsClassifyBackend:
    """Ultralytics 分類模型後端。"""

    def __init__(
        self,
        weight_path: str,
        imgsz: int,
        device: int | str,
        use_half: bool,
    ) -> None:
        self.model = YOLO(weight_path, task="classify")
        self.imgsz = imgsz
        self.device = device
        self.use_half = use_half

    def warmup(self) -> None:
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        self.predict_batch([dummy])

    def predict_batch(self, crops: list[np.ndarray]) -> list[dict[str, float]]:
        if not crops:
            return []
        preds = self.model.predict(
            crops,
            imgsz=self.imgsz,
            half=self.use_half,
            device=self.device,
            verbose=False,
        )
        return [
            {res.names[i]: float(p) for i, p in enumerate(res.probs.data.tolist())}
            for res in preds
        ]


BACKEND_REGISTRY: dict[str, type[ClassifierBackend]] = {
    "ultralytics_cls": UltralyticsClassifyBackend,
}


def build_backend(backend_type: str, **kwargs: Any) -> ClassifierBackend:
    if backend_type not in BACKEND_REGISTRY:
        available = ", ".join(sorted(BACKEND_REGISTRY))
        raise ValueError(
            f"不支援的推論後端 '{backend_type}'，目前可用：{available}"
        )
    return BACKEND_REGISTRY[backend_type](**kwargs)