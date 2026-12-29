from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

ROIFn = Callable[[np.ndarray, tuple[int, int, int, int]], np.ndarray | None]


class ClassifierBackend(Protocol):
    """統一 Stage 2 分類推論介面（可切換 Ultralytics / PyTorch / ONNX）。"""

    imgsz: int

    def warmup(self) -> None: ...

    def predict_batch(self, crops: list[np.ndarray]) -> list[dict[str, float]]: ...


def evaluate_status(
    probs_dict: dict[str, float],
    positive_label: str,
    negative_label: str,
    violate_conf: float,
    safe_conf: float,
) -> tuple[str, float]:
    """保留原本非對稱門檻判定：優先攔截高信心違規，其次放行合規，其餘標為 unknown。"""
    if not probs_dict:
        return "unknown", 0.0
    if probs_dict.get(negative_label, 0.0) >= violate_conf:
        return negative_label, probs_dict[negative_label]
    if probs_dict.get(positive_label, 0.0) >= safe_conf:
        return positive_label, probs_dict[positive_label]
    best_k = max(probs_dict, key=lambda k: probs_dict[k])
    return "unknown", probs_dict[best_k]


@dataclass
class PPEItemChecker:
    """單一 PPE 檢查項目的完整封裝（裁切策略＋推論後端＋門檻判定）。"""

    name: str
    display_name: str
    roi_fn: ROIFn
    backend: ClassifierBackend
    positive_label: str
    negative_label: str
    violate_conf: float
    safe_conf: float
    backend_type: str = "ultralytics_cls"

    def extract_crop(
        self, frame: np.ndarray, bbox: tuple[int, int, int, int]
    ) -> np.ndarray | None:
        return self.roi_fn(frame, bbox)

    def classify_batch(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        if not crops:
            return []
        probs_list = self.backend.predict_batch(crops)
        return [
            evaluate_status(
                probs,
                self.positive_label,
                self.negative_label,
                self.violate_conf,
                self.safe_conf,
            )
            for probs in probs_list
        ]

    def is_violation(self, label: str) -> bool:
        return label == self.negative_label