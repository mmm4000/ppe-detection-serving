import cv2
import numpy as np

from ppe_serving.checkers.base import ROIFn

ROI_REGISTRY: dict[str, ROIFn] = {}


def register_roi(name: str):
    """註冊可由 config.yaml 直接指定的 ROI 裁切函式。"""

    def decorator(fn: ROIFn) -> ROIFn:
        ROI_REGISTRY[name] = fn
        return fn

    return decorator


def get_roi_extractor(name: str) -> ROIFn:
    if name not in ROI_REGISTRY:
        available = ", ".join(sorted(ROI_REGISTRY))
        raise ValueError(f"未知的 ROI 策略 '{name}'，可用選項：{available}")
    return ROI_REGISTRY[name]


def extract_person_crop(
    frame: np.ndarray, bbox: tuple[int, int, int, int], pad_ratio: float = 0.05
) -> np.ndarray | None:
    """依工人 bbox 外擴裁切人物影像，同時濾除異常寬扁框。"""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0 or bw > bh * 1.5:
        return None

    px, py = bw * pad_ratio, bh * pad_ratio
    cx1, cy1 = max(0, int(x1 - px)), max(0, int(y1 - py))
    cx2, cy2 = min(w, int(x2 + px)), min(h, int(y2 + py))
    full_crop = frame[cy1:cy2, cx1:cx2]
    if full_crop.size == 0:
        return None
    return full_crop


def enhance_torso_contrast(bgr_crop: np.ndarray) -> np.ndarray:
    """轉至 LAB 色彩空間，僅對 L 通道做 CLAHE 以提升暗部背心對比且不偏色。"""
    lab = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


@register_roi("head_upper")
def extract_head_upper(
    frame: np.ndarray, bbox: tuple[int, int, int, int]
) -> np.ndarray | None:
    full_crop = extract_person_crop(frame, bbox)
    if full_crop is None:
        return None
    ch = full_crop.shape[0]
    crop = full_crop[0 : max(8, int(ch * 0.50)), :]
    return crop if crop.size > 0 else None


@register_roi("torso_clahe")
def extract_torso_clahe(
    frame: np.ndarray, bbox: tuple[int, int, int, int]
) -> np.ndarray | None:
    full_crop = extract_person_crop(frame, bbox)
    if full_crop is None:
        return None
    ch = full_crop.shape[0]
    ty1 = int(ch * 0.18)
    ty2 = max(ty1 + 8, int(ch * 0.68))
    torso = full_crop[ty1:ty2, :]
    if torso.size == 0:
        return None
    return enhance_torso_contrast(torso)