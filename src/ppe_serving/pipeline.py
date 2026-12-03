import time
import math
from collections import defaultdict, deque
from typing import Dict, List, Tuple, Optional, Any

import cv2
import yaml
import torch
import numpy as np
from ultralytics import YOLO

from ppe_serving.schemas import (
    AttributePrediction,
    PersonPPEDetection,
    FrameInferenceResponse,
)


class TrackStateManager:
    """管理多目標追蹤的跨幀狀態快取、投票平滑與空間 ID 繼承"""

    def __init__(self, window_size: int = 15, recheck_interval: int = 30, min_hits: int = 4) -> None:
        self.window_size = window_size
        self.recheck_interval = recheck_interval
        self.min_hits = min_hits
        self.hat_history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=window_size))
        self.vest_history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=window_size))
        self.locked_state: Dict[int, Dict[str, Any]] = {}
        self.last_positions: Dict[int, Tuple[float, float, int]] = {}
        self.id_alias: Dict[int, int] = {}
        self.hit_counts: Dict[int, int] = defaultdict(int)
        self.pos_history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=30))

    def reset(self) -> None:
        self.hat_history.clear()
        self.vest_history.clear()
        self.locked_state.clear()
        self.last_positions.clear()
        self.id_alias.clear()
        self.hit_counts.clear()
        self.pos_history.clear()

    def resolve_id(self, raw_tid: int) -> int:
        return self.id_alias.get(raw_tid, raw_tid)

    def try_inherit_state(
        self,
        raw_tid: int,
        bbox: Tuple[int, int, int, int],
        frame_idx: int,
        base_max_dist: float = 80.0,
        max_frame_gap: int = 150,
    ) -> int:
        if raw_tid == -1:
            return -1

        tid = self.resolve_id(raw_tid)
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        dynamic_max_dist = max(base_max_dist, float(y2 - y1) * 0.8)

        if tid not in self.locked_state:
            best_old_tid: Optional[int] = None
            min_dist = dynamic_max_dist

            for old_tid, (ox, oy, last_f) in self.last_positions.items():
                if old_tid == tid or old_tid not in self.locked_state:
                    continue
                gap = frame_idx - last_f
                if 1 <= gap <= max_frame_gap:
                    dist = math.hypot(cx - ox, cy - oy)
                    if dist < min_dist:
                        min_dist = dist
                        best_old_tid = old_tid

            if best_old_tid is not None:
                self.id_alias[raw_tid] = best_old_tid
                tid = best_old_tid

        self.last_positions[tid] = (cx, cy, frame_idx)
        return tid

    def is_valid_person_track(
        self, tid: int, bbox: Tuple[int, int, int, int], frame_shape: Tuple[int, ...]
    ) -> bool:
        if tid == -1:
            return False

        H, W = frame_shape[:2]
        x1, y1, x2, y2 = bbox
        pw, ph = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

        if cy < H * 0.22 and ph < H * 0.15:
            return False

        aspect_ratio = ph / max(1.0, float(pw))
        if aspect_ratio < 0.8 or aspect_ratio > 4.2:
            return False

        self.hit_counts[tid] += 1
        if self.hit_counts[tid] < self.min_hits:
            return False

        self.pos_history[tid].append((cx, cy))
        pts = self.pos_history[tid]
        if len(pts) >= 25:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            if (max(xs) - min(xs)) < 5.0 and (max(ys) - min(ys)) < 5.0:
                return False

        return True

    def need_inference(self, tid: int, frame_idx: int) -> bool:
        if tid == -1 or tid not in self.locked_state:
            return True
        state = self.locked_state[tid]
        if state["hat"][0] == "unknown" or state["vest"][0] == "unknown":
            return True
        return (frame_idx - state["last_frame"]) >= self.recheck_interval

    def update_and_get(
        self,
        tid: int,
        frame_idx: int,
        raw_hat: Tuple[str, float],
        raw_vest: Tuple[str, float],
    ) -> Tuple[Tuple[str, float], Tuple[str, float]]:
        if raw_hat[0] != "unknown":
            self.hat_history[tid].append(raw_hat)
        if raw_vest[0] != "unknown":
            self.vest_history[tid].append(raw_vest)

        stable_hat = self._vote_best(self.hat_history[tid], fallback=raw_hat)
        stable_vest = self._vote_best(self.vest_history[tid], fallback=raw_vest)

        if tid != -1:
            self.locked_state[tid] = {
                "hat": stable_hat,
                "vest": stable_vest,
                "last_frame": frame_idx,
            }
        return stable_hat, stable_vest

    def get_cached(self, tid: int) -> Tuple[Tuple[str, float], Tuple[str, float]]:
        state = self.locked_state[tid]
        return state["hat"], state["vest"]

    @staticmethod
    def _vote_best(
        history_deque: deque, fallback: Tuple[str, float]
    ) -> Tuple[str, float]:
        if not history_deque:
            return fallback
        counts: Dict[str, List[float]] = defaultdict(list)
        for cls_name, conf in history_deque:
            counts[cls_name].append(conf)
        best_cls = max(counts.keys(), key=lambda k: len(counts[k]))
        avg_conf = sum(counts[best_cls]) / len(counts[best_cls])
        return (best_cls, avg_conf)


class PPEPipelinePredictor:
    """企業級兩階段 PPE 偵測推論引擎（支援單張無狀態 API 與多幀有狀態追蹤）"""

    def __init__(self, config_path: str = "configs/config.yaml", use_half: bool = True) -> None:
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.use_half = use_half and torch.cuda.is_available()

        p_cfg = self.cfg["models"]["person"]
        h_cfg = self.cfg["models"]["helmet"]
        v_cfg = self.cfg["models"]["vest"]

        self.person_model = YOLO(p_cfg["pt_path"], task="detect")
        self.helmet_model = YOLO(h_cfg["pt_path"], task="classify")
        self.vest_model = YOLO(v_cfg["pt_path"], task="classify")

        self.person_imgsz: int = p_cfg["imgsz"]
        self.person_conf: float = p_cfg["conf"]
        self.tracker_cfg: str = p_cfg["tracker_cfg"]

        self.helmet_imgsz: int = h_cfg["imgsz"]
        self.vest_imgsz: int = v_cfg["imgsz"]
        self.hat_violate_conf: float = h_cfg["violate_conf"]
        self.vest_violate_conf: float = v_cfg["violate_conf"]
        self.safe_conf: float = self.cfg["models"]["safe_conf"]

        self.state_manager = TrackStateManager()

    @staticmethod
    def _enhance_torso_contrast(bgr_crop: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        l_eq = clahe.apply(l)
        return cv2.cvtColor(cv2.merge((l_eq, a, b)), cv2.COLOR_LAB2BGR)

    def _extract_rois(
        self, frame: np.ndarray, bbox: Tuple[int, int, int, int], pad_ratio: float = 0.05
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0 or bw > bh * 1.5:
            return None

        px, py = bw * pad_ratio, bh * pad_ratio
        cx1, cy1 = max(0, int(x1 - px)), max(0, int(y1 - py))
        cx2, cy2 = min(W, int(x2 + px)), min(H, int(y2 + py))
        full_crop = frame[cy1:cy2, cx1:cx2]
        if full_crop.size == 0:
            return None

        ch = full_crop.shape[0]
        hat_crop = full_crop[0 : max(8, int(ch * 0.50)), :]
        ty1 = int(ch * 0.18)
        ty2 = max(ty1 + 8, int(ch * 0.68))
        vest_crop = self._enhance_torso_contrast(full_crop[ty1:ty2, :])
        return hat_crop, vest_crop

    def _evaluate_status(
        self, probs_dict: Dict[str, float], positive_key: str, negative_key: str, violate_th: float
    ) -> Tuple[str, float]:
        if probs_dict.get(negative_key, 0.0) >= violate_th:
            return negative_key, probs_dict[negative_key]
        if probs_dict.get(positive_key, 0.0) >= self.safe_conf:
            return positive_key, probs_dict[positive_key]
        best_k = max(probs_dict, key=lambda k: probs_dict[k])
        return "unknown", probs_dict[best_k]

    def predict_image(self, frame: np.ndarray) -> FrameInferenceResponse:
        """單張圖片無狀態推論（專供 FastAPI REST Endpoint 呼叫）"""
        t0 = time.perf_counter()
        det_res = self.person_model.predict(
            frame,
            classes=[0],
            conf=self.person_conf,
            imgsz=self.person_imgsz,
            half=self.use_half,
            device=self.device,
            verbose=False,
        )[0]

        valid_bboxes: List[Tuple[int, int, int, int]] = []
        helmet_crops: List[np.ndarray] = []
        vest_crops: List[np.ndarray] = []

        if det_res.boxes is not None and len(det_res.boxes) > 0:
            for box in det_res.boxes.xyxy.cpu().numpy():
                bbox = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
                rois = self._extract_rois(frame, bbox)
                if rois is not None:
                    valid_bboxes.append(bbox)
                    helmet_crops.append(rois[0])
                    vest_crops.append(rois[1])

        detections: List[PersonPPEDetection] = []
        if valid_bboxes:
            hat_preds = self.helmet_model.predict(
                helmet_crops, imgsz=self.helmet_imgsz, half=self.use_half, device=self.device, verbose=False
            )
            vest_preds = self.vest_model.predict(
                vest_crops, imgsz=self.vest_imgsz, half=self.use_half, device=self.device, verbose=False
            )

            for bbox, h_res, v_res in zip(valid_bboxes, hat_preds, vest_preds):
                h_probs = {h_res.names[i]: float(p) for i, p in enumerate(h_res.probs.data.tolist())}
                v_probs = {v_res.names[i]: float(p) for i, p in enumerate(v_res.probs.data.tolist())}

                hat_lbl, hat_conf = self._evaluate_status(h_probs, "hardhat", "no-hardhat", self.hat_violate_conf)
                vest_lbl, vest_conf = self._evaluate_status(v_probs, "vest", "no-vest", self.vest_violate_conf)

                detections.append(
                    PersonPPEDetection(
                        track_id=-1,
                        bbox=bbox,
                        helmet=AttributePrediction(label=hat_lbl, confidence=round(hat_conf, 4)),
                        vest=AttributePrediction(label=vest_lbl, confidence=round(vest_conf, 4)),
                        is_violation=(hat_lbl == "no-hardhat" or vest_lbl == "no-vest"),
                    )
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000
        return FrameInferenceResponse(
            frame_index=0,
            inference_time_ms=round(elapsed_ms, 2),
            person_count=len(detections),
            detections=detections,
        )

    def predict_batch(self, frames: List[np.ndarray]) -> List[FrameInferenceResponse]:
        """多張圖片真 GPU 批次推論（Stage 1 影像合批 + Stage 2 跨圖工人合批）"""
        if not frames:
            return []

        t0 = time.perf_counter()

        # 1. Stage 1：將所有圖片打包成單一 Batch 張量送入 GPU 平行偵測
        det_results = self.person_model.predict(
            frames,
            classes=[0],
            conf=self.person_conf,
            imgsz=self.person_imgsz,
            half=self.use_half,
            device=self.device,
            verbose=False,
        )

        # 2. 跨圖收集所有合法工人的 ROI，並記錄所屬的 frame_idx
        roi_meta: List[Tuple[int, Tuple[int, int, int, int]]] = []
        all_helmet_crops: List[np.ndarray] = []
        all_vest_crops: List[np.ndarray] = []

        for frame_idx, (frame, det_res) in enumerate(zip(frames, det_results)):
            if det_res.boxes is None or len(det_res.boxes) == 0:
                continue
            for box in det_res.boxes.xyxy.cpu().numpy():
                bbox = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
                rois = self._extract_rois(frame, bbox)
                if rois is not None:
                    roi_meta.append((frame_idx, bbox))
                    all_helmet_crops.append(rois[0])
                    all_vest_crops.append(rois[1])

        # 3. Stage 2：將所有圖片的工人裁切一次合批送進分類模型
        per_frame_detections: List[List[PersonPPEDetection]] = [[] for _ in frames]

        if roi_meta:
            hat_preds = self.helmet_model.predict(
                all_helmet_crops,
                imgsz=self.helmet_imgsz,
                half=self.use_half,
                device=self.device,
                verbose=False,
            )
            vest_preds = self.vest_model.predict(
                all_vest_crops,
                imgsz=self.vest_imgsz,
                half=self.use_half,
                device=self.device,
                verbose=False,
            )

            for (frame_idx, bbox), h_res, v_res in zip(roi_meta, hat_preds, vest_preds):
                h_probs = {h_res.names[i]: float(p) for i, p in enumerate(h_res.probs.data.tolist())}
                v_probs = {v_res.names[i]: float(p) for i, p in enumerate(v_res.probs.data.tolist())}

                hat_lbl, hat_conf = self._evaluate_status(
                    h_probs, "hardhat", "no-hardhat", self.hat_violate_conf
                )
                vest_lbl, vest_conf = self._evaluate_status(
                    v_probs, "vest", "no-vest", self.vest_violate_conf
                )

                per_frame_detections[frame_idx].append(
                    PersonPPEDetection(
                        track_id=-1,
                        bbox=bbox,
                        helmet=AttributePrediction(label=hat_lbl, confidence=round(hat_conf, 4)),
                        vest=AttributePrediction(label=vest_lbl, confidence=round(vest_conf, 4)),
                        is_violation=(hat_lbl == "no-hardhat" or vest_lbl == "no-vest"),
                    )
                )

        # 4. 依原圖片順序組裝結構化回傳（單張耗時以批次均攤時間表示）
        total_ms = (time.perf_counter() - t0) * 1000
        avg_ms = round(total_ms / len(frames), 2)

        return [
            FrameInferenceResponse(
                frame_index=idx,
                inference_time_ms=avg_ms,
                person_count=len(dets),
                detections=dets,
            )
            for idx, dets in enumerate(per_frame_detections)
        ]