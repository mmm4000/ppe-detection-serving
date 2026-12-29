import math
import time
from collections import defaultdict, deque
from collections.abc import Collection
from typing import Any

import numpy as np
import torch
import yaml
from ultralytics import YOLO

from ppe_serving.checkers.base import PPEItemChecker
from ppe_serving.checkers.registry import CheckerRegistry
from ppe_serving.checkers.roi import extract_person_crop
from ppe_serving.schemas import (
    AttributePrediction,
    FrameInferenceResponse,
    PersonPPEDetection,
)


class TrackStateManager:
    """管理單一攝影機的多目標追蹤跨幀狀態、任意檢查項目投票平滑與空間 ID 繼承。"""

    def __init__(
        self, window_size: int = 15, recheck_interval: int = 30, min_hits: int = 4
    ) -> None:
        self.window_size = window_size
        self.recheck_interval = recheck_interval
        self.min_hits = min_hits
        self.item_histories: dict[str, dict[int, deque[tuple[str, float]]]] = {}
        self.locked_state: dict[int, dict[str, Any]] = {}
        self.last_positions: dict[int, tuple[float, float, int]] = {}
        self.id_alias: dict[int, int] = {}
        self.hit_counts: dict[int, int] = defaultdict(int)
        self.pos_history: dict[int, deque[tuple[float, float]]] = defaultdict(
            lambda: deque(maxlen=30)
        )

    def reset(self) -> None:
        self.item_histories.clear()
        self.locked_state.clear()
        self.last_positions.clear()
        self.id_alias.clear()
        self.hit_counts.clear()
        self.pos_history.clear()

    def _get_history(self, item: str, tid: int) -> deque[tuple[str, float]]:
        return self.item_histories.setdefault(item, {}).setdefault(
            tid, deque(maxlen=self.window_size)
        )

    def resolve_id(self, raw_tid: int) -> int:
        return self.id_alias.get(raw_tid, raw_tid)

    def try_inherit_state(
        self,
        raw_tid: int,
        bbox: tuple[int, int, int, int],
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
            best_old_tid: int | None = None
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
        self, tid: int, bbox: tuple[int, int, int, int], frame_shape: tuple[int, ...]
    ) -> bool:
        if tid == -1:
            return False

        h, _ = frame_shape[:2]
        x1, y1, x2, y2 = bbox
        pw, ph = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

        if cy < h * 0.22 and ph < h * 0.15:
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

    def items_to_infer(
        self, tid: int, frame_idx: int, active_items: Collection[str]
    ) -> list[str]:
        """回傳該追蹤 ID 在此幀實際需要執行 Stage 2 的檢查項目子集合。"""
        items_list = list(active_items)
        if not items_list:
            return []
        if tid == -1 or tid not in self.locked_state:
            return items_list

        state = self.locked_state[tid]
        cached_items: dict[str, tuple[str, float]] = state["items"]
        last_checked: dict[str, int] = state["last_checked"]
        needed: list[str] = []

        for item in items_list:
            if (
                item not in cached_items
                or cached_items[item][0] == "unknown"
                or (frame_idx - last_checked.get(item, -1)) >= self.recheck_interval
            ):
                needed.append(item)
        return needed

    def need_inference(
        self,
        tid: int,
        frame_idx: int,
        active_items: Collection[str] | None = None,
    ) -> bool:
        if active_items is not None:
            return bool(self.items_to_infer(tid, frame_idx, active_items))
        if tid == -1 or tid not in self.locked_state:
            return True
        tracked = list(self.locked_state[tid]["items"].keys())
        if not tracked:
            return True
        return bool(self.items_to_infer(tid, frame_idx, tracked))

    def update_items_and_get(
        self,
        tid: int,
        frame_idx: int,
        raw_results: dict[str, tuple[str, float]],
        active_items: Collection[str] | None = None,
    ) -> dict[str, tuple[str, float]]:
        """更新有重推的項目並投票平滑，其餘 active_items 直接沿用快取。"""
        state = (
            self.locked_state.setdefault(tid, {"items": {}, "last_checked": {}})
            if tid != -1
            else None
        )

        if state is not None:
            for item, raw_pred in raw_results.items():
                history = self._get_history(item, tid)
                if raw_pred[0] != "unknown":
                    history.append(raw_pred)
                state["items"][item] = self._vote_best(history, fallback=raw_pred)
                state["last_checked"][item] = frame_idx

        keys = list(active_items) if active_items is not None else list(raw_results)
        if state is None:
            return {k: raw_results.get(k, ("unknown", 0.0)) for k in keys}
        return {k: state["items"].get(k, ("unknown", 0.0)) for k in keys}

    def get_cached_items(
        self, tid: int, active_items: Collection[str]
    ) -> dict[str, tuple[str, float]]:
        cached = self.locked_state.get(tid, {}).get("items", {})
        return {k: cached.get(k, ("unknown", 0.0)) for k in active_items}

    @staticmethod
    def _vote_best(
        history_deque: deque[tuple[str, float]], fallback: tuple[str, float]
    ) -> tuple[str, float]:
        if not history_deque:
            return fallback
        counts: dict[str, list[float]] = defaultdict(list)
        for cls_name, conf in history_deque:
            counts[cls_name].append(conf)
        best_cls = max(counts.keys(), key=lambda k: len(counts[k]))
        avg_conf = sum(counts[best_cls]) / len(counts[best_cls])
        return (best_cls, avg_conf)


class PPEPipelinePredictor:
    """模組化兩階段 PPE 偵測推論引擎（Stage 1 共用偵測＋可插拔 Stage 2 檢查器）。"""

    def __init__(
        self, config_path: str = "configs/config.yaml", use_half: bool = True
    ) -> None:
        with open(config_path, encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.use_half = use_half and torch.cuda.is_available()

        p_cfg = self.cfg["models"]["person"]
        self.person_model = YOLO(p_cfg["pt_path"], task="detect")
        self.person_imgsz: int = int(p_cfg["imgsz"])
        self.person_conf: float = float(p_cfg["conf"])
        self.tracker_cfg: str = str(p_cfg["tracker_cfg"])

        self.registry = CheckerRegistry.from_config(
            self.cfg, device=self.device, use_half=self.use_half
        )
        self.state_manager = TrackStateManager()

    @property
    def available_items(self) -> list[str]:
        return self.registry.available_items

    def warmup_stage2(self) -> None:
        """主動以空白小圖暖機所有 Stage 2 模型，避開首次有人請求的延遲尖峰。"""
        self.registry.warmup_all()

    def run_stage2(
        self,
        records: list[tuple[np.ndarray, tuple[int, int, int, int]]],
        active_checkers: list[PPEItemChecker],
        per_record_items: list[set[str]] | None = None,
        timings_out: dict[str, float] | None = None,
    ) -> list[dict[str, tuple[str, float]]]:
        """針對各檢查器分別收集有效裁切並批次推論，可選擇記錄各項目耗時（秒）。"""
        results: list[dict[str, tuple[str, float]]] = [{} for _ in records]
        if not records or not active_checkers:
            return results

        for checker in active_checkers:
            crops: list[np.ndarray] = []
            target_indices: list[int] = []
            for rec_idx, (frame, bbox) in enumerate(records):
                if (
                    per_record_items is not None
                    and checker.name not in per_record_items[rec_idx]
                ):
                    continue
                crop = checker.extract_crop(frame, bbox)
                if crop is not None:
                    crops.append(crop)
                    target_indices.append(rec_idx)

            if not crops:
                continue

            t_item = time.perf_counter()
            preds = checker.classify_batch(crops)
            if timings_out is not None:
                timings_out[checker.name] = timings_out.get(checker.name, 0.0) + (
                    time.perf_counter() - t_item
                )
            for rec_idx, pred in zip(target_indices, preds, strict=True):
                results[rec_idx][checker.name] = pred

        return results

    @staticmethod
    def _build_detection(
        track_id: int,
        bbox: tuple[int, int, int, int],
        item_results: dict[str, tuple[str, float]],
        active_checkers: list[PPEItemChecker],
    ) -> PersonPPEDetection:
        checks = {
            checker.name: AttributePrediction(
                label=item_results.get(checker.name, ("unknown", 0.0))[0],
                confidence=round(
                    item_results.get(checker.name, ("unknown", 0.0))[1], 4
                ),
            )
            for checker in active_checkers
        }
        violation_items = [
            checker.name
            for checker in active_checkers
            if checker.is_violation(checks[checker.name].label)
        ]
        return PersonPPEDetection(
            track_id=track_id,
            bbox=bbox,
            helmet=(
                checks["helmet"]
                if "helmet" in checks
                else AttributePrediction(label="unknown", confidence=0.0)
            ),
            vest=(
                checks["vest"]
                if "vest" in checks
                else AttributePrediction(label="unknown", confidence=0.0)
            ),
            checks=checks,
            violation_items=violation_items,
            is_violation=bool(violation_items),
        )

    def predict_image(
        self,
        frame: np.ndarray,
        active_items: Collection[str] | None = None,
        timings_out: dict[str, float] | None = None,
    ) -> FrameInferenceResponse:
        """單張圖片無狀態推論（支援按需指定 active_items）。"""
        active_checkers = self.registry.resolve_active(active_items)
        checked_names = [c.name for c in active_checkers]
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

        records: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
        if det_res.boxes is not None and len(det_res.boxes) > 0:
            for box in det_res.boxes.xyxy.cpu().numpy():
                bbox = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
                if extract_person_crop(frame, bbox) is not None:
                    records.append((frame, bbox))

        stage2_results = self.run_stage2(
            records, active_checkers, timings_out=timings_out
        )
        detections = [
            self._build_detection(-1, bbox, item_res, active_checkers)
            for (_, bbox), item_res in zip(records, stage2_results, strict=True)
        ]

        elapsed_ms = (time.perf_counter() - t0) * 1000
        return FrameInferenceResponse(
            frame_index=0,
            inference_time_ms=round(elapsed_ms, 2),
            person_count=len(detections),
            checked_items=checked_names,
            detections=detections,
        )

    def predict_batch(
        self,
        frames: list[np.ndarray],
        active_items: Collection[str] | None = None,
        timings_out: dict[str, float] | None = None,
    ) -> list[FrameInferenceResponse]:
        """多張圖片真 GPU 批次推論（Stage 1 影像合批＋Stage 2 跨圖工人按項目合批）。"""
        if not frames:
            return []

        active_checkers = self.registry.resolve_active(active_items)
        checked_names = [c.name for c in active_checkers]
        t0 = time.perf_counter()

        det_results = self.person_model.predict(
            frames,
            classes=[0],
            conf=self.person_conf,
            imgsz=self.person_imgsz,
            half=self.use_half,
            device=self.device,
            verbose=False,
        )

        frame_indices: list[int] = []
        records: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
        for frame_idx, (frame, det_res) in enumerate(
            zip(frames, det_results, strict=True)
        ):
            if det_res.boxes is None or len(det_res.boxes) == 0:
                continue
            for box in det_res.boxes.xyxy.cpu().numpy():
                bbox = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
                if extract_person_crop(frame, bbox) is not None:
                    frame_indices.append(frame_idx)
                    records.append((frame, bbox))

        stage2_results = self.run_stage2(
            records, active_checkers, timings_out=timings_out
        )
        per_frame_detections: list[list[PersonPPEDetection]] = [[] for _ in frames]
        for frame_idx, (_, bbox), item_res in zip(
            frame_indices, records, stage2_results, strict=True
        ):
            per_frame_detections[frame_idx].append(
                self._build_detection(-1, bbox, item_res, active_checkers)
            )

        total_ms = (time.perf_counter() - t0) * 1000
        avg_ms = round(total_ms / len(frames), 2)
        return [
            FrameInferenceResponse(
                frame_index=idx,
                inference_time_ms=avg_ms,
                person_count=len(dets),
                checked_items=checked_names,
                detections=dets,
            )
            for idx, dets in enumerate(per_frame_detections)
        ]

    def infer_tracked_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        tracker: Any,
        state_manager: TrackStateManager,
        active_items: Collection[str],
        timings_out: dict[str, float] | None = None,
    ) -> FrameInferenceResponse:
        """多路串流專用：Stage 1 共用模型無狀態推論，追蹤與快取交由各路物件隔離。"""
        active_checkers = self.registry.resolve_active(active_items)
        checked_names = [c.name for c in active_checkers]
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

        boxes = det_res.boxes.cpu().numpy() if det_res.boxes is not None else None
        tracks = tracker.update(boxes, frame) if boxes is not None else []

        valid_entries: list[tuple[int, tuple[int, int, int, int], list[str]]] = []
        stage2_records: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
        per_record_items: list[set[str]] = []
        stage2_map: dict[int, int] = {}

        for trk in tracks:
            if len(trk) < 5:
                continue
            bbox = (int(trk[0]), int(trk[1]), int(trk[2]), int(trk[3]))
            raw_tid = int(trk[4])
            tid = state_manager.try_inherit_state(raw_tid, bbox, frame_idx)
            if not state_manager.is_valid_person_track(tid, bbox, frame.shape):
                continue

            needed = state_manager.items_to_infer(tid, frame_idx, checked_names)
            entry_idx = len(valid_entries)
            valid_entries.append((tid, bbox, needed))
            if needed:
                stage2_map[entry_idx] = len(stage2_records)
                stage2_records.append((frame, bbox))
                per_record_items.append(set(needed))

        stage2_outputs = self.run_stage2(
            stage2_records,
            active_checkers,
            per_record_items=per_record_items,
            timings_out=timings_out,
        )

        detections: list[PersonPPEDetection] = []
        for entry_idx, (tid, bbox, needed) in enumerate(valid_entries):
            if needed:
                raw_res = stage2_outputs[stage2_map[entry_idx]]
                item_res = state_manager.update_items_and_get(
                    tid, frame_idx, raw_res, active_items=checked_names
                )
            else:
                item_res = state_manager.get_cached_items(tid, checked_names)
            detections.append(
                self._build_detection(tid, bbox, item_res, active_checkers)
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000
        return FrameInferenceResponse(
            frame_index=frame_idx,
            inference_time_ms=round(elapsed_ms, 2),
            person_count=len(detections),
            checked_items=checked_names,
            detections=detections,
        )