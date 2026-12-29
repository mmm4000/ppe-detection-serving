import inspect
import threading
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import yaml
from ultralytics.trackers.byte_tracker import BYTETracker

from ppe_serving.pipeline import PPEPipelinePredictor, TrackStateManager
from ppe_serving.schemas import FrameInferenceResponse


def build_byte_tracker(tracker_cfg_path: str, frame_rate: int = 10) -> BYTETracker:
    """依 YAML 建立獨立的 BYTETracker 實例（相容新舊版 Ultralytics 簽章）。"""
    with open(tracker_cfg_path, encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f) or {}
    args = SimpleNamespace(**raw_cfg)
    if "frame_rate" in inspect.signature(BYTETracker.__init__).parameters:
        return BYTETracker(args=args, frame_rate=max(1, frame_rate))
    return BYTETracker(args=args)


class CameraSession:
    """單路攝影機的隔離執行單元：獨立讀幀執行緒、Tracker、狀態快取與動態檢查項目。"""

    def __init__(
        self,
        camera_id: str,
        name: str,
        source: str,
        tracker_cfg_path: str,
        enabled_items: list[str],
        target_fps: float = 5.0,
        loop: bool = True,
    ) -> None:
        self.camera_id = camera_id
        self.name = name
        self.source = source
        self.tracker_cfg_path = tracker_cfg_path
        self.target_fps = max(0.5, float(target_fps))
        self.loop = loop

        self._frame_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._latest_frame: np.ndarray | None = None
        self._frame_seq = 0
        self._loop_gen = 0
        self._connected = False
        self._last_error: str | None = None

        self._enabled_items = list(enabled_items)
        self._latest_jpeg: bytes | None = None
        self._jpeg_seq = 0
        self._frame_idx = 0
        self._active_loop_gen = 0
        self._fps_timestamps: deque[float] = deque(maxlen=20)
        self._current_fps = 0.0
        self._person_count = 0
        self._violation_count = 0
        self._last_inference_ms = 0.0

        self.tracker: Any = build_byte_tracker(
            tracker_cfg_path, frame_rate=round(self.target_fps)
        )
        self.state_manager = TrackStateManager()

    def _is_network_or_device_source(self) -> bool:
        lower = self.source.lower()
        return lower.startswith(("rtsp://", "http://", "https://")) or self.source.isdigit()

    def start_capture(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name=f"capture-{self.camera_id}",
            daemon=True,
        )
        self._thread.start()

    def stop_capture(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        with self._frame_lock:
            self._connected = False

    def _open_capture(self) -> cv2.VideoCapture | None:
        if self.source.isdigit():
            cap = cv2.VideoCapture(int(self.source))
        elif self.source.lower().startswith(("rtsp://", "http://", "https://")):
            cap = cv2.VideoCapture(self.source)
        else:
            path = Path(self.source)
            if not path.exists():
                with self._frame_lock:
                    self._connected = False
                    self._last_error = f"找不到影片檔案：{self.source}"
                return None
            cap = cv2.VideoCapture(str(path))

        if not cap.isOpened():
            cap.release()
            with self._frame_lock:
                self._connected = False
                self._last_error = f"無法開啟影像來源：{self.source}"
            return None
        return cap

    def _capture_loop(self) -> None:
        is_live = self._is_network_or_device_source()
        while not self._stop_event.is_set():
            cap = self._open_capture()
            if cap is None:
                self._stop_event.wait(2.0)
                continue

            fps = cap.get(cv2.CAP_PROP_FPS)
            if not fps or fps <= 0 or fps > 120:
                fps = 24.0
            frame_interval = 1.0 / fps

            with self._frame_lock:
                self._connected = True
                self._last_error = None

            try:
                while not self._stop_event.is_set():
                    t_start = time.perf_counter()
                    ok, frame = cap.read()
                    if not ok:
                        if not is_live and self.loop:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            with self._frame_lock:
                                self._loop_gen += 1
                            continue
                        with self._frame_lock:
                            self._connected = False
                            self._last_error = "影像串流已結束或中斷"
                        break

                    with self._frame_lock:
                        self._latest_frame = frame
                        self._frame_seq += 1

                    if not is_live:
                        elapsed = time.perf_counter() - t_start
                        remain = frame_interval - elapsed
                        if remain > 0:
                            self._stop_event.wait(remain)
            finally:
                cap.release()

            if not self._stop_event.is_set():
                self._stop_event.wait(1.0)

    def get_latest_frame(self) -> tuple[int, int, np.ndarray | None]:
        with self._frame_lock:
            if self._latest_frame is None:
                return self._frame_seq, self._loop_gen, None
            return self._frame_seq, self._loop_gen, self._latest_frame.copy()

    def get_enabled_items(self) -> list[str]:
        with self._state_lock:
            return list(self._enabled_items)

    def set_enabled_items(self, items: list[str]) -> None:
        with self._state_lock:
            self._enabled_items = list(items)

    def infer_once(
        self,
        predictor: PPEPipelinePredictor,
        frame: np.ndarray,
        loop_gen: int,
        active_items: list[str],
        timings_out: dict[str, float],
    ) -> FrameInferenceResponse:
        """在單一推論執行緒內呼叫（由 StreamManager 包在 gpu_lock 內）。"""
        if loop_gen != self._active_loop_gen:
            self.tracker = build_byte_tracker(
                self.tracker_cfg_path, frame_rate=round(self.target_fps)
            )
            self.state_manager.reset()
            self._frame_idx = 0
            self._active_loop_gen = loop_gen

        self._frame_idx += 1
        return predictor.infer_tracked_frame(
            frame=frame,
            frame_idx=self._frame_idx,
            tracker=self.tracker,
            state_manager=self.state_manager,
            active_items=active_items,
            timings_out=timings_out,
        )

    def render_and_update(
        self,
        frame: np.ndarray,
        result: FrameInferenceResponse,
        display_size: tuple[int, int] = (960, 540),
    ) -> None:
        """在鎖外等比縮放至統一顯示尺寸（Letterbox），再繪製固定比例的框與文字。"""
        target_w, target_h = display_size
        orig_h, orig_w = frame.shape[:2]
        scale = min(target_w / max(1, orig_w), target_h / max(1, orig_h))
        new_w = max(1, round(orig_w * scale))
        new_h = max(1, round(orig_h * scale))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)

        annotated = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        pad_x = (target_w - new_w) // 2
        pad_y = (target_h - new_h) // 2
        annotated[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized

        for det in result.detections:
            x1, y1, x2, y2 = det.bbox
            dx1 = round(x1 * scale) + pad_x
            dy1 = round(y1 * scale) + pad_y
            dx2 = round(x2 * scale) + pad_x
            dy2 = round(y2 * scale) + pad_y

            if det.is_violation:
                color = (60, 76, 231)  # BGR: 紅
            elif det.checks and all(
                pred.label != "unknown" for pred in det.checks.values()
            ):
                color = (113, 204, 46)  # BGR: 綠
            else:
                color = (0, 196, 255)  # BGR: 黃

            cv2.rectangle(annotated, (dx1, dy1), (dx2, dy2), color, 2)
            parts = [f"ID:{det.track_id}"]
            for item_name, pred in det.checks.items():
                parts.append(f"{item_name}:{pred.label}({pred.confidence:.2f})")
            label_text = " | ".join(parts)
            cv2.putText(
                annotated,
                label_text,
                (max(4, dx1), max(20, dy1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

        ok, buf = cv2.imencode(
            ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80]
        )
        now = time.perf_counter()
        violations = sum(1 for d in result.detections if d.is_violation)

        with self._state_lock:
            self._fps_timestamps.append(now)
            if len(self._fps_timestamps) >= 2:
                span = self._fps_timestamps[-1] - self._fps_timestamps[0]
                self._current_fps = (
                    (len(self._fps_timestamps) - 1) / span if span > 0 else 0.0
                )
            self._person_count = result.person_count
            self._violation_count = violations
            self._last_inference_ms = result.inference_time_ms
            if ok:
                self._latest_jpeg = buf.tobytes()
                self._jpeg_seq += 1

    def get_latest_jpeg(self) -> tuple[int, bytes | None]:
        with self._state_lock:
            return self._jpeg_seq, self._latest_jpeg

    def get_status(self) -> dict[str, Any]:
        with self._frame_lock:
            connected = self._connected
            last_error = self._last_error
        with self._state_lock:
            return {
                "camera_id": self.camera_id,
                "name": self.name,
                "connected": connected,
                "enabled_items": list(self._enabled_items),
                "target_fps": self.target_fps,
                "current_fps": round(self._current_fps, 2),
                "person_count": self._person_count,
                "violation_count": self._violation_count,
                "last_inference_ms": round(self._last_inference_ms, 2),
                "last_error": last_error,
            }