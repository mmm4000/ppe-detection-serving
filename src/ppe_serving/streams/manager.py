import asyncio
import logging
import time
from pathlib import Path
from typing import Any

import yaml

from ppe_serving.metrics import (
    CAMERA_ENABLED_ITEMS,
    CAMERA_STREAM_FPS,
    CAMERA_STREAM_UP,
    init_item_metrics,
    record_prediction_metrics,
    record_stage2_timings,
    track_gpu_lock,
)
from ppe_serving.pipeline import PPEPipelinePredictor
from ppe_serving.streams.session import CameraSession

logger = logging.getLogger("ppe_serving.streams")


class StreamManager:
    """統一管理多路攝影機背景任務，共用單一 gpu_lock 排程與 Prometheus 指標。"""

    def __init__(
        self,
        predictor: PPEPipelinePredictor,
        gpu_lock: asyncio.Lock,
        config_path: str = "configs/cameras.yaml",
    ) -> None:
        self.predictor = predictor
        self.gpu_lock = gpu_lock
        self.config_path = Path(config_path)
        self.sessions: dict[str, CameraSession] = {}
        self._tasks: list[asyncio.Task[None]] = []
        self._load_config()

    def _load_config(self) -> None:
        if not self.config_path.exists():
            logger.info("未偵測到 %s，多路串流模式暫不啟用。", self.config_path)
            return

        with open(self.config_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        available = self.predictor.available_items
        for entry in raw.get("cameras", []):
            cam_id = str(entry["camera_id"])
            if cam_id in self.sessions:
                raise ValueError(f"cameras.yaml 存在重複的 camera_id：'{cam_id}'")
            enabled = list(entry.get("enabled_items", available))
            # 啟動時驗證設定項目是否皆存在於 CheckerRegistry
            self.predictor.registry.resolve_active(enabled)

            self.sessions[cam_id] = CameraSession(
                camera_id=cam_id,
                name=str(entry.get("name", cam_id)),
                source=str(entry["source"]),
                tracker_cfg_path=self.predictor.tracker_cfg,
                enabled_items=enabled,
                target_fps=float(entry.get("target_fps", 5.0)),
                loop=bool(entry.get("loop", True)),
            )

        neg_labels = [
            meta["negative_label"] for meta in self.predictor.registry.list_metadata()
        ]
        init_item_metrics(neg_labels, list(self.sessions.keys()), available)
        for cam_id, session in self.sessions.items():
            self._sync_item_gauges(cam_id, session.get_enabled_items())

    def _sync_item_gauges(self, camera_id: str, enabled_items: list[str]) -> None:
        enabled_set = set(enabled_items)
        for item in self.predictor.available_items:
            CAMERA_ENABLED_ITEMS.labels(camera_id=camera_id, item=item).set(
                1.0 if item in enabled_set else 0.0
            )

    async def start(self) -> None:
        for cam_id, session in self.sessions.items():
            session.start_capture()
            task = asyncio.create_task(
                self._inference_loop(session), name=f"infer-{cam_id}"
            )
            self._tasks.append(task)
        if self.sessions:
            logger.info("已啟動 %d 路攝影機串流：%s", len(self.sessions), list(self.sessions))

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
            self._tasks.clear()
        for session in self.sessions.values():
            session.stop_capture()
            CAMERA_STREAM_UP.labels(camera_id=session.camera_id).set(0.0)
            CAMERA_STREAM_FPS.labels(camera_id=session.camera_id).set(0.0)
        logger.info("所有攝影機串流已安全關閉。")

    def list_statuses(self) -> list[dict[str, Any]]:
        return [s.get_status() for s in self.sessions.values()]

    def get_session(self, camera_id: str) -> CameraSession:
        if camera_id not in self.sessions:
            raise KeyError(f"找不到攝影機 '{camera_id}'")
        return self.sessions[camera_id]

    def update_camera_items(
        self, camera_id: str, enabled_items: list[str]
    ) -> dict[str, Any]:
        session = self.get_session(camera_id)
        # 驗證並去重，保留 Registry 註冊順序
        resolved = self.predictor.registry.resolve_active(enabled_items)
        canonical = [c.name for c in resolved]
        session.set_enabled_items(canonical)
        self._sync_item_gauges(camera_id, canonical)
        logger.info("攝影機 %s 檢查項目已更新為：%s", camera_id, canonical)
        return session.get_status()

    async def _inference_loop(self, session: CameraSession) -> None:
        interval = 1.0 / session.target_fps
        last_seq = -1

        try:
            while True:
                t_loop = time.perf_counter()
                seq, loop_gen, frame = session.get_latest_frame()
                status_now = session.get_status()
                CAMERA_STREAM_UP.labels(camera_id=session.camera_id).set(
                    1.0 if status_now["connected"] else 0.0
                )

                if frame is None or seq == last_seq:
                    await asyncio.sleep(0.05)
                    continue

                last_seq = seq
                active_items = session.get_enabled_items()
                stage2_timings: dict[str, float] = {}

                async with track_gpu_lock(self.gpu_lock, endpoint="stream"):
                    result = await asyncio.to_thread(
                        session.infer_once,
                        self.predictor,
                        frame,
                        loop_gen,
                        active_items,
                        stage2_timings,
                    )

                record_prediction_metrics(result, camera_id=session.camera_id)
                record_stage2_timings(stage2_timings)
                await asyncio.to_thread(session.render_and_update, frame, result)
                CAMERA_STREAM_FPS.labels(camera_id=session.camera_id).set(
                    session.get_status()["current_fps"]
                )

                elapsed = time.perf_counter() - t_loop
                await asyncio.sleep(max(0.005, interval - elapsed))
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("攝影機 %s 推論迴圈發生未預期錯誤", session.camera_id)
            CAMERA_STREAM_UP.labels(camera_id=session.camera_id).set(0.0)