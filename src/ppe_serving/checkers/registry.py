from collections.abc import Collection
from typing import Any

from ppe_serving.checkers.backends import build_backend
from ppe_serving.checkers.base import PPEItemChecker
from ppe_serving.checkers.roi import get_roi_extractor


class CheckerRegistry:
    """從 config.yaml 組裝與管理所有 Stage 2 檢查器。"""

    def __init__(self, checkers: list[PPEItemChecker]) -> None:
        self._checkers: dict[str, PPEItemChecker] = {c.name: c for c in checkers}

    @classmethod
    def from_config(
        cls, cfg: dict[str, Any], device: int | str, use_half: bool
    ) -> "CheckerRegistry":
        if "stage2_checkers" in cfg:
            raw_checkers = cfg["stage2_checkers"]
        else:
            # 向下相容舊版 config.yaml（models.helmet / models.vest）
            models_cfg = cfg["models"]
            safe_conf = float(models_cfg["safe_conf"])
            raw_checkers = {
                "helmet": {
                    "enabled": True,
                    "display_name": "安全帽",
                    "backend": "ultralytics_cls",
                    "weight_path": models_cfg["helmet"]["pt_path"],
                    "roi": "head_upper",
                    "imgsz": models_cfg["helmet"]["imgsz"],
                    "positive_label": "hardhat",
                    "negative_label": "no-hardhat",
                    "violate_conf": models_cfg["helmet"]["violate_conf"],
                    "safe_conf": safe_conf,
                },
                "vest": {
                    "enabled": True,
                    "display_name": "反光背心",
                    "backend": "ultralytics_cls",
                    "weight_path": models_cfg["vest"]["pt_path"],
                    "roi": "torso_clahe",
                    "imgsz": models_cfg["vest"]["imgsz"],
                    "positive_label": "vest",
                    "negative_label": "no-vest",
                    "violate_conf": models_cfg["vest"]["violate_conf"],
                    "safe_conf": safe_conf,
                },
            }

        default_safe_conf = float(cfg.get("models", {}).get("safe_conf", 0.55))
        checkers: list[PPEItemChecker] = []

        for name, item_cfg in raw_checkers.items():
            if not item_cfg.get("enabled", True):
                continue
            backend_type = item_cfg.get("backend", "ultralytics_cls")
            backend = build_backend(
                backend_type,
                weight_path=item_cfg["weight_path"],
                imgsz=int(item_cfg["imgsz"]),
                device=device,
                use_half=use_half,
            )
            checkers.append(
                PPEItemChecker(
                    name=name,
                    display_name=item_cfg.get("display_name", name),
                    roi_fn=get_roi_extractor(item_cfg["roi"]),
                    backend=backend,
                    positive_label=item_cfg["positive_label"],
                    negative_label=item_cfg["negative_label"],
                    violate_conf=float(item_cfg["violate_conf"]),
                    safe_conf=float(item_cfg.get("safe_conf", default_safe_conf)),
                    backend_type=backend_type,
                )
            )
        return cls(checkers)

    @property
    def available_items(self) -> list[str]:
        return list(self._checkers.keys())

    def get(self, name: str) -> PPEItemChecker:
        return self._checkers[name]

    def list_metadata(self) -> list[dict[str, str]]:
        return [
            {
                "name": c.name,
                "display_name": c.display_name,
                "backend": c.backend_type,
                "positive_label": c.positive_label,
                "negative_label": c.negative_label,
            }
            for c in self._checkers.values()
        ]

    def resolve_active(
        self, active_items: Collection[str] | None = None
    ) -> list[PPEItemChecker]:
        """None 代表全開；空集合 [] 代表全部跳過；未知項目直接拋出 ValueError。"""
        if active_items is None:
            return list(self._checkers.values())
        requested = set(active_items)
        unknown = sorted(requested - self._checkers.keys())
        if unknown:
            raise ValueError(
                f"不支援的檢查項目：{unknown}；目前可用：{self.available_items}"
            )
        return [c for name, c in self._checkers.items() if name in requested]

    def warmup_all(self) -> None:
        for checker in self._checkers.values():
            checker.backend.warmup()