import numpy as np
import pytest

from ppe_serving.checkers.base import PPEItemChecker, evaluate_status
from ppe_serving.pipeline import PPEPipelinePredictor, TrackStateManager


class _FakeBackend:
    def __init__(self, probs_map: list[dict[str, float]]) -> None:
        self.imgsz = 64
        self._probs_map = probs_map
        self.calls: list[int] = []

    def warmup(self) -> None:
        return None

    def predict_batch(self, crops: list[np.ndarray]) -> list[dict[str, float]]:
        self.calls.append(len(crops))
        return self._probs_map[: len(crops)]


@pytest.fixture
def manager() -> TrackStateManager:
    return TrackStateManager(window_size=15, recheck_interval=30, min_hits=4)


def test_voting_smoothing_and_caching(manager: TrackStateManager) -> None:
    """測試多數決平滑投票：偶發誤判不應推翻多數結果，且 unknown 不應污染歷史。"""
    tid = 1
    manager.update_items_and_get(
        tid,
        frame_idx=1,
        raw_results={"helmet": ("hardhat", 0.90), "vest": ("vest", 0.95)},
    )
    # unknown 不計入歷史，helmet 應維持原本多數決結果
    res_unknown = manager.update_items_and_get(
        tid,
        frame_idx=2,
        raw_results={"helmet": ("unknown", 0.40), "vest": ("vest", 0.85)},
    )
    assert res_unknown["helmet"] == ("hardhat", 0.90)
    assert res_unknown["vest"][0] == "vest"
    assert res_unknown["vest"][1] == pytest.approx(0.90)

    # 偶發相反判定不應推翻多數票
    manager.update_items_and_get(
        tid,
        frame_idx=3,
        raw_results={"helmet": ("no-hardhat", 0.80), "vest": ("vest", 0.90)},
    )
    res_final = manager.update_items_and_get(
        tid,
        frame_idx=4,
        raw_results={"helmet": ("hardhat", 0.80), "vest": ("no-vest", 0.99)},
    )
    assert res_final["helmet"][0] == "hardhat"
    assert res_final["helmet"][1] == pytest.approx(0.85)
    assert res_final["vest"][0] == "vest"
    assert res_final["vest"][1] == pytest.approx(0.90)

    cached = manager.get_cached_items(tid, ["helmet", "vest"])
    assert cached == res_final


def test_need_inference_interval_and_unknown_recheck(
    manager: TrackStateManager,
) -> None:
    """測試快取跳過邏輯：鎖定後間隔內免推論，超時或為 unknown 時必須重測。"""
    tid = 10
    assert manager.need_inference(tid, frame_idx=0) is True

    manager.update_items_and_get(
        tid,
        frame_idx=10,
        raw_results={"helmet": ("hardhat", 0.95), "vest": ("vest", 0.92)},
    )
    assert manager.need_inference(tid, frame_idx=11) is False
    assert manager.need_inference(tid, frame_idx=39) is False
    assert manager.need_inference(tid, frame_idx=40) is True

    # 單項為 unknown 時僅該項需重推，其餘已鎖定項目仍可跳過
    tid_unknown = 11
    manager.update_items_and_get(
        tid_unknown,
        frame_idx=10,
        raw_results={"helmet": ("unknown", 0.45), "vest": ("vest", 0.90)},
    )
    assert manager.need_inference(tid_unknown, frame_idx=11) is True
    assert manager.items_to_infer(
        tid_unknown, frame_idx=11, active_items=["helmet", "vest"]
    ) == ["helmet"]


def test_per_item_recheck_and_partial_cache(manager: TrackStateManager) -> None:
    """測試運行中途啟用新檢查項目時，僅補推新項目並保留既有項目快取。"""
    tid = 20
    manager.update_items_and_get(
        tid,
        frame_idx=10,
        raw_results={"helmet": ("hardhat", 0.91)},
        active_items=["helmet"],
    )

    assert manager.items_to_infer(
        tid, frame_idx=12, active_items=["helmet", "vest"]
    ) == ["vest"]

    merged = manager.update_items_and_get(
        tid,
        frame_idx=12,
        raw_results={"vest": ("no-vest", 0.88)},
        active_items=["helmet", "vest"],
    )
    assert merged["helmet"] == ("hardhat", 0.91)
    assert merged["vest"] == ("no-vest", 0.88)

    # 第 40 幀僅 helmet 到期，第 42 幀兩項皆到期
    assert manager.items_to_infer(
        tid, frame_idx=40, active_items=["helmet", "vest"]
    ) == ["helmet"]
    assert manager.items_to_infer(
        tid, frame_idx=42, active_items=["helmet", "vest"]
    ) == ["helmet", "vest"]


def test_spatial_id_inheritance(manager: TrackStateManager) -> None:
    """測試短暫遮擋後換 ID 時，能依據空間距離繼承舊 ID 與鎖定狀態。"""
    old_tid = 5
    bbox_t1 = (100, 200, 180, 400)  # 中心 (140, 300), 高 200, 動態半徑 160

    resolved_1 = manager.try_inherit_state(old_tid, bbox_t1, frame_idx=10)
    assert resolved_1 == old_tid
    manager.update_items_and_get(
        old_tid,
        frame_idx=10,
        raw_results={"helmet": ("hardhat", 0.95), "vest": ("no-vest", 0.90)},
    )

    # 距離與影格間隔都在門檻內，應繼承舊 ID
    bbox_near = (120, 210, 200, 410)
    resolved_2 = manager.try_inherit_state(99, bbox_near, frame_idx=15)
    assert resolved_2 == old_tid
    assert manager.resolve_id(99) == old_tid
    assert manager.get_cached_items(resolved_2, ["helmet", "vest"])["vest"] == (
        "no-vest",
        0.90,
    )

    # 距離過遠不應繼承
    bbox_far = (500, 200, 580, 400)
    assert manager.try_inherit_state(100, bbox_far, frame_idx=16) == 100

    # 影格間隔超過 max_frame_gap (150) 不應繼承
    assert manager.try_inherit_state(101, bbox_near, frame_idx=200) == 101


def test_is_valid_person_track_filtering(manager: TrackStateManager) -> None:
    """測試人員軌跡四重過濾：無效 ID、遠處雜訊、異常比例、連續幀與靜止誤檢。"""
    shape = (1080, 1920, 3)

    assert manager.is_valid_person_track(-1, (100, 300, 200, 600), shape) is False
    assert manager.is_valid_person_track(1, (100, 50, 150, 150), shape) is False
    assert manager.is_valid_person_track(1, (100, 400, 400, 600), shape) is False
    assert manager.is_valid_person_track(1, (100, 100, 150, 600), shape) is False

    # 連續第 4 次命中才通過驗證
    valid_bbox = (300, 400, 400, 700)
    assert manager.is_valid_person_track(2, valid_bbox, shape) is False
    assert manager.is_valid_person_track(2, valid_bbox, shape) is False
    assert manager.is_valid_person_track(2, valid_bbox, shape) is False
    assert manager.is_valid_person_track(2, valid_bbox, shape) is True

    # 長期靜止物體：前 3 次未滿 min_hits 為 False；
    # 第 4~27 次通過（pos_history 累積 1~24 筆）；第 28 次達 25 筆且位移 < 5px 被濾除
    static_results = [
        manager.is_valid_person_track(3, (500, 400, 600, 700), shape)
        for _ in range(28)
    ]
    assert static_results[:3] == [False, False, False]
    assert all(static_results[3:27])
    assert static_results[27] is False


def test_reset_clears_all_states(manager: TrackStateManager) -> None:
    """測試 reset() 能完整清空所有追蹤歷史與快取。"""
    manager.try_inherit_state(1, (100, 200, 200, 500), frame_idx=1)
    manager.update_items_and_get(
        1,
        frame_idx=1,
        raw_results={"helmet": ("hardhat", 0.9), "vest": ("vest", 0.9)},
    )
    manager.is_valid_person_track(1, (100, 200, 200, 500), (1080, 1920, 3))

    manager.reset()
    assert not manager.item_histories
    assert not manager.locked_state
    assert not manager.last_positions
    assert not manager.id_alias
    assert not manager.hit_counts
    assert not manager.pos_history
    assert manager.need_inference(1, frame_idx=2) is True


def test_evaluate_status_and_run_stage2_selective() -> None:
    """測試非對稱門檻與 run_stage2 局部裁切失敗時不會發生索引錯位。"""
    assert evaluate_status(
        {"hardhat": 0.2, "no-hardhat": 0.8}, "hardhat", "no-hardhat", 0.75, 0.55
    ) == ("no-hardhat", 0.8)
    assert evaluate_status(
        {"hardhat": 0.6, "no-hardhat": 0.4}, "hardhat", "no-hardhat", 0.75, 0.55
    ) == ("hardhat", 0.6)
    assert evaluate_status(
        {"hardhat": 0.4, "no-hardhat": 0.6}, "hardhat", "no-hardhat", 0.75, 0.55
    ) == ("unknown", 0.6)

    dummy_frame = np.zeros((200, 200, 3), dtype=np.uint8)
    # 模擬第一筆 bbox 裁切失敗 (None)，第二筆成功
    helmet_backend = _FakeBackend([{"hardhat": 0.9, "no-hardhat": 0.1}])
    vest_backend = _FakeBackend(
        [{"vest": 0.1, "no-vest": 0.9}, {"vest": 0.8, "no-vest": 0.2}]
    )

    helmet_checker = PPEItemChecker(
        name="helmet",
        display_name="安全帽",
        roi_fn=lambda _f, bbox: None if bbox[0] == 0 else np.zeros((16, 16, 3), np.uint8),
        backend=helmet_backend,
        positive_label="hardhat",
        negative_label="no-hardhat",
        violate_conf=0.75,
        safe_conf=0.55,
    )
    vest_checker = PPEItemChecker(
        name="vest",
        display_name="反光背心",
        roi_fn=lambda _f, _bbox: np.zeros((16, 16, 3), np.uint8),
        backend=vest_backend,
        positive_label="vest",
        negative_label="no-vest",
        violate_conf=0.75,
        safe_conf=0.55,
    )

    predictor = object.__new__(PPEPipelinePredictor)
    records = [
        (dummy_frame, (0, 0, 50, 100)),
        (dummy_frame, (60, 0, 120, 100)),
    ]
    timings: dict[str, float] = {}
    outputs = predictor.run_stage2(
        records,
        [helmet_checker, vest_checker],
        per_record_items=[{"helmet", "vest"}, {"helmet", "vest"}],
        timings_out=timings,
    )

    assert helmet_backend.calls == [1]
    assert vest_backend.calls == [2]
    assert "helmet" not in outputs[0]
    assert outputs[0]["vest"] == ("no-vest", 0.9)
    assert outputs[1]["helmet"] == ("hardhat", 0.9)
    assert outputs[1]["vest"] == ("vest", 0.8)
    assert set(timings.keys()) == {"helmet", "vest"}