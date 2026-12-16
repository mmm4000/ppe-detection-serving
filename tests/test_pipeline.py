import pytest

from ppe_serving.pipeline import TrackStateManager


@pytest.fixture
def manager() -> TrackStateManager:
    return TrackStateManager(window_size=5, recheck_interval=30, min_hits=3)


def test_voting_smoothing_and_caching(manager: TrackStateManager):
    """測試多數決平滑投票：偶發誤判不應推翻多數結果，且 unknown 不應污染歷史"""
    tid = 1
    manager.update_and_get(tid, frame_idx=1, raw_hat=("hardhat", 0.90), raw_vest=("vest", 0.95))
    manager.update_and_get(tid, frame_idx=2, raw_hat=("hardhat", 0.80), raw_vest=("vest", 0.91))
    # 模擬單幀誤判與 unknown
    hat, vest = manager.update_and_get(
        tid, frame_idx=3, raw_hat=("no-hardhat", 0.70), raw_vest=("unknown", 0.40)
    )

    assert hat[0] == "hardhat"
    assert hat[1] == pytest.approx(0.85)  # (0.90 + 0.80) / 2
    assert vest[0] == "vest"
    assert manager.get_cached(tid) == (hat, vest)


def test_need_inference_interval_and_unknown_recheck(manager: TrackStateManager):
    """測試快取跳過邏輯：鎖定後在間隔內免推論，超時或為 unknown 時必須重測"""
    tid = 10
    assert manager.need_inference(tid, frame_idx=0) is True

    # 鎖定有效狀態
    manager.update_and_get(tid, frame_idx=10, raw_hat=("hardhat", 0.95), raw_vest=("vest", 0.92))
    assert manager.need_inference(tid, frame_idx=20) is False  # 間隔 10 < 30
    assert manager.need_inference(tid, frame_idx=40) is True   # 間隔 30 >= 30

    # 若任一屬性仍為 unknown，應強制重新推論
    tid_unknown = 11
    manager.update_and_get(tid_unknown, frame_idx=10, raw_hat=("unknown", 0.40), raw_vest=("vest", 0.90))
    assert manager.need_inference(tid_unknown, frame_idx=11) is True


def test_spatial_id_inheritance(manager: TrackStateManager):
    """測試短暫遮擋後換 ID 時，能依據空間距離繼承舊 ID 與鎖定狀態"""
    old_tid = 5
    bbox_t1 = (100, 200, 180, 400)  # 中心 (140, 300), 高 200

    # 第 10 幀建立舊 ID 位置並鎖定狀態
    resolved_1 = manager.try_inherit_state(old_tid, bbox_t1, frame_idx=10)
    assert resolved_1 == old_tid
    manager.update_and_get(old_tid, frame_idx=10, raw_hat=("hardhat", 0.95), raw_vest=("no-vest", 0.90))

    # 第 25 幀（間隔 15 <= 150）在附近出現新 ID=99，應自動繼承舊 ID=5
    bbox_t2 = (110, 205, 190, 405)  # 位移僅 ~11 px
    resolved_2 = manager.try_inherit_state(99, bbox_t2, frame_idx=25)
    assert resolved_2 == old_tid
    assert manager.resolve_id(99) == old_tid

    # 距離過遠的新 ID=100 不應誤繼承
    bbox_far = (800, 200, 880, 400)
    resolved_3 = manager.try_inherit_state(100, bbox_far, frame_idx=26)
    assert resolved_3 == 100


def test_is_valid_person_track_filters(manager: TrackStateManager):
    """測試幾何比例、畫面頂部遠景雜訊、最小命中次數與靜止假陽性過濾"""
    frame_shape = (1080, 1920, 3)

    # 1. 無效 ID (-1)
    assert manager.is_valid_person_track(-1, (100, 300, 200, 600), frame_shape) is False

    # 2. 畫面頂部小框（遠景雜訊：cy < 237.6 且 ph < 162）
    assert manager.is_valid_person_track(1, (500, 50, 540, 130), frame_shape) is False

    # 3. 異常長寬比（太扁：ph/pw = 50/200 = 0.25 < 0.8）
    assert manager.is_valid_person_track(2, (500, 500, 700, 550), frame_shape) is False

    # 4. 最小命中次數門檻（min_hits=3）
    valid_bbox = (500, 400, 600, 700)  # ph/pw = 3.0
    assert manager.is_valid_person_track(3, valid_bbox, frame_shape) is False  # 第 1 次
    assert manager.is_valid_person_track(3, valid_bbox, frame_shape) is False  # 第 2 次
    assert manager.is_valid_person_track(3, valid_bbox, frame_shape) is True   # 第 3 次通過

    # 5. 長時間完全靜止（25 幀位移 < 5px）應被判定為背景誤檢
    static_tid = 4
    results = [
        manager.is_valid_person_track(static_tid, valid_bbox, frame_shape)
        for _ in range(28)
    ]
    assert results[2] is True     # 第 3 幀剛通過 min_hits
    assert results[-1] is False   # 累積超過 25 幀紋絲不動後被濾除


def test_reset_clears_all_states(manager: TrackStateManager):
    """測試 reset() 能完整清空所有追蹤歷史與快取"""
    manager.try_inherit_state(1, (100, 200, 200, 500), frame_idx=1)
    manager.update_and_get(1, frame_idx=1, raw_hat=("hardhat", 0.9), raw_vest=("vest", 0.9))
    manager.reset()

    assert len(manager.locked_state) == 0
    assert len(manager.last_positions) == 0
    assert len(manager.id_alias) == 0
    assert len(manager.hit_counts) == 0