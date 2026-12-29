from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

METRIC_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|[+-]?Inf|NaN)$"
)
LABEL_RE = re.compile(r'(\w+)="([^"]*)"')


@dataclass
class ScenarioResult:
    name: str
    camera_count: int
    total_fps: float
    per_cam_fps: dict[str, float]
    stream_frames: int
    infer_p50_ms: float | None
    infer_p95_ms: float | None
    queue_p95_ms: float | None
    stage2_calls: dict[str, int]
    stage2_p95_ms: dict[str, float | None]
    peak_vram_mb: float | None
    avg_gpu_util: float | None


def _http_json(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 10.0,
) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_text(url: str, timeout: float = 10.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


def parse_prometheus_text(
    text: str,
) -> dict[tuple[str, tuple[tuple[str, str], ...]], float]:
    """將 Prometheus /metrics 文字解析為 (metric_name, sorted_labels) -> value。"""
    parsed: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = METRIC_LINE_RE.match(line)
        if not match:
            continue
        name, raw_labels, raw_val = match.groups()
        labels = (
            tuple(sorted(LABEL_RE.findall(raw_labels))) if raw_labels else ()
        )
        try:
            val = float(raw_val)
        except ValueError:
            continue
        parsed[(name, labels)] = val
    return parsed


def _histogram_delta(
    before: dict[tuple[str, tuple[tuple[str, str], ...]], float],
    after: dict[tuple[str, tuple[tuple[str, str], ...]], float],
    bucket_metric: str,
    match_labels: dict[str, str] | None = None,
) -> dict[float, float]:
    """計算指定直方圖在壓測視窗內的各 bucket 增量。"""
    match_labels = match_labels or {}
    buckets: dict[float, float] = {}
    for (name, labels), after_val in after.items():
        if name != bucket_metric:
            continue
        label_dict = dict(labels)
        if "le" not in label_dict:
            continue
        if any(label_dict.get(k) != v for k, v in match_labels.items()):
            continue
        le_raw = label_dict["le"]
        upper = math.inf if le_raw == "+Inf" else float(le_raw)
        before_val = before.get((name, labels), 0.0)
        buckets[upper] = max(0.0, after_val - before_val)
    return buckets


def histogram_quantile(buckets: dict[float, float], q: float) -> float | None:
    """依 Prometheus 線性內插規則計算直方圖分位數（單位同原始 bucket）。"""
    total = buckets.get(math.inf, 0.0)
    if total <= 0.0:
        return None
    rank = q * total
    finite = sorted((le, cnt) for le, cnt in buckets.items() if math.isfinite(le))
    if not finite:
        return None

    prev_le = 0.0
    prev_cnt = 0.0
    for upper, cnt in finite:
        if cnt >= rank:
            if cnt <= prev_cnt:
                return upper
            return prev_le + (upper - prev_le) * (rank - prev_cnt) / (
                cnt - prev_cnt
            )
        prev_le = upper
        prev_cnt = cnt
    return finite[-1][0]


def sample_gpu_stats() -> tuple[float, float] | None:
    """透過 nvidia-smi 讀取目前 GPU 顯存使用量 (MB) 與算力使用率 (%)。"""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3.0,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    first_line = out.strip().splitlines()[0] if out.strip() else ""
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 2:
        return None
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return None


def apply_camera_items(
    base_url: str, plan: dict[str, list[str]]
) -> None:
    for cam_id, items in plan.items():
        _http_json(
            f"{base_url}/cameras/{cam_id}/items",
            method="PATCH",
            payload={"enabled_items": items},
        )


def build_scenarios(
    camera_ids: list[str], available_items: list[str]
) -> list[tuple[str, dict[str, list[str]]]]:
    """動態建立三組基準情境：全開、每路單開、僅跑 Stage 1。"""
    scenarios: list[tuple[str, dict[str, list[str]]]] = [
        ("Full Stage 2 (全開)", {cid: list(available_items) for cid in camera_ids}),
    ]
    if len(available_items) >= 2:
        selective_plan = {
            cid: [available_items[idx % len(available_items)]]
            for idx, cid in enumerate(camera_ids)
        }
        scenarios.append(("Selective (每路單開 1 項)", selective_plan))
    scenarios.append(("Stage 1 Only (關閉 Stage 2)", {cid: [] for cid in camera_ids}))
    return scenarios


def run_scenario(
    base_url: str,
    name: str,
    plan: dict[str, list[str]],
    available_items: list[str],
    warmup_sec: float,
    duration_sec: float,
    poll_interval: float,
) -> ScenarioResult:
    print(f"\n>>> 情境：{name}")
    for cid, items in plan.items():
        print(f"    - {cid}: {items}")

    apply_camera_items(base_url, plan)
    if warmup_sec > 0:
        print(f"    等待穩態暖機 {warmup_sec:.0f}s...")
        time.sleep(warmup_sec)

    before_metrics = parse_prometheus_text(_http_text(f"{base_url}/metrics"))
    fps_samples: dict[str, list[float]] = {cid: [] for cid in plan}
    vram_samples: list[float] = []
    gpu_util_samples: list[float] = []

    t_end = time.perf_counter() + duration_sec
    while time.perf_counter() < t_end:
        cams_resp = _http_json(f"{base_url}/cameras")
        for cam in cams_resp.get("cameras", []):
            cid = cam["camera_id"]
            if cid in fps_samples:
                fps_samples[cid].append(float(cam.get("current_fps", 0.0)))

        gpu = sample_gpu_stats()
        if gpu is not None:
            vram_samples.append(gpu[0])
            gpu_util_samples.append(gpu[1])

        remain = t_end - time.perf_counter()
        if remain > 0:
            time.sleep(min(poll_interval, remain))

    after_metrics = parse_prometheus_text(_http_text(f"{base_url}/metrics"))

    infer_buckets = _histogram_delta(
        before_metrics,
        after_metrics,
        "ppe_inference_duration_seconds_bucket",
        {"endpoint": "stream"},
    )
    queue_buckets = _histogram_delta(
        before_metrics,
        after_metrics,
        "ppe_gpu_queue_wait_seconds_bucket",
    )

    infer_p50 = histogram_quantile(infer_buckets, 0.50)
    infer_p95 = histogram_quantile(infer_buckets, 0.95)
    queue_p95 = histogram_quantile(queue_buckets, 0.95)
    stream_frames = round(infer_buckets.get(math.inf, 0.0))

    stage2_calls: dict[str, int] = {}
    stage2_p95_ms: dict[str, float | None] = {}
    for item in available_items:
        s2_buckets = _histogram_delta(
            before_metrics,
            after_metrics,
            "ppe_stage2_inference_duration_seconds_bucket",
            {"item": item},
        )
        stage2_calls[item] = round(s2_buckets.get(math.inf, 0.0))
        q95 = histogram_quantile(s2_buckets, 0.95)
        stage2_p95_ms[item] = round(q95 * 1000, 2) if q95 is not None else None

    per_cam_fps = {
        cid: round(sum(vals) / len(vals), 2) if vals else 0.0
        for cid, vals in fps_samples.items()
    }
    total_fps = round(sum(per_cam_fps.values()), 2)

    return ScenarioResult(
        name=name,
        camera_count=len(plan),
        total_fps=total_fps,
        per_cam_fps=per_cam_fps,
        stream_frames=stream_frames,
        infer_p50_ms=round(infer_p50 * 1000, 2) if infer_p50 is not None else None,
        infer_p95_ms=round(infer_p95 * 1000, 2) if infer_p95 is not None else None,
        queue_p95_ms=round(queue_p95 * 1000, 2) if queue_p95 is not None else None,
        stage2_calls=stage2_calls,
        stage2_p95_ms=stage2_p95_ms,
        peak_vram_mb=round(max(vram_samples), 1) if vram_samples else None,
        avg_gpu_util=(
            round(sum(gpu_util_samples) / len(gpu_util_samples), 1)
            if gpu_util_samples
            else None
        ),
    )


def _fmt(val: float | None, suffix: str = "") -> str:
    return "-" if val is None else f"{val:.2f}{suffix}"


def format_markdown_report(
    health: dict[str, Any],
    results: list[ScenarioResult],
    available_items: list[str],
    duration_sec: float,
) -> str:
    device = health.get("device", "unknown")
    fp16 = "FP16" if health.get("fp16_enabled") else "FP32"
    lines = [
        f"### Multi-Stream Benchmark ({device}, {fp16}, 每組量測 {duration_sec:.0f}s)",
        "",
        "| 情境 | 攝影機數 | 總吞吐 (FPS) | 推論 P50 (ms) | 推論 P95 (ms) | GPU 排隊 P95 (ms) | 峰值 VRAM (MB) | 平均 GPU (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        vram_str = "-" if r.peak_vram_mb is None else f"{r.peak_vram_mb:.0f}"
        util_str = "-" if r.avg_gpu_util is None else f"{r.avg_gpu_util:.1f}%"
        lines.append(
            f"| {r.name} | {r.camera_count} | {r.total_fps:.2f} | "
            f"{_fmt(r.infer_p50_ms)} | {_fmt(r.infer_p95_ms)} | "
            f"{_fmt(r.queue_p95_ms)} | {vram_str} | {util_str} |"
        )

    lines.extend(
        [
            "",
            "#### Stage 2 各模組觸發次數與 P95 延遲（驗證按需推論與快取跳過）",
            "",
            "| 情境 | 處理影格數 | "
            + " | ".join(f"{item} 次數 / P95 (ms)" for item in available_items)
            + " |",
            "| :--- | :---: | "
            + " | ".join(":---:" for _ in available_items)
            + " |",
        ]
    )
    for r in results:
        item_cols = [
            f"{r.stage2_calls.get(item, 0)} / {_fmt(r.stage2_p95_ms.get(item))}"
            for item in available_items
        ]
        lines.append(
            f"| {r.name} | {r.stream_frames} | " + " | ".join(item_cols) + " |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="PPE Multi-Stream 動態模組切換效能壓測腳本"
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="PPE Serving API 位址（預設 http://127.0.0.1:8000）",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=30.0,
        help="每個情境的量測秒數（預設 30 秒）",
    )
    parser.add_argument(
        "--warmup",
        type=float,
        default=5.0,
        help="切換設定後的穩態等待秒數（預設 5 秒）",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=2.0,
        help="輪詢 /cameras 與 nvidia-smi 的間隔秒數（預設 2 秒）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="可選，將 Markdown 結果存檔（例如 benchmark_multistream.md）",
    )
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    try:
        health = _http_json(f"{base_url}/health")
        items_resp = _http_json(f"{base_url}/items")
        cams_resp = _http_json(f"{base_url}/cameras")
    except (urllib.error.URLError, TimeoutError) as err:
        print(f"[錯誤] 無法連線至 {base_url}：{err}", file=sys.stderr)
        return 1

    available_items = [item["name"] for item in items_resp.get("items", [])]
    cameras = cams_resp.get("cameras", [])
    if not cameras:
        print("[錯誤] /cameras 未回傳任何攝影機，請先確認 configs/cameras.yaml。", file=sys.stderr)
        return 1

    original_plan = {
        cam["camera_id"]: list(cam.get("enabled_items", [])) for cam in cameras
    }
    camera_ids = list(original_plan.keys())
    scenarios = build_scenarios(camera_ids, available_items)

    print(
        f"連線成功 | Device={health.get('device')} | FP16={health.get('fp16_enabled')} | "
        f"Cameras={camera_ids} | Items={available_items}"
    )

    results: list[ScenarioResult] = []
    try:
        for scenario_name, plan in scenarios:
            res = run_scenario(
                base_url=base_url,
                name=scenario_name,
                plan=plan,
                available_items=available_items,
                warmup_sec=args.warmup,
                duration_sec=args.duration,
                poll_interval=args.poll_interval,
            )
            results.append(res)
    except KeyboardInterrupt:
        print("\n[中斷] 收到中斷訊號，正在還原攝影機原始設定...")
        return 130
    finally:
        try:
            apply_camera_items(base_url, original_plan)
            print("\n已還原各路攝影機原本的檢查項目設定。")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as err:
            print(f"[警告] 還原攝影機設定失敗：{err}", file=sys.stderr)

    report = format_markdown_report(health, results, available_items, args.duration)
    print("\n" + "=" * 72)
    print(report)
    print("=" * 72)

    if args.output is not None:
        args.output.write_text(report + "\n", encoding="utf-8")
        print(f"\n已輸出報告至：{args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())