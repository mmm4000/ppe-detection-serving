"""
GPU Docker 容器（FastAPI PPE 服務）並發排隊與吞吐量實測腳本。

測試項目：
1. 並發排隊時間軸測試：同時送出多個 POST /predict，並在推論進行中穿插 GET /health，
   驗證 Event Loop 不被阻塞且 gpu_lock 讓請求依序安全通過 GPU。
2. 吞吐量對比測試：比較「多筆並發單圖 /predict」與「單次多圖 /predict/batch」的
   端到端總耗時、延遲分佈（Avg / P95）與有效吞吐量（Images/sec）。
"""

import argparse
import asyncio
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np


def load_or_create_image_bytes(image_path: str | None) -> tuple[bytes, str]:
    """
    載入測試用圖片的原始位元組；若未指定路徑，則在記憶體中建立一張合成測試圖。

    Args:
        image_path: 本機測試圖片路徑（建議使用包含多人的工地實拍圖以觸發 Stage 2 模型）。

    Returns:
        (raw_bytes, filename) 元組。
    """
    if image_path:
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"找不到指定的測試圖片：{path.resolve()}")
        raw_bytes = path.read_bytes()
        if not raw_bytes:
            raise ValueError(f"測試圖片為空檔案：{path.resolve()}")
        print(f"[設定] 使用真實測試圖片：{path.name} ({len(raw_bytes) / 1024:.1f} KB)")
        return raw_bytes, path.name

    # 若未提供圖片路徑，於記憶體內建立一張 1920x1080 合成圖作為壓測載體
    print(
        "[提示] 未指定 --image，改用記憶體合成 1080p 圖片測試。\n"
        "       （合成圖可能偵測不到行人而跳過 Stage 2；建議加上 --image 指向真實工地照以測出完整兩階段耗時）"
    )
    dummy = np.full((1080, 1920, 3), 120, dtype=np.uint8)
    cv2.rectangle(dummy, (400, 200), (700, 900), (60, 180, 220), -1)
    ok, encoded = cv2.imencode(".jpg", dummy, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("無法將合成圖片編碼為 JPEG 格式。")
    return encoded.tobytes(), "synthetic_1080p.jpg"


async def check_server_health(client: httpx.AsyncClient, base_url: str) -> None:
    """
    壓測前先確認 Docker 容器是否可連線且處於就緒狀態。
    """
    try:
        resp = await client.get(f"{base_url}/health")
        resp.raise_for_status()
        data = resp.json()
        print("\n" + "=" * 72)
        print("0. 目標服務健康檢查 (/health)")
        print("=" * 72)
        print(
            f"狀態：{data.get('status')} | 裝置：{data.get('device')} | "
            f"FP16 啟用：{data.get('fp16_enabled')}"
        )
        if data.get("status") != "ok":
            raise RuntimeError(f"服務尚未就緒，目前狀態：{data}")
    except httpx.ConnectError as exc:
        raise ConnectionError(
            f"無法連線至 {base_url}，請確認 Docker 容器是否已啟動（docker ps）。"
        ) from exc


async def run_queue_and_health_timeline(
    client: httpx.AsyncClient,
    base_url: str,
    img_bytes: bytes,
    filename: str,
    num_concurrent: int = 4,
) -> None:
    """
    測試一：並發排隊時間軸與 /health 非阻塞驗證。

    同時發出 num_concurrent 個 /predict 請求，並在 15ms 後插入一個 /health 請求，
    印出每個請求的「發出時間 -> 完成時間」，直觀觀察 Event Loop 與 gpu_lock 行為。
    """
    print("\n" + "=" * 72)
    print(f"1. 並發排隊與 /health 非阻塞實測（同時 {num_concurrent} 筆 /predict + 穿插 1 筆 /health）")
    print("=" * 72)

    t0 = time.perf_counter()

    async def send_predict(req_id: int) -> dict[str, Any]:
        start_ms = (time.perf_counter() - t0) * 1000
        files = {"file": (filename, img_bytes, "image/jpeg")}
        resp = await client.post(f"{base_url}/predict", files=files)
        end_ms = (time.perf_counter() - t0) * 1000
        resp.raise_for_status()
        payload = resp.json()
        return {
            "name": f"POST /predict #{req_id}",
            "status": resp.status_code,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "client_ms": end_ms - start_ms,
            "server_ms": payload.get("inference_time_ms", 0.0),
            "persons": len(payload.get("detections", [])),
        }

    async def send_health(delay_ms: float = 15.0) -> dict[str, Any]:
        # 刻意延遲 15ms，確保在第一個 /predict 佔住 gpu_lock 時才打進來
        await asyncio.sleep(delay_ms / 1000.0)
        start_ms = (time.perf_counter() - t0) * 1000
        resp = await client.get(f"{base_url}/health")
        end_ms = (time.perf_counter() - t0) * 1000
        resp.raise_for_status()
        return {
            "name": "GET  /health (穿插)",
            "status": resp.status_code,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "client_ms": end_ms - start_ms,
            "server_ms": None,
            "persons": None,
        }

    tasks = [send_predict(i + 1) for i in range(num_concurrent)]
    tasks.append(send_health(delay_ms=15.0))
    results = await asyncio.gather(*tasks)

    # 依「完成時間」排序，清楚看出誰最先回傳、誰依序排隊出關
    results.sort(key=lambda r: r["end_ms"])

    header = (
        f"{'請求名稱':<22} | {'HTTP':<4} | {'開始 (ms)':>9} | {'完成 (ms)':>9} | "
        f"{'端到端 (ms)':>11} | {'GPU 推論 (ms)':>13} | {'人數':>4}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        srv_str = f"{r['server_ms']:.2f}" if r["server_ms"] is not None else "-"
        per_str = str(r["persons"]) if r["persons"] is not None else "-"
        print(
            f"{r['name']:<22} | {r['status']:<4} | {r['start_ms']:>9.1f} | "
            f"{r['end_ms']:>9.1f} | {r['client_ms']:>11.1f} | {srv_str:>13} | {per_str:>4}"
        )

    print(
        "\n[觀察重點] 若 GET /health 在 /predict 排隊期間仍以極低延遲（通常 < 10 ms）搶先完成，"
        "\n           且各筆 /predict 依序完成無 500 錯誤，代表 asyncio.to_thread 與 gpu_lock 運作正常！"
    )


async def run_throughput_comparison(
    client: httpx.AsyncClient,
    base_url: str,
    img_bytes: bytes,
    filename: str,
    batch_size: int = 8,
    rounds: int = 3,
) -> None:
    """
    測試二：單圖並發 (/predict) vs. 跨圖真批次 (/predict/batch) 吞吐量比較。

    每一輪皆處理 batch_size 張圖片，重複 rounds 輪計算平均吞吐量（FPS）與延遲指標。
    """
    total_images = batch_size * rounds
    print("\n" + "=" * 72)
    print(f"2. 吞吐量實測對比（每輪 {batch_size} 張 × {rounds} 輪 = 共 {total_images} 張）")
    print("=" * 72)

    # 先跑一次暖身請求，排除連線池建立（TCP Handshake）造成的初次誤差
    await client.post(
        f"{base_url}/predict",
        files={"file": (filename, img_bytes, "image/jpeg")},
    )

    # --- 模式 A：每輪同時並發 batch_size 個單圖 /predict ---
    single_round_times: list[float] = []
    single_req_latencies: list[float] = []

    async def single_call() -> float:
        t_start = time.perf_counter()
        resp = await client.post(
            f"{base_url}/predict",
            files={"file": (filename, img_bytes, "image/jpeg")},
        )
        resp.raise_for_status()
        return (time.perf_counter() - t_start) * 1000

    for _ in range(rounds):
        r_start = time.perf_counter()
        latencies = await asyncio.gather(*(single_call() for _ in range(batch_size)))
        single_round_times.append(time.perf_counter() - r_start)
        single_req_latencies.extend(latencies)

    single_total_sec = sum(single_round_times)
    single_fps = total_images / single_total_sec
    single_avg_ms = statistics.mean(single_req_latencies)
    single_p95_ms = sorted(single_req_latencies)[int(len(single_req_latencies) * 0.95) - 1]

    # --- 模式 B：每輪送出 1 次包含 batch_size 張圖的 /predict/batch ---
    batch_round_times: list[float] = []
    batch_server_total_ms: list[float] = []

    for _ in range(rounds):
        files_payload = [
            ("files", (f"batch_{i}_{filename}", img_bytes, "image/jpeg"))
            for i in range(batch_size)
        ]
        r_start = time.perf_counter()
        resp = await client.post(f"{base_url}/predict/batch", files=files_payload)
        elapsed_sec = time.perf_counter() - r_start
        resp.raise_for_status()

        data = resp.json()
        if data.get("total_images") != batch_size:
            raise ValueError(
                f"批次張數不符：預期 {batch_size}，實際回傳 {data.get('total_images')}"
            )
        batch_round_times.append(elapsed_sec)
        batch_server_total_ms.append(data.get("total_inference_time_ms", 0.0))

    batch_total_sec = sum(batch_round_times)
    batch_fps = total_images / batch_total_sec
    batch_avg_round_ms = statistics.mean(batch_round_times) * 1000
    batch_avg_per_img_ms = batch_avg_round_ms / batch_size
    batch_srv_avg_ms = statistics.mean(batch_server_total_ms)
    batch_round_detail = " | ".join(
        f"R{idx + 1}: {t * 1000:.1f} ms (GPU {srv:.1f} ms)"
        for idx, (t, srv) in enumerate(zip(batch_round_times, batch_server_total_ms))
    )

    speedup = batch_fps / single_fps if single_fps > 0 else 0.0

    # --- 印出彙整報表 ---
    print(f"[模式 A] 並發單圖 POST /predict (每次 {batch_size} 並發)")
    print(f"  - 總耗時：{single_total_sec:.3f} s | 有效吞吐量：{single_fps:.2f} images/sec (FPS)")
    print(f"  - 單筆請求端到端延遲（含排隊）：Avg = {single_avg_ms:.1f} ms | P95 = {single_p95_ms:.1f} ms")
    print()
    print(f"[模式 B] 真批次   POST /predict/batch (Batch Size = {batch_size})")
    print(f"  - 總耗時：{batch_total_sec:.3f} s | 有效吞吐量：{batch_fps:.2f} images/sec (FPS)")
    print(
        f"  - 單批端到端延遲：Avg = {batch_avg_round_ms:.1f} ms "
        f"（均攤每張 {batch_avg_per_img_ms:.1f} ms | 伺服器 GPU 推論 Avg = {batch_srv_avg_ms:.1f} ms）"
    )
    print(f"  - 各輪明細：{batch_round_detail}")
    print("-" * 72)
    print(f"🚀 批次推論相較單圖並發的吞吐量加速比：{speedup:.2f}x")
    print("=" * 72)


async def async_main(args: argparse.Namespace) -> None:
    """主非同步進入點，統一管理 HTTP 連線池與例外處理。"""
    img_bytes, filename = load_or_create_image_bytes(args.image)

    # 放寬超時限制，避免高並發排隊時客戶端過早斷線
    timeout = httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0)
    limits = httpx.Limits(max_connections=32, max_keepalive_connections=16)

    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        await check_server_health(client, args.url)
        await run_queue_and_health_timeline(
            client=client,
            base_url=args.url,
            img_bytes=img_bytes,
            filename=filename,
            num_concurrent=args.concurrent,
        )
        await run_throughput_comparison(
            client=client,
            base_url=args.url,
            img_bytes=img_bytes,
            filename=filename,
            batch_size=args.batch_size,
            rounds=args.rounds,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="實測 PPE GPU Docker API 的並發排隊與吞吐量表現"
    )
    parser.add_argument(
        "--url",
        type=str,
        default="http://127.0.0.1:8000",
        help="FastAPI 服務基底網址（預設：http://127.0.0.1:8000）",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="本機測試圖片路徑（建議提供有多位工人的工地圖片）",
    )
    parser.add_argument(
        "--concurrent",
        type=int,
        default=4,
        help="排隊時間軸測試的並發 /predict 數量（預設：4）",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="批次測試的單次張數，須 <= 伺服器 MAX_BATCH_SIZE=8（預設：8）",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=3,
        help="吞吐量測試重複輪數（預設：3）",
    )
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    try:
        asyncio.run(async_main(cli_args))
    except KeyboardInterrupt:
        print("\n[中斷] 使用者手動取消壓測。")
        sys.exit(130)
    except (httpx.HTTPError, OSError, RuntimeError, ValueError) as err:
        print(f"\n[錯誤] 壓測執行失敗：{err}", file=sys.stderr)
        sys.exit(1)