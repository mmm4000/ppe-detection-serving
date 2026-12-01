import time
import yaml
import cv2
import torch
import numpy as np
from pathlib import Path
from ultralytics import YOLO

def enhance_torso_contrast(bgr_crop: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    l_eq = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l_eq, a, b)), cv2.COLOR_LAB2BGR)

def run_benchmark(config_path: str = "configs/config.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    p_cfg = cfg["models"]["person"]
    h_cfg = cfg["models"]["helmet"]
    v_cfg = cfg["models"]["vest"]
    b_cfg = cfg["benchmark"]

    print(f"載入模型至 {torch.cuda.get_device_name(0)}...")
    person_model = YOLO(p_cfg["pt_path"])
    helmet_model = YOLO(h_cfg["pt_path"])
    vest_model = YOLO(v_cfg["pt_path"])

    cap = cv2.VideoCapture(b_cfg["video_path"])
    if not cap.isOpened():
        raise FileNotFoundError(f"找不到測試影片: {b_cfg['video_path']}")

    # 1. 暖機 (Warm-up)
    print(f"執行前 {b_cfg['warmup_frames']} 幀 GPU 暖機...")
    for _ in range(b_cfg["warmup_frames"]):
        ret, frame = cap.read()
        if not ret:
            break
        _ = person_model.track(
            frame, classes=[0], conf=p_cfg["conf"], imgsz=p_cfg["imgsz"],
            persist=True, tracker=p_cfg["tracker_cfg"], device=0, verbose=False
        )
    torch.cuda.synchronize()

    # 2. 正式分階段測速
    torch.cuda.reset_peak_memory_stats(device)
    times = {"decode": [], "stage1_track": [], "roi_preprocess": [], "stage2_cls": [], "total": []}
    person_counts = []

    print(f"開始量測接下來 {b_cfg['eval_frames']} 幀效能...")
    for _ in range(b_cfg["eval_frames"]):
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break
        t1 = time.perf_counter()

        # Stage 1: 行人偵測 + ByteTrack
        torch.cuda.synchronize()
        ts1_start = time.perf_counter()
        det_res = person_model.track(
            frame, classes=[0], conf=p_cfg["conf"], imgsz=p_cfg["imgsz"],
            persist=True, tracker=p_cfg["tracker_cfg"], device=0, verbose=False
        )[0]
        torch.cuda.synchronize()
        ts1_end = time.perf_counter()

        # ROI 裁切與 CLAHE 前處理 (模擬無快取最壞情況 Worst-Case Load)
        t_prep_start = time.perf_counter()
        helmet_crops, vest_crops = [], []
        if det_res.boxes is not None and len(det_res.boxes) > 0:
            H, W, _ = frame.shape
            for box in det_res.boxes.xyxy.cpu().numpy():
                x1, y1, x2, y2 = map(int, box)
                pw, ph = x2 - x1, y2 - y1
                if pw <= 0 or ph <= 0 or pw > ph * 1.5:
                    continue
                px, py = pw * 0.05, ph * 0.05
                cx1, cy1 = max(0, int(x1 - px)), max(0, int(y1 - py))
                cx2, cy2 = min(W, int(x2 + px)), min(H, int(y2 + py))
                full_crop = frame[cy1:cy2, cx1:cx2]
                if full_crop.size == 0:
                    continue
                ch = full_crop.shape[0]
                helmet_crops.append(full_crop[0:max(8, int(ch * 0.50)), :])
                ty1, ty2 = int(ch * 0.18), max(int(ch * 0.18) + 8, int(ch * 0.68))
                vest_crops.append(enhance_torso_contrast(full_crop[ty1:ty2, :]))
        t_prep_end = time.perf_counter()

        # Stage 2: 雙分類模型批次推論
        torch.cuda.synchronize()
        ts2_start = time.perf_counter()
        if helmet_crops:
            _ = helmet_model.predict(helmet_crops, imgsz=h_cfg["imgsz"], device=0, verbose=False)
            _ = vest_model.predict(vest_crops, imgsz=v_cfg["imgsz"], device=0, verbose=False)
        torch.cuda.synchronize()
        ts2_end = time.perf_counter()

        t_end = time.perf_counter()

        person_counts.append(len(helmet_crops))
        times["decode"].append((t1 - t0) * 1000)
        times["stage1_track"].append((ts1_end - ts1_start) * 1000)
        times["roi_preprocess"].append((t_prep_end - t_prep_start) * 1000)
        times["stage2_cls"].append((ts2_end - ts2_start) * 1000)
        times["total"].append((t_end - t0) * 1000)

    cap.release()
    peak_vram = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    print("\n" + "=" * 55)
    print(f" PyTorch FP32 分階段基準報告 (測試幀數: {len(times['total'])})")
    print("=" * 55)
    print(f"平均單幀偵測人數 : {np.mean(person_counts):.2f} 人 (最大: {np.max(person_counts)} 人)")
    print(f"GPU 峰值 VRAM    : {peak_vram:.1f} MB")
    print("-" * 55)
    for k, label in [
        ("decode", "1. 影片解碼 (CPU I/O)   "),
        ("stage1_track", "2. Stage 1 偵測+追蹤    "),
        ("roi_preprocess", "3. ROI 裁切 + CLAHE     "),
        ("stage2_cls", "4. Stage 2 雙分類 (Batch)"),
        ("total", "端到端總耗時 (Total)    "),
    ]:
        arr = np.array(times[k])
        print(f"{label} | Mean: {np.mean(arr):6.2f} ms | P95: {np.percentile(arr, 95):6.2f} ms")
    print("-" * 55)
    print(f"系統端到端平均 FPS: {1000 / np.mean(times['total']):.2f} FPS")

if __name__ == "__main__":
    run_benchmark()