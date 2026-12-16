import os

os.environ["YOLO_AUTOINSTALL"] = "False"
import time

import cv2
import numpy as np
import tensorrt as trt
import torch
import yaml
from ultralytics import YOLO

if not hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):
    trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH = 0

def enhance_torso_contrast(bgr_crop: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    l_eq = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l_eq, a, b)), cv2.COLOR_LAB2BGR)

def verify_accuracy_parity(cfg: dict, target_ext: str = ".onnx"):
    """驗證量化/轉換後的模型與原生 PyTorch 的輸出機率誤差"""
    print(f"\n[精度驗證] 比對 PyTorch FP32 vs. {target_ext.upper()} 輸出誤差...")
    dummy_crop = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    
    for key in ["helmet", "vest"]:
        pt_model = YOLO(cfg["models"][key]["pt_path"], task="classify")
        accel_path = cfg["models"][key]["pt_path"].replace(".pt", target_ext)
        accel_model = YOLO(accel_path, task="classify")
        
        pt_probs = pt_model.predict(dummy_crop, imgsz=224, device=0, verbose=False)[0].probs.data.cpu().numpy()
        ac_probs = accel_model.predict(dummy_crop, imgsz=224, device=0, verbose=False)[0].probs.data.cpu().numpy()
        max_diff = np.max(np.abs(pt_probs - ac_probs))
        print(f"  - {key.capitalize()} 模型最大機率偏差: {max_diff:.6f} ({'通過' if max_diff < 0.02 else '需檢查'})")

def benchmark_backend(cfg: dict, ext: str, label_name: str):
    p_cfg = cfg["models"]["person"]
    h_cfg = cfg["models"]["helmet"]
    v_cfg = cfg["models"]["vest"]
    b_cfg = cfg["benchmark"]

    person_model = YOLO(p_cfg["pt_path"].replace(".pt", ext), task="detect")
    helmet_model = YOLO(h_cfg["pt_path"].replace(".pt", ext), task="classify")
    vest_model = YOLO(v_cfg["pt_path"].replace(".pt", ext), task="classify")

    cap = cv2.VideoCapture(b_cfg["video_path"])
    for _ in range(b_cfg["warmup_frames"]):
        ret, frame = cap.read()
        if not ret:
            break
        _ = person_model.track(
            frame, classes=[0], conf=p_cfg["conf"], imgsz=p_cfg["imgsz"],
            persist=True, tracker=p_cfg["tracker_cfg"], device=0, verbose=False
        )
    torch.cuda.synchronize()

    times = {"stage1": [], "stage2": [], "total": []}
    for _ in range(b_cfg["eval_frames"]):
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break

        torch.cuda.synchronize()
        ts1 = time.perf_counter()
        det_res = person_model.track(
            frame, classes=[0], conf=p_cfg["conf"], imgsz=p_cfg["imgsz"],
            persist=True, tracker=p_cfg["tracker_cfg"], device=0, verbose=False
        )[0]
        torch.cuda.synchronize()
        te1 = time.perf_counter()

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

        torch.cuda.synchronize()
        ts2 = time.perf_counter()
        if helmet_crops:
            _ = helmet_model.predict(helmet_crops, imgsz=h_cfg["imgsz"], device=0, verbose=False)
            _ = vest_model.predict(vest_crops, imgsz=v_cfg["imgsz"], device=0, verbose=False)
        torch.cuda.synchronize()
        te2 = time.perf_counter()

        t_end = time.perf_counter()
        times["stage1"].append((te1 - ts1) * 1000)
        times["stage2"].append((te2 - ts2) * 1000)
        times["total"].append((t_end - t0) * 1000)

    cap.release()
    mean_s1 = np.mean(times["stage1"])
    mean_s2 = np.mean(times["stage2"])
    mean_tot = np.mean(times["total"])
    p95_tot = np.percentile(times["total"], 95)
    print(f"\n>>> {label_name} <<<")
    print(f"  Stage 1 Mean: {mean_s1:6.2f} ms | Stage 2 Mean: {mean_s2:6.2f} ms")
    print(f"  端到端 Mean : {mean_tot:6.2f} ms | P95: {p95_tot:6.2f} ms | 平均 FPS: {1000 / mean_tot:5.2f} FPS")

if __name__ == "__main__":
    with open("configs/config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # verify_accuracy_parity(cfg, ".onnx")
    # benchmark_backend(cfg, ".onnx", "ONNX Runtime (CUDA GPU)")

    if os.path.exists(cfg["models"]["person"]["pt_path"].replace(".pt", ".engine")):
        verify_accuracy_parity(cfg, ".engine")
        benchmark_backend(cfg, ".engine", "TensorRT 11.5 Engine")