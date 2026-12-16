import yaml
from ultralytics import YOLO


def export_all_to_onnx(config_path: str = "configs/config.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # 1. Stage 1 行人偵測模型 (單路串流以 batch=1 為主，若需多路可改 dynamic=True)
    p_cfg = cfg["models"]["person"]
    print(f"\n[1/3] 匯出 Stage 1 行人偵測模型 (imgsz={p_cfg['imgsz']})...")
    person_model = YOLO(p_cfg["pt_path"])
    person_model.export(
        format="onnx",
        imgsz=p_cfg["imgsz"],
        half=True,      # <--- 關鍵：直接匯出 FP16 權重
        device=0,       # <--- 關鍵：匯出 FP16 必須指定 GPU
        dynamic=False,
        simplify=True,
        opset=17
    )

    # 2 & 3. Stage 2 安全帽與背心分類模型 (單幀人數不固定，務必開啟 dynamic=True)
    for key, name in [("helmet", "安全帽分類"), ("vest", "反光背心分類")]:
        m_cfg = cfg["models"][key]
        print(f"\n匯出 Stage 2 {name}模型 (imgsz={m_cfg['imgsz']}, dynamic=True)...")
        cls_model = YOLO(m_cfg["pt_path"])
        cls_model.export(
            format="onnx",
            imgsz=m_cfg["imgsz"],
            dynamic=True,   # 支援動態人數 Batch (N, 3, H, W)
            simplify=True,
            opset=17
        )

    print("\n所有模型已全數匯出為 ONNX 格式！")

if __name__ == "__main__":
    export_all_to_onnx()