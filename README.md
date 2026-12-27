# PPE Detection Serving API

[![PPE Serving CI](https://github.com/mmm4000/ppe-detection-serving/actions/workflows/ci.yml/badge.svg)](https://github.com/mmm4000/ppe-detection-serving/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-FP16%20CUDA-EE4C2C?logo=pytorch&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![Prometheus](https://img.shields.io/badge/Observability-Prometheus-E6522C?logo=prometheus&logoColor=white)

面向工地安全合規監控的高併發 **個人防護裝備（PPE：安全帽、反光背心）AI 推論微服務**。採用「行人偵測 + 部位屬性分類」兩階段三模型架構，結合非同步排隊鎖控、FP16 半精度推理、Prometheus 業務與延遲監控，以及無 GPU 環境可運行的自動化 CI 流水線。

---

## 核心工程亮點

- **兩階段三模型級聯管線（Two-Stage Cascade）**：Stage 1 偵測畫面中的行人邊界框並過濾靜止背景誤檢；Stage 2 裁切頭部與軀幹 ROI（含 LAB 色彩空間 `L` 通道 CLAHE 對比度增強），分別進行安全帽與反光背心分類，並支援跨幀滑動視窗多數決投票（`TrackStateManager`）。
- **單卡高併發與顯存防護（`gpu_lock` + `to_thread`）**：
  - 採用 `--workers 1` 單進程部署，避免多 Worker 重複載入三份模型權重導致 12 GB VRAM 溢出。
  - 影像位元組解碼（`cv2.imdecode`）安排在 `asyncio.Lock` 之外執行，讓 CPU 解碼與 GPU 推論重疊；GPU 推論透過 `asyncio.to_thread` 卸載至執行緒池，確保 `/health` 與 `/metrics` 探針在高負載下依然零阻塞。
  - 服務啟動（`lifespan`）自動執行 3 次 1080p 空白影格暖機，預先觸發 CUDA / cuDNN 核心編譯，消除首筆請求冷啟動抖動。
- **全鏈路 Prometheus 可觀測性**：整合 `prometheus-fastapi-instrumentator` 與自訂 `ppe_` 指標，即時追蹤 GPU 鎖排隊深度、排隊等待時間、鎖內純 GPU 推論延遲，以及累計偵測人數與未戴安全帽／未穿反光背心違規次數。
- **免 GPU 與免權重的自動化 CI**：透過 `FakePPEPipelinePredictor` 與記憶體動態合成測試圖，在 GitHub Actions 無顯卡環境中於 2 秒內完成全套 API 契約與指標累加驗證。

---

## 系統架構

```mermaid
flowchart LR
    Client["Client / Camera Stream"] --> API["FastAPI (Uvicorn Worker x1)"]
    API --> Decode["CPU Image Decode (Lock-Free)"]
    Decode --> Lock["asyncio.Lock (gpu_lock) + Prometheus Tracker"]
    Lock --> Thread["asyncio.to_thread"]
    subgraph GPU["GPU Inference Pipeline (PyTorch FP16)"]
        S1["Stage 1: Person Detection"] --> ROI["ROI Crop & LAB-CLAHE"]
        ROI --> S2A["Stage 2a: Helmet Classifier"]
        ROI --> S2B["Stage 2b: Vest Classifier"]
    end
    Thread --> GPU
    GPU --> Metrics["/metrics (Prometheus)"]
    GPU --> Resp["Structured JSON Response"]
```

---

## 效能基準測試（Benchmark）

測試硬體：**NVIDIA GeForce RTX 5070 Ti Laptop GPU（12 GB VRAM）**，輸入解析度 **`1920 × 1920`**，啟用 **PyTorch FP16** 半精度推理：

| 測試情境 | 端點 | 穩態鎖內純 GPU 耗時 | 系統整體吞吐量 | 架構觀察與結論 |
| :--- | :--- | :---: | :---: | :--- |
| **4 並發單圖串流** | `POST /predict` | **65 – 80 ms** | **14.20 FPS** | CPU 解碼與 GPU 推論平行重疊，高解析度下吞吐量最佳 |
| **批次推論（Batch = 4）** | `POST /predict/batch` | **250 – 400 ms** | **11.55 FPS** | 跨圖合併所有工人 ROI 單次前向傳播，適合離線或積壓佇列消化 |
| **影片管線基準（FP32）** | Pipeline Baseline | 90.42 ms / frame | 11.06 FPS | 平均每幀 5.57 位工人之端到端基準 |

---

## 快速啟動（Docker Compose）

### 1. 準備模型權重
權重檔透過 Docker Volume 唯讀掛載（不打包進映像檔，更新模型僅需重啟容器）。請將訓練完成的權重放置於 `weights/` 目錄下，並確認 `configs/config.yaml` 路徑對應正確。

### 2. 建置並啟動服務
```bash
docker compose up --build -d
```

確認容器健康狀態（含自動 `HEALTHCHECK`）：
```bash
docker ps
curl [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
```

---

## API 端點一覽

| 方法 | 路徑 | 說明 |
| :--- | :--- | :--- |
| `GET` | `/health` | 回傳服務狀態、GPU 型號與 FP16 啟用狀態 |
| `POST` | `/predict` | 單張圖片（JPG/PNG）即時 PPE 合規推論 |
| `POST` | `/predict/batch` | 多張圖片真張量批次推論（單次上限 `MAX_BATCH_SIZE = 8`） |
| `GET` | `/metrics` | 暴露 Prometheus 格式的系統與業務監控指標 |
| `GET` | `/docs` | FastAPI 自動生成的互動式 Swagger API 文件 |

### 推論請求範例
```bash
# 單張圖片推論
curl -X POST "[http://127.0.0.1:8000/predict](http://127.0.0.1:8000/predict)" \
  -F "file=@data/sample_public/source-0e59077ef44d89df66fa8b340b15aca0.jpg"

# 多張圖片批次推論
curl -X POST "[http://127.0.0.1:8000/predict/batch](http://127.0.0.1:8000/predict/batch)" \
  -F "files=@img1.jpg" \
  -F "files=@img2.jpg"
```

---

## Prometheus 監控指標

除標準 HTTP 請求延遲與狀態碼外，服務於 `/metrics` 提供以下自訂指標：

| 指標名稱 | 類型 | 標籤（Labels） | 監控用途 |
| :--- | :--- | :--- | :--- |
| `ppe_gpu_queue_waiting` | Gauge | — | 當下正在排隊等待 `gpu_lock` 的並發請求數 |
| `ppe_gpu_queue_wait_seconds` | Histogram | — | 請求在 GPU 鎖外排隊等待的時間分佈（秒） |
| `ppe_inference_duration_seconds` | Histogram | `endpoint` | 鎖內純 GPU 模型推論執行耗時分佈（秒） |
| `ppe_detected_persons_total` | Counter | — | 服務啟動以來累計偵測到的合法工人總數 |
| `ppe_violations_total` | Counter | `violation_type` | 累計安全違規次數（`no-hardhat` / `no-vest`） |

---

## 本機開發、測試與 CI

```bash
# 1. 靜態程式碼品質與型別風格檢查（零警告）
ruff check

# 2. 執行自動化測試（預設使用 Mock Predictor，無需 GPU 與權重檔）
PYTHONPATH=src pytest -v

# 3. 若本機備有 GPU 與真實權重，可切換為端到端實測模式
PPE_USE_REAL_MODEL=1 PYTHONPATH=src pytest -v
```

---

## 專案目錄結構

```text
ppe-detection-serving/
├── .github/workflows/ci.yml      # GitHub Actions CI（Ruff Lint + CPU Pytest + Docker 驗證）
├── configs/config.yaml           # 模型路徑、信心度門檻與追蹤平滑參數設定
├── scripts/
│   ├── benchmark_docker_api.py   # 非同步高併發 HTTP 壓測腳本
│   ├── benchmark_accel.py        # PyTorch / ONNX Runtime / TensorRT 三方引擎效能對比
│   ├── benchmark_video.py        # 影片逐幀管線基準測試
│   ├── export_onnx.py            # 動態批次 ONNX 模型匯出工具
│   └── export_trt.py             # TensorRT FP16 引擎編譯工具
├── src/ppe_serving/
│   ├── api.py                    # FastAPI 路由、lifespan 模型暖機與併發鎖控制
│   ├── pipeline.py               # 兩階段三模型推論核心與 TrackStateManager
│   ├── metrics.py                # Prometheus 指標定義與 GPU 鎖追蹤裝飾器
│   └── schemas.py                # Pydantic 請求與回應資料契約
├── tests/
│   ├── test_api.py               # API 端點、錯誤處理與 /metrics 指標契約測試（支援 Mock）
│   └── test_pipeline.py          # 跨幀投票、ID 繼承與靜止誤檢過濾單元測試
├── Dockerfile                    # CUDA 12.8 執行環境與健康檢查定義
├── docker-compose.yml            # GPU 資源分配與唯讀權重掛載配置
└── requirements.txt              # 正式環境 Python 相依套件
```


> **Demo 素材來源**：測試影片取自公開資料集 [Voxel51/Safe_and_Unsafe_Behaviours](https://huggingface.co/datasets/Voxel51/Safe_and_Unsafe_Behaviours)（curated by Oğuzhan Önal & Emre Dandıl，採用 **CC BY 4.0** 授權）。畫面中的行人邊界框、安全帽／反光背心屬性分類與監控數據皆由本專案 `ppe-detection-serving` 即時推論產生。