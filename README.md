# PPE Detection Serving API

[![PPE Serving CI](https://github.com/mmm4000/ppe-detection-serving/actions/workflows/ci.yml/badge.svg)](https://github.com/mmm4000/ppe-detection-serving/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-FP16%20CUDA-EE4C2C?logo=pytorch&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![Prometheus](https://img.shields.io/badge/Observability-Prometheus-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Dashboard-Grafana-F46800?logo=grafana&logoColor=white)

面向工地安全合規監控的 **模組化多路個人防護裝備（PPE）AI 推論與即時監控平台**。採用「全域共用 Stage 1 行人偵測 + 可插拔 Stage 2 部位屬性分類」架構，支援多路攝影機併發追蹤、各路檢查項目即時開關、單卡非同步鎖控排程、Prometheus + Grafana 全鏈路可觀測性，以及無 GPU 環境可秒速運行的自動化 CI 流水線。

---

## 即時多路監控 Demo 展示

<!-- 若要在 GitHub README 內嵌直接播放，建議在 GitHub 網頁編輯器直接拖曳 demo/ 內的無聲 .mp4 取代下方連結 -->
▶ **完整展示錄影**：請見 [`demo/`](demo/) 資料夾

本展示透過 `/demo` 互動控制台與 Grafana `PPE Detection Serving Overview` 雙視窗並排呈現多路即時監控能力：
- **雙路異質場域併發**：同時監控 **區域 A（僅戴安全帽場景）** 與 **區域 B（僅穿反光背心場景）**，兩路各自維持獨立追蹤 ID 與穩定 `5 FPS` 推論，並於鎖外進行 `960 × 540` Letterbox 等比縮放呈現，確保不同解析度來源畫面一致對齊。
- **按路動態啟停檢查項目**：初始全開狀態下，區域 A 觸發 `no-vest` 紅框警報、區域 B 觸發 `no-hardhat` 紅框警報；於前端即時取消勾選個別路徑不需檢查的項目（呼叫 `PATCH /cameras/{camera_id}/items`）後，畫面立即切換為合規綠框並停止執行該項 Stage 2 模型推論。
- **Grafana 即時雙向連動**：Prometheus 每 5 秒抓取 `/metrics`，看板同步更新各路檢查項目啟停狀態、即時推論 FPS、Stage 2 單項 P95 延遲，並支援透過頂端 `$camera_id` 下拉選單獨立檢視各路違規統計分佈。

---

## 核心工程亮點

- **可插拔 Stage 2 插件架構（`CheckerRegistry` + Adapter Pattern）**：將部位 ROI 裁切（`roi.py`，含軀幹 LAB 色彩空間 `L` 通道 CLAHE 對比度增強）、分類推論後端（`backends.py`）與非對稱門檻判定（`base.py`）完全解耦。擴充新裝備（如護目鏡、手套）或切換自訂 PyTorch / ONNX 權重時，無需改動主流程與前端介面。
- **多路狀態隔離與項目級跨幀快取**：每路 `CameraSession` 各自持有獨立的 `BYTETracker` 與泛型化 `TrackStateManager`，徹底避免多路追蹤 ID 互相污染；跨幀滑動視窗多數決投票與重檢週期（`recheck_interval`）以檢查項目為單位獨立維護，單一項目遇 `unknown` 重檢時不影響其他已鎖定項目。
- **單卡高併發、無阻塞串流與顯存防護（`gpu_lock` + `to_thread`）**：
  - 採用 `--workers 1` 單進程部署並全域共用模型權重，多路並發下峰值 VRAM 穩定維持於約 `2.54 GB / 12 GB`。
  - REST 圖片解碼（`cv2.imdecode`）與串流標註繪製／JPEG 編碼皆安排於 `asyncio.Lock` 之外執行；讀幀執行緒採用 Latest-Frame-Wins 機制避免佇列堆積；GPU 推論透過 `asyncio.to_thread` 卸載，確保 `/health`、`/metrics` 與控制 API 高負載下零阻塞。
  - 服務啟動（`lifespan`）自動執行 Stage 1（3 次 1080p 空白影格）與 Stage 2 主動暖機，預先完成 CUDA / cuDNN 編譯，消除首波請求延遲尖峰。
- **全鏈路 Prometheus + Grafana 可觀測性**：透過 Docker Compose 自動佈建 Prometheus 資料來源與 Grafana 監控看板，以低基數 `camera_id`、`endpoint`、`item` 標籤追蹤 GPU 排隊壓力、推論 P50 / P95 延遲、各路 FPS 與違規統計。
- **免 GPU 與免權重的自動化 CI**：透過 `FakePPEPipelinePredictor`、`FakeStreamManager` 與動態合成測試圖，在 GitHub Actions 無顯卡環境中於數秒內完成全套 16 項 API 契約、多路項目切換、跨幀狀態與指標累加驗證。

---

## 系統架構

```mermaid
flowchart LR
    subgraph Sources["輸入來源"]
        REST["REST Client (/predict, /predict/batch)"]
        CAM1["Camera 1 Thread (Latest-Frame-Wins)"]
        CAM2["Camera N Thread (Latest-Frame-Wins)"]
    end

    REST --> Decode["CPU Image Decode (Lock-Free)"]
    CAM1 --> Sess1["CameraSession 1 (BYTETracker + TrackStateManager)"]
    CAM2 --> Sess2["CameraSession N (BYTETracker + TrackStateManager)"]

    Decode --> Lock["Shared asyncio.Lock (gpu_lock) + Prometheus Tracker"]
    Sess1 --> Lock
    Sess2 --> Lock
    Lock --> Thread["asyncio.to_thread"]

    subgraph GPU["Shared GPU Pipeline (PyTorch FP16)"]
        S1["Stage 1: Person Detection"] --> Reg["Stage 2: CheckerRegistry (Selective Inference)"]
        Reg --> S2A["helmet (head_upper + Backend)"]
        Reg --> S2B["vest (torso_clahe + Backend)"]
        Reg --> S2X["extensible items via config.yaml"]
    end

    Thread --> GPU
    GPU --> Render["Lock-Free Letterbox Render & MJPEG / SSE"]
    Render --> Demo["/demo Interactive Console"]
    GPU --> Resp["Structured JSON Response"]
    GPU --> Metrics["/metrics (Prometheus) -> Grafana Dashboard"]
```

---

## 效能基準測試（Benchmark）

測試硬體：**NVIDIA GeForce RTX 5070 Ti Laptop GPU（12 GB VRAM）**，啟用 **PyTorch FP16** 半精度推理。

### 1. 多路串流動態模組切換壓測（v2.0）

透過 `scripts/benchmark_multistream.py` 自動切換 2 路攝影機（各設 `target_fps: 5`）的三種檢查模式，每組穩態量測 30 秒：

```bash
python scripts/benchmark_multistream.py --duration 30 --warmup 5
```

| 情境 | 攝影機數 | 總吞吐 (FPS) | 推論 P50 (ms) | 推論 P95 (ms) | GPU 排隊 P95 (ms) | 峰值 VRAM (MB) | 平均 GPU (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Stage 2（全開）** | 2 | 10.00 | 32.45 | 71.11 | 0.96 | 2536 | 24.1% |
| **Selective（每路單開 1 項）** | 2 | 9.99 | 32.50 | 68.00 | 0.95 | 2543 | 25.7% |
| **Stage 1 Only（關閉 Stage 2）** | 2 | 9.99 | 32.10 | 54.23 | 0.95 | 2543 | 23.9% |

#### Stage 2 各模組觸發次數與 P95 延遲（驗證按需推論與項目級快取跳過）

| 情境 | 處理影格數 | `helmet` 次數 / P95 (ms) | `vest` 次數 / P95 (ms) |
| :--- | :---: | :---: | :---: |
| **Full Stage 2（全開）** | 300 | 30 / 38.70 | 14 / 19.12 |
| **Selective（每路單開 1 項）** | 300 | 25 / 39.00 | 9 / 18.87 |
| **Stage 1 Only（關閉 Stage 2）** | 300 | 0 / - | 0 / - |

**壓測結論**：
- **項目級跨幀快取有效過濾冗餘推論**：300 幀內 Stage 2 僅觸發 14–30 次（4.7%–10.0%），使三組情境的中位數延遲（P50）皆穩定於 `~32 ms`；停用 Stage 2 節省的分類耗時精準反映於長尾 **P95 延遲降低 23.7%**（`71.11 ms → 54.23 ms`）。
- **多路併發餘裕充裕**：雙路滿載 `10 FPS` 下，GPU 鎖排隊 P95 僅 `< 1 ms`，全域模型共用使顯存穩定於 `~2.54 GB`、平均 GPU 使用率約 `24%`，具備良好的橫向擴展空間。

### 2. 高解析度 REST API 壓測（`1920 × 1920`）

| 測試情境 | 端點 | 穩態鎖內純 GPU 耗時 | 系統整體吞吐量 | 架構觀察與結論 |
| :--- | :--- | :---: | :---: | :--- |
| **4 並發單圖串流** | `POST /predict` | **65 – 80 ms** | **14.20 FPS** | CPU 解碼與 GPU 推論平行重疊，高解析度下吞吐量最佳 |
| **批次推論（Batch = 4）** | `POST /predict/batch` | **250 – 400 ms** | **11.55 FPS** | 跨圖合併所有工人 ROI 單次前向傳播，適合離線或積壓佇列消化 |
| **影片管線基準（FP32）** | Pipeline Baseline | 90.42 ms / frame | 11.06 FPS | 平均每幀 5.57 位工人之端到端基準 |

---

## 快速啟動（Docker Compose）

### 1. 準備模型權重與測試影片
權重、設定檔與測試影片皆透過 Docker Volume 唯讀掛載（不打包進映像檔，亦不納入 Git 版控；更新權重或調整 `configs/cameras.yaml` 僅需 `docker compose restart ppe-api`）：
- 將訓練完成的權重放置於 `weights/`，並確認 `configs/config.yaml` 路徑對應正確。
- 將測試用 `.mp4` 影片放置於 `data/public_videos/`，並於 `configs/cameras.yaml` 設定各路攝影機來源與預設 `enabled_items`。

### 2. 建置並啟動完整服務堆疊（API + Prometheus + Grafana）
```bash
docker compose up --build -d
```

確認容器健康狀態（含自動 `HEALTHCHECK`）：
```bash
docker compose ps
curl [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
```

### 3. 開啟服務與監控介面
- **多路監控互動控制台**：`http://127.0.0.1:8000/demo`
- **互動式 Swagger API 文件**：`http://127.0.0.1:8000/docs`
- **Prometheus**：`http://127.0.0.1:9090`
- **Grafana 監控看板**：`http://127.0.0.1:3000`（預設帳密 `admin` / `admin`，進入 **Dashboards → PPE Monitoring → PPE Detection Serving Overview**）

---

## API 端點一覽

| 方法 | 路徑 | 說明 |
| :--- | :--- | :--- |
| `GET` | `/health` | 回傳服務存活狀態、GPU 型號與 FP16 啟用狀態 |
| `GET` | `/items` | 回傳 `CheckerRegistry` 目前註冊的所有 Stage 2 檢查項目 |
| `POST` | `/predict` | 單張圖片推論（選填表單 `items=helmet,vest`；傳 `none` 跳過 Stage 2） |
| `POST` | `/predict/batch` | 多張圖片真張量批次推論（上限 `MAX_BATCH_SIZE = 8`，支援選填 `items`） |
| `GET` | `/cameras` | 列出所有攝影機路徑的連線狀態、FPS、人數、違規數與啟用項目 |
| `PATCH` | `/cameras/{camera_id}/items` | 即時切換指定攝影機的檢查項目清單（允許空陣列代表僅跑 Stage 1） |
| `GET` | `/cameras/{camera_id}/stream` | 輸出等比 Letterbox 標註框選與動態標籤的 MJPEG 串流 |
| `GET` | `/cameras/events` | Server-Sent Events（SSE），每秒推播各路即時狀態 |
| `GET` | `/demo` | 免建置的多路監控互動控制台頁面 |
| `GET` | `/metrics` | 暴露 Prometheus 格式的系統、串流與業務監控指標 |
| `GET` | `/docs` | FastAPI 自動生成的互動式 Swagger API 文件 |

### 請求範例
```bash
# 單張圖片推論（全項檢查）
curl -X POST "[http://127.0.0.1:8000/predict](http://127.0.0.1:8000/predict)" \
  -F "file=@data/sample_public/source-0e59077ef44d89df66fa8b340b15aca0.jpg"

# 單張圖片按需推論（僅檢查安全帽）
curl -X POST "[http://127.0.0.1:8000/predict](http://127.0.0.1:8000/predict)" \
  -F "file=@data/sample_public/source-0e59077ef44d89df66fa8b340b15aca0.jpg" \
  -F "items=helmet"

# 多張圖片批次推論
curl -X POST "[http://127.0.0.1:8000/predict/batch](http://127.0.0.1:8000/predict/batch)" \
  -F "files=@img1.jpg" \
  -F "files=@img2.jpg"

# 即時切換 cam_01 僅檢查安全帽
curl -X PATCH "[http://127.0.0.1:8000/cameras/cam_01/items](http://127.0.0.1:8000/cameras/cam_01/items)" \
  -H "Content-Type: application/json" \
  -d '{"enabled_items": ["helmet"]}'
```

---

## 如何擴充新的 PPE 檢查項目

新增裝備（例如護目鏡 `goggles` 或防護手套 `gloves`）僅需 3 個步驟，完全不需改動主協調器與 `/demo` 前端：

1. 在 `src/ppe_serving/checkers/roi.py` 使用 `@register_roi("face_upper")` 註冊該裝備的裁切與前處理函式。
2. 將分類器權重放置於 `weights/`（若為非 Ultralytics 格式，可於 `src/ppe_serving/checkers/backends.py` 實作 `ClassifierBackend` 介面並註冊）。
3. 於 `configs/config.yaml` 的 `stage2_checkers` 新增對應區塊，重啟容器後 `/items`、`/demo` 勾選框與 Prometheus 指標即自動生效。

---

## Prometheus 監控指標

除標準 HTTP 請求延遲與狀態碼（已排除 `/cameras/events` 與 `/cameras/*/stream` 長連線端點）外，服務於 `/metrics` 提供以下自訂指標：

| 指標名稱 | 類型 | 標籤（Labels） | 監控用途 |
| :--- | :--- | :--- | :--- |
| `ppe_gpu_queue_waiting` | Gauge | — | 當下等待 `gpu_lock` 的並發請求／串流數 |
| `ppe_gpu_queue_wait_seconds` | Histogram | — | 請求在 GPU 鎖外排隊等待的時間分佈（秒） |
| `ppe_inference_duration_seconds` | Histogram | `endpoint` | 鎖內純 GPU 推論耗時分佈（`/predict`、`/predict/batch`、`stream`） |
| `ppe_stage2_inference_duration_seconds` | Histogram | `item` | Stage 2 各檢查項目的獨立分類推論耗時（秒） |
| `ppe_detected_persons_total` | Counter | `camera_id` | 累計偵測到的合法工人總數（依 `api` 與各攝影機區分） |
| `ppe_violations_total` | Counter | `camera_id`, `violation_type` | 累計安全違規次數（如 `no-hardhat`、`no-vest`） |
| `ppe_camera_stream_up` | Gauge | `camera_id` | 攝影機來源連線狀態（`1` 在線 / `0` 離線） |
| `ppe_camera_stream_fps` | Gauge | `camera_id` | 各路攝影機即時推論處理 FPS |
| `ppe_camera_enabled_items` | Gauge | `camera_id`, `item` | 各路攝影機的檢查項目即時啟用狀態（`1` 啟用 / `0` 停用） |

---

## 本機開發、測試與 CI

```bash
# 1. 靜態程式碼品質與風格檢查（零警告）
ruff check src/ tests/ scripts/

# 2. 執行自動化測試（預設使用 Mock Predictor 與 Mock StreamManager，無需 GPU 與權重）
PYTHONPATH=src pytest -v

# 3. 若本機備有 GPU 與真實權重，可切換為端到端實測模式
USE_REAL_MODEL=true PYTHONPATH=src pytest -v
```

---

## 專案目錄結構

```text
ppe-detection-serving/
├── .github/workflows/ci.yml               # GitHub Actions CI（Ruff Lint + CPU Pytest + Docker 驗證）
├── configs/
│   ├── config.yaml                        # Stage 1 模型與 Stage 2 插件式檢查器設定
│   ├── cameras.yaml                       # 多路攝影機來源、目標 FPS 與預設啟用項目
│   └── custom_bytetrack.yaml              # BYTETracker 跨幀追蹤參數
├── demo/                                  # 系統展示錄影（/demo 多路控制台與 Grafana 即時連動）
├── monitoring/
│   ├── prometheus/
│   │   └── prometheus.yml                 # Prometheus 5 秒抓取設定
│   └── grafana/
│       ├── provisioning/                  # Datasource 與 Dashboard 自動佈建配置
│       └── dashboards/
│           └── ppe-serving-overview.json  # 多路 PPE 效能與合規監控看板
├── scripts/
│   ├── benchmark_multistream.py           # 多路動態項目切換效能壓測與 Markdown 報表腳本
│   ├── benchmark_docker_api.py            # 非同步高併發 REST API 壓測腳本
│   ├── benchmark_accel.py                 # PyTorch / ONNX Runtime / TensorRT 三方引擎效能對比
│   ├── benchmark_video.py                 # 影片逐幀管線基準測試
│   ├── export_onnx.py                     # 動態批次 ONNX 模型匯出工具
│   └── export_trt.py                      # TensorRT FP16 引擎編譯工具
├── src/ppe_serving/
│   ├── api.py                             # FastAPI 路由、雙階段暖機、併發鎖與 MJPEG/SSE 端點
│   ├── pipeline.py                        # 兩階段推論協調器與泛型化 TrackStateManager
│   ├── metrics.py                         # Prometheus 指標定義與 GPU 鎖追蹤器
│   ├── schemas.py                         # Pydantic 請求、回應與動態 checks 資料契約
│   ├── checkers/                          # Stage 2 插件式檢查器模組
│   │   ├── base.py                        # PPEItemChecker 與非對稱門檻判定
│   │   ├── roi.py                         # 部位 ROI 裁切與 LAB-CLAHE 增強註冊表
│   │   ├── backends.py                    # 分類模型後端 Adapter（Ultralytics 等）
│   │   └── registry.py                    # 依 config.yaml 動態載入與解析啟用項目
│   ├── streams/                           # 多路攝影機串流管理模組
│   │   ├── session.py                     # 單路讀幀、獨立 BYTETracker 與等比 Letterbox 繪製
│   │   └── manager.py                     # 多路生命週期調度與即時項目切換
│   └── static/
│       └── demo.html                      # 免建置多路監控互動控制台前端
├── tests/
│   ├── test_api.py                        # API 端點、按需過濾、攝影機切換與 /metrics 契約測試
│   └── test_pipeline.py                   # 跨幀投票、項目級快取、ID 繼承與 Stage 2 模組測試
├── Dockerfile                             # CUDA 12.8 執行環境與健康檢查定義
├── docker-compose.yml                     # API + Prometheus + Grafana 一鍵編排與唯讀掛載
└── requirements.txt                       # 正式環境 Python 相依套件
```

---

> **Demo 素材來源與授權聲明**
> - **多路即時監控互動 Demo**：雙路對照測試影片（僅戴安全帽之室內作業場景、僅穿反光背心之道路交通場景）取自 [Pexels](https://www.pexels.com/) 免費免版稅公開影片庫（採用 **Pexels License**，可免費使用於技術展示與作品集）。
> - **單圖測試與基準評估素材**：公開工地測試圖／影片取自 [Voxel51/Safe_and_Unsafe_Behaviours](https://huggingface.co/datasets/Voxel51/Safe_and_Unsafe_Behaviours) 資料集（curated by Oğuzhan Önal & Emre Dandıl，採用 **CC BY 4.0** 授權）。
> - 所有畫面中的行人邊界框、跨幀追蹤 ID、安全帽／反光背心即時判定結果與 Grafana 監控指標，皆由本專案 `ppe-detection-serving` 於本機 GPU 實時推論產生。
