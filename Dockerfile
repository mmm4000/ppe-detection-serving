# 使用支援 RTX 50 系列 (CUDA 12.8) 與 cuDNN 的精簡執行期映像檔
FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04

# 避免 apt 互動提示，並設定 Python 不寫入 .pyc 與即時輸出 Log
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# 1. 安裝 Python 3、pip、curl（供 HEALTHCHECK 使用）與 OpenCV 基礎系統庫
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    curl \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/bin/python

# 2. 先安裝支援 CUDA 12.8 的 PyTorch，再利用 Docker Layer Cache 安裝其他依賴
COPY requirements.txt .
RUN python3 -m pip install --no-cache-dir --upgrade pip && \
    python3 -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu128 && \
    python3 -m pip install --no-cache-dir -r requirements.txt

# 2.5 移除 ultralytics 連帶安裝的桌面版 opencv-python，改回純 headless 版避免缺少 libxcb/libGL
RUN python3 -m pip uninstall -y opencv-python && \
    python3 -m pip install --no-cache-dir --force-reinstall "opencv-python-headless>=4.10.0"

# 新增在 opencv-python-headless 修復層之後（不觸發 PyTorch 重載）
RUN pip install --no-cache-dir "prometheus-fastapi-instrumentator>=7.0.0"

# 3. 複製正式服務程式碼（configs 與 weights 建議於執行期掛載）
COPY src/ ./src/
COPY configs/ ./configs/

# 4. 建立非 root 使用者提升容器安全性
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# 5. 容器內建健康檢查：給予 40 秒開機載入模型與 GPU 暖機寬限期
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://127.0.0.1:8000/health || exit 1

# 6. 啟動 FastAPI（嚴格鎖定 --workers 1，避免多行程重複佔用 VRAM 與破壞 gpu_lock）
CMD ["uvicorn", "ppe_serving.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]