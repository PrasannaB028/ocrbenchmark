# CPU-only invoice extraction API + web UI. Build from the repo root:
#   docker build -f deploy/Dockerfile -t invoice-ocr:1.0 .
#   docker run -d --name invoice-ocr --restart unless-stopped -p 127.0.0.1:8000:8000 \
#       -e OCR_API_KEY=<long-random-string> -v /srv/invoice-ocr/results:/opt/invoice-ocr/results invoice-ocr:1.0
FROM python:3.11-slim

# libgl/glib for OpenCV, libgomp for Paddle's OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/invoice-ocr
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PADDLE_PDX_CACHE_HOME=/opt/invoice-ocr/models \
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
    OCR_RESULTS_DIR=/opt/invoice-ocr/results \
    CUDA_VISIBLE_DEVICES=""

COPY requirements.txt ./
RUN pip install --upgrade pip setuptools wheel \
 && pip install paddlepaddle==3.2.2 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/ \
 && pip install -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
COPY models ./models
RUN pip install -e . --no-deps \
 && python -c "import paddle; assert not paddle.is_compiled_with_cuda(); print('paddle cpu ok')"

RUN useradd --system --home /opt/invoice-ocr ocr && mkdir -p results && chown -R ocr /opt/invoice-ocr
USER ocr

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s CMD curl -fs http://127.0.0.1:8000/health || exit 1

# 0 = auto: one single-thread OCR worker per vCPU, capped by RAM (~0.9 GB each)
ENV OCR_WORKERS=0 OCR_MAX_PENDING=200
CMD ["sh", "-c", "python -m invoice_ocr serve --host 0.0.0.0 --port 8000 --workers ${OCR_WORKERS} --max-pending ${OCR_MAX_PENDING}"]
