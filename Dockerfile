# MedHelp - CPU image. The Llama-2 model file is NOT baked in: mount ./model at /app/model.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/app/.cache/huggingface \
    HOST=0.0.0.0 \
    PORT=8080

# libgomp1: OpenMP runtime needed by torch / ctransformers; tesseract-ocr: prescription-photo reader (English)
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app

WORKDIR /app

# CPU-only torch first (avoids the multi-GB CUDA wheels), then the rest
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install -r requirements.txt

COPY --chown=app:app . .
RUN mkdir -p /app/model /app/data /home/app/.cache/huggingface && chown -R app:app /app/model /app/data /home/app
USER app

EXPOSE 8080

# /health is 503 until the model has loaded, so allow a long start period
HEALTHCHECK --interval=30s --timeout=5s --start-period=240s --retries=3 \
  CMD python -c "import os,urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8080')+'/health', timeout=4).status==200 else 1)"

# ONE worker: the model (~4 GB RAM) lives in each worker. Threads share it; generation is serialised by a lock.
CMD ["gunicorn", "--workers", "1", "--threads", "4", "--timeout", "300", "--bind", "0.0.0.0:8080", "app:create_app()"]
