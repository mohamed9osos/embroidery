FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV MODELS_DIR=/app/models

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# تحميل موديلات HuggingFace وقت الـ Build
RUN mkdir -p /app/models && \
    python -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='briaai/RMBG-1.4', filename='onnx/model.onnx')" && \
    python -c "import urllib.request; urllib.request.urlretrieve('https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/resolve/main/realesr-general-x4v3.onnx', '/app/models/realesr-general-x4v3.onnx')"

COPY embroidery_model.onnx .
COPY degloss_v2_small_fp16.onnx .
COPY server.py .
COPY upscale_router.py .
COPY bg_remove_router.py .

EXPOSE 8080
CMD exec uvicorn server:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1
