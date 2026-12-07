FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py .
COPY embroidery_model.onnx .
COPY degloss_v2_small_fp16.onnx .

EXPOSE 8080
CMD ["python", "server.py"]
