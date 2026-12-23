import asyncio
import io
import logging
import os
import threading
import zipfile

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger("bg_remove")
router = APIRouter()

CPU_THREADS = int(os.environ.get("RMBG_CPU_THREADS", str(min(2, os.cpu_count() or 2))))
MAX_UPLOAD_BYTES = 15 * 1024 * 1024

_session_rmbg = None
_rmbg_input_name = None
_model_lock = threading.Lock()
_rmbg_semaphore = threading.Semaphore(1)


def get_rmbg_session():
    """تحميل RMBG-1.4 عند أول طلب فقط مع توفير الـ RAM"""
    global _session_rmbg, _rmbg_input_name
    if _session_rmbg is not None:
        return _session_rmbg, _rmbg_input_name

    with _model_lock:
        if _session_rmbg is None:
            model_path = hf_hub_download(repo_id="briaai/RMBG-1.4", filename="onnx/model.onnx")
            sess_opts = ort.SessionOptions()
            sess_opts.enable_cpu_mem_arena = False
            sess_opts.enable_mem_pattern = False
            sess_opts.inter_op_num_threads = 1
            sess_opts.intra_op_num_threads = max(1, CPU_THREADS)
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            _session_rmbg = ort.InferenceSession(
                model_path, sess_options=sess_opts, providers=["CPUExecutionProvider"]
            )
            _rmbg_input_name = _session_rmbg.get_inputs()[0].name
            logger.info("[RMBG-1.4] Ready (%d threads)", sess_opts.intra_op_num_threads)

    return _session_rmbg, _rmbg_input_name


def rmbg_process(pil_img: Image.Image) -> Image.Image:
    session, input_name = get_rmbg_session()
    rgb_img = pil_img.convert("RGB")
    w, h = rgb_img.size

    img = rgb_img.resize((1024, 1024), Image.Resampling.BILINEAR)
    img_data = np.array(img, dtype=np.float32) / 255.0
    img_data = (img_data - 0.5) / 1.0
    img_data = np.transpose(img_data, (2, 0, 1))[np.newaxis, ...]

    with _rmbg_semaphore:
        output = session.run(None, {input_name: np.ascontiguousarray(img_data)})

    result = output[0][0][0]
    ma, mi = float(np.max(result)), float(np.min(result))
    denom = ma - mi
    if denom > 1e-6:
        result = ((result - mi) / denom * 255.0).astype(np.uint8)
    else:
        result = np.zeros_like(result, dtype=np.uint8)

    mask = Image.fromarray(result).resize((w, h), Image.Resampling.LANCZOS)
    final_img = rgb_img.copy()
    final_img.putalpha(mask)
    return final_img


def _remove_bg_sync(raw_bytes: bytes) -> bytes:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            img = ImageOps.exif_transpose(opened).convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError("الملف المرفوع ليس صورة صالحة") from e

    output = rmbg_process(img)
    buf = io.BytesIO()
    output.save(buf, format="PNG")
    return buf.getvalue()


def _smart_slice_sync(raw_bytes: bytes) -> list[bytes]:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            img = ImageOps.exif_transpose(opened).convert("RGB")
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError("الملف المرفوع ليس صورة صالحة") from e

    clean_img = rmbg_process(img)
    img_np = np.array(clean_img)
    alpha = img_np[:, :, 3]

    _, thresh = cv2.threshold(alpha, 50, 255, cv2.THRESH_BINARY)
    kernel = np.ones((20, 20), np.uint8)
    dilated = cv2.dilate(thresh, kernel, iterations=1)

    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    bounding_boxes = [cv2.boundingRect(c) for c in contours]
    _, bounding_boxes = zip(*sorted(zip(contours, bounding_boxes), key=lambda b: b[1][1]))

    sliced_images = []
    img_h, img_w = img_np.shape[:2]

    for x, y, w, h in bounding_boxes:
        if w < 50 or h < 50:
            continue
        pad = 10
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(img_w, x + w + pad)
        y2 = min(img_h, y + h + pad)

        cropped = clean_img.crop((x1, y1, x2, y2))
        buf = io.BytesIO()
        cropped.save(buf, format="PNG")
        sliced_images.append(buf.getvalue())

    return sliced_images


async def _read_upload_limited(upload: UploadFile) -> bytes:
    chunks = []
    total = 0
    while chunk := await upload.read(1024 * 1024):
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="حجم الصورة يتجاوز الحد الأقصى (15MB)")
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise HTTPException(status_code=400, detail="الملف المرفوع فارغ")
    return data


@router.post("/remove/fast")
@router.post("/remove/complex")
async def remove_bg(image: UploadFile = File(...)):
    content = await _read_upload_limited(image)
    try:
        out_bytes = await asyncio.to_thread(_remove_bg_sync, content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return Response(content=out_bytes, media_type="image/png")


@router.post("/process/grid")
async def process_grid(image: UploadFile = File(...)):
    content = await _read_upload_limited(image)
    try:
        slices = await asyncio.to_thread(_smart_slice_sync, content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if not slices:
        return JSONResponse(status_code=400, content={"error": "No items detected"})

    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for idx, img_bytes in enumerate(slices):
            zip_file.writestr(f"design_{idx + 1}.png", img_bytes)

    return Response(
        content=zip_buffer.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=icons.zip"},
    )
