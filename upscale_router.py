import asyncio
import io
import logging
import math
import os
import secrets
import shutil
import threading
import time
import urllib.request

import numpy as np
import onnxruntime as ort
from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger("upscale")
router = APIRouter()

# --- الإعدادات (يفضل ضبطها من متغيرات البيئة .env عند الدمج) ---
INTERNAL_SECRET = os.environ.get("INTERNAL_RENDER_KEY", "")
# غيّر السطر ده بس في الملف اللي فوق:
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.environ.get("MODELS_DIR", os.path.join(BASE_DIR, "models"))
MODEL_PATH = os.path.join(MODELS_DIR, "realesr-general-x4v3.onnx")

# تقييد الموارد عشان ميسحبش السيرفر من المشروعين التانيين
CPU_THREADS = int(os.environ.get("UPSCALE_CPU_THREADS", str(min(2, os.cpu_count() or 2))))
MAX_CONCURRENCY = int(os.environ.get("UPSCALE_MAX_CONCURRENCY", "1"))
MAX_UPLOAD_MB = int(os.environ.get("UPSCALE_MAX_UPLOAD_MB", "15"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
MAX_AI_PIXELS = 640_000  # يعادل 800x800 -> يطلع 3200x3200

MODEL_URLS = [
    "https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/resolve/main/realesr-general-x4v3.onnx",
    "https://huggingface.co/momoapps/optimix-models/resolve/main/realesr-general-x4v3.onnx",
]

_session = None
_input_name = None
_model_lock = threading.Lock()
_inference_semaphore = threading.Semaphore(max(1, MAX_CONCURRENCY))


def ensure_model() -> None:
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 1_000_000:
        return

    tmp_path = MODEL_PATH + ".tmp"
    for url in MODEL_URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "UpscaleService/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as out_f:
                shutil.copyfileobj(resp, out_f, length=1024 * 1024)
            os.replace(tmp_path, MODEL_PATH)
            return
        except Exception as e:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            logger.warning("فشل تحميل موديل التحسين من %s: %s", url, e)

    raise RuntimeError("تعذر تحميل ملف موديل التحسين.")


def get_session():
    """تحميل الموديل عند أول طلب فقط (Lazy Loading) مع حماية ضد التداخل"""
    global _session, _input_name
    if _session is not None:
        return _session, _input_name

    with _model_lock:
        if _session is None:
            ensure_model()
            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = max(1, CPU_THREADS)
            sess_options.inter_op_num_threads = 1
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            # بيقلل استهلاك الـ RAM الثابت على السيرفرات المحدودة زي Render
            sess_options.enable_cpu_mem_arena = False

            _session = ort.InferenceSession(
                MODEL_PATH, sess_options=sess_options, providers=["CPUExecutionProvider"]
            )
            _input_name = _session.get_inputs()[0].name
            logger.info("[Upscale] تم تحميل الموديل على CPU (%d threads)", sess_options.intra_op_num_threads)

    return _session, _input_name


def _infer_single(session, input_name: str, rgb_np: np.ndarray) -> np.ndarray:
    inp = rgb_np.astype(np.float32) * (1.0 / 255.0)
    inp = np.transpose(inp, (2, 0, 1))[np.newaxis, ...]
    out = session.run(None, {input_name: inp})[0][0]
    out = np.clip(out, 0.0, 1.0)
    out = np.transpose(out, (1, 2, 0))
    return (out * 255.0).round().astype(np.uint8)


def run_upscale_fast(rgb_np: np.ndarray, tile_size: int = 512, tile_pad: int = 8) -> np.ndarray:
    session, input_name = get_session()
    h, w, _ = rgb_np.shape
    scale = 4

    if w <= tile_size and h <= tile_size:
        return _infer_single(session, input_name, rgb_np)

    output = np.zeros((h * scale, w * scale, 3), dtype=np.uint8)
    tiles_x = math.ceil(w / tile_size)
    tiles_y = math.ceil(h / tile_size)

    for y in range(tiles_y):
        for x in range(tiles_x):
            in_start_x = x * tile_size
            in_end_x = min(in_start_x + tile_size, w)
            in_start_y = y * tile_size
            in_end_y = min(in_start_y + tile_size, h)

            in_start_x_pad = max(in_start_x - tile_pad, 0)
            in_end_x_pad = min(in_end_x + tile_pad, w)
            in_start_y_pad = max(in_start_y - tile_pad, 0)
            in_end_y_pad = min(in_end_y + tile_pad, h)

            tile = rgb_np[in_start_y_pad:in_end_y_pad, in_start_x_pad:in_end_x_pad, :]
            out_tile = _infer_single(session, input_name, tile)

            tile_start_x = (in_start_x - in_start_x_pad) * scale
            tile_end_x = (in_end_x - in_start_x_pad) * scale
            tile_start_y = (in_start_y - in_start_y_pad) * scale
            tile_end_y = (in_end_y - in_start_y_pad) * scale

            output[
                in_start_y * scale : in_end_y * scale,
                in_start_x * scale : in_end_x * scale,
                :,
            ] = out_tile[tile_start_y:tile_end_y, tile_start_x:tile_end_x, :]

    return output


def upscale_alpha_sharp(alpha_ch: Image.Image, target_size: tuple[int, int]) -> Image.Image:
    up_alpha = alpha_ch.resize(target_size, Image.Resampling.LANCZOS)
    arr = np.array(up_alpha, dtype=np.float32)
    arr = np.clip((arr - 127.5) * 1.45 + 127.5, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


def encode_under_limit(
    img: Image.Image, max_kb: int = 950, out_format: str = "webp"
) -> tuple[bytes, str, int, tuple[int, int]]:
    fmt = out_format.strip().lower()
    if fmt == "png":
        buf = io.BytesIO()
        img.save(buf, format="PNG", compress_level=6)
        return buf.getvalue(), "image/png", 100, img.size

    max_bytes = max_kb * 1024
    if max_kb <= 0:
        buf = io.BytesIO()
        img.save(buf, format="WEBP", quality=92, method=2)
        return buf.getvalue(), "image/webp", 92, img.size

    last_data = b""
    last_q = 70
    for q in (92, 85, 78, 70):
        buf = io.BytesIO()
        img.save(buf, format="WEBP", quality=q, method=2)
        last_data = buf.getvalue()
        last_q = q
        if len(last_data) <= max_bytes:
            return last_data, "image/webp", q, img.size

    cur_img = img
    while max(cur_img.size) > 1200:
        cur_img = cur_img.resize(
            (round(cur_img.width * 0.85), round(cur_img.height * 0.85)),
            Image.Resampling.LANCZOS,
        )
        buf = io.BytesIO()
        cur_img.save(buf, format="WEBP", quality=75, method=2)
        last_data = buf.getvalue()
        last_q = 75
        if len(last_data) <= max_bytes:
            return last_data, "image/webp", 75, cur_img.size

    return last_data, "image/webp", last_q, cur_img.size


def _process_image_sync(
    raw_bytes: bytes,
    max_kb: int,
    target_w: int,
    target_h: int,
    out_format: str,
) -> tuple[bytes, str, int, tuple[int, int], tuple[int, int]]:
    """المعالجة التقيلة كلها هنا عشان تشتغل في Thread منفصل وماتعلقش السيرفر"""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened_img:
            img = ImageOps.exif_transpose(opened_img)
            img.load()
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError("الملف المرفوع ليس صورة صالحة") from e

    orig_size = img.size

    # فحص وجود شفافية حقيقية
    has_real_alpha = False
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        if rgba.getchannel("A").getextrema()[0] < 255:
            has_real_alpha = True
        work_img = rgba if has_real_alpha else rgba.convert("RGB")
    else:
        work_img = img.convert("RGB")

    # سقف ذكي لمدخل الـ AI
    cur_pixels = work_img.width * work_img.height
    if cur_pixels > MAX_AI_PIXELS:
        pre_scale = math.sqrt(MAX_AI_PIXELS / cur_pixels)
        work_img = work_img.resize(
            (max(1, round(work_img.width * pre_scale)), max(1, round(work_img.height * pre_scale))),
            Image.Resampling.LANCZOS,
        )

    if has_real_alpha:
        rgb_np = np.array(work_img.convert("RGB"))
        alpha_ch = work_img.getchannel("A")
    else:
        rgb_np = np.array(work_img)
        alpha_ch = None

    # تقييد التزامن عشان الـ RAM متضربش لو جت طلبات مع بعض
    with _inference_semaphore:
        up_rgb_np = run_upscale_fast(rgb_np, tile_size=512, tile_pad=8)

    up_img = Image.fromarray(up_rgb_np, mode="RGB")
    if alpha_ch is not None:
        up_img.putalpha(upscale_alpha_sharp(alpha_ch, up_img.size))

    # ضبط المقاس النهائي مع الحفاظ على النسبة والتناسب
    if target_w > 0 and target_h > 0:
        r = min(target_w / up_img.width, target_h / up_img.height)
        if r < 1.0:
            up_img = up_img.resize(
                (max(1, round(up_img.width * r)), max(1, round(up_img.height * r))),
                Image.Resampling.LANCZOS,
            )
    elif target_w > 0 and target_w < up_img.width:
        r = target_w / up_img.width
        up_img = up_img.resize((target_w, max(1, round(up_img.height * r))), Image.Resampling.LANCZOS)
    elif target_h > 0 and target_h < up_img.height:
        r = target_h / up_img.height
        up_img = up_img.resize((max(1, round(up_img.width * r)), target_h), Image.Resampling.LANCZOS)
    elif max(up_img.size) > 4000:
        r = 4000 / max(up_img.size)
        up_img = up_img.resize((round(up_img.width * r), round(up_img.height * r)), Image.Resampling.LANCZOS)

    out_bytes, mime, used_q, final_size = encode_under_limit(up_img, max_kb=max_kb, out_format=out_format)
    return out_bytes, mime, used_q, orig_size, final_size


@router.post("/upscale")
async def upscale_image(
    file: UploadFile = File(...),
    max_kb: int = Form(950),
    target_w: int = Form(0),
    target_h: int = Form(0),
    out_format: str = Form("webp"),
    x_internal_secret: str | None = Header(default=None),
):
    if INTERNAL_SECRET and (not x_internal_secret or not secrets.compare_digest(x_internal_secret, INTERNAL_SECRET)):
        raise HTTPException(status_code=401, detail="غير مصرح لك بالوصول")

    t0 = time.perf_counter()

    # قراءة الملف على دفعات للتحقق من الحجم قبل تحميله كامل في الـ RAM
    chunks = []
    total_size = 0
    while chunk := await file.read(1024 * 1024):
        total_size += len(chunk)
        if total_size > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"حجم الصورة يتجاوز الحد الأقصى ({MAX_UPLOAD_MB}MB)")
        chunks.append(chunk)

    raw_bytes = b"".join(chunks)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="الملف المرفوع فارغ")

    try:
        out_bytes, mime, used_q, orig_size, final_size = await asyncio.to_thread(
            _process_image_sync,
            raw_bytes,
            max_kb,
            target_w,
            target_h,
            out_format,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    elapsed = time.perf_counter() - t0

    return Response(
        content=out_bytes,
        media_type=mime,
        headers={
            "X-Process-Time": f"{elapsed:.2f}",
            "X-Orig-Size": f"{orig_size[0]}x{orig_size[1]}",
            "X-Out-Size": f"{final_size[0]}x{final_size[1]}",
            "X-Out-Bytes": str(len(out_bytes)),
            "X-Used-Quality": str(used_q),
        },
    )
