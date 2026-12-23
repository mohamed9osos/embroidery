import hashlib
import io
import os
import time
import threading
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, FileResponse

from bg_remove_router import router as bg_remove_router
from upscale_router import router as upscale_router

# ───────────────────────── الإعدادات ─────────────────────────
# 9.5 = جودة قريبة جداً من 12.0 مع وقت إجمالي ~6.5-8 ثواني
# (لو عايز أعلى شوية جرّب 10.0، لو عايز أسرع شوية جرّب 8.5)
PX_PER_MM = 9.5
RES_RATIO = PX_PER_MM / 12.0

MIN_DESIGN_MM, MAX_DESIGN_MM = 20.0, 85.0
DEFAULT_DESIGN_MM = 80.0

OUTLINE_MM = 1.6
COLOR_SIGMA_MM = 0.5
LIGHT_TARGET = 175.0
LIGHT_K_MIN = 0.6
DEFRINGE_PX = max(2, int(round(3 * RES_RATIO)))
COLOR_FIDELITY = 0.8
CROSS_CELL_MM = 1.5
APPLIQUE_BORDER_MM = 2.0
APPLIQUE_GROW_PX = int(round(APPLIQUE_BORDER_MM * PX_PER_MM))
PATCH_GROW_PX = int(round(44 * RES_RATIO))

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 40_000_000
VALID_STYLES = {"classic", "puff", "patch", "outline", "metallic", "cross", "applique"}
VALID_RELIEFS = {"flat", "raised"}

BG_RGB = np.array([235, 235, 235], dtype=np.uint8)

INTERNAL_SECRET = os.environ.get("INTERNAL_RENDER_KEY", "")
REQUIRE_SECRET_LOCAL = os.environ.get("REQUIRE_SECRET_LOCAL", "false").lower() == "true"

BASE_DIR = Path(__file__).resolve().parent
HTML_FILE = BASE_DIR / "index.html"
EMB_MODEL_PATH = BASE_DIR / "embroidery_model.onnx"
DEGLOSS_MODEL_PATH = BASE_DIR / "degloss_v2_small_fp16.onnx"

assert EMB_MODEL_PATH.exists(), f"ضع ملف الموديل {EMB_MODEL_PATH} في نفس المجلد!"
assert (
    DEGLOSS_MODEL_PATH.exists()
), f"ضع ملف الموديل {DEGLOSS_MODEL_PATH} في نفس المجلد!"

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "X-Process-Time",
        "X-Degloss-Stage",
        "X-Cache-Hit",
        "X-Orig-Size",
        "X-Out-Size",
        "X-Out-Bytes",
        "X-Used-Quality",
    ],
)

app.include_router(bg_remove_router)
app.include_router(upscale_router)

sess_opts = ort.SessionOptions()
sess_opts.enable_cpu_mem_arena = False
sess_opts.enable_mem_pattern = False
sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
sess_opts.inter_op_num_threads = 1
sess_opts.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

_avail = ort.get_available_providers()
PROVIDERS = (
    ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if "CUDAExecutionProvider" in _avail
    else ["CPUExecutionProvider"]
)

EMB_SESSION = ort.InferenceSession(
    str(EMB_MODEL_PATH),
    sess_options=sess_opts,
    providers=PROVIDERS,
)

DEGLOSS_SESSION = ort.InferenceSession(
    str(DEGLOSS_MODEL_PATH),
    sess_options=sess_opts,
    providers=PROVIDERS,
)
DEGLOSS_INPUT = DEGLOSS_SESSION.get_inputs()[0].name
DEGLOSS_OUTPUT = DEGLOSS_SESSION.get_outputs()[0].name

print(
    f"Loaded Models (Providers={EMB_SESSION.get_providers()}, "
    f"Threads={sess_opts.intra_op_num_threads}, PX_PER_MM={PX_PER_MM})"
)

_INFER_LOCK = threading.Semaphore(1)


# ───────────────────────── كاش خفيف (آخر صورتين) ─────────────────────────
class _LRUCache:
    def __init__(self, max_items: int = 2):
        self.max_items = max_items
        self._data: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            val = self._data.get(key)
            if val is not None:
                self._data.move_to_end(key)
            return val

    def set(self, key, val):
        with self._lock:
            self._data[key] = val
            self._data.move_to_end(key)
            while len(self._data) > self.max_items:
                self._data.popitem(last=False)


_DEGLOSS_CACHE = _LRUCache(max_items=2)
_BASE_EMB_CACHE = _LRUCache(max_items=2)


# ═══════════════════════════════════════════════════════════════
# المرحلة الأولى: إزالة اللمعان وتسطيح الألوان (بنفس الجودة الأصلية)
# ═══════════════════════════════════════════════════════════════
def pad_to_square(pil_img, fill_color=(128, 128, 128)):
    w, h = pil_img.size
    side = max(w, h)
    canvas = Image.new(pil_img.mode, (side, side), fill_color)
    left = (side - w) // 2
    top = (side - h) // 2
    canvas.paste(pil_img, (left, top))
    return canvas, (left, top, left + w, top + h), side


def fill_transparent_border(bgr, alpha_mask, iters=8):
    filled = bgr.copy()
    mask = alpha_mask.copy()
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(iters):
        dilated = cv2.dilate(mask.astype(np.uint8), kernel) > 0
        ring = dilated & (~mask)
        if not np.any(ring):
            break
        num = cv2.blur((filled * mask[:, :, None]).astype(np.float32), (3, 3))
        den = cv2.blur(mask.astype(np.float32), (3, 3))[:, :, None]
        valid = ring & (den[:, :, 0] > 1e-5)
        filled[valid] = np.clip(num[valid] / den[valid], 0, 255).astype(np.uint8)
        mask = dilated
    return filled


def run_onnx_degloss(orig_rgb_512):
    x = np.array(orig_rgb_512, dtype=np.float32) * (1.0 / 255.0)
    x = np.ascontiguousarray(np.transpose(x, (2, 0, 1))[None, ...])
    with _INFER_LOCK:
        pred = DEGLOSS_SESSION.run([DEGLOSS_OUTPUT], {DEGLOSS_INPUT: x})[0]
    pred = np.transpose(pred[0], (1, 2, 0))
    pred_u8 = np.clip(pred * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(pred_u8)


def _fast_sq_dists(points: np.ndarray, centers: np.ndarray) -> np.ndarray:
    p_norm = np.sum(points * points, axis=1, keepdims=True)
    c_norm = np.sum(centers * centers, axis=1)[None, :]
    return np.maximum(p_norm + c_norm - 2.0 * (points @ centers.T), 0.0)


def restore_original_palette(orig_pil, albedo_pil, alpha_mask=None, n_clusters=24):
    orig_lab = cv2.cvtColor(np.array(orig_pil), cv2.COLOR_RGB2LAB).astype(np.float32)
    alb_lab = cv2.cvtColor(np.array(albedo_pil), cv2.COLOR_RGB2LAB).astype(np.float32)

    has_mask = alpha_mask is not None and np.any(alpha_mask)
    p_orig = (
        orig_lab[alpha_mask].reshape(-1, 3) if has_mask else orig_lab.reshape(-1, 3)
    )
    p_alb = alb_lab[alpha_mask].reshape(-1, 3) if has_mask else alb_lab.reshape(-1, 3)

    if len(p_alb) < 30:
        return albedo_pil

    rng = np.random.default_rng(42)
    sample_size = min(20000, len(p_alb))
    sample_alb = np.ascontiguousarray(
        p_alb[rng.choice(len(p_alb), size=sample_size, replace=False)]
    )

    k = min(n_clusters, sample_size)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    with _INFER_LOCK:
        cv2.setRNGSeed(42)
        _, _, centers_alb = cv2.kmeans(
            sample_alb, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
        )

    dists_sq = _fast_sq_dists(p_alb, centers_alb)
    nearest = np.argmin(dists_sq, axis=1)

    shifts = np.zeros_like(centers_alb)
    valid = np.zeros(k, dtype=bool)
    for c in range(k):
        m = nearest == c
        if np.sum(m) >= 10:
            shifts[c, 1:] = np.median(p_orig[m, 1:], axis=0) - np.median(
                p_alb[m, 1:], axis=0
            )
            valid[c] = True

    if not np.any(valid):
        return albedo_pil

    sigma = 18.0
    logits = -dists_sq[:, valid] / (2.0 * sigma * sigma)
    logits -= np.max(logits, axis=1, keepdims=True)
    weights = np.exp(logits)
    weights /= np.sum(weights, axis=1, keepdims=True) + 1e-8

    corrected = np.clip(p_alb + (weights @ shifts[valid]), 0, 255).astype(np.uint8)

    if has_mask:
        out_lab = np.zeros_like(alb_lab, dtype=np.uint8)
        out_lab[alpha_mask] = corrected
        out_rgb = cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB)
        out_rgb[~alpha_mask] = 0
    else:
        out_lab = corrected.reshape(alb_lab.shape).astype(np.uint8)
        out_rgb = cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB)

    return Image.fromarray(out_rgb)


def protect_dark_details(orig_pil, deglossed_pil, alpha_mask=None, strength=0.85):
    orig = np.array(orig_pil, dtype=np.float32)
    deg = np.array(deglossed_pil, dtype=np.float32)

    orig_gray = cv2.cvtColor(orig.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(
        np.float32
    )
    deg_gray = cv2.cvtColor(deg.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)

    gx = cv2.Sobel(orig_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(orig_gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_orig = np.sqrt(gx**2 + gy**2)

    gx_d = cv2.Sobel(deg_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy_d = cv2.Sobel(deg_gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_deg = np.sqrt(gx_d**2 + gy_d**2)

    lost_edges = np.clip((edge_orig - edge_deg - 25.0) / 50.0, 0.0, 1.0)
    lost_region = cv2.dilate(lost_edges, np.ones((9, 9), np.uint8), iterations=1)
    lost_region = cv2.GaussianBlur(lost_region, (7, 7), 0)

    local_bg = cv2.GaussianBlur(orig_gray, (31, 31), 0)
    local_dark = np.clip((local_bg - orig_gray - 12.0) / 35.0, 0.0, 1.0)

    darker_than_deg = np.clip((deg_gray - orig_gray - 10.0) / 35.0, 0.0, 1.0)

    detail_mask = np.clip(
        lost_region * local_dark * darker_than_deg * strength, 0.0, 1.0
    )
    detail_mask = cv2.GaussianBlur(detail_mask, (3, 3), 0)

    out = deg * (1.0 - detail_mask[:, :, None]) + orig * detail_mask[:, :, None]
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    if alpha_mask is not None and np.any(alpha_mask):
        out_u8[~alpha_mask] = 0

    return Image.fromarray(out_u8)


def match_luminance_to_original(
    orig_pil, albedo_pil, alpha_mask=None, strength=0.8, max_drop=45.0
):
    """
    بتغمّق الـ albedo لو طلع أفتح من الأصل، ومبتفتّحوش أبداً.
    - الصور الغامقة/المشبعة: الفرق قريب من صفر فمفيش تغيير تقريباً.
    - الصور الباهتة: بتتغمق تدريجياً لحد ما تقارب سطوع الأصل.
    اللون (a,b) مبيتغيرش، السطوع (L) بس.
    """
    orig_lab = cv2.cvtColor(np.array(orig_pil), cv2.COLOR_RGB2LAB).astype(np.float32)
    alb_lab = cv2.cvtColor(np.array(albedo_pil), cv2.COLOR_RGB2LAB).astype(np.float32)
    h, w = orig_lab.shape[:2]

    has_mask = alpha_mask is not None and np.any(alpha_mask)
    valid = alpha_mask if has_mask else np.ones((h, w), dtype=bool)
    if int(valid.sum()) < 30:
        return albedo_pil

    L_o = orig_lab[:, :, 0]
    L_a = alb_lab[:, :, 0]

    # 1) تصحيح عام (gamma) بالـ median — للتغميق فقط
    mo = max(float(np.median(L_o[valid])), 1.0)
    ma = max(float(np.median(L_a[valid])), 1.0)
    L_adj = L_a
    if ma > mo + 3.0:
        g = np.log(mo / 255.0) / np.log(ma / 255.0)
        g = float(np.clip(1.0 + (g - 1.0) * strength, 1.0, 1.6))
        L_adj = 255.0 * np.power(np.clip(L_a / 255.0, 0, 1), g)

    # 2) تصحيح محلي ناعم: يرجّع الغمقان اللي اتمسح (ظلال، عمق الشعر)
    wm = valid.astype(np.float32)
    sigma = 10.0
    den = np.maximum(cv2.GaussianBlur(wm, (0, 0), sigma), 1e-3)

    def mblur(x):
        return cv2.GaussianBlur(x * wm, (0, 0), sigma) / den

    delta = mblur(L_o) - mblur(L_adj)
    delta = np.clip(delta, -max_drop, 0.0) * strength  # تغميق بس

    L_final = np.clip(L_adj + delta, 0, 255)

    out_lab = alb_lab.copy()
    out_lab[:, :, 0] = L_final
    out_rgb = cv2.cvtColor(np.clip(out_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    if has_mask:
        out_rgb[~valid] = 0
    return Image.fromarray(out_rgb)


def cleanup_small_regions(label_map, valid_mask, min_area=60):
    out = label_map.copy()
    h, w = out.shape
    kernel = np.ones((5, 5), np.uint8)
    ids = np.unique(out[valid_mask])
    for cid in ids:
        comp_mask = ((out == cid) & valid_mask).astype(np.uint8)
        n, cc, stats, _ = cv2.connectedComponentsWithStats(comp_mask, connectivity=8)
        for comp in range(1, n):
            if stats[comp, cv2.CC_STAT_AREA] >= min_area:
                continue
            x0 = max(0, int(stats[comp, cv2.CC_STAT_LEFT]) - 2)
            y0 = max(0, int(stats[comp, cv2.CC_STAT_TOP]) - 2)
            x1 = min(
                w,
                int(stats[comp, cv2.CC_STAT_LEFT] + stats[comp, cv2.CC_STAT_WIDTH]) + 2,
            )
            y1 = min(
                h,
                int(stats[comp, cv2.CC_STAT_TOP] + stats[comp, cv2.CC_STAT_HEIGHT]) + 2,
            )

            region = cc[y0:y1, x0:x1] == comp
            ring = cv2.dilate(region.astype(np.uint8), kernel) > 0
            ring &= ~region
            ring &= valid_mask[y0:y1, x0:x1]
            neighbors = out[y0:y1, x0:x1][ring]
            if neighbors.size == 0:
                continue
            vals, counts = np.unique(neighbors, return_counts=True)
            out[y0:y1, x0:x1][region] = vals[np.argmax(counts)]
    return out


def smooth_label_boundaries(label_map, valid_mask, orig_gray=None, sigma=5.0):
    ids = np.unique(label_map[valid_mask])
    if len(ids) <= 1:
        return label_map

    h, w = label_map.shape
    scores = np.zeros((len(ids), h, w), dtype=np.float32)

    for idx, cid in enumerate(ids):
        mask = ((label_map == cid) & valid_mask).astype(np.float32)
        scores[idx] = cv2.GaussianBlur(mask, (0, 0), sigma)

    smoothed = ids[np.argmax(scores, axis=0)]

    if orig_gray is not None:
        gx = cv2.Sobel(orig_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(orig_gray, cv2.CV_32F, 0, 1, ksize=3)
        edge = np.sqrt(gx**2 + gy**2)
        sharp_edge = (
            cv2.dilate((edge > 35.0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        )
        smoothed[sharp_edge] = label_map[sharp_edge]

    out = label_map.copy()
    out[valid_mask] = smoothed[valid_mask]
    return out


def match_palette_to_original(flat_pil, orig_pil, alpha_mask=None):
    flat_rgb = np.array(flat_pil)
    orig_lab = cv2.cvtColor(np.array(orig_pil), cv2.COLOR_RGB2LAB).astype(np.float32)

    h, w = flat_rgb.shape[:2]
    valid = (
        alpha_mask
        if (alpha_mask is not None and np.any(alpha_mask))
        else np.ones((h, w), dtype=bool)
    )

    packed = (
        (flat_rgb[:, :, 0].astype(np.uint32) << 16)
        | (flat_rgb[:, :, 1].astype(np.uint32) << 8)
        | flat_rgb[:, :, 2].astype(np.uint32)
    )
    uniq_colors, inverse = np.unique(packed, return_inverse=True)
    inverse = inverse.reshape(h, w)

    out_lab = np.zeros((h, w, 3), dtype=np.float32)
    for idx in range(len(uniq_colors)):
        region = (inverse == idx) & valid
        if np.sum(region) < 20:
            continue
        pix = orig_lab[region]
        med = np.median(pix, axis=0)
        out_lab[region] = med

    out_lab = np.clip(out_lab, 0, 255).astype(np.uint8)
    out_rgb = cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB)
    out_rgb[~valid] = 0
    untouched = valid & (np.all(out_lab == 0, axis=2))
    out_rgb[untouched] = flat_rgb[untouched]
    return Image.fromarray(out_rgb)


def quantize_flat_colors(pil_img, alpha_mask=None, n_colors=5):
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    has_mask = alpha_mask is not None and np.any(alpha_mask)
    if has_mask:
        img_bgr = fill_transparent_border(img_bgr, alpha_mask, iters=8)

    smooth = cv2.bilateralFilter(img_bgr, d=9, sigmaColor=35, sigmaSpace=35)
    smooth = cv2.bilateralFilter(smooth, d=9, sigmaColor=35, sigmaSpace=35)

    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)
    pixels = (
        lab[alpha_mask].reshape((-1, 3)).astype(np.float32)
        if has_mask
        else lab.reshape((-1, 3)).astype(np.float32)
    )

    feat = pixels.copy()
    feat[:, 0] *= 0.5
    feat = np.ascontiguousarray(feat)

    k = min(n_colors + 4, len(pixels))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    with _INFER_LOCK:
        cv2.setRNGSeed(42)
        _, labels, _ = cv2.kmeans(feat, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    labels_flat = labels.flatten()

    DARK_L = 100.0
    CHROMA_MIN = 15.0

    def get_centers():
        ids = np.unique(labels_flat)
        return {int(i): np.median(pixels[labels_flat == i], axis=0) for i in ids}

    def hue_deg(c):
        return np.degrees(np.arctan2(c[2] - 128.0, c[1] - 128.0))

    def chroma(c):
        return float(np.hypot(c[1] - 128.0, c[2] - 128.0))

    def hue_diff(a, b):
        d = abs(hue_deg(a) - hue_deg(b)) % 360.0
        return min(d, 360.0 - d)

    def mergeable(a, b):
        if (a[0] < DARK_L) != (b[0] < DARK_L):
            return False
        ca, cb = chroma(a), chroma(b)
        if ca > CHROMA_MIN and cb > CHROMA_MIN:
            return hue_diff(a, b) < 22.0 and abs(a[0] - b[0]) < 75.0
        if ca <= CHROMA_MIN and cb <= CHROMA_MIN:
            return abs(a[0] - b[0]) < 40.0
        return False

    def merge(i, j):
        if np.sum(labels_flat == i) >= np.sum(labels_flat == j):
            labels_flat[labels_flat == j] = i
        else:
            labels_flat[labels_flat == i] = j

    changed = True
    while changed:
        changed = False
        centers = get_centers()
        ids = list(centers.keys())
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                if mergeable(centers[ids[x]], centers[ids[y]]):
                    merge(ids[x], ids[y])
                    changed = True
                    break
            if changed:
                break

    while True:
        centers = get_centers()
        ids = list(centers.keys())
        if len(ids) <= n_colors:
            break
        best, best_d = None, 1e18
        for x in range(len(ids)):
            for y in range(x + 1, len(ids)):
                a, b = centers[ids[x]], centers[ids[y]]
                d = np.hypot(a[1] - b[1], a[2] - b[2]) + 0.5 * abs(a[0] - b[0])
                if (a[0] < DARK_L) != (b[0] < DARK_L):
                    d += 1000.0
                if d < best_d:
                    best_d, best = d, (ids[x], ids[y])
        merge(*best)

    centers = get_centers()
    palette = np.zeros((k, 3), dtype=np.uint8)
    for i, c in centers.items():
        palette[i] = np.clip(c, 0, 255).astype(np.uint8)

    h, w = lab.shape[:2]
    label_map = np.full((h, w), -1, dtype=np.int32)
    if has_mask:
        label_map[alpha_mask] = labels_flat
        valid = alpha_mask
    else:
        label_map = labels_flat.reshape(h, w).astype(np.int32)
        valid = np.ones((h, w), dtype=bool)

    label_map = cleanup_small_regions(label_map, valid, min_area=60)
    orig_gray = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)
    label_map = smooth_label_boundaries(
        label_map, valid, orig_gray=orig_gray, sigma=5.0
    )
    label_map[~valid] = 0

    out_lab = palette[label_map]
    out_rgb = cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB)
    if has_mask:
        out_rgb[~alpha_mask] = 0

    return Image.fromarray(out_rgb)


def auto_choose_stage(albedo_pil, flat_pil, alpha_mask=None):
    g_alb = cv2.cvtColor(np.array(albedo_pil), cv2.COLOR_RGB2GRAY)
    g_f5 = cv2.cvtColor(np.array(flat_pil), cv2.COLOR_RGB2GRAY)

    if alpha_mask is not None and np.any(alpha_mask):
        inner_mask = (
            cv2.erode(alpha_mask.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
        )
    else:
        inner_mask = np.ones(g_alb.shape, dtype=bool)
        inner_mask[:8, :] = inner_mask[-8:, :] = inner_mask[:, :8] = inner_mask[
            :, -8:
        ] = False

    if not np.any(inner_mask):
        inner_mask = np.ones(g_alb.shape, dtype=bool)

    def grad_mag(gray):
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return np.sqrt(gx**2 + gy**2)

    mag_alb = grad_mag(g_alb)
    mag_f5 = grad_mag(g_f5)

    detail_density = float(np.mean(mag_alb[inner_mask] > 40))
    lost_details = float(
        np.mean((mag_alb[inner_mask] > 45) & (mag_f5[inner_mask] < 20))
    )

    if detail_density < 0.16 and lost_details < 0.085:
        return flat_pil, "FLAT"
    return albedo_pil, "NO GLOSS"


def is_clean_2d_graphic(pil_img, alpha_mask=None):
    rgb = np.array(pil_img, dtype=np.float32)
    h, w = rgb.shape[:2]
    valid = (
        alpha_mask
        if (alpha_mask is not None and np.any(alpha_mask))
        else np.ones((h, w), dtype=bool)
    )

    gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.sqrt(gx**2 + gy**2)

    inner = cv2.erode(valid.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    if np.sum(inner) < 200:
        return False

    edge_ratio = float(np.mean(edge[inner] > 30.0))
    if edge_ratio > 0.12:
        return False

    sharp = cv2.dilate((edge > 30.0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    smooth_zone = inner & (~sharp)
    if np.sum(smooth_zone) < 200:
        return False

    blurred = cv2.GaussianBlur(rgb, (5, 5), 0)
    hf = np.mean(np.abs(rgb - blurred), axis=2)
    hf_mean = float(np.mean(hf[smooth_zone]))
    hf_p90 = float(np.percentile(hf[smooth_zone], 90))

    return (hf_mean < 1.5) and (hf_p90 < 3.0)


def run_degloss_pipeline(
    pil_rgba: Image.Image,
    n_colors: int = 5,
    true_colors: bool = True,
    mode: str = "auto",
) -> tuple[Image.Image, str]:
    rgba = pil_rgba.convert("RGBA")
    arr_a = np.array(rgba)[:, :, 3]
    has_alpha = int(arr_a.min()) < 250

    if has_alpha:
        sq_rgba, crop_box, side = pad_to_square(rgba, fill_color=(0, 0, 0, 0))
        sq_rgba_512 = sq_rgba.resize((512, 512), Image.LANCZOS)
        alpha_512 = sq_rgba_512.split()[3]
        alpha_mask_512 = np.array(alpha_512) > 30

        model_in_512 = Image.new("RGB", (512, 512), (128, 128, 128))
        model_in_512.paste(sq_rgba_512, mask=alpha_512)

        orig_512 = Image.new("RGB", (512, 512), (0, 0, 0))
        orig_512.paste(sq_rgba_512, mask=alpha_512)
    else:
        rgb = rgba.convert("RGB")
        sq_rgb, crop_box, side = pad_to_square(rgb, fill_color=(128, 128, 128))
        model_in_512 = sq_rgb.resize((512, 512), Image.LANCZOS)
        orig_512 = model_in_512
        alpha_512 = None
        alpha_mask_512 = None

    use_direct = False
    if mode != "no_gloss" and is_clean_2d_graphic(orig_512, alpha_mask=alpha_mask_512):
        flat_direct = quantize_flat_colors(
            orig_512, alpha_mask=alpha_mask_512, n_colors=n_colors
        )
        if true_colors:
            flat_direct = match_palette_to_original(
                flat_direct, orig_512, alpha_mask=alpha_mask_512
            )

        if mode == "flat":
            final_512, stage_label = flat_direct, f"DIRECT -> {n_colors} FLAT"
            use_direct = True
        else:
            _, auto_choice = auto_choose_stage(
                orig_512, flat_direct, alpha_mask=alpha_mask_512
            )
            if auto_choice == "FLAT":
                final_512, stage_label = flat_direct, f"DIRECT -> {n_colors} FLAT"
                use_direct = True

    if not use_direct:
        albedo_raw_512 = run_onnx_degloss(model_in_512)

        if true_colors:
            no_gloss_512 = restore_original_palette(
                orig_512, albedo_raw_512, alpha_mask=alpha_mask_512
            )
        else:
            no_gloss_512 = albedo_raw_512
            if alpha_mask_512 is not None:
                arr = np.array(no_gloss_512)
                arr[~alpha_mask_512] = 0
                no_gloss_512 = Image.fromarray(arr)

        no_gloss_512 = protect_dark_details(
            orig_512, no_gloss_512, alpha_mask=alpha_mask_512
        )

        if mode == "no_gloss":
            final_512, stage_label = (
                match_luminance_to_original(
                    orig_512, no_gloss_512, alpha_mask=alpha_mask_512
                ),
                "NO GLOSS",
            )
        else:
            flat_512 = quantize_flat_colors(
                no_gloss_512, alpha_mask=alpha_mask_512, n_colors=n_colors
            )
            if true_colors:
                flat_512 = match_palette_to_original(
                    flat_512, orig_512, alpha_mask=alpha_mask_512
                )

            if mode == "flat":
                final_512, stage_label = flat_512, f"{n_colors} FLAT"
            else:
                auto_img, auto_choice = auto_choose_stage(
                    no_gloss_512, flat_512, alpha_mask=alpha_mask_512
                )
                if auto_choice == "FLAT":
                    final_512, stage_label = auto_img, f"AUTO -> {n_colors} FLAT"
                else:
                    final_512 = match_luminance_to_original(
                        orig_512, auto_img, alpha_mask=alpha_mask_512
                    )
                    stage_label = "AUTO -> NO GLOSS"

    scale = 512.0 / side
    c_box_512 = (
        int(round(crop_box[0] * scale)),
        int(round(crop_box[1] * scale)),
        max(int(round(crop_box[0] * scale)) + 1, int(round(crop_box[2] * scale))),
        max(int(round(crop_box[1] * scale)) + 1, int(round(crop_box[3] * scale))),
    )

    out_rgb = final_512.crop(c_box_512)
    if alpha_512 is not None:
        out_rgba = out_rgb.convert("RGBA")
        out_rgba.putalpha(alpha_512.crop(c_box_512))
        return out_rgba, stage_label
    return out_rgb.convert("RGBA"), stage_label


# ═══════════════════════════════════════════════════════════════
# المرحلة الثانية: محرك التطريز (دقة عالية + تبديل فوري Flat ↔ Raised)
# ═══════════════════════════════════════════════════════════════
def hex_to_rgb(hex_color: str, default=(255, 255, 255)) -> tuple:
    try:
        h = hex_color.lstrip("#")
        return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))
    except Exception:
        return default


def odd(n: int, lo: int = 3) -> int:
    n = max(lo, int(round(n)))
    return n if n % 2 == 1 else n + 1


def resize_rgba(rgba: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    h, w = rgba.shape[:2]
    interp = cv2.INTER_AREA if (new_w * new_h) < (w * h) else cv2.INTER_CUBIC
    a = rgba[:, :, 3].astype(np.float32) * (1.0 / 255.0)
    rgb = rgba[:, :, :3].astype(np.float32) * a[:, :, None]
    rgb = cv2.resize(rgb, (new_w, new_h), interpolation=interp)
    a = np.clip(cv2.resize(a, (new_w, new_h), interpolation=interp), 0.0, 1.0)
    rgb = rgb / np.maximum(a[:, :, None], 1e-4)
    rgb[a < (1.0 / 255.0)] = 0
    return np.dstack(
        [
            np.clip(rgb, 0, 255),
            np.clip(a * 255.0, 0, 255),
        ]
    ).astype(np.uint8)


def masked_blur(img: np.ndarray, a: np.ndarray, sigma: float) -> np.ndarray:
    img = img.astype(np.float32)
    num = cv2.GaussianBlur(img * a[:, :, None], (0, 0), sigma)
    if num.ndim == 2:
        num = num[:, :, None]
    den = cv2.GaussianBlur(a, (0, 0), sigma)
    return num / np.maximum(den[:, :, None], 1e-3)


def estimate_stroke_px(alpha: np.ndarray) -> float:
    binary = (alpha > 128).astype(np.uint8)
    if binary.sum() == 0:
        return 0.0
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
    half = np.percentile(dist[dist > 0], 90)
    return float(2.0 * half)


def convert_to_outline(rgba: np.ndarray) -> np.ndarray:
    alpha = rgba[:, :, 3]
    binary = (alpha > 40).astype(np.uint8) * 255
    t = odd(OUTLINE_MM * PX_PER_MM)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (t, t))
    eroded = cv2.erode(binary, k, iterations=1)
    ring = cv2.subtract(binary, eroded)
    ring = cv2.GaussianBlur(ring, (3, 3), 0)
    out = rgba.copy()
    out[:, :, 3] = np.minimum(alpha, ring)
    return out


def wrap_as_patch(rgba: np.ndarray, bg_hex: str, border_hex: str) -> np.ndarray:
    extra_pad = max(24, int(round(54 * RES_RATIO)))
    padded = cv2.copyMakeBorder(
        rgba,
        extra_pad,
        extra_pad,
        extra_pad,
        extra_pad,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0, 0),
    )
    alpha = (padded[:, :, 3] > 25).astype(np.uint8) * 255

    kb = odd(45 * RES_RATIO, lo=15)
    k_base = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kb, kb))
    base_mask = cv2.dilate(alpha, k_base, iterations=1)
    base_mask = cv2.morphologyEx(base_mask, cv2.MORPH_CLOSE, k_base)
    bl = odd(15 * RES_RATIO, lo=5)
    base_mask = cv2.GaussianBlur(base_mask, (bl, bl), 0)
    _, base_bin = cv2.threshold(base_mask, 120, 255, cv2.THRESH_BINARY)

    kbr = odd(23 * RES_RATIO, lo=9)
    k_border = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kbr, kbr))
    inner_bin = cv2.erode(base_bin, k_border, iterations=1)
    border_ring = cv2.subtract(base_bin, inner_bin)

    bg_rgb = hex_to_rgb(bg_hex, (255, 255, 255))
    border_rgb = hex_to_rgb(border_hex, (17, 24, 39))

    canvas = np.zeros_like(padded)
    canvas[base_bin > 0, :3] = bg_rgb
    canvas[base_bin > 0, 3] = 255
    canvas[border_ring > 0, :3] = border_rgb

    fg_a = padded[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    canvas[:, :, :3] = np.clip(
        padded[:, :, :3].astype(np.float32) * fg_a
        + canvas[:, :, :3].astype(np.float32) * (1.0 - fg_a),
        0,
        255,
    ).astype(np.uint8)
    canvas[:, :, 3] = np.maximum(canvas[:, :, 3], padded[:, :, 3])
    return canvas


def transfer_color_from_input(
    out_rgb: np.ndarray, src_rgb: np.ndarray, a: np.ndarray, strength: float
) -> np.ndarray:
    if strength <= 0:
        return out_rgb
    sigma = max(1.0, COLOR_SIGMA_MM * PX_PER_MM)
    low_in = masked_blur(src_rgb, a, sigma)
    low_out = masked_blur(out_rgb, a, sigma)
    res = out_rgb.astype(np.float32) + strength * (low_in - low_out)
    return np.clip(res, 0, 255).astype(np.uint8)


def compute_light_k(rgb: np.ndarray, a: np.ndarray) -> np.ndarray:
    gray = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    sigma = max(1.0, COLOR_SIGMA_MM * PX_PER_MM)
    lum = masked_blur(gray[:, :, None], a, sigma)[:, :, 0]
    k = np.clip(LIGHT_TARGET / np.maximum(lum, 1.0), LIGHT_K_MIN, 1.0)
    return k[:, :, None].astype(np.float32)


def defringe(rgb, alpha, band=DEFRINGE_PX):
    core = (alpha > 0.95).astype(np.uint8)
    core = cv2.erode(
        core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))
    )
    core_f = core.astype(np.float32)
    sigma = band * 0.8 + 1.0
    fill = masked_blur(rgb, core_f, sigma)
    valid = cv2.GaussianBlur(core_f, (0, 0), sigma) > 0.02

    gray = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    protect = (gray < 90) & (alpha > 0.4)

    use_fill = (core_f < 0.5) & valid & ~protect
    out = np.where(use_fill[:, :, None], fill, rgb.astype(np.float32))
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_3d_puff_shading(
    rgb: np.ndarray,
    mask_f: np.ndarray,
    stroke_px: float = 100.0,
    strength: float = 1.0,
) -> np.ndarray:
    binary = (mask_f > 0.3).astype(np.uint8)
    if not np.any(binary):
        return rgb

    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    max_d = max(float(dist.max()), 1.0)
    cap = min(max_d, max(22.0, 0.55 * stroke_px))

    t = np.clip(dist / cap, 0.0, 1.0)
    height = np.sqrt(np.clip(2.0 * t - t * t, 0.0, 1.0))

    blur_sigma = float(np.clip(cap * 0.08, 2.0, 14.0))
    height = cv2.GaussianBlur(height, (0, 0), blur_sigma)

    gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3) / 8.0

    elevation = 0.58 * strength
    dz_dx = gx * cap * elevation
    dz_dy = gy * cap * elevation

    nx = -dz_dx
    ny = -dz_dy
    inv_norm = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
    nx *= inv_norm
    ny *= inv_norm
    nz = inv_norm

    light_dir = np.array([-0.55, -0.60, 0.58], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    ndotl = nx * light_dir[0] + ny * light_dir[1] + nz * light_dir[2]
    diff = ndotl - light_dir[2]

    half_vec = light_dir + np.array([0.0, 0.0, 1.0], dtype=np.float32)
    half_vec /= np.linalg.norm(half_vec)
    ndoth = np.clip(nx * half_vec[0] + ny * half_vec[1] + nz * half_vec[2], 0.0, 1.0)
    h_clip = np.clip(height, 0.0, 1.0)
    spec = np.power(ndoth, 10.0) * h_clip

    ao = 1.0 - 0.18 * strength * ((1.0 - h_clip) ** 2)

    shade_mult = (
        1.0 + np.clip(diff * 0.78 * strength, -0.36 * strength, 0.36 * strength)
    ) * ao

    f = rgb.astype(np.float32)
    shaded = f * shade_mult[:, :, None] + (spec * 38.0 * strength)[:, :, None]

    w = np.clip(mask_f, 0.0, 1.0)[:, :, None]
    out = shaded * w + f * (1.0 - w)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_metallic_effect(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    merged = cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2RGB).astype(np.float32)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) * (1.0 / 255.0)
    highlights = np.power(np.clip((gray - 0.55) / 0.45, 0.0, 1.0), 1.8) * 65.0
    merged = merged * 1.06 + highlights[:, :, None]
    return np.clip(merged, 0, 255).astype(np.uint8)


def apply_thread_relief(
    rgb: np.ndarray, a: np.ndarray, relief=1.0, sheen=1.0
) -> np.ndarray:
    f = rgb.astype(np.float32)
    gray = f @ np.array([0.299, 0.587, 0.114], np.float32)

    hf = gray - cv2.GaussianBlur(gray, (0, 0), 2.5)
    h = cv2.GaussianBlur(hf, (0, 0), 0.7)

    gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3)

    shade = np.clip((-gx * 0.7 - gy * 0.7) * 0.035 * relief, -0.25, 0.25)

    s = 3.0
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), s)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), s)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), s)
    theta_grad = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    theta_stitch = theta_grad + np.pi / 2

    light_angle = np.deg2rad(-45)
    sheen_map = np.abs(np.cos(theta_stitch - light_angle)) ** 4
    sheen_map = cv2.GaussianBlur(sheen_map.astype(np.float32), (0, 0), 2.0)

    lum01 = np.clip(gray * (1.0 / 255.0), 0, 1)
    spec = sheen_map * (0.35 + 0.65 * lum01) * 22.0 * sheen

    out = f * (1.0 + shade[:, :, None]) + spec[:, :, None]
    out = np.clip(out, 0, 255)

    w = a[:, :, None]
    return (out * w + f * (1 - w)).astype(np.uint8)


def render_cross_stitch(rgba: np.ndarray, has_transparency: bool) -> np.ndarray:
    cell = max(7, int(round(CROSS_CELL_MM * PX_PER_MM)))
    h, w = rgba.shape[:2]
    gw, gh = max(1, w // cell), max(1, h // cell)
    grid = resize_rgba(rgba, gw, gh)
    active = grid[:, :, 3] >= 128
    colors = ((grid[:, :, :3].astype(np.int32) // 16) * 16 + 8).astype(np.float32)

    H, W = gh * cell, gw * cell
    if has_transparency:
        canvas = np.zeros((H, W, 3), np.uint8)
        alpha = np.zeros((H, W), np.uint8)
    else:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        weave = (
            1.0
            + 0.03 * np.sin(2 * np.pi * xx / (cell / 2))
            + 0.03 * np.sin(2 * np.pi * yy / (cell / 2))
        )
        base = np.array([242, 238, 228], np.float32)
        canvas = np.clip(base[None, None, :] * weave[:, :, None], 0, 255).astype(
            np.uint8
        )
        alpha = np.full((H, W), 255, np.uint8)

    rng = np.random.default_rng(7)
    t = max(3, int(cell * 0.34))
    inset = max(1, int(cell * 0.12))
    cells = list(zip(*np.nonzero(active)))
    jitter = rng.uniform(0.94, 1.06, len(cells))

    for diag in (0, 1):
        for (gy, gx), j in zip(cells, jitter):
            x0, y0 = gx * cell, gy * cell
            if diag == 0:
                p1, p2 = (x0 + inset, y0 + cell - inset), (
                    x0 + cell - inset,
                    y0 + inset,
                )
            else:
                p1, p2 = (x0 + inset, y0 + inset), (
                    x0 + cell - inset,
                    y0 + cell - inset,
                )
            c = np.clip(colors[gy, gx] * j, 0, 255)
            layers = (
                (tuple(int(v) for v in c * 0.62), t, 0),
                (tuple(int(v) for v in c), max(2, int(t * 0.72)), 0),
                (
                    tuple(int(v) for v in np.clip(c * 1.22 + 14, 0, 255)),
                    max(1, int(t * 0.26)),
                    -1,
                ),
            )
            for col, th, off in layers:
                a, b = (p1[0] + off, p1[1] + off), (p2[0] + off, p2[1] + off)
                cv2.line(canvas, a, b, col, th, cv2.LINE_AA)
                if th >= 3:
                    cv2.circle(canvas, a, th // 2, col, -1, cv2.LINE_AA)
                    cv2.circle(canvas, b, th // 2, col, -1, cv2.LINE_AA)
            if has_transparency:
                cv2.line(alpha, p1, p2, 255, t, cv2.LINE_AA)
                cv2.circle(alpha, p1, t // 2, 255, -1, cv2.LINE_AA)
                cv2.circle(alpha, p2, t // 2, 255, -1, cv2.LINE_AA)

    return np.dstack([canvas, alpha])


def build_applique_layers(rgba: np.ndarray, border_hex: str):
    b = odd(APPLIQUE_BORDER_MM * PX_PER_MM)
    half = b // 2
    m = half + 4
    rgba = cv2.copyMakeBorder(rgba, m, m, m, m, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    a = (rgba[:, :, 3] > 25).astype(np.uint8) * 255
    a = cv2.morphologyEx(
        a, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (b, b))
    ring = cv2.subtract(cv2.dilate(a, k), cv2.erode(a, k))
    ring = cv2.GaussianBlur(ring, (3, 3), 0)

    border_rgb = hex_to_rgb(border_hex, (17, 24, 39))
    ring_rgba = np.zeros_like(rgba)
    ring_rgba[:, :, :3] = border_rgb
    ring_rgba[:, :, 3] = ring

    H, W = a.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    period = max(4.0, 0.45 * PX_PER_MM)
    twill = np.sin((xx + yy) * 2 * np.pi / period)
    grain = cv2.GaussianBlur(
        np.random.default_rng(3).normal(0, 1, (H, W)).astype(np.float32), (0, 0), 0.8
    )
    tex = 1.0 + 0.05 * twill + 0.04 * grain
    fill_rgb = np.clip(
        rgba[:, :, :3].astype(np.float32) * tex[:, :, None], 0, 255
    ).astype(np.uint8)
    fill_rgba = np.dstack([fill_rgb, cv2.GaussianBlur(a, (3, 3), 0)])
    return fill_rgba, ring_rgba


def compute_embroidery_base(
    pil_rgba: Image.Image,
    design_mm: float = DEFAULT_DESIGN_MM,
    style: str = "classic",
    patch_bg: str = "#ffffff",
    patch_border: str = "#111827",
) -> tuple[dict, float]:
    """المرحلة المشتركة بين Flat و Raised — تُحفظ في الكاش"""
    rgba = np.array(pil_rgba.convert("RGBA"))
    has_transparency = int(rgba[:, :, 3].min()) < 250

    if has_transparency:
        ys, xs = np.where(rgba[:, :, 3] > 10)
        if len(xs) > 0 and len(ys) > 0:
            rgba = rgba[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

    design_mm = float(np.clip(design_mm, MIN_DESIGN_MM, MAX_DESIGN_MM))
    target = design_mm * PX_PER_MM
    if style == "applique" and not has_transparency:
        style = "classic"
    if style == "patch" and has_transparency:
        target -= PATCH_GROW_PX
    elif style == "applique":
        target -= APPLIQUE_GROW_PX

    h0, w0 = rgba.shape[:2]
    scale = target / max(h0, w0)
    if abs(scale - 1.0) > 0.02:
        rgba = resize_rgba(
            rgba, max(16, int(round(w0 * scale))), max(16, int(round(h0 * scale)))
        )

    if style == "outline" and has_transparency:
        rgba = convert_to_outline(rgba)
    elif style == "patch" and has_transparency:
        rgba = wrap_as_patch(rgba, patch_bg, patch_border)
    elif style == "cross":
        rgba = render_cross_stitch(rgba, has_transparency)

    fill_rgba = None
    if style == "applique":
        fill_rgba, rgba = build_applique_layers(rgba, patch_border)

    stroke_px = (
        estimate_stroke_px(rgba[:, :, 3])
        if has_transparency
        else float(min(rgba.shape[:2]))
    )

    pad = 24
    h, w = rgba.shape[0] + 2 * pad, rgba.shape[1] + 2 * pad
    pad_b = (4 - h % 4) % 4
    pad_r = (4 - w % 4) % 4

    def _pad(arr):
        arr = cv2.copyMakeBorder(
            arr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0)
        )
        if pad_b or pad_r:
            arr = cv2.copyMakeBorder(
                arr, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0)
            )
        return arr

    rgba_padded = _pad(rgba)
    a_norm = rgba_padded[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)

    k_map = None
    rgb_model_in = rgba_padded[:, :, :3].astype(np.float32)
    if style != "cross":
        wa = a_norm[:, :, 0] if has_transparency else np.ones_like(a_norm[:, :, 0])
        k_map = compute_light_k(rgba_padded[:, :, :3], wa)
        rgb_model_in = rgb_model_in * k_map

    rgb_on_bg = rgb_model_in * a_norm + BG_RGB.astype(np.float32) * (1.0 - a_norm)
    rgb_on_bg = np.clip(rgb_on_bg, 0, 255).astype(np.uint8)

    t_onnx = time.time()
    if style == "cross":
        out_rgb = rgba_padded[:, :, :3].copy()
    else:
        inp = np.ascontiguousarray(
            rgb_on_bg.astype(np.float32).transpose(2, 0, 1)[None, ...] * (1.0 / 255.0)
        )
        with _INFER_LOCK:
            out = EMB_SESSION.run(["output"], {"input": inp})[0][0]
        out_rgb = (np.clip(out.transpose(1, 2, 0), 0.0, 1.0) * 255.0).astype(np.uint8)

        blur = cv2.GaussianBlur(out_rgb, (0, 0), 0.8)
        out_rgb = cv2.addWeighted(out_rgb, 1.08, blur, -0.08, 0)
    onnx_sec = time.time() - t_onnx

    orig_a = rgba_padded[:, :, 3].astype(np.float32) * (1.0 / 255.0)
    if style not in ("metallic", "cross"):
        weight_a = orig_a if has_transparency else np.ones_like(orig_a)
        src = rgb_model_in if has_transparency else rgb_on_bg
        out_rgb = transfer_color_from_input(out_rgb, src, weight_a, COLOR_FIDELITY)

    if k_map is not None:
        out_rgb = np.clip(out_rgb.astype(np.float32) / k_map, 0, 255).astype(np.uint8)

    if style != "cross":
        relief_a = orig_a if has_transparency else np.ones_like(orig_a)
        out_rgb = apply_thread_relief(out_rgb, relief_a, relief=1.0, sheen=1.0)

    if style == "applique":
        fill_p = _pad(fill_rgba)
        fill_a = fill_p[:, :, 3].astype(np.float32) * (1.0 / 255.0)
        ring_a = orig_a
        out_rgb = np.clip(
            out_rgb.astype(np.float32) * ring_a[:, :, None]
            + fill_p[:, :, :3].astype(np.float32) * (1.0 - ring_a[:, :, None]),
            0,
            255,
        ).astype(np.uint8)
        orig_a = np.maximum(ring_a, fill_a)

    fg_a = None
    if has_transparency:
        hh, ww = orig_a.shape
        if style == "cross":
            wavy_a = orig_a
        else:
            grid_y, grid_x = np.mgrid[0:hh, 0:ww].astype(np.float32)
            wave_x = np.sin(grid_y * 0.75) * 0.85
            wave_y = np.sin(grid_x * 0.75) * 0.85
            wavy_a = cv2.remap(
                orig_a,
                grid_x + wave_x,
                grid_y + wave_y,
                cv2.INTER_LINEAR,
                borderValue=0.0,
            )
        fg_a = np.clip((wavy_a - 0.18) / 0.72, 0.0, 1.0)
        if style != "cross":
            fg_a = cv2.erode(fg_a, np.ones((3, 3), np.uint8))

    return (
        {
            "base_rgb": out_rgb,
            "orig_a": orig_a,
            "fg_a": fg_a,
            "stroke_px": stroke_px,
            "has_transparency": has_transparency,
            "effective_style": style,
            "pad": pad,
            "h": h,
            "w": w,
            "pad_b": pad_b,
            "pad_r": pad_r,
        },
        onnx_sec,
    )


def finish_embroidery_from_base(
    base_data: dict,
    relief: str = "flat",
    with_shadow: bool = True,
) -> Image.Image:
    """المرحلة الفورية — تطبق Flat أو Raised والظل فقط"""
    is_raised = relief == "raised"
    style = base_data["effective_style"]
    out_rgb = base_data["base_rgb"].copy()
    orig_a = base_data["orig_a"]
    stroke_px = base_data["stroke_px"]
    has_transparency = base_data["has_transparency"]
    pad = base_data["pad"]
    h = base_data["h"]
    w = base_data["w"]
    pad_b = base_data["pad_b"]
    pad_r = base_data["pad_r"]

    if style != "cross":
        if is_raised and style == "puff":
            out_rgb = apply_3d_puff_shading(out_rgb, orig_a, stroke_px, strength=1.25)
        elif is_raised or style == "puff":
            out_rgb = apply_3d_puff_shading(out_rgb, orig_a, stroke_px, strength=1.0)

    if style == "metallic":
        out_rgb = apply_metallic_effect(out_rgb)

    if not has_transparency:
        res = out_rgb[pad : h - pad, pad : w - pad]
        return Image.fromarray(res, mode="RGB")

    if style != "cross":
        out_rgb = defringe(out_rgb, orig_a)

    fg_a = base_data["fg_a"]
    hh, ww = fg_a.shape
    fg_a_3d = fg_a[:, :, None]

    if with_shadow:
        if style == "puff":
            sh_dx, sh_dy, sh_blur, sh_op = 5.5, 7.5, 17, 0.65
        elif is_raised:
            sh_dx, sh_dy, sh_blur, sh_op = 4.5, 6.0, 15, 0.58
        elif style in ("patch", "applique"):
            sh_dx, sh_dy, sh_blur, sh_op = 3.5, 4.5, 13, 0.52
        else:
            sh_dx, sh_dy, sh_blur, sh_op = 2.5, 3.5, 11, 0.42

        sh_dx *= RES_RATIO
        sh_dy *= RES_RATIO
        sh_blur = odd(sh_blur * RES_RATIO, lo=5)

        M_shift = np.float32([[1, 0, sh_dx], [0, 1, sh_dy]])
        sh_mask = cv2.warpAffine(fg_a, M_shift, (ww, hh), borderValue=0.0)
        sh_a = np.clip(
            cv2.GaussianBlur(sh_mask, (sh_blur, sh_blur), 0) * sh_op, 0.0, 1.0
        )[:, :, None]
        final_a = fg_a_3d + sh_a * (1.0 - fg_a_3d)
    else:
        final_a = fg_a_3d

    final_rgb = (out_rgb.astype(np.float32) * fg_a_3d) / np.maximum(final_a, 1e-5)

    result_rgba = np.dstack(
        [
            np.clip(final_rgb, 0, 255).astype(np.uint8),
            np.clip(final_a[:, :, 0] * 255.0, 0, 255).astype(np.uint8),
        ]
    )

    if pad_b:
        result_rgba = result_rgba[:-pad_b, :]
    if pad_r:
        result_rgba = result_rgba[:, :-pad_r]

    return Image.fromarray(result_rgba, mode="RGBA")


# ───────────────────────── الـ API ─────────────────────────
@app.get("/")
def home():
    return {"status": "Unified De-Gloss + Embroidery ONNX Engine Ready"}


@app.get("/ui")
def ui_page():
    if not HTML_FILE.exists():
        raise HTTPException(
            status_code=404, detail="index.html غير موجود بجانب السيرفر"
        )
    return FileResponse(HTML_FILE)


@app.post("/embroidery")
def apply_embroidery(
    file: UploadFile = File(...),
    style: str = Form("classic"),
    relief: str = Form("flat"),  # flat | raised
    patch_bg: str = Form("#ffffff"),
    patch_border: str = Form("#111827"),
    design_mm: float = Form(DEFAULT_DESIGN_MM),
    with_shadow: bool = Form(True),
    is_text: bool = Form(False),
    degloss_enabled: bool = Form(True),
    degloss_mode: str = Form("auto"),  # auto | flat | no_gloss
    n_colors: int = Form(5),
    true_colors: bool = Form(True),
    x_internal_secret: str = Header(None),
):
    if (
        REQUIRE_SECRET_LOCAL
        and INTERNAL_SECRET
        and x_internal_secret != INTERNAL_SECRET
    ):
        raise HTTPException(status_code=401, detail="Unauthorized")

    if style not in VALID_STYLES:
        raise HTTPException(status_code=400, detail=f"style غير مدعوم: {style}")
    if relief not in VALID_RELIEFS:
        raise HTTPException(status_code=400, detail=f"relief غير مدعوم: {relief}")

    try:
        t0 = time.time()
        contents = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(contents) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="الصورة كبيرة (الحد 15MB)")

        img_hash = hashlib.sha256(contents).hexdigest()
        clamped_colors = max(2, min(12, n_colors))
        clamped_mm = round(float(np.clip(design_mm, MIN_DESIGN_MM, MAX_DESIGN_MM)), 2)

        degloss_key = (
            img_hash,
            is_text,
            degloss_enabled,
            degloss_mode,
            clamped_colors,
            true_colors,
        )
        base_key = (degloss_key, clamped_mm, style, patch_bg, patch_border)

        cache_hit = "none"
        degloss_sec = 0.0
        emb_onnx_sec = 0.0
        cached_base = _BASE_EMB_CACHE.get(base_key)

        if cached_base is not None:
            base_data, degloss_stage = cached_base
            cache_hit = "base"
        else:
            cached_degloss = _DEGLOSS_CACHE.get(degloss_key)
            if cached_degloss is not None:
                img, degloss_stage = cached_degloss
                cache_hit = "degloss"
            else:
                t_dg = time.time()
                img = Image.open(io.BytesIO(contents))
                img = ImageOps.exif_transpose(img)
                img = img.convert("RGBA")

                degloss_stage = "SKIPPED (TEXT)" if is_text else "OFF"
                if (not is_text) and degloss_enabled:
                    img, degloss_stage = run_degloss_pipeline(
                        img,
                        n_colors=clamped_colors,
                        true_colors=true_colors,
                        mode=degloss_mode,
                    )
                degloss_sec = time.time() - t_dg
                _DEGLOSS_CACHE.set(degloss_key, (img, degloss_stage))

            base_data, emb_onnx_sec = compute_embroidery_base(
                img,
                design_mm=clamped_mm,
                style=style,
                patch_bg=patch_bg,
                patch_border=patch_border,
            )
            _BASE_EMB_CACHE.set(base_key, (base_data, degloss_stage))

        t_fin = time.time()
        emb_img = finish_embroidery_from_base(
            base_data,
            relief=relief,
            with_shadow=with_shadow,
        )
        fin_sec = time.time() - t_fin

        buf = io.BytesIO()
        emb_img.save(buf, format="WEBP", quality=92, method=2)
        elapsed = time.time() - t0

        print(
            f"[TIMING] total={elapsed:.2f}s | degloss={degloss_sec:.2f}s | "
            f"emb_onnx={emb_onnx_sec:.2f}s | finish={fin_sec:.2f}s | cache={cache_hit}"
        )

        return Response(
            content=buf.getvalue(),
            media_type="image/webp",
            headers={
                "X-Process-Time": f"{elapsed:.2f}",
                "X-Degloss-Stage": degloss_stage,
                "X-Cache-Hit": cache_hit,
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8080))
    uvicorn.run(app, host="0.0.0.0", port=port)
