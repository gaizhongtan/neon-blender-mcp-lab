"""S20 (`f715-f839`) radiant royal-blue `Gemini 4 Neon` motion-graphics end card (Feature F17).

Design guarantees:
- ZERO top-level ``bpy``, ``PIL``, ``scipy``, or ``av`` imports (100% dual-runtime safe in
  both host ``.venv`` Python 3.12 and Blender 5.2.5 LTS bundled Python 3.13).
- Uses offline local system TrueType fonts via lazy Pillow when available (FreeSans ->
  LiberationSans -> DejaVuSans) with an automatic zero-dependency pure-NumPy analytic
  vector/SDF stroke glyph fallback when Pillow is absent.
- Encodes RGBA8 PNGs via M2's ``scene_builder.textures.encode_png_rgba`` (pure stdlib zlib).
- Exact choreography across 125 frames (``f715..f839`` at 24 fps = 5.21 s), peaking cleanly
  at canonical hero frame ``f780`` and reaching exact digital black ``(0, 0, 0)`` at ``f838-f839``.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from .textures import _get_ft_engine, encode_png_rgba

END_CARD_START_FRAME: int = 715
END_CARD_END_FRAME: int = 839
END_CARD_HERO_FRAME: int = 780
END_CARD_FRAME_COUNT: int = END_CARD_END_FRAME - END_CARD_START_FRAME + 1  # 125
END_CARD_TEXT: str = "Gemini 4 Neon"

LOCAL_FONT_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/truetype/manrope/Manrope-Medium.ttf",
    "/usr/share/fonts/truetype/montserrat/Montserrat-Medium.ttf",
    "/usr/share/fonts/truetype/manrope/Manrope-Regular.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)

# Google 4-color Gemini sparkle quadrant palette (sRGB 0..255)
_COL_BLUE = np.array([66.0, 133.0, 244.0], dtype=np.float64)    # #4285F4 (45 deg)
_COL_RED = np.array([234.0, 67.0, 53.0], dtype=np.float64)      # #EA4335 (135 deg)
_COL_YELLOW = np.array([251.0, 188.0, 4.0], dtype=np.float64)   # #FBBC04 (225 deg)
_COL_GREEN = np.array([52.0, 168.0, 83.0], dtype=np.float64)    # #34A853 (315 deg)

# Per-(width, height, force_sdf) cache to render 125 frames in <2 s
_LAYOUT_CACHE: dict[tuple[int, int, bool], dict[str, Any]] = {}


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _ease_out_cubic(t: float) -> float:
    u = max(0.0, min(1.0, float(t)))
    inv = 1.0 - u
    return 1.0 - inv * inv * inv


def _raised_cosine_down(t: float) -> float:
    u = max(0.0, min(1.0, float(t)))
    return 0.5 * (1.0 + math.cos(math.pi * u))


def _gaussian_blur_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Fast pure-NumPy separable 2D Gaussian blur for 2D ``(H, W)`` or 3D ``(H, W, C)`` float arrays."""
    if sigma <= 0.25:
        return arr.copy()
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()

    def _blur_2d_plane(plane: np.ndarray) -> np.ndarray:
        h, w = plane.shape
        # Horizontal pass with edge clamping
        padded_x = np.pad(plane, ((0, 0), (radius, radius)), mode="edge")
        tmp = np.zeros((h, w), dtype=np.float64)
        for k_idx, kval in enumerate(kernel):
            tmp += kval * padded_x[:, k_idx : k_idx + w]
        # Vertical pass with edge clamping
        padded_y = np.pad(tmp, ((radius, radius), (0, 0)), mode="edge")
        out = np.zeros((h, w), dtype=np.float64)
        for k_idx, kval in enumerate(kernel):
            out += kval * padded_y[k_idx : k_idx + h, :]
        return out

    if arr.ndim == 2:
        return _blur_2d_plane(arr)
    out = np.empty_like(arr, dtype=np.float64)
    for c in range(arr.shape[2]):
        out[:, :, c] = _blur_2d_plane(arr[:, :, c])
    return out


# ---------------------------------------------------------------------------
# Pure-NumPy Analytic Stroke Glyph Fallback (Zero-Dependency Backup for Blender Py)
# ---------------------------------------------------------------------------

_SDF_GLYPHS: dict[str, tuple[float, list[tuple[float, float, float, float]]]] = {
    "G": (
        0.78,
        [
            (0.68, 0.22, 0.52, 0.08),
            (0.52, 0.08, 0.26, 0.08),
            (0.26, 0.08, 0.10, 0.28),
            (0.10, 0.28, 0.10, 0.72),
            (0.10, 0.72, 0.26, 0.92),
            (0.26, 0.92, 0.54, 0.92),
            (0.54, 0.92, 0.70, 0.76),
            (0.70, 0.76, 0.70, 0.52),
            (0.70, 0.52, 0.42, 0.52),
        ],
    ),
    "e": (
        0.58,
        [
            (0.08, 0.62, 0.50, 0.62),
            (0.50, 0.62, 0.48, 0.44),
            (0.48, 0.44, 0.30, 0.36),
            (0.30, 0.36, 0.12, 0.46),
            (0.12, 0.46, 0.08, 0.66),
            (0.08, 0.66, 0.14, 0.84),
            (0.14, 0.84, 0.32, 0.92),
            (0.32, 0.92, 0.48, 0.84),
        ],
    ),
    "m": (
        0.84,
        [
            (0.10, 0.38, 0.10, 0.92),
            (0.10, 0.50, 0.24, 0.38),
            (0.24, 0.38, 0.38, 0.46),
            (0.38, 0.46, 0.42, 0.62),
            (0.42, 0.62, 0.42, 0.92),
            (0.42, 0.50, 0.56, 0.38),
            (0.56, 0.38, 0.70, 0.46),
            (0.70, 0.46, 0.74, 0.62),
            (0.74, 0.62, 0.74, 0.92),
        ],
    ),
    "i": (
        0.26,
        [
            (0.13, 0.15, 0.13, 0.18),
            (0.13, 0.38, 0.13, 0.92),
        ],
    ),
    "n": (
        0.58,
        [
            (0.10, 0.38, 0.10, 0.92),
            (0.10, 0.52, 0.26, 0.38),
            (0.26, 0.38, 0.42, 0.44),
            (0.42, 0.44, 0.48, 0.60),
            (0.48, 0.60, 0.48, 0.92),
        ],
    ),
    "4": (
        0.64,
        [
            (0.46, 0.92, 0.46, 0.10),
            (0.46, 0.10, 0.08, 0.66),
            (0.08, 0.66, 0.58, 0.66),
        ],
    ),
    "N": (
        0.74,
        [
            (0.10, 0.92, 0.10, 0.08),
            (0.10, 0.08, 0.64, 0.92),
            (0.64, 0.92, 0.64, 0.08),
        ],
    ),
    "o": (
        0.58,
        [
            (0.29, 0.36, 0.46, 0.46),
            (0.46, 0.46, 0.50, 0.64),
            (0.50, 0.64, 0.46, 0.82),
            (0.46, 0.82, 0.29, 0.92),
            (0.29, 0.92, 0.12, 0.82),
            (0.12, 0.82, 0.08, 0.64),
            (0.08, 0.64, 0.12, 0.46),
            (0.12, 0.46, 0.29, 0.36),
        ],
    ),
    " ": (0.34, []),
}


def _rasterize_sdf_wordmark(text: str, font_px: int) -> np.ndarray:
    """Pure-NumPy anti-aliased SDF stroke rasterizer for ``Gemini 4 Neon``."""
    pad = max(6, int(round(font_px * 0.14)))
    total_units = sum(_SDF_GLYPHS.get(ch, (0.50, []))[0] + 0.06 for ch in text)
    w = max(16, int(math.ceil(total_units * font_px)) + 2 * pad)
    h = max(16, int(math.ceil(font_px * 1.15)) + 2 * pad)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    min_dist = np.full((h, w), 1e6, dtype=np.float64)

    stroke_r = max(1.6, font_px * 0.044)
    cursor_x = float(pad)
    origin_y = float(pad)

    for ch in text:
        adv, segs = _SDF_GLYPHS.get(ch, (0.50, []))
        for x0, y0, x1, y1 in segs:
            ax = cursor_x + x0 * font_px
            ay = origin_y + y0 * font_px
            bx = cursor_x + x1 * font_px
            by = origin_y + y1 * font_px
            dx = bx - ax
            dy = by - ay
            denom = dx * dx + dy * dy
            if denom < 1e-8:
                dist = np.hypot(xx - ax, yy - ay)
            else:
                t = np.clip(((xx - ax) * dx + (yy - ay) * dy) / denom, 0.0, 1.0)
                dist = np.hypot(xx - (ax + t * dx), yy - (ay + t * dy))
            min_dist = np.minimum(min_dist, dist)
        cursor_x += (adv + 0.06) * font_px

    aa = max(1.0, font_px * 0.018)
    alpha = 1.0 - _smoothstep(stroke_r - aa, stroke_r + aa, min_dist)
    return np.clip(alpha, 0.0, 1.0)


def _find_local_font() -> str | None:
    for path in LOCAL_FONT_CANDIDATES:
        if os.path.isfile(path):
            return path
    return None


def _rasterize_wordmark_alpha(
    text: str,
    font_px: int,
    *,
    force_sdf: bool = False,
) -> tuple[np.ndarray, str]:
    """Rasterize crisp anti-aliased white wordmark alpha mask in [0, 1] via FreeType (100% dual-Python)."""
    if not force_sdf:
        font_path = _find_local_font()
        if font_path is not None:
            # 1. Primary: dual-Python ctypes FreeType 2 (identical on host Py 3.12 & Blender Py 3.13)
            eng = _get_ft_engine()
            if eng.available:
                tracking_px = max(0.0, font_px * 0.015)
                res = eng.render_glyphs(font_path, text, font_px, tracking_px=tracking_px)
                if res is not None:
                    glyphs, total_w, ascender = res
                    pad = max(8, int(round(font_px * 0.18)))
                    min_x = 0.0
                    max_x = float(total_w)
                    min_y = -float(ascender)
                    max_y = float(font_px) * 0.30
                    for g in glyphs:
                        cov = g["bitmap"]
                        if cov is None:
                            continue
                        gx0 = float(g["x"])
                        gy0 = float(g["y_from_baseline"])
                        min_x = min(min_x, gx0)
                        max_x = max(max_x, gx0 + cov.shape[1])
                        min_y = min(min_y, gy0)
                        max_y = max(max_y, gy0 + cov.shape[0])
                    tw = max(16, int(math.ceil(max_x - min_x)) + 2 * pad)
                    th = max(16, int(math.ceil(max_y - min_y)) + 2 * pad)
                    alpha = np.zeros((th, tw), dtype=np.float64)
                    ox = pad - min_x
                    oy = pad - min_y
                    for g in glyphs:
                        cov = g["bitmap"]
                        if cov is None:
                            continue
                        x0 = int(round(ox + float(g["x"])))
                        y0 = int(round(oy + float(g["y_from_baseline"])))
                        gh, gw = cov.shape
                        dx0, dy0 = max(0, x0), max(0, y0)
                        dx1, dy1 = min(tw, x0 + gw), min(th, y0 + gh)
                        if dx1 > dx0 and dy1 > dy0:
                            sx0, sy0 = dx0 - x0, dy0 - y0
                            alpha[dy0:dy1, dx0:dx1] = np.maximum(
                                alpha[dy0:dy1, dx0:dx1],
                                cov[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)],
                            )
                    return np.clip(alpha, 0.0, 1.0), os.path.basename(font_path)

            # 2. Secondary: lazy Pillow fallback if FreeType shared lib unavailable
            try:
                from PIL import Image, ImageDraw, ImageFont

                font = ImageFont.truetype(font_path, font_px)
                dummy = Image.new("L", (16, 16), 0)
                draw_d = ImageDraw.Draw(dummy)
                bbox = draw_d.textbbox((0, 0), text, font=font)
                pad = max(8, int(round(font_px * 0.16)))
                tw = max(16, (bbox[2] - bbox[0]) + 2 * pad)
                th = max(16, (bbox[3] - bbox[1]) + 2 * pad)
                img = Image.new("L", (tw, th), 0)
                draw = ImageDraw.Draw(img)
                draw.text((pad - bbox[0], pad - bbox[1]), text, fill=255, font=font)
                alpha = np.asarray(img, dtype=np.float64) / 255.0
                return alpha, os.path.basename(font_path)
            except Exception:
                pass
    return _rasterize_sdf_wordmark(text, font_px), "numpy_sdf_fallback"


# ---------------------------------------------------------------------------
# Background & Sparkle Compositing
# ---------------------------------------------------------------------------


def _get_layout_cache(width: int, height: int, *, force_sdf: bool = False) -> dict[str, Any]:
    key = (int(width), int(height), bool(force_sdf))
    cached = _LAYOUT_CACHE.get(key)
    if cached is not None:
        return cached

    w = int(width)
    h = int(height)
    scale = h / 720.0

    u = (np.arange(w, dtype=np.float64) + 0.5) / float(w)
    v = (np.arange(h, dtype=np.float64) + 0.5) / float(h)
    uu, vv = np.meshgrid(u, v)

    # Radiant royal-blue / cobalt gradient calibrated to mean RGB ~ (29, 75, 179)
    d = np.sqrt(((uu - 0.50) * 1.15) ** 2 + ((vv - 0.48) * 1.00) ** 2)
    radial = np.exp(-3.45 * (d ** 2))
    vert_glow = np.exp(-5.5 * ((vv - 0.48) ** 2)) * 0.06
    g = np.clip(radial + vert_glow, 0.0, 1.0)

    c_center = np.array([42.0, 102.0, 226.0], dtype=np.float64)
    c_edge = np.array([7.0, 30.0, 114.0], dtype=np.float64)
    bg_rgb = c_edge[None, None, :] + (c_center - c_edge)[None, None, :] * g[:, :, None]

    # Subtle radial vignette near extreme corners for cinematic framing
    vign = 1.0 - 0.14 * np.clip(((uu - 0.5) * 1.8) ** 2 + ((vv - 0.5) * 1.8) ** 2 - 0.35, 0.0, 1.0)
    bg_rgb *= vign[:, :, None]

    # Deterministic ±0.5 LSB triangular-PDF spatial dither field eliminating 8-bit gradient banding
    iy = np.arange(h, dtype=np.uint32)[:, None]
    ix = np.arange(w, dtype=np.uint32)[None, :]
    h1 = (ix * np.uint32(1664525) ^ iy * np.uint32(1013904223)) * np.uint32(2246822519)
    h1 ^= h1 >> np.uint32(16)
    h2 = (ix * np.uint32(2246822519) ^ iy * np.uint32(3266489917)) * np.uint32(668265263)
    h2 ^= h2 >> np.uint32(16)
    dither_tpdf = 0.5 * ((h1.astype(np.float64) + h2.astype(np.float64)) / 4294967295.0 - 1.0)

    # Typography rasterization & lock-up geometry
    font_px = max(16, int(round(0.098 * h)))
    text_alpha, font_used = _rasterize_wordmark_alpha(END_CARD_TEXT, font_px, force_sdf=force_sdf)
    shadow_alpha = _gaussian_blur_2d(text_alpha, max(1.0, 3.2 * scale))

    # Measure tight ink bounds inside padded alpha mask for razor horizontal/vertical centering
    ys, xs = np.where(text_alpha > 0.05)
    if len(xs) > 0:
        ink_x0, ink_x1 = int(xs.min()), int(xs.max()) + 1
        ink_y0, ink_y1 = int(ys.min()), int(ys.max()) + 1
    else:
        ink_x0, ink_x1 = 0, text_alpha.shape[1]
        ink_y0, ink_y1 = 0, text_alpha.shape[0]
    text_ink_w = float(ink_x1 - ink_x0)
    text_ink_cy = 0.5 * (ink_y0 + ink_y1)

    r_star = 0.072 * h
    gap = 0.032 * h
    lockup_w = (2.0 * r_star) + gap + text_ink_w
    x_star_final = 0.5 * w - 0.5 * lockup_w + r_star
    x_text_ink_left = x_star_final + r_star + gap
    x_text_mask_left = x_text_ink_left - ink_x0
    y_text_mask_top = 0.50 * h - text_ink_cy

    entry = {
        "width": w,
        "height": h,
        "scale": scale,
        "uu": uu,
        "vv": vv,
        "bg_rgb": bg_rgb,
        "dither_tpdf": dither_tpdf,
        "r_star": r_star,
        "x_star_final": x_star_final,
        "y_star": 0.50 * h,
        "text_alpha": text_alpha,
        "shadow_alpha": shadow_alpha,
        "x_text_mask_left": x_text_mask_left,
        "y_text_mask_top": y_text_mask_top,
        "font_px": font_px,
        "font_used": font_used,
    }
    _LAYOUT_CACHE[key] = entry
    return entry


def _render_sparkle_layer(
    width: int,
    height: int,
    cx: float,
    cy: float,
    radius: float,
    shimmer: float = 1.0,
    angle_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render sleek 4-color Google Gemini sparkle (p=0.52 astroid) with dual-scale inner+outer bloom."""
    r = max(2.0, float(radius))
    sigma_inner = max(1.0, 0.013 * height)
    sigma_outer = max(2.0, 0.040 * height)
    margin = int(math.ceil(r + 3.4 * sigma_outer + 4.0))

    x0 = max(0, int(math.floor(cx - margin)))
    x1 = min(width, int(math.ceil(cx + margin)))
    y0 = max(0, int(math.floor(cy - margin)))
    y1 = min(height, int(math.ceil(cy + margin)))

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    dx_raw = (xx + 0.5) - cx
    dy_raw = (yy + 0.5) - cy
    dist = np.hypot(dx_raw, dy_raw)

    # Rotate local sparkle coordinates cleanly during entrance glide-in
    if abs(angle_deg) > 1e-4:
        rad = math.radians(angle_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        dx = dx_raw * ca + dy_raw * sa
        dy = -dx_raw * sa + dy_raw * ca
    else:
        dx, dy = dx_raw, dy_raw

    # Sleek Google Gemini concave 4-point diamond astroid SDF: (|dx|/R)^0.52 + (|dy|/R)^0.52 <= 1
    p = 0.52
    ax = np.abs(dx) / r
    ay = np.abs(dy) / r
    f_val = np.power(ax + 1e-12, p) + np.power(ay + 1e-12, p)
    grad_x = p * np.power(ax + 1e-4, p - 1.0) / r
    grad_y = p * np.power(ay + 1e-4, p - 1.0) / r
    grad_mag = np.maximum(np.hypot(grad_x, grad_y), 1.0 / (r * 2.0))
    signed_px = (f_val - 1.0) / grad_mag
    star_alpha = 1.0 - _smoothstep(-0.80, 0.80, signed_px)

    # Smooth 4-color Google angular quadrant blend (Blue=45, Red=135, Yellow=225, Green=315)
    theta = np.arctan2(-dy, dx)
    w_blue = np.maximum(0.0, np.cos(theta - math.radians(45.0))) ** 2
    w_red = np.maximum(0.0, np.cos(theta - math.radians(135.0))) ** 2
    w_yellow = np.maximum(0.0, np.cos(theta - math.radians(-135.0))) ** 2
    w_green = np.maximum(0.0, np.cos(theta - math.radians(-45.0))) ** 2
    w_sum = np.maximum(w_blue + w_red + w_yellow + w_green, 1e-8)

    star_rgb = (
        w_blue[:, :, None] * _COL_BLUE[None, None, :]
        + w_red[:, :, None] * _COL_RED[None, None, :]
        + w_yellow[:, :, None] * _COL_YELLOW[None, None, :]
        + w_green[:, :, None] * _COL_GREEN[None, None, :]
    ) / w_sum[:, :, None]

    # Luminous crystalline core boost
    core_boost = 0.36 * shimmer * np.exp(-((dist / (0.33 * r)) ** 2))
    star_rgb = np.clip(star_rgb * (1.0 - core_boost[:, :, None]) + 255.0 * core_boost[:, :, None], 0.0, 255.0)

    # Dual-scale additive optical bloom: tight vibrant edge glow + wide soft atmospheric halo
    premul = star_rgb * star_alpha[:, :, None]
    bloom_inner = _gaussian_blur_2d(premul, sigma_inner) * (0.28 * shimmer)
    bloom_outer = _gaussian_blur_2d(premul, sigma_outer) * (0.34 * shimmer)
    bloom_rgb = bloom_inner + bloom_outer

    return (
        np.array([x0, y0, x1, y1], dtype=np.int64),
        np.concatenate([star_rgb, star_alpha[:, :, None]], axis=2),
        bloom_rgb,
    )


def _frame_animation_params(frame: int) -> dict[str, float]:
    """Compute exact choreography parameters for any S20 frame in ``715..839``."""
    f = int(frame)
    if f >= 838:
        return {
            "master_alpha": 0.0,
            "star_scale": 1.0,
            "star_angle_deg": 0.0,
            "glide_t": 1.0,
            "text_alpha": 1.0,
            "text_slide_t": 1.0,
            "pulse": 1.0,
            "shimmer": 1.0,
        }

    # Fade-in (f715..f726) & raised-cosine fade-out (f822..f837)
    if f <= 715:
        master_alpha = 0.04
    elif f < 726:
        master_alpha = _ease_out_cubic((f - 715) / 11.0)
    elif f <= 822:
        master_alpha = 1.0
    else:
        master_alpha = _raised_cosine_down((f - 822) / 15.0)

    # Star pop-in scale (f715..f726: 0.68 -> 1.03 -> 1.00) & graceful 16 deg -> 0 deg twist
    if f < 723:
        t = max(0.0, (f - 715) / 8.0)
        star_scale = 0.68 + 0.35 * _ease_out_cubic(t)
    elif f < 726:
        t = (f - 723) / 3.0
        star_scale = 1.03 - 0.03 * t
    else:
        star_scale = 1.00

    if f < 744:
        star_angle_deg = 16.0 * (1.0 - _ease_out_cubic(max(0.0, (f - 715) / 29.0)))
    else:
        star_angle_deg = 0.0

    # Star glide from center -> lockup left (f726..f744)
    if f <= 726:
        glide_t = 0.0
    elif f < 744:
        glide_t = _ease_out_cubic((f - 726) / 18.0)
    else:
        glide_t = 1.0

    # Wordmark fade-in + subtle left slide (f730..f744)
    if f <= 730:
        text_alpha = 0.0
        text_slide_t = 0.0
    elif f < 744:
        u = (f - 730) / 14.0
        text_alpha = _ease_out_cubic(u)
        text_slide_t = _ease_out_cubic(u)
    else:
        text_alpha = 1.0
        text_slide_t = 1.0

    # Subtle brand-hold shimmer & radiance pulse (f744..f822)
    pulse = 1.0 + 0.045 * math.sin(2.0 * math.pi * max(0, f - 744) / 48.0)
    shimmer = 1.0 + 0.06 * math.sin(2.0 * math.pi * max(0, f - 744) / 36.0)

    return {
        "master_alpha": max(0.0, min(1.0, master_alpha)),
        "star_scale": star_scale,
        "star_angle_deg": star_angle_deg,
        "glide_t": glide_t,
        "text_alpha": max(0.0, min(1.0, text_alpha)),
        "text_slide_t": text_slide_t,
        "pulse": pulse,
        "shimmer": shimmer,
    }


def render_end_card_frame(
    frame: int,
    width: int = 1280,
    height: int = 720,
    *,
    force_sdf_font: bool = False,
) -> np.ndarray:
    """Render a single S20 ``Gemini 4 Neon`` end-card frame as ``(H, W, 4) uint8`` RGBA."""
    w = int(width)
    h = int(height)
    if w < 16 or h < 16:
        raise ValueError(f"Invalid end-card dimensions: {w}x{h}")

    f = int(frame)
    params = _frame_animation_params(f)
    master_alpha = params["master_alpha"]

    # Exact digital black on terminal frames f838-f839 (strictly zero dither!)
    if master_alpha <= 1e-6:
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[:, :, 3] = 255
        return rgba

    layout = _get_layout_cache(w, h, force_sdf=force_sdf_font)
    uu = layout["uu"]
    vv = layout["vv"]
    canvas = layout["bg_rgb"].copy()

    # Star position interpolates from centered (0.50 W) to lock-up left (x_star_final)
    cx = (0.5 * w) * (1.0 - params["glide_t"]) + layout["x_star_final"] * params["glide_t"]
    cy = layout["y_star"]
    u_star = cx / float(w)

    # Subtle specular radiance halo tracking behind the moving 4-color sparkle
    halo_field = np.exp(-(((uu - u_star) ** 2) * 3.1 + ((vv - 0.50) ** 2)) * 9.0) * params["pulse"]
    halo_rgb = np.array([18.0, 36.0, 56.0], dtype=np.float64)
    canvas += halo_field[:, :, None] * halo_rgb[None, None, :]

    # Composite sparkle dual-scale bloom + crisp 4-color star
    r_cur = layout["r_star"] * params["star_scale"]
    roi, star_rgba, bloom_rgb = _render_sparkle_layer(
        w,
        h,
        cx,
        cy,
        r_cur,
        shimmer=params["shimmer"],
        angle_deg=params["star_angle_deg"],
    )
    x0, y0, x1, y1 = int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])
    canvas[y0:y1, x0:x1, :] += bloom_rgb
    sa = star_rgba[:, :, 3:4]
    canvas[y0:y1, x0:x1, :] = canvas[y0:y1, x0:x1, :] * (1.0 - sa) + star_rgba[:, :, :3] * sa

    # Composite "Gemini 4 Neon" geometric wordmark with soft dark-cobalt drop shadow
    ta = params["text_alpha"]
    if ta > 1e-4:
        slide_px = (1.0 - params["text_slide_t"]) * (0.022 * w)
        tx0 = int(round(layout["x_text_mask_left"] + slide_px))
        ty0 = int(round(layout["y_text_mask_top"]))
        mask = layout["text_alpha"]
        sh_mask = layout["shadow_alpha"]
        mh, mw = mask.shape

        dst_x0 = max(0, tx0)
        dst_y0 = max(0, ty0)
        dst_x1 = min(w, tx0 + mw)
        dst_y1 = min(h, ty0 + mh)
        if dst_x1 > dst_x0 and dst_y1 > dst_y0:
            src_x0 = dst_x0 - tx0
            src_y0 = dst_y0 - ty0
            src_x1 = src_x0 + (dst_x1 - dst_x0)
            src_y1 = src_y0 + (dst_y1 - dst_y0)

            sh_a = (sh_mask[src_y0:src_y1, src_x0:src_x1] * (0.24 * ta))[:, :, None]
            shadow_col = np.array([6.0, 16.0, 48.0], dtype=np.float64)
            patch = canvas[dst_y0:dst_y1, dst_x0:dst_x1, :]
            patch = patch * (1.0 - sh_a) + shadow_col[None, None, :] * sh_a

            fg_a = (mask[src_y0:src_y1, src_x0:src_x1] * ta)[:, :, None]
            patch = patch * (1.0 - fg_a) + 255.0 * fg_a
            canvas[dst_y0:dst_y1, dst_x0:dst_x1, :] = patch

    # Apply master fade-in / fade-out envelope + smooth ±0.5 LSB TPDF dither (zero banding)
    canvas = canvas * master_alpha + layout["dither_tpdf"][:, :, None] * master_alpha

    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.clip(np.rint(canvas), 0, 255).astype(np.uint8)
    rgba[:, :, 3] = 255
    return rgba


def save_end_card_png(
    frame: int,
    output_path: str | Path,
    width: int = 1280,
    height: int = 720,
    *,
    compression_level: int = 3,
    force_sdf_font: bool = False,
) -> dict[str, Any]:
    """Render and write a single S20 PNG frame using pure-stdlib PNG encoding."""
    rgba = render_end_card_frame(frame, width=width, height=height, force_sdf_font=force_sdf_font)
    png_bytes = encode_png_rgba(rgba, compression_level=compression_level)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(png_bytes)
    rgb = rgba[:, :, :3]
    return {
        "output_path": str(out_p),
        "frame": int(frame),
        "width": int(width),
        "height": int(height),
        "bytes": len(png_bytes),
        "sha256": hashlib.sha256(png_bytes).hexdigest(),
        "mean_rgb": [round(float(rgb[:, :, c].mean()), 2) for c in range(3)],
        "max_rgb": [int(rgb[:, :, c].max()) for c in range(3)],
    }


def render_end_card_sequence(
    output_dir: str | Path,
    width: int = 640,
    height: int = 360,
    *,
    frame_start: int = END_CARD_START_FRAME,
    frame_end: int = END_CARD_END_FRAME,
    filename_pattern: str = "frame_{frame:04d}.png",
    compression_level: int = 2,
    force_sdf_font: bool = False,
) -> list[str]:
    """Render S20 end-card frames ``[frame_start..frame_end]`` into ``output_dir``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for f in range(int(frame_start), int(frame_end) + 1):
        target = out_dir / filename_pattern.format(frame=f)
        save_end_card_png(
            f,
            target,
            width=width,
            height=height,
            compression_level=compression_level,
            force_sdf_font=force_sdf_font,
        )
        written.append(str(target))
    return written
