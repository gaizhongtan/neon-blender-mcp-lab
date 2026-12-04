"""Dual-Python pure-NumPy analytic SDF procedural texture engine for Milestone M2.

Design guarantees:
- ZERO ``PIL`` / ``Pillow`` dependency (Blender 5.2.5 LTS bundled Python 3.13 ships
  ``numpy`` and stdlib ``zlib``/``struct``, NOT ``PIL``).
- ZERO top-level ``bpy`` import (lazy ``import bpy`` ONLY inside
  :func:`array_to_blender_image`).
- 100% bit-exact deterministic SHA-256 parity across host ``.venv`` Python 3.12
  and Blender 5.2.5 LTS Python 3.13.
- Method A in-memory Blender image packing (``foreach_set`` + ``img.pack()`` +
  ``filepath = ""`` + ``filepath_raw = ""``) compliant with M1 export confinement.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import os
import struct
import zlib
from typing import Any

import numpy as np

from .config import (
    PLAQUE_TEXTS,
    TAPE_SPECS,
    TEXTURE_SPECS,
    VALVE_CAP_TEXT,
)

# ---------------------------------------------------------------------------
# Pure-Stdlib Deterministic PNG Codec & Hashing
# ---------------------------------------------------------------------------

_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag)
    crc = zlib.crc32(payload, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def encode_png_rgba(rgba: np.ndarray, compression_level: int = 3) -> bytes:
    """Encode a top-down ``(H, W, 4) uint8`` RGBA array into valid RGBA8 PNG bytes."""
    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError(f"Expected (H, W, 4) uint8 RGBA array, got {rgba.shape} {rgba.dtype}")
    h, w, _ = rgba.shape
    if h <= 0 or w <= 0:
        raise ValueError(f"Expected positive image dimensions, got {w}x{h}")
    arr = np.ascontiguousarray(rgba)
    # Prepend filter byte 0 (None) to every scanline
    raw = np.empty((h, w * 4 + 1), dtype=np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = arr.reshape(h, w * 4)
    compressed = zlib.compress(raw.tobytes(), level=compression_level)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    return (
        _PNG_SIG
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )


def array_sha256(rgba: np.ndarray) -> str:
    """Bit-exact SHA-256 digest of dimensions + raw RGBA uint8 buffer."""
    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    h, w, c = arr.shape
    hasher = hashlib.sha256()
    hasher.update(f"{w}x{h}x{c}:".encode("ascii"))
    hasher.update(arr.tobytes())
    return hasher.hexdigest()


def png_sha256(rgba: np.ndarray, compression_level: int = 3) -> str:
    """SHA-256 digest of encoded RGBA8 PNG bytes."""
    return hashlib.sha256(encode_png_rgba(rgba, compression_level=compression_level)).hexdigest()


# ---------------------------------------------------------------------------
# Deterministic Integer-Hashed Value Noise (100% Cross-Python Bit-Exact)
# ---------------------------------------------------------------------------


def _hash_u32(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic uint32 spatial hash mapped to float64 in [0.0, 1.0)."""
    # Use uint64 masks so NumPy 2.x overflow semantics are identical across versions.
    x = (ix.astype(np.uint64) * np.uint64(374761393)) & np.uint64(0xFFFFFFFF)
    y = (iy.astype(np.uint64) * np.uint64(668265263)) & np.uint64(0xFFFFFFFF)
    s = np.uint64(seed & 0xFFFFFFFF) * np.uint64(1442695041) & np.uint64(0xFFFFFFFF)
    h = (x ^ y ^ s) & np.uint64(0xFFFFFFFF)
    h = ((h ^ (h >> np.uint64(13))) * np.uint64(1274126177)) & np.uint64(0xFFFFFFFF)
    h = (h ^ (h >> np.uint64(16))) & np.uint64(0xFFFFFFFF)
    return h.astype(np.float64) * (1.0 / 4294967296.0)


def _tileable_value_noise(h: int, w: int, gx: int, gy: int, seed: int) -> np.ndarray:
    """Smooth periodic tileable 2D value noise in [0.0, 1.0] of shape ``(h, w)``."""
    u = np.arange(w, dtype=np.float64) * (gx / float(w))
    v = np.arange(h, dtype=np.float64) * (gy / float(h))
    ix0 = np.floor(u).astype(np.int64) % gx
    iy0 = np.floor(v).astype(np.int64) % gy
    ix1 = (ix0 + 1) % gx
    iy1 = (iy0 + 1) % gy
    fx = u - np.floor(u)
    fy = v - np.floor(v)
    # Quintic smoothstep
    sx = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    sy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)

    n00 = _hash_u32(ix0[None, :], iy0[:, None], seed)
    n10 = _hash_u32(ix1[None, :], iy0[:, None], seed)
    n01 = _hash_u32(ix0[None, :], iy1[:, None], seed)
    n11 = _hash_u32(ix1[None, :], iy1[:, None], seed)

    nx0 = n00 + (n10 - n00) * sx[None, :]
    nx1 = n01 + (n11 - n01) * sx[None, :]
    return nx0 + (nx1 - nx0) * sy[:, None]


def _fbm_tileable(
    h: int,
    w: int,
    octaves: tuple[tuple[int, int, float], ...],
    seed: int,
) -> np.ndarray:
    """Multi-octave periodic FBM noise normalized cleanly to [0.0, 1.0]."""
    acc = np.zeros((h, w), dtype=np.float64)
    w_sum = 0.0
    for idx, (gx, gy, amp) in enumerate(octaves):
        acc += amp * _tileable_value_noise(h, w, gx, gy, seed + idx * 97)
        w_sum += amp
    if w_sum > 0.0:
        acc /= w_sum
    return acc


def _seeded_float(seed: int, index: int) -> float:
    """Single deterministic scalar in [-1.0, +1.0]."""
    x = ((seed * 1103515245 + index * 12345 + 98765) & 0xFFFFFFFF)
    x = (((x ^ (x >> 13)) * 1274126177) & 0xFFFFFFFF)
    x = (x ^ (x >> 16)) & 0xFFFFFFFF
    return (float(x) / 2147483648.0) - 1.0


# ---------------------------------------------------------------------------
# Analytic SDF Compositing & Rasterization Primitives
# ---------------------------------------------------------------------------


def _composite_color(
    canvas: np.ndarray,
    alpha: np.ndarray,
    color_rgb: tuple[float, float, float],
    opacity: float = 1.0,
) -> None:
    """Alpha-over composite RGB color onto float64 RGBA canvas in-place."""
    a = np.clip(alpha * opacity, 0.0, 1.0)
    inv = 1.0 - a
    canvas[:, :, 0] = canvas[:, :, 0] * inv + color_rgb[0] * a
    canvas[:, :, 1] = canvas[:, :, 1] * inv + color_rgb[1] * a
    canvas[:, :, 2] = canvas[:, :, 2] * inv + color_rgb[2] * a


def _smoothstep_cov(dist: np.ndarray, aa: float = 1.05) -> np.ndarray:
    """Convert signed distance (<=0 inside) to smooth anti-aliased coverage [0, 1]."""
    half = max(aa * 0.5, 1e-4)
    t = np.clip((half - dist) / (2.0 * half), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def draw_capsules_sdf(
    alpha_buf: np.ndarray,
    segments: list[tuple[float, float, float, float, float, float]],
    aa: float = 1.05,
) -> None:
    """Rasterize tapered capsules ``(x0, y0, x1, y1, r0, r1)`` into ``alpha_buf``."""
    h, w = alpha_buf.shape
    pad = aa + 1.5
    for x0, y0, x1, y1, r0, r1 in segments:
        rmax = max(r0, r1)
        xmin = max(0, int(math.floor(min(x0, x1) - rmax - pad)))
        xmax = min(w, int(math.ceil(max(x0, x1) + rmax + pad)) + 1)
        ymin = max(0, int(math.floor(min(y0, y1) - rmax - pad)))
        ymax = min(h, int(math.ceil(max(y0, y1) + rmax + pad)) + 1)
        if xmin >= xmax or ymin >= ymax:
            continue
        xs = np.arange(xmin, xmax, dtype=np.float64)[None, :] + 0.5
        ys = np.arange(ymin, ymax, dtype=np.float64)[:, None] + 0.5
        dx = x1 - x0
        dy = y1 - y0
        len2 = dx * dx + dy * dy
        if len2 < 1e-9:
            dist = np.hypot(xs - x0, ys - y0) - rmax
        else:
            t = np.clip(((xs - x0) * dx + (ys - y0) * dy) / len2, 0.0, 1.0)
            px = x0 + t * dx
            py = y0 + t * dy
            r = r0 + t * (r1 - r0)
            dist = np.hypot(xs - px, ys - py) - r
        cov = _smoothstep_cov(dist, aa=aa)
        sub = alpha_buf[ymin:ymax, xmin:xmax]
        np.maximum(sub, cov, out=sub)


def fill_rounded_rect_sdf(
    alpha_buf: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    radius: float = 0.0,
    aa: float = 1.05,
) -> None:
    """Fill an axis-aligned rounded rectangle using exact analytic SDF."""
    h, w = alpha_buf.shape
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    hx = max(0.0, 0.5 * (x1 - x0) - radius)
    hy = max(0.0, 0.5 * (y1 - y0) - radius)
    pad = aa + 2.0
    xmin = max(0, int(math.floor(x0 - pad)))
    xmax = min(w, int(math.ceil(x1 + pad)) + 1)
    ymin = max(0, int(math.floor(y0 - pad)))
    ymax = min(h, int(math.ceil(y1 + pad)) + 1)
    if xmin >= xmax or ymin >= ymax:
        return
    xs = np.arange(xmin, xmax, dtype=np.float64)[None, :] + 0.5
    ys = np.arange(ymin, ymax, dtype=np.float64)[:, None] + 0.5
    qx = np.abs(xs - cx) - hx
    qy = np.abs(ys - cy) - hy
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    dist = outside + inside - radius
    cov = _smoothstep_cov(dist, aa=aa)
    sub = alpha_buf[ymin:ymax, xmin:xmax]
    np.maximum(sub, cov, out=sub)


def stroke_rounded_rect_sdf(
    alpha_buf: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    radius: float,
    stroke_width: float,
    aa: float = 1.05,
) -> None:
    """Stroke a rounded rectangle outline using exact SDF."""
    h, w = alpha_buf.shape
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    hx = max(0.0, 0.5 * (x1 - x0) - radius)
    hy = max(0.0, 0.5 * (y1 - y0) - radius)
    half_s = 0.5 * stroke_width
    pad = half_s + aa + 2.0
    xmin = max(0, int(math.floor(x0 - pad)))
    xmax = min(w, int(math.ceil(x1 + pad)) + 1)
    ymin = max(0, int(math.floor(y0 - pad)))
    ymax = min(h, int(math.ceil(y1 + pad)) + 1)
    if xmin >= xmax or ymin >= ymax:
        return
    xs = np.arange(xmin, xmax, dtype=np.float64)[None, :] + 0.5
    ys = np.arange(ymin, ymax, dtype=np.float64)[:, None] + 0.5
    qx = np.abs(xs - cx) - hx
    qy = np.abs(ys - cy) - hy
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    d_rect = outside + inside - radius
    dist = np.abs(d_rect) - half_s
    cov = _smoothstep_cov(dist, aa=aa)
    sub = alpha_buf[ymin:ymax, xmin:xmax]
    np.maximum(sub, cov, out=sub)


def fill_circle_sdf(
    alpha_buf: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    aa: float = 1.05,
) -> None:
    h, w = alpha_buf.shape
    pad = aa + 2.0
    xmin = max(0, int(math.floor(cx - radius - pad)))
    xmax = min(w, int(math.ceil(cx + radius + pad)) + 1)
    ymin = max(0, int(math.floor(cy - radius - pad)))
    ymax = min(h, int(math.ceil(cy + radius + pad)) + 1)
    if xmin >= xmax or ymin >= ymax:
        return
    xs = np.arange(xmin, xmax, dtype=np.float64)[None, :] + 0.5
    ys = np.arange(ymin, ymax, dtype=np.float64)[:, None] + 0.5
    dist = np.hypot(xs - cx, ys - cy) - radius
    cov = _smoothstep_cov(dist, aa=aa)
    sub = alpha_buf[ymin:ymax, xmin:xmax]
    np.maximum(sub, cov, out=sub)


def stroke_ring_sdf(
    alpha_buf: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    stroke_width: float,
    aa: float = 1.05,
) -> None:
    h, w = alpha_buf.shape
    half_s = 0.5 * stroke_width
    pad = half_s + aa + 2.0
    xmin = max(0, int(math.floor(cx - radius - pad)))
    xmax = min(w, int(math.ceil(cx + radius + pad)) + 1)
    ymin = max(0, int(math.floor(cy - radius - pad)))
    ymax = min(h, int(math.ceil(cy + radius + pad)) + 1)
    if xmin >= xmax or ymin >= ymax:
        return
    xs = np.arange(xmin, xmax, dtype=np.float64)[None, :] + 0.5
    ys = np.arange(ymin, ymax, dtype=np.float64)[:, None] + 0.5
    dist = np.abs(np.hypot(xs - cx, ys - cy) - radius) - half_s
    cov = _smoothstep_cov(dist, aa=aa)
    sub = alpha_buf[ymin:ymax, xmin:xmax]
    np.maximum(sub, cov, out=sub)


def fill_polygon_aa(
    alpha_buf: np.ndarray,
    vertices: list[tuple[float, float]],
    aa: float = 1.05,
) -> None:
    """Analytic signed-distance polygon fill (even-odd inside test + exact edge distance)."""
    if len(vertices) < 3:
        return
    h, w = alpha_buf.shape
    xs_v = [p[0] for p in vertices]
    ys_v = [p[1] for p in vertices]
    pad = aa + 2.0
    xmin = max(0, int(math.floor(min(xs_v) - pad)))
    xmax = min(w, int(math.ceil(max(xs_v) + pad)) + 1)
    ymin = max(0, int(math.floor(min(ys_v) - pad)))
    ymax = min(h, int(math.ceil(max(ys_v) + pad)) + 1)
    if xmin >= xmax or ymin >= ymax:
        return
    px = np.arange(xmin, xmax, dtype=np.float64)[None, :] + 0.5
    py = np.arange(ymin, ymax, dtype=np.float64)[:, None] + 0.5
    n = len(vertices)
    min_d2 = np.full((ymax - ymin, xmax - xmin), 1e18, dtype=np.float64)
    inside = np.zeros((ymax - ymin, xmax - xmin), dtype=bool)
    for i in range(n):
        ax, ay = vertices[i]
        bx, by = vertices[(i + 1) % n]
        ex = bx - ax
        ey = by - ay
        len2 = ex * ex + ey * ey
        if len2 > 1e-12:
            t = np.clip(((px - ax) * ex + (py - ay) * ey) / len2, 0.0, 1.0)
            cx = ax + t * ex
            cy = ay + t * ey
            d2 = (px - cx) ** 2 + (py - cy) ** 2
            np.minimum(min_d2, d2, out=min_d2)
        # Ray crossing test
        cond = (ay > py) != (by > py)
        if np.any(cond):
            x_int = ax + (py - ay) * (bx - ax) / (by - ay + 1e-18)
            inside ^= cond & (px < x_int)
    dist = np.sqrt(min_d2)
    signed_dist = np.where(inside, -dist, dist)
    cov = _smoothstep_cov(signed_dist, aa=aa)
    sub = alpha_buf[ymin:ymax, xmin:xmax]
    np.maximum(sub, cov, out=sub)


def sample_quadratic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    steps: int = 8,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / float(steps)
        mt = 1.0 - t
        x = mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0]
        y = mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1]
        pts.append((x, y))
    return pts


def sample_cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 10,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / float(steps)
        mt = 1.0 - t
        x = (
            mt * mt * mt * p0[0]
            + 3.0 * mt * mt * t * p1[0]
            + 3.0 * mt * t * t * p2[0]
            + t * t * t * p3[0]
        )
        y = (
            mt * mt * mt * p0[1]
            + 3.0 * mt * mt * t * p1[1]
            + 3.0 * mt * t * t * p2[1]
            + t * t * t * p3[1]
        )
        pts.append((x, y))
    return pts


# ---------------------------------------------------------------------------
# Vector Stroke Font System: Industrial DIN / Tech Sans + Felt-Tip Calligraphy
#
# Coordinates inside each glyph cell:
#   x in [0.0, advance_width], y in [0.0 (cap top), 1.0 (baseline)], descenders to ~1.26.
# Each stroke is either:
#   ("L", (x0, y0), (x1, y1), ...)         -> polyline
#   ("Q", (x0, y0), (cx, cy), (x1, y1))    -> quadratic Bezier
#   ("C", p0, p1, p2, p3)                  -> cubic Bezier
#   ("D", (cx, cy), radius_scale)          -> solid dot
# ---------------------------------------------------------------------------

GlyphDef = tuple[float, tuple[tuple[Any, ...], ...]]


def _oval(cx: float, cy: float, rx: float, ry: float) -> tuple[tuple[Any, ...], ...]:
    """4-quadrant smooth cubic oval approximation."""
    kx = rx * 0.5523
    ky = ry * 0.5523
    return (
        ("C", (cx, cy - ry), (cx + kx, cy - ry), (cx + rx, cy - ky), (cx + rx, cy)),
        ("C", (cx + rx, cy), (cx + rx, cy + ky), (cx + kx, cy + ry), (cx, cy + ry)),
        ("C", (cx, cy + ry), (cx - kx, cy + ry), (cx - rx, cy + ky), (cx - rx, cy)),
        ("C", (cx - rx, cy), (cx - rx, cy - ky), (cx - kx, cy - ry), (cx, cy - ry)),
    )


TECH_SANS_GLYPHS: dict[str, GlyphDef] = {
    " ": (0.42, ()),
    "A": (
        0.74,
        (
            ("L", (0.06, 1.00), (0.37, 0.00), (0.68, 1.00)),
            ("L", (0.17, 0.68), (0.57, 0.68)),
        ),
    ),
    "B": (
        0.70,
        (
            ("L", (0.10, 0.00), (0.10, 1.00)),
            ("L", (0.10, 0.00), (0.42, 0.00)),
            ("C", (0.42, 0.00), (0.62, 0.00), (0.62, 0.48), (0.42, 0.48)),
            ("L", (0.10, 0.48), (0.44, 0.48)),
            ("C", (0.44, 0.48), (0.65, 0.48), (0.65, 1.00), (0.44, 1.00)),
            ("L", (0.44, 1.00), (0.10, 1.00)),
        ),
    ),
    "C": (
        0.70,
        (
            ("C", (0.62, 0.22), (0.55, 0.00), (0.36, 0.00), (0.22, 0.06)),
            ("C", (0.22, 0.06), (0.08, 0.16), (0.08, 0.84), (0.22, 0.94)),
            ("C", (0.22, 0.94), (0.36, 1.00), (0.55, 1.00), (0.62, 0.78)),
        ),
    ),
    "D": (
        0.72,
        (
            ("L", (0.10, 0.00), (0.10, 1.00)),
            ("L", (0.10, 0.00), (0.36, 0.00)),
            ("C", (0.36, 0.00), (0.64, 0.02), (0.64, 0.98), (0.36, 1.00)),
            ("L", (0.36, 1.00), (0.10, 1.00)),
        ),
    ),
    "E": (
        0.64,
        (
            ("L", (0.56, 0.00), (0.10, 0.00), (0.10, 1.00), (0.58, 1.00)),
            ("L", (0.10, 0.49), (0.50, 0.49)),
        ),
    ),
    "F": (
        0.62,
        (
            ("L", (0.56, 0.00), (0.10, 0.00), (0.10, 1.00)),
            ("L", (0.10, 0.49), (0.49, 0.49)),
        ),
    ),
    "G": (
        0.74,
        (
            ("C", (0.64, 0.22), (0.56, 0.00), (0.36, 0.00), (0.21, 0.07)),
            ("C", (0.21, 0.07), (0.08, 0.18), (0.08, 0.82), (0.21, 0.93)),
            ("C", (0.21, 0.93), (0.36, 1.00), (0.56, 1.00), (0.64, 0.82)),
            ("L", (0.64, 0.82), (0.64, 0.52), (0.39, 0.52)),
        ),
    ),
    "H": (
        0.72,
        (
            ("L", (0.10, 0.00), (0.10, 1.00)),
            ("L", (0.62, 0.00), (0.62, 1.00)),
            ("L", (0.10, 0.49), (0.62, 0.49)),
        ),
    ),
    "I": (
        0.34,
        (
            ("L", (0.17, 0.00), (0.17, 1.00)),
            ("L", (0.06, 0.00), (0.28, 0.00)),
            ("L", (0.06, 1.00), (0.28, 1.00)),
        ),
    ),
    "J": (
        0.58,
        (
            ("L", (0.46, 0.00), (0.46, 0.74)),
            ("C", (0.46, 0.74), (0.46, 1.00), (0.10, 1.00), (0.08, 0.76)),
        ),
    ),
    "K": (
        0.70,
        (
            ("L", (0.10, 0.00), (0.10, 1.00)),
            ("L", (0.62, 0.00), (0.12, 0.54)),
            ("L", (0.24, 0.42), (0.64, 1.00)),
        ),
    ),
    "L": (0.60, (("L", (0.10, 0.00), (0.10, 1.00), (0.56, 1.00)),)),
    "M": (
        0.84,
        (("L", (0.10, 1.00), (0.10, 0.00), (0.42, 0.64), (0.74, 0.00), (0.74, 1.00)),),
    ),
    "N": (0.74, (("L", (0.10, 1.00), (0.10, 0.00), (0.64, 1.00), (0.64, 0.00)),)),
    "O": (0.76, _oval(0.38, 0.50, 0.29, 0.50)),
    "P": (
        0.68,
        (
            ("L", (0.10, 1.00), (0.10, 0.00), (0.40, 0.00)),
            ("C", (0.40, 0.00), (0.63, 0.00), (0.63, 0.54), (0.40, 0.54)),
            ("L", (0.40, 0.54), (0.10, 0.54)),
        ),
    ),
    "Q": (
        0.78,
        _oval(0.38, 0.50, 0.29, 0.50) + (("L", (0.46, 0.76), (0.70, 1.06)),),
    ),
    "R": (
        0.70,
        (
            ("L", (0.10, 1.00), (0.10, 0.00), (0.40, 0.00)),
            ("C", (0.40, 0.00), (0.62, 0.00), (0.62, 0.52), (0.40, 0.52)),
            ("L", (0.40, 0.52), (0.10, 0.52)),
            ("L", (0.37, 0.52), (0.63, 1.00)),
        ),
    ),
    "S": (
        0.68,
        (
            ("C", (0.60, 0.20), (0.56, 0.00), (0.34, 0.00), (0.19, 0.06)),
            ("C", (0.19, 0.06), (0.06, 0.14), (0.08, 0.42), (0.34, 0.48)),
            ("C", (0.34, 0.48), (0.62, 0.54), (0.65, 0.84), (0.50, 0.94)),
            ("C", (0.50, 0.94), (0.34, 1.02), (0.12, 0.98), (0.08, 0.78)),
        ),
    ),
    "T": (
        0.66,
        (
            ("L", (0.04, 0.00), (0.62, 0.00)),
            ("L", (0.33, 0.00), (0.33, 1.00)),
        ),
    ),
    "U": (
        0.72,
        (
            ("L", (0.10, 0.00), (0.10, 0.68)),
            ("C", (0.10, 0.68), (0.10, 1.02), (0.62, 1.02), (0.62, 0.68)),
            ("L", (0.62, 0.68), (0.62, 0.00)),
        ),
    ),
    "V": (0.72, (("L", (0.06, 0.00), (0.36, 1.00), (0.66, 0.00)),)),
    "W": (
        0.92,
        (("L", (0.06, 0.00), (0.24, 1.00), (0.46, 0.28), (0.68, 1.00), (0.86, 0.00)),),
    ),
    "X": (
        0.70,
        (
            ("L", (0.08, 0.00), (0.62, 1.00)),
            ("L", (0.62, 0.00), (0.08, 1.00)),
        ),
    ),
    "Y": (
        0.68,
        (
            ("L", (0.06, 0.00), (0.34, 0.50), (0.62, 0.00)),
            ("L", (0.34, 0.50), (0.34, 1.00)),
        ),
    ),
    "Z": (0.66, (("L", (0.08, 0.00), (0.58, 0.00), (0.08, 1.00), (0.58, 1.00)),)),
    # Lowercase (x-height at y=0.30..1.00)
    "a": (
        0.60,
        (
            ("Q", (0.11, 0.39), (0.31, 0.25), (0.49, 0.42)),
            ("L", (0.49, 0.42), (0.49, 1.00)),
            ("C", (0.49, 0.60), (0.08, 0.56), (0.06, 0.98), (0.30, 1.00)),
            ("Q", (0.30, 1.00), (0.44, 1.00), (0.49, 0.86)),
        ),
    ),
    "b": (
        0.62,
        (
            ("L", (0.11, 0.00), (0.11, 1.00)),
            ("C", (0.11, 0.48), (0.22, 0.26), (0.53, 0.28), (0.53, 0.65)),
            ("C", (0.53, 0.65), (0.53, 1.02), (0.22, 1.04), (0.11, 0.84)),
        ),
    ),
    "c": (
        0.56,
        (
            ("C", (0.49, 0.42), (0.42, 0.28), (0.12, 0.28), (0.10, 0.65)),
            ("C", (0.10, 0.65), (0.10, 1.02), (0.42, 1.02), (0.49, 0.88)),
        ),
    ),
    "d": (
        0.62,
        (
            ("L", (0.51, 0.00), (0.51, 1.00)),
            ("C", (0.51, 0.48), (0.40, 0.26), (0.09, 0.28), (0.09, 0.65)),
            ("C", (0.09, 0.65), (0.09, 1.02), (0.40, 1.04), (0.51, 0.84)),
        ),
    ),
    "e": (
        0.58,
        (
            ("L", (0.10, 0.64), (0.50, 0.64)),
            ("C", (0.50, 0.64), (0.52, 0.30), (0.10, 0.28), (0.10, 0.65)),
            ("C", (0.10, 0.65), (0.10, 1.02), (0.42, 1.02), (0.49, 0.88)),
        ),
    ),
    "f": (
        0.42,
        (
            ("Q", (0.37, 0.02), (0.19, 0.00), (0.19, 0.22)),
            ("L", (0.19, 0.22), (0.19, 1.00)),
            ("L", (0.06, 0.35), (0.34, 0.35)),
        ),
    ),
    "g": (
        0.62,
        (
            ("C", (0.51, 0.48), (0.40, 0.26), (0.09, 0.28), (0.09, 0.64)),
            ("C", (0.09, 0.64), (0.09, 1.00), (0.40, 1.02), (0.51, 0.82)),
            ("L", (0.51, 0.32), (0.51, 1.06)),
            ("C", (0.51, 1.06), (0.51, 1.28), (0.18, 1.28), (0.12, 1.15)),
        ),
    ),
    "h": (
        0.60,
        (
            ("L", (0.11, 0.00), (0.11, 1.00)),
            ("C", (0.11, 0.52), (0.18, 0.28), (0.50, 0.28), (0.50, 0.55)),
            ("L", (0.50, 0.55), (0.50, 1.00)),
        ),
    ),
    "i": (
        0.28,
        (
            ("L", (0.14, 0.32), (0.14, 1.00)),
            ("D", (0.14, 0.12), 1.15),
        ),
    ),
    "j": (
        0.30,
        (
            ("L", (0.18, 0.32), (0.18, 1.06)),
            ("Q", (0.18, 1.06), (0.17, 1.24), (0.05, 1.22)),
            ("D", (0.18, 0.12), 1.15),
        ),
    ),
    "k": (
        0.56,
        (
            ("L", (0.11, 0.00), (0.11, 1.00)),
            ("L", (0.49, 0.32), (0.13, 0.68)),
            ("L", (0.24, 0.58), (0.51, 1.00)),
        ),
    ),
    "l": (0.28, (("L", (0.14, 0.00), (0.14, 1.00)),)),
    "m": (
        0.86,
        (
            ("L", (0.10, 0.32), (0.10, 1.00)),
            ("C", (0.10, 0.50), (0.16, 0.28), (0.43, 0.28), (0.43, 0.52)),
            ("L", (0.43, 0.52), (0.43, 1.00)),
            ("C", (0.43, 0.50), (0.50, 0.28), (0.76, 0.28), (0.76, 0.52)),
            ("L", (0.76, 0.52), (0.76, 1.00)),
        ),
    ),
    "n": (
        0.60,
        (
            ("L", (0.11, 0.32), (0.11, 1.00)),
            ("C", (0.11, 0.52), (0.18, 0.28), (0.50, 0.28), (0.50, 0.55)),
            ("L", (0.50, 0.55), (0.50, 1.00)),
        ),
    ),
    "o": (0.62, _oval(0.31, 0.65, 0.22, 0.35)),
    "p": (
        0.62,
        (
            ("L", (0.11, 0.32), (0.11, 1.24)),
            ("C", (0.11, 0.48), (0.22, 0.26), (0.53, 0.28), (0.53, 0.65)),
            ("C", (0.53, 0.65), (0.53, 1.02), (0.22, 1.04), (0.11, 0.84)),
        ),
    ),
    "q": (
        0.62,
        (
            ("L", (0.51, 0.32), (0.51, 1.24)),
            ("C", (0.51, 0.48), (0.40, 0.26), (0.09, 0.28), (0.09, 0.65)),
            ("C", (0.09, 0.65), (0.09, 1.02), (0.40, 1.04), (0.51, 0.84)),
        ),
    ),
    "r": (
        0.44,
        (
            ("L", (0.12, 0.32), (0.12, 1.00)),
            ("Q", (0.12, 0.52), (0.20, 0.30), (0.39, 0.33)),
        ),
    ),
    "s": (
        0.54,
        (
            ("C", (0.46, 0.43), (0.41, 0.28), (0.10, 0.28), (0.10, 0.48)),
            ("C", (0.10, 0.48), (0.10, 0.64), (0.48, 0.64), (0.48, 0.83)),
            ("C", (0.48, 0.83), (0.48, 1.02), (0.14, 1.02), (0.09, 0.88)),
        ),
    ),
    "t": (
        0.42,
        (
            ("L", (0.19, 0.08), (0.19, 0.84)),
            ("Q", (0.19, 0.84), (0.19, 1.00), (0.36, 0.99)),
            ("L", (0.06, 0.34), (0.35, 0.34)),
        ),
    ),
    "u": (
        0.60,
        (
            ("L", (0.11, 0.32), (0.11, 0.78)),
            ("C", (0.11, 0.78), (0.11, 1.02), (0.49, 1.02), (0.49, 0.78)),
            ("L", (0.49, 0.32), (0.49, 1.00)),
        ),
    ),
    "v": (0.56, (("L", (0.07, 0.32), (0.28, 1.00), (0.49, 0.32)),)),
    "w": (
        0.78,
        (("L", (0.06, 0.32), (0.21, 1.00), (0.39, 0.46), (0.57, 1.00), (0.72, 0.32)),),
    ),
    "x": (
        0.54,
        (
            ("L", (0.08, 0.32), (0.46, 1.00)),
            ("L", (0.46, 0.32), (0.08, 1.00)),
        ),
    ),
    "y": (
        0.58,
        (
            ("L", (0.08, 0.32), (0.29, 0.96)),
            ("L", (0.50, 0.32), (0.24, 1.15)),
            ("Q", (0.24, 1.15), (0.18, 1.25), (0.08, 1.24)),
        ),
    ),
    "z": (0.52, (("L", (0.08, 0.32), (0.44, 0.32), (0.08, 1.00), (0.44, 1.00)),)),
    # Digits
    "0": (0.68, _oval(0.34, 0.50, 0.25, 0.50)),
    "1": (
        0.54,
        (
            ("L", (0.14, 0.22), (0.31, 0.00), (0.31, 1.00)),
            ("L", (0.13, 1.00), (0.47, 1.00)),
        ),
    ),
    "2": (
        0.66,
        (
            ("C", (0.10, 0.24), (0.14, 0.00), (0.56, 0.00), (0.56, 0.26)),
            ("C", (0.56, 0.26), (0.56, 0.48), (0.24, 0.72), (0.09, 1.00)),
            ("L", (0.09, 1.00), (0.58, 1.00)),
        ),
    ),
    "3": (
        0.66,
        (
            ("C", (0.11, 0.18), (0.18, 0.00), (0.55, 0.00), (0.55, 0.24)),
            ("C", (0.55, 0.24), (0.55, 0.44), (0.38, 0.48), (0.26, 0.48)),
            ("C", (0.26, 0.48), (0.58, 0.48), (0.58, 0.76), (0.56, 0.80)),
            ("C", (0.56, 0.80), (0.52, 1.02), (0.16, 1.02), (0.10, 0.82)),
        ),
    ),
    "4": (
        0.68,
        (
            ("L", (0.49, 1.00), (0.49, 0.00), (0.08, 0.68), (0.61, 0.68)),
        ),
    ),
    "5": (
        0.66,
        (
            ("L", (0.55, 0.00), (0.15, 0.00), (0.12, 0.46)),
            ("C", (0.12, 0.46), (0.26, 0.34), (0.58, 0.38), (0.58, 0.68)),
            ("C", (0.58, 0.68), (0.58, 1.02), (0.18, 1.04), (0.10, 0.82)),
        ),
    ),
    "6": (
        0.66,
        (
            ("C", (0.53, 0.12), (0.38, -0.02), (0.10, 0.08), (0.10, 0.58)),
            ("C", (0.10, 0.58), (0.10, 1.02), (0.56, 1.02), (0.56, 0.68)),
            ("C", (0.56, 0.68), (0.56, 0.36), (0.16, 0.36), (0.10, 0.58)),
        ),
    ),
    "7": (0.64, (("L", (0.08, 0.00), (0.58, 0.00), (0.24, 1.00)),)),
    "8": (
        0.66,
        _oval(0.33, 0.24, 0.21, 0.24) + _oval(0.33, 0.74, 0.24, 0.26),
    ),
    "9": (
        0.66,
        (
            ("C", (0.13, 0.88), (0.28, 1.02), (0.56, 0.92), (0.56, 0.42)),
            ("C", (0.56, 0.42), (0.56, -0.02), (0.10, -0.02), (0.10, 0.32)),
            ("C", (0.10, 0.32), (0.10, 0.64), (0.50, 0.64), (0.56, 0.42)),
        ),
    ),
    # Subscript 4 (U+2084) lowered cleanly below baseline
    "\u2084": (
        0.48,
        (
            ("L", (0.35, 1.18), (0.35, 0.52), (0.06, 0.97), (0.43, 0.97)),
        ),
    ),
    # Punctuation
    ".": (0.26, (("D", (0.13, 0.95), 1.35),)),
    ",": (
        0.28,
        (
            ("D", (0.15, 0.93), 1.25),
            ("Q", (0.16, 0.94), (0.17, 1.08), (0.07, 1.18)),
        ),
    ),
    "-": (0.44, (("L", (0.08, 0.54), (0.36, 0.54)),)),
    "\u2014": (0.86, (("L", (0.06, 0.54), (0.80, 0.54)),)),  # em-dash —
    "\u00b7": (0.38, (("D", (0.19, 0.52), 1.45),)),  # middle dot ·
    "/": (0.46, (("L", (0.39, 0.00), (0.07, 1.02)),)),
    "(": (0.36, (("C", (0.28, -0.04), (0.06, 0.24), (0.06, 0.80), (0.28, 1.08)),)),
    ")": (0.36, (("C", (0.08, -0.04), (0.30, 0.24), (0.30, 0.80), (0.08, 1.08)),)),
    ":": (
        0.28,
        (
            ("D", (0.14, 0.36), 1.25),
            ("D", (0.14, 0.92), 1.25),
        ),
    ),
}

# Organic felt-tip handwritten marker glyphs for the 5 masking tape labels.
HANDWRITTEN_MARKER_GLYPHS: dict[str, GlyphDef] = {
    "A": (
        0.74,
        (
            ("Q", (0.07, 1.02), (0.23, 0.48), (0.41, -0.02)),
            ("Q", (0.41, -0.02), (0.54, 0.49), (0.67, 1.01)),
            ("Q", (0.17, 0.66), (0.38, 0.62), (0.61, 0.64)),
        ),
    ),
    "C": (
        0.68,
        (
            ("C", (0.62, 0.16), (0.48, -0.04), (0.14, 0.04), (0.08, 0.52)),
            ("C", (0.08, 0.52), (0.04, 0.96), (0.36, 1.06), (0.63, 0.84)),
        ),
    ),
    "H": (
        0.72,
        (
            ("Q", (0.13, -0.02), (0.11, 0.50), (0.09, 1.02)),
            ("Q", (0.63, 0.00), (0.60, 0.50), (0.59, 1.01)),
            ("Q", (0.10, 0.53), (0.36, 0.47), (0.62, 0.49)),
        ),
    ),
    "N": (
        0.76,
        (
            ("Q", (0.10, 1.01), (0.12, 0.50), (0.14, 0.00)),
            ("Q", (0.14, 0.00), (0.40, 0.52), (0.62, 1.00)),
            ("Q", (0.62, 1.00), (0.65, 0.50), (0.68, -0.01)),
        ),
    ),
    "a": (
        0.58,
        (
            ("C", (0.48, 0.48), (0.36, 0.28), (0.08, 0.36), (0.08, 0.72)),
            ("C", (0.08, 0.72), (0.08, 1.03), (0.38, 1.02), (0.48, 0.76)),
            ("Q", (0.49, 0.38), (0.47, 0.74), (0.53, 1.01)),
        ),
    ),
    "b": (
        0.60,
        (
            ("Q", (0.13, -0.02), (0.11, 0.50), (0.12, 1.00)),
            ("C", (0.12, 0.52), (0.24, 0.28), (0.54, 0.36), (0.52, 0.70)),
            ("C", (0.52, 0.70), (0.50, 1.02), (0.22, 1.03), (0.12, 0.88)),
        ),
    ),
    "d": (
        0.62,
        (
            ("C", (0.49, 0.50), (0.36, 0.28), (0.07, 0.38), (0.08, 0.72)),
            ("C", (0.08, 0.72), (0.09, 1.03), (0.38, 1.02), (0.49, 0.78)),
            ("Q", (0.53, -0.02), (0.50, 0.52), (0.53, 1.01)),
        ),
    ),
    "e": (
        0.56,
        (
            ("Q", (0.11, 0.66), (0.36, 0.62), (0.49, 0.56)),
            ("C", (0.49, 0.56), (0.50, 0.30), (0.12, 0.28), (0.09, 0.66)),
            ("C", (0.09, 0.66), (0.08, 1.02), (0.38, 1.04), (0.51, 0.88)),
        ),
    ),
    "g": (
        0.60,
        (
            ("C", (0.49, 0.46), (0.36, 0.28), (0.08, 0.38), (0.09, 0.68)),
            ("C", (0.09, 0.68), (0.10, 0.98), (0.38, 0.99), (0.49, 0.76)),
            ("Q", (0.50, 0.36), (0.50, 0.82), (0.46, 1.12)),
            ("C", (0.46, 1.12), (0.41, 1.32), (0.16, 1.30), (0.10, 1.14)),
        ),
    ),
    "n": (
        0.58,
        (
            ("Q", (0.11, 0.36), (0.10, 0.68), (0.10, 1.01)),
            ("C", (0.10, 0.54), (0.20, 0.28), (0.48, 0.30), (0.49, 0.58)),
            ("Q", (0.49, 0.58), (0.49, 0.82), (0.52, 1.01)),
        ),
    ),
    "o": (
        0.58,
        (
            ("C", (0.32, 0.32), (0.54, 0.32), (0.54, 0.98), (0.29, 1.00)),
            ("C", (0.29, 1.00), (0.06, 1.00), (0.06, 0.34), (0.33, 0.33)),
        ),
    ),
    "r": (
        0.44,
        (
            ("Q", (0.13, 0.34), (0.12, 0.68), (0.11, 1.01)),
            ("Q", (0.12, 0.56), (0.22, 0.30), (0.40, 0.36)),
        ),
    ),
    "y": (
        0.56,
        (
            ("Q", (0.08, 0.34), (0.19, 0.68), (0.29, 0.96)),
            ("Q", (0.50, 0.34), (0.35, 0.78), (0.20, 1.24)),
            ("Q", (0.20, 1.24), (0.15, 1.30), (0.07, 1.25)),
        ),
    ),
    "(": (0.38, (("C", (0.31, -0.04), (0.06, 0.26), (0.06, 0.82), (0.29, 1.10)),)),
    ")": (0.38, (("C", (0.09, -0.04), (0.32, 0.26), (0.32, 0.82), (0.09, 1.10)),)),
    "\u2084": (
        0.50,
        (
            ("Q", (0.35, 0.54), (0.21, 0.78), (0.06, 0.99)),
            ("Q", (0.06, 0.99), (0.25, 0.97), (0.45, 0.97)),
            ("Q", (0.36, 0.52), (0.35, 0.86), (0.34, 1.22)),
        ),
    ),
}


def measure_text_width(
    text: str,
    font_size: float,
    *,
    tracking: float = 0.08,
    handwritten: bool = False,
) -> float:
    """Measure pixel width of ``text`` rendered at ``font_size``."""
    table = HANDWRITTEN_MARKER_GLYPHS if handwritten else TECH_SANS_GLYPHS
    total = 0.0
    for idx, ch in enumerate(text):
        g = table.get(ch) or TECH_SANS_GLYPHS.get(ch) or TECH_SANS_GLYPHS[" "]
        total += g[0] * font_size
        if idx < len(text) - 1:
            total += tracking * font_size
    return total


def _collect_text_segments(
    text: str,
    x_start: float,
    y_top: float,
    font_size: float,
    stroke_radius: float,
    *,
    tracking: float = 0.08,
    handwritten: bool = False,
    seed: int = 0,
) -> list[tuple[float, float, float, float, float, float]]:
    """Convert string into a list of tapered capsule segments ``(x0,y0,x1,y1,r0,r1)``."""
    table = HANDWRITTEN_MARKER_GLYPHS if handwritten else TECH_SANS_GLYPHS
    segments: list[tuple[float, float, float, float, float, float]] = []
    cx = x_start
    for c_idx, ch in enumerate(text):
        glyph = table.get(ch) or TECH_SANS_GLYPHS.get(ch) or TECH_SANS_GLYPHS[" "]
        adv, strokes = glyph
        # Subtle organic hand jitter for felt-tip marker mode
        if handwritten:
            slant = -0.08 + 0.03 * _seeded_float(seed, c_idx * 17 + 1)
            dy_j = 0.038 * font_size * _seeded_float(seed, c_idx * 17 + 2)
            sc_j = 1.0 + 0.045 * _seeded_float(seed, c_idx * 17 + 3)
            r_char = stroke_radius * (1.0 + 0.10 * _seeded_float(seed, c_idx * 17 + 4))
        else:
            slant = 0.0
            dy_j = 0.0
            sc_j = 1.0
            r_char = stroke_radius

        def _xform(pt: tuple[float, float]) -> tuple[float, float]:
            gx, gy = pt
            # Slant top slightly right like natural right-handed felt-tip lettering
            sx = cx + (gx * sc_j + slant * (0.5 - gy)) * font_size
            sy = y_top + dy_j + gy * sc_j * font_size
            return (sx, sy)

        for s_idx, st in enumerate(strokes):
            kind = st[0]
            if kind == "D":
                px, py = _xform(st[1])
                rd = r_char * float(st[2])
                segments.append((px, py, px, py, rd, rd))
                continue
            if kind == "L":
                pts = [_xform(p) for p in st[1:]]
            elif kind == "Q":
                pts = [_xform(p) for p in sample_quadratic_bezier(st[1], st[2], st[3], steps=8)]
            elif kind == "C":
                pts = [
                    _xform(p)
                    for p in sample_cubic_bezier(st[1], st[2], st[3], st[4], steps=10)
                ]
            else:
                continue

            n_seg = len(pts) - 1
            for i in range(n_seg):
                p0 = pts[i]
                p1 = pts[i + 1]
                if handwritten:
                    # Slight pressure modulation: fuller on downstrokes, tapered exits
                    t0 = i / max(1.0, float(n_seg))
                    t1 = (i + 1) / max(1.0, float(n_seg))
                    dy_seg = p1[1] - p0[1]
                    dx_seg = p1[0] - p0[0]
                    down_boost = 1.08 if dy_seg > abs(dx_seg) * 0.4 else 0.96
                    # Subtle exit taper at very end of stroke
                    e0 = 0.90 if (i == 0 and s_idx > 0) else 1.0
                    e1 = 0.84 if (i == n_seg - 1) else 1.0
                    # Micro hand pressure wave
                    w0 = 1.0 + 0.06 * math.sin(t0 * math.pi * 2.0 + s_idx)
                    w1 = 1.0 + 0.06 * math.sin(t1 * math.pi * 2.0 + s_idx)
                    r0 = r_char * down_boost * e0 * w0
                    r1 = r_char * down_boost * e1 * w1
                else:
                    r0 = r_char
                    r1 = r_char
                segments.append((p0[0], p0[1], p1[0], p1[1], r0, r1))

        cx += (adv + tracking) * font_size
    return segments


def render_text_to_alpha(
    alpha_buf: np.ndarray,
    text: str,
    x: float,
    y_top: float,
    font_size: float,
    stroke_radius: float,
    *,
    align: str = "left",  # "left" | "center" | "right"
    tracking: float = 0.08,
    handwritten: bool = False,
    seed: int = 0,
    aa: float = 1.05,
) -> None:
    """Render anti-aliased vector text into ``alpha_buf``."""
    width = measure_text_width(text, font_size, tracking=tracking, handwritten=handwritten)
    if align == "center":
        x_start = x - 0.5 * width
    elif align == "right":
        x_start = x - width
    else:
        x_start = x
    segs = _collect_text_segments(
        text,
        x_start,
        y_top,
        font_size,
        stroke_radius,
        tracking=tracking,
        handwritten=handwritten,
        seed=seed,
    )
    draw_capsules_sdf(alpha_buf, segs, aa=aa)


# ---------------------------------------------------------------------------
# Deterministic Dual-Python FreeType 2 TrueType Rasterizer (ctypes, ZERO PIL)
# ---------------------------------------------------------------------------

_FT_LIB_CANDIDATES: tuple[str, ...] = (
    "/lib/x86_64-linux-gnu/libfreetype.so.6",
    "/usr/lib/x86_64-linux-gnu/libfreetype.so.6",
    "libfreetype.so.6",
)

_FONT_INDUSTRIAL_BOLD: tuple[str, ...] = (
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
)

_FONT_INDUSTRIAL_NARROW_BOLD: tuple[str, ...] = (
    "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)

_FONT_INDUSTRIAL_REGULAR: tuple[str, ...] = (
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
)

_FONT_MARKER_HANDWRITTEN: tuple[str, ...] = (
    "/usr/share/fonts/truetype/yusei-magic/YuseiMagic-Regular.ttf",
    "/usr/share/fonts/truetype/fifthhorseman/dkgBd.ttf",
    "/usr/share/fonts/truetype/humor-sans/Humor-Sans.ttf",
)


class _FT_Vector(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _FT_Bitmap(ctypes.Structure):
    _fields_ = [
        ("rows", ctypes.c_uint),
        ("width", ctypes.c_uint),
        ("pitch", ctypes.c_int),
        ("buffer", ctypes.POINTER(ctypes.c_ubyte)),
        ("num_grays", ctypes.c_ushort),
        ("pixel_mode", ctypes.c_ubyte),
        ("palette_mode", ctypes.c_ubyte),
        ("palette", ctypes.c_void_p),
    ]


class _FreeTypeEngine:
    """LP64 Linux ctypes wrapper around system ``libfreetype.so.6``.

    Guaranteed bit-exact across host Python 3.12 and Blender 5.2 bundled Python 3.13
    because both execute the exact same native shared library and TrueType files.
    """

    _FACE_GLYPH_OFFSET = 152
    _FACE_SIZE_OFFSET = 160
    _SLOT_ADVANCE_OFFSET = 128
    _SLOT_BITMAP_OFFSET = 152
    _SLOT_BITMAP_LEFT_OFFSET = 192
    _SLOT_BITMAP_TOP_OFFSET = 196
    _SIZE_ASCENDER_OFFSET = 48
    _FT_LOAD_RENDER = 4
    _FT_KERNING_DEFAULT = 0

    def __init__(self) -> None:
        self.available = False
        self._lib: Any = None
        self._ft_library = ctypes.c_void_p()
        self._faces: dict[str, ctypes.c_void_p] = {}
        if ctypes.sizeof(ctypes.c_void_p) != 8 or ctypes.sizeof(ctypes.c_long) != 8:
            return
        for path in _FT_LIB_CANDIDATES:
            try:
                lib = ctypes.CDLL(path)
                lib.FT_Init_FreeType.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
                lib.FT_Init_FreeType.restype = ctypes.c_int
                lib.FT_New_Face.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_char_p,
                    ctypes.c_long,
                    ctypes.POINTER(ctypes.c_void_p),
                ]
                lib.FT_New_Face.restype = ctypes.c_int
                lib.FT_Set_Pixel_Sizes.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint]
                lib.FT_Set_Pixel_Sizes.restype = ctypes.c_int
                lib.FT_Get_Char_Index.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
                lib.FT_Get_Char_Index.restype = ctypes.c_uint
                lib.FT_Get_Kerning.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint,
                    ctypes.c_uint,
                    ctypes.c_uint,
                    ctypes.POINTER(_FT_Vector),
                ]
                lib.FT_Get_Kerning.restype = ctypes.c_int
                lib.FT_Load_Glyph.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int32]
                lib.FT_Load_Glyph.restype = ctypes.c_int
                if lib.FT_Init_FreeType(ctypes.byref(self._ft_library)) == 0:
                    self._lib = lib
                    self.available = True
                    return
            except OSError:
                continue

    def _get_face(self, font_path: str) -> ctypes.c_void_p | None:
        if not self.available or not os.path.isfile(font_path):
            return None
        cached = self._faces.get(font_path)
        if cached is not None:
            return cached
        face = ctypes.c_void_p()
        rc = self._lib.FT_New_Face(self._ft_library, font_path.encode("utf-8"), 0, ctypes.byref(face))
        if rc != 0 or not face.value:
            return None
        self._faces[font_path] = face
        return face

    def render_glyphs(
        self,
        font_path: str,
        text: str,
        pixel_size: int,
        *,
        tracking_px: float = 0.0,
        expand_subscripts: bool = True,
    ) -> tuple[list[dict[str, Any]], float, float] | None:
        """Render each glyph to a float64 coverage array and return ``(glyphs, total_w, ascender)``."""
        face = self._get_face(font_path)
        if face is None:
            return None
        px = max(6, int(round(pixel_size)))
        if self._lib.FT_Set_Pixel_Sizes(face, 0, px) != 0:
            return None

        face_addr = int(face.value)
        size_ptr = ctypes.c_void_p.from_address(face_addr + self._FACE_SIZE_OFFSET).value
        ascender = (
            ctypes.c_long.from_address(int(size_ptr) + self._SIZE_ASCENDER_OFFSET).value / 64.0
            if size_ptr
            else px * 0.80
        )

        glyphs: list[dict[str, Any]] = []
        pen_x = 0.0
        prev_idx = 0
        sub_map = {"\u2084": "4", "\u2082": "2", "\u2083": "3"}

        for ch in text:
            is_sub = expand_subscripts and ch in sub_map
            draw_ch = sub_map[ch] if is_sub else ch
            cur_px = max(6, int(round(px * 0.62))) if is_sub else px
            if self._lib.FT_Set_Pixel_Sizes(face, 0, cur_px) != 0:
                return None

            gidx = self._lib.FT_Get_Char_Index(face, ord(draw_ch))
            if prev_idx and gidx and not is_sub:
                kern = _FT_Vector()
                if self._lib.FT_Get_Kerning(face, prev_idx, gidx, self._FT_KERNING_DEFAULT, ctypes.byref(kern)) == 0:
                    pen_x += kern.x / 64.0

            if self._lib.FT_Load_Glyph(face, gidx, self._FT_LOAD_RENDER) != 0:
                prev_idx = 0
                continue

            slot_addr = int(ctypes.c_void_p.from_address(face_addr + self._FACE_GLYPH_OFFSET).value)
            adv = _FT_Vector.from_address(slot_addr + self._SLOT_ADVANCE_OFFSET)
            bmp = _FT_Bitmap.from_address(slot_addr + self._SLOT_BITMAP_OFFSET)
            bleft = int(ctypes.c_int.from_address(slot_addr + self._SLOT_BITMAP_LEFT_OFFSET).value)
            btop = int(ctypes.c_int.from_address(slot_addr + self._SLOT_BITMAP_TOP_OFFSET).value)

            rows = int(bmp.rows)
            cols = int(bmp.width)
            pitch = int(bmp.pitch)
            cov = None
            if rows > 0 and cols > 0 and bmp.buffer:
                stride = abs(pitch)
                raw = ctypes.string_at(bmp.buffer, rows * stride)
                arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, stride)[:, :cols]
                if pitch < 0:
                    arr = arr[::-1, :]
                cov = arr.astype(np.float64) * (1.0 / 255.0)

            y_shift = (0.28 * px) if is_sub else 0.0
            glyphs.append(
                {
                    "char": ch,
                    "x": pen_x + bleft,
                    "y_from_baseline": -btop + y_shift,
                    "bitmap": cov,
                    "is_sub": is_sub,
                }
            )
            pen_x += (adv.x / 64.0) + tracking_px
            prev_idx = 0 if is_sub else gidx

        if glyphs and tracking_px:
            pen_x -= tracking_px
        return glyphs, pen_x, ascender


_FT_ENGINE: _FreeTypeEngine | None = None


def _get_ft_engine() -> _FreeTypeEngine:
    global _FT_ENGINE
    if _FT_ENGINE is None:
        _FT_ENGINE = _FreeTypeEngine()
    return _FT_ENGINE


def _resolve_font_path(candidates: tuple[str, ...]) -> str | None:
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


def _render_truetype_text_to_alpha(
    alpha_buf: np.ndarray,
    text: str,
    *,
    font_candidates: tuple[str, ...],
    x: float,
    y_top: float,
    pixel_size: float,
    align: str = "center",
    tracking_px: float = 0.0,
    max_width: float | None = None,
    bold_dilate: int = 0,
    handwritten_seed: int | None = None,
    fallback_stroke_radius: float = 2.0,
    fallback_tracking: float = 0.10,
    fallback_handwritten: bool = False,
) -> bool:
    """Rasterize TrueType text into ``alpha_buf`` via ctypes FreeType 2 (fallback to SDF)."""
    eng = _get_ft_engine()
    font_path = _resolve_font_path(font_candidates)
    if eng.available and font_path is not None:
        px = max(8, int(round(pixel_size)))
        res = eng.render_glyphs(font_path, text, px, tracking_px=tracking_px)
        if res is not None:
            glyphs, total_w, ascender = res
            if max_width is not None and total_w > max_width and total_w > 1.0:
                scale = max_width / total_w
                px = max(8, int(math.floor(px * scale)))
                res = eng.render_glyphs(font_path, text, px, tracking_px=tracking_px * scale)
                if res is not None:
                    glyphs, total_w, ascender = res

            if align == "center":
                origin_x = x - 0.5 * total_w
            elif align == "right":
                origin_x = x - total_w
            else:
                origin_x = x

            # Align optical cap-height top cleanly to y_top
            baseline_y = y_top + ascender * 0.88
            h, w = alpha_buf.shape

            for idx, g in enumerate(glyphs):
                cov = g["bitmap"]
                if cov is None:
                    continue
                if bold_dilate > 0:
                    # Subtle horizontal/vertical stem thickening for heavy silkscreen ink
                    d = cov.copy()
                    if cov.shape[1] > 1:
                        d[:, 1:] = np.maximum(d[:, 1:], cov[:, :-1] * 0.72)
                    if bold_dilate >= 2 and cov.shape[0] > 1:
                        d[1:, :] = np.maximum(d[1:, :], cov[:-1, :] * 0.45)
                    cov = d

                jx = 0.0
                jy = 0.0
                if handwritten_seed is not None:
                    jx = _seeded_float(handwritten_seed, 41 + idx * 13) * 1.4
                    jy = _seeded_float(handwritten_seed, 97 + idx * 17) * 2.4

                gx0 = int(round(origin_x + g["x"] + jx))
                gy0 = int(round(baseline_y + g["y_from_baseline"] + jy))
                gh, gw = cov.shape

                sx0 = max(0, -gx0)
                sy0 = max(0, -gy0)
                dx0 = max(0, gx0)
                dy0 = max(0, gy0)
                dx1 = min(w, gx0 + gw)
                dy1 = min(h, gy0 + gh)
                if dx1 <= dx0 or dy1 <= dy0:
                    continue
                sub_src = cov[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]
                sub_dst = alpha_buf[dy0:dy1, dx0:dx1]
                np.maximum(sub_dst, sub_src, out=sub_dst)
            return True

    # Fallback: deterministic pure-NumPy analytic capsule SDF
    render_text_to_alpha(
        alpha_buf,
        text,
        x=x,
        y_top=y_top,
        font_size=pixel_size * 0.88,
        stroke_radius=fallback_stroke_radius,
        align=align,
        tracking=fallback_tracking,
        handwritten=fallback_handwritten,
        seed=handwritten_seed or 0,
    )
    return False


# ---------------------------------------------------------------------------
# 1. Dual Mirrored MODEL G-5000 Anodized Aluminum Front Plaques (1024 x 742)
# ---------------------------------------------------------------------------


def _draw_warning_triangle_with_bolt(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
) -> None:
    """Draw equilateral warning triangle with crisp yellow-white lightning bolt."""
    h, w, _ = canvas.shape
    top = (cx, cy - radius)
    bl = (cx - radius * 0.92, cy + radius * 0.68)
    br = (cx + radius * 0.92, cy + radius * 0.68)

    tri_fill = np.zeros((h, w), dtype=np.float64)
    fill_polygon_aa(tri_fill, [top, br, bl], aa=1.1)
    _composite_color(canvas, tri_fill, (132.0, 14.0, 14.0), opacity=0.92)

    tri_stroke = np.zeros((h, w), dtype=np.float64)
    sw = max(2.2, radius * 0.11)
    draw_capsules_sdf(
        tri_stroke,
        [
            (top[0], top[1], br[0], br[1], sw * 0.5, sw * 0.5),
            (br[0], br[1], bl[0], bl[1], sw * 0.5, sw * 0.5),
            (bl[0], bl[1], top[0], top[1], sw * 0.5, sw * 0.5),
        ],
        aa=1.1,
    )
    _composite_color(canvas, tri_stroke, (246.0, 244.0, 238.0), opacity=1.0)

    s = radius
    bolt = [
        (cx + 0.04 * s, cy - 0.54 * s),
        (cx - 0.24 * s, cy + 0.06 * s),
        (cx - 0.01 * s, cy + 0.06 * s),
        (cx - 0.16 * s, cy + 0.54 * s),
        (cx + 0.26 * s, cy - 0.08 * s),
        (cx + 0.03 * s, cy - 0.08 * s),
    ]
    bolt_alpha = np.zeros((h, w), dtype=np.float64)
    fill_polygon_aa(bolt_alpha, bolt, aa=1.0)
    _composite_color(canvas, bolt_alpha, (255.0, 244.0, 186.0), opacity=1.0)


def generate_plaque_texture(channel: str) -> np.ndarray:
    """Generate a crisp ``1024x742`` anodized aluminum ``MODEL G-5000`` front plaque."""
    key = channel.lower()
    if key not in PLAQUE_TEXTS:
        raise ValueError(f"Unsupported plaque channel {channel!r}; expected 'argon' or 'neon'")
    pt = PLAQUE_TEXTS[key]
    spec = TEXTURE_SPECS[f"plaque_{key}"]
    w, h = spec.width, spec.height
    seed = 5001 if key == "argon" else 5004

    canvas = np.zeros((h, w, 4), dtype=np.float64)
    canvas[:, :, 3] = 255.0

    # 1. Brushed silver-aluminum base frame (anisotropic horizontal lathe/brush streaks + subtle patina)
    brush = _fbm_tileable(h, w, ((6, 128, 0.52), (16, 256, 0.33), (4, 32, 0.15)), seed)
    wear = _fbm_tileable(h, w, ((8, 8, 0.55), (24, 24, 0.45)), seed + 71)
    yy = np.linspace(0.0, 1.0, h, dtype=np.float64)[:, None]
    bevel_grad = 188.0 - 20.0 * yy + (brush - 0.5) * 32.0 - (wear - 0.5) * 10.0
    canvas[:, :, 0] = np.clip(bevel_grad + 2.0, 0.0, 255.0)
    canvas[:, :, 1] = np.clip(bevel_grad + 3.0, 0.0, 255.0)
    canvas[:, :, 2] = np.clip(bevel_grad + 6.0, 0.0, 255.0)

    # Outer dark chamfer rim
    outer_rim = np.zeros((h, w), dtype=np.float64)
    stroke_rounded_rect_sdf(outer_rim, 3.0, 3.0, w - 3.0, h - 3.0, 10.0, 4.0)
    _composite_color(canvas, outer_rim, (64.0, 68.0, 74.0), opacity=0.88)

    # 2. Inner dark anodized charcoal face (#121418 with fine brushed grain & subtle scuff patina)
    inner_mask = np.zeros((h, w), dtype=np.float64)
    fill_rounded_rect_sdf(inner_mask, 24.0, 24.0, w - 24.0, h - 24.0, 8.0)
    dark_base = 18.0 + (brush - 0.5) * 7.5 + (wear - 0.5) * 4.5
    inv = 1.0 - inner_mask
    canvas[:, :, 0] = canvas[:, :, 0] * inv + dark_base * inner_mask
    canvas[:, :, 1] = canvas[:, :, 1] * inv + (dark_base + 1.8) * inner_mask
    canvas[:, :, 2] = canvas[:, :, 2] * inv + (dark_base + 4.8) * inner_mask

    # Crisp thin silver inner hairline border
    inner_border = np.zeros((h, w), dtype=np.float64)
    stroke_rounded_rect_sdf(inner_border, 31.0, 31.0, w - 31.0, h - 31.0, 5.0, 2.4)
    _composite_color(canvas, inner_border, (196.0, 202.0, 210.0), opacity=0.92)

    # 3. Crimson-red DANGER header band (#B41616) + white inner frame + warning triangles
    red_band = np.zeros((h, w), dtype=np.float64)
    fill_rounded_rect_sdf(red_band, 44.0, 46.0, w - 44.0, 174.0, 4.0)
    red_shade = (brush - 0.5) * 10.0
    red_r = np.clip(182.0 + red_shade, 0.0, 255.0)
    red_g = np.clip(22.0 + red_shade * 0.25, 0.0, 255.0)
    red_b = np.clip(22.0 + red_shade * 0.25, 0.0, 255.0)
    inv_r = 1.0 - red_band
    canvas[:, :, 0] = canvas[:, :, 0] * inv_r + red_r * red_band
    canvas[:, :, 1] = canvas[:, :, 1] * inv_r + red_g * red_band
    canvas[:, :, 2] = canvas[:, :, 2] * inv_r + red_b * red_band

    red_frame = np.zeros((h, w), dtype=np.float64)
    stroke_rounded_rect_sdf(red_frame, 52.0, 54.0, w - 52.0, 166.0, 3.0, 2.6)
    _composite_color(canvas, red_frame, (242.0, 240.0, 236.0), opacity=0.95)

    # Left & right equilateral warning triangles with lightning bolts
    _draw_warning_triangle_with_bolt(canvas, 140.0, 113.0, 40.0)
    _draw_warning_triangle_with_bolt(canvas, w - 140.0, 113.0, 40.0)

    # Bold TrueType industrial silkscreen typography (LiberationSans-Bold / Narrow-Bold)
    white_txt = np.zeros((h, w), dtype=np.float64)
    _render_truetype_text_to_alpha(
        white_txt,
        pt.header,
        font_candidates=_FONT_INDUSTRIAL_BOLD,
        x=w * 0.5,
        y_top=74.0,
        pixel_size=90.0,
        align="center",
        tracking_px=11.0,
        max_width=520.0,
        bold_dilate=1,
        fallback_stroke_radius=4.8,
        fallback_tracking=0.22,
    )

    # 4. Line 1: 5,000 V AC · HIGH VOLTAGE (large bold white)
    _render_truetype_text_to_alpha(
        white_txt,
        pt.line1,
        font_candidates=_FONT_INDUSTRIAL_BOLD,
        x=w * 0.5,
        y_top=214.0,
        pixel_size=56.0,
        align="center",
        tracking_px=2.2,
        max_width=860.0,
        bold_dilate=1,
        fallback_stroke_radius=3.1,
        fallback_tracking=0.10,
    )

    # Divider Rule 1
    div_buf = np.zeros((h, w), dtype=np.float64)
    fill_rounded_rect_sdf(div_buf, 66.0, 286.0, w - 66.0, 289.0, 0.5)

    # 5. Line 2: CH. 1 — ARGON (Ar) TUBE / CH. 4 — NEON (Ne) TUBE
    _render_truetype_text_to_alpha(
        white_txt,
        pt.line2,
        font_candidates=_FONT_INDUSTRIAL_BOLD,
        x=w * 0.5,
        y_top=320.0,
        pixel_size=52.0,
        align="center",
        tracking_px=1.6,
        max_width=860.0,
        bold_dilate=1,
        fallback_stroke_radius=2.7,
        fallback_tracking=0.09,
    )

    # 6. Line 3: NOBLE GAS DISCHARGE · 4.2/5.5 Torr · 18 mA RMS
    silver_txt = np.zeros((h, w), dtype=np.float64)
    _render_truetype_text_to_alpha(
        silver_txt,
        pt.line3,
        font_candidates=_FONT_INDUSTRIAL_NARROW_BOLD,
        x=w * 0.5,
        y_top=394.0,
        pixel_size=34.0,
        align="center",
        tracking_px=1.4,
        max_width=870.0,
        fallback_stroke_radius=1.75,
        fallback_tracking=0.09,
    )

    # Divider Rule 2
    fill_rounded_rect_sdf(div_buf, 66.0, 456.0, w - 66.0, 459.0, 0.5)

    # 7. Line 4: CENTRAL SCIENTIFIC CO. · CHICAGO, USA · LUMINOUS SPECTRUM SUPPLY
    _render_truetype_text_to_alpha(
        silver_txt,
        pt.line4,
        font_candidates=_FONT_INDUSTRIAL_NARROW_BOLD,
        x=w * 0.5,
        y_top=490.0,
        pixel_size=27.0,
        align="center",
        tracking_px=1.0,
        max_width=880.0,
        fallback_stroke_radius=1.45,
        fallback_tracking=0.08,
    )

    # Subtle rule above footer
    fill_rounded_rect_sdf(div_buf, 66.0, 560.0, w - 66.0, 562.0, 0.5)

    # 8. Footer Row: MODEL G-5000 · 60 Hz | DISCONNECT BEFORE SERVICING | S/N 54-0017/24
    _render_truetype_text_to_alpha(
        silver_txt,
        pt.footer_left,
        font_candidates=_FONT_INDUSTRIAL_NARROW_BOLD,
        x=68.0,
        y_top=602.0,
        pixel_size=24.0,
        align="left",
        tracking_px=0.6,
        max_width=270.0,
        fallback_stroke_radius=1.35,
        fallback_tracking=0.07,
    )
    _render_truetype_text_to_alpha(
        silver_txt,
        pt.footer_center,
        font_candidates=_FONT_INDUSTRIAL_NARROW_BOLD,
        x=w * 0.540,
        y_top=603.0,
        pixel_size=22.5,
        align="center",
        tracking_px=0.6,
        max_width=340.0,
        fallback_stroke_radius=1.28,
        fallback_tracking=0.065,
    )
    _render_truetype_text_to_alpha(
        silver_txt,
        pt.footer_right,
        font_candidates=_FONT_INDUSTRIAL_NARROW_BOLD,
        x=w - 68.0,
        y_top=602.0,
        pixel_size=24.0,
        align="right",
        tracking_px=0.6,
        max_width=210.0,
        fallback_stroke_radius=1.35,
        fallback_tracking=0.07,
    )

    # Decorative engraved instrument bottom hairline
    fill_rounded_rect_sdf(div_buf, 68.0, 666.0, w - 68.0, 668.0, 0.5)

    # Subtle contact AO ring around each of the 4 3D corner brass rivets (14 px inset)
    xs_grid = np.arange(w, dtype=np.float64)[None, :] + 0.5
    ys_grid = np.arange(h, dtype=np.float64)[:, None] + 0.5
    rivet_ao = np.zeros((h, w), dtype=np.float64)
    for rx in (14.0, w - 14.0):
        for ry in (14.0, h - 14.0):
            rr = np.hypot(xs_grid - rx, ys_grid - ry)
            rivet_ao = np.maximum(rivet_ao, np.exp(-((rr / 14.0) ** 2)) * 0.38)
    canvas[:, :, :3] *= (1.0 - rivet_ao)[:, :, None]

    # Subtle micro-wear silkscreen grain modulation on text so ink looks physically printed
    ink_grain = 0.94 + 0.06 * wear
    _composite_color(canvas, div_buf, (172.0, 180.0, 190.0), opacity=0.86)
    _composite_color(canvas, silver_txt * ink_grain, (220.0, 224.0, 230.0), opacity=0.96)
    _composite_color(canvas, white_txt * ink_grain, (244.0, 244.0, 240.0), opacity=1.0)

    return np.clip(np.rint(canvas), 0, 255).astype(np.uint8)


def generate_plaque_orm_texture() -> np.ndarray:
    """Generate ``1024x742`` Non-Color ORM map (R=AO, G=Roughness, B=Metallic) for G-5000 plaques."""
    spec = TEXTURE_SPECS["plaque_orm"]
    w, h = spec.width, spec.height
    brush = _fbm_tileable(h, w, ((6, 128, 0.55), (16, 256, 0.45)), 5091)
    smudge = _fbm_tileable(h, w, ((5, 5, 0.55), (14, 14, 0.30), (36, 36, 0.15)), 5097)

    inner_mask = np.zeros((h, w), dtype=np.float64)
    fill_rounded_rect_sdf(inner_mask, 24.0, 24.0, w - 24.0, h - 24.0, 8.0)

    red_band = np.zeros((h, w), dtype=np.float64)
    fill_rounded_rect_sdf(red_band, 44.0, 46.0, w - 44.0, 174.0, 4.0)

    hairline = np.zeros((h, w), dtype=np.float64)
    stroke_rounded_rect_sdf(hairline, 31.0, 31.0, w - 31.0, h - 31.0, 5.0, 2.4)
    fill_rounded_rect_sdf(hairline, 66.0, 286.0, w - 66.0, 289.0, 0.5)
    fill_rounded_rect_sdf(hairline, 66.0, 456.0, w - 66.0, 459.0, 0.5)
    fill_rounded_rect_sdf(hairline, 66.0, 560.0, w - 66.0, 562.0, 0.5)
    fill_rounded_rect_sdf(hairline, 68.0, 666.0, w - 68.0, 668.0, 0.5)

    # AO channel: subtle darkening around 4 corner rivets and inner bezel step
    xs_grid = np.arange(w, dtype=np.float64)[None, :] + 0.5
    ys_grid = np.arange(h, dtype=np.float64)[:, None] + 0.5
    ao = np.ones((h, w), dtype=np.float64)
    for rx in (14.0, w - 14.0):
        for ry in (14.0, h - 14.0):
            rr = np.hypot(xs_grid - rx, ys_grid - ry)
            ao -= np.exp(-((rr / 16.0) ** 2)) * 0.25
    ao = np.clip(ao - 0.04 * (1.0 - brush), 0.55, 1.0)

    # Roughness: 0.22 brushed silver bezel, 0.36 +/- 0.07 anodized dark enamel, 0.28 crimson paint
    rough = (
        (1.0 - inner_mask) * (0.21 + 0.07 * brush)
        + inner_mask * (0.37 + 0.11 * (smudge - 0.5) + 0.04 * (brush - 0.5))
    )
    rough = rough * (1.0 - red_band) + (0.28 + 0.06 * (smudge - 0.5)) * red_band
    rough = rough * (1.0 - hairline) + 0.22 * hairline

    # Metallic: 0.90 brushed aluminum border & hairline rules, 0.18 black anodized enamel, 0.06 red paint
    metal = (1.0 - inner_mask) * 0.90 + inner_mask * 0.18
    metal = metal * (1.0 - red_band) + 0.06 * red_band
    metal = np.maximum(metal, hairline * 0.85)

    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[:, :, 0] = np.clip(np.rint(ao * 255.0), 0, 255).astype(np.uint8)
    rgba[:, :, 1] = np.clip(np.rint(np.clip(rough, 0.12, 0.65) * 255.0), 0, 255).astype(np.uint8)
    rgba[:, :, 2] = np.clip(np.rint(np.clip(metal, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)
    rgba[:, :, 3] = 255
    return rgba


# ---------------------------------------------------------------------------
# 2. Crinkled Crepe Masking Tape Bench Labels (512 x 192) + Crepe Normal Map
# ---------------------------------------------------------------------------


def _crepe_heightfield(h: int, w: int, seed: int) -> np.ndarray:
    """Fine crinkled masking-tape crepe paper ridge heightfield in [0.0, 1.0]."""
    xs = np.arange(w, dtype=np.float64)[None, :]
    ys = np.arange(h, dtype=np.float64)[:, None]
    warp = _fbm_tileable(h, w, ((6, 4, 0.65), (14, 10, 0.35)), seed + 11)
    # Fine vertical/slightly diagonal crepe pleats characteristic of masking tape
    phase = xs * 0.46 + ys * 0.062 + (warp - 0.5) * 11.5
    ridges = 0.5 + 0.5 * np.sin(phase)
    micro = _fbm_tileable(h, w, ((32, 16, 0.5), (64, 32, 0.35), (128, 64, 0.15)), seed + 29)
    crinkle = _fbm_tileable(h, w, ((8, 4, 0.6), (16, 8, 0.4)), seed + 53)
    return np.clip(0.48 * ridges + 0.28 * micro + 0.24 * crinkle, 0.0, 1.0)


def generate_tape_texture(text: str, seed: int) -> np.ndarray:
    """Generate a ``512x192`` beige crinkled crepe masking tape texture with marker text."""
    w, h = 512, 192
    height = _crepe_heightfield(h, w, seed)
    fiber = _fbm_tileable(h, w, ((16, 16, 0.55), (48, 48, 0.45)), seed + 83)

    canvas = np.zeros((h, w, 4), dtype=np.float64)
    canvas[:, :, 3] = 255.0

    # Authentic warm aged cream-beige crepe masking tape (#D8C9AA) that stays rich under Cycles AgX
    # while keeping margin means comfortably above R>195, G>180, B>155, R>B+15
    shade = (height - 0.5) * 28.0 + (fiber - 0.5) * 10.0
    u = np.linspace(0.0, 1.0, w, dtype=np.float64)[None, :]
    v = np.linspace(0.0, 1.0, h, dtype=np.float64)[:, None]
    edge_dist = np.minimum(np.minimum(u, 1.0 - u) * 5.2, np.minimum(v, 1.0 - v) * 3.6)
    edge_vignette = np.clip(edge_dist, 0.0, 1.0)
    edge_dark = (1.0 - edge_vignette) * 14.0

    canvas[:, :, 0] = np.clip(218.0 + shade - edge_dark, 0.0, 255.0)
    canvas[:, :, 1] = np.clip(204.0 + shade * 0.94 - edge_dark, 0.0, 255.0)
    canvas[:, :, 2] = np.clip(176.0 + shade * 0.85 - edge_dark * 0.9, 0.0, 255.0)

    # Render organic black permanent-marker handwriting via FreeType (YuseiMagic-Regular.ttf)
    ink_buf = np.zeros((h, w), dtype=np.float64)
    px_size = 98.0 if len(text) <= 6 else 86.0
    y_top = 34.0 if len(text) <= 6 else 42.0
    if "\u2084" in text:
        px_size = 96.0
        y_top = 34.0

    used_ft = _render_truetype_text_to_alpha(
        ink_buf,
        text,
        font_candidates=_FONT_MARKER_HANDWRITTEN,
        x=w * 0.5,
        y_top=y_top,
        pixel_size=px_size,
        align="center",
        tracking_px=2.0,
        max_width=w * 0.78,
        bold_dilate=1,
        handwritten_seed=seed,
        fallback_stroke_radius=max(4.2, px_size * 0.062),
        fallback_tracking=0.055,
        fallback_handwritten=True,
    )
    if not used_ft:
        # Ensure clean fit if fallback was invoked
        ink_buf.fill(0.0)
        max_w = w * 0.78
        base_fs = 88.0 if len(text) <= 6 else 74.0
        measured = measure_text_width(text, base_fs, tracking=0.055, handwritten=True)
        font_size = base_fs * min(1.0, max_w / max(measured, 1.0))
        stroke_r = max(4.2, font_size * 0.068)
        yt = (h - font_size) * 0.48 - (font_size * 0.06 if "\u2084" in text else 0.0)
        render_text_to_alpha(
            ink_buf,
            text,
            x=w * 0.5,
            y_top=yt,
            font_size=font_size,
            stroke_radius=stroke_r,
            align="center",
            tracking=0.055,
            handwritten=True,
            seed=seed,
            aa=1.65,
        )

    # Soft felt-tip ink absorption & dry-fiber modulation across crepe ridges
    ink_bleed = np.clip(ink_buf * (0.88 + 0.22 * (1.0 - height) + 0.08 * (fiber - 0.5)), 0.0, 1.0)
    _composite_color(canvas, ink_bleed, (16.0, 17.0, 21.0), opacity=0.95)

    return np.clip(np.rint(canvas), 0, 255).astype(np.uint8)


def generate_tape_crepe_normal(seed: int = 777, scale: float = 3.1) -> np.ndarray:
    """Generate a ``512x192`` OpenGL tangent-space RGB normal map (``Non-Color``).

    Computed via periodic central differences on :func:`_crepe_heightfield`.
    Because row 0 is the TOP of the image while OpenGL UV ``+V`` points UP
    (decreasing row index), ``dH/dV = -dh_dy_down``, so the tangent-space OpenGL
    normal is ``normalize(-dh_dx * scale, +dh_dy_down * scale, 1.0)``.
    """
    spec = TEXTURE_SPECS["tape_crepe_normal"]
    height = _crepe_heightfield(spec.height, spec.width, seed)
    dh_dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * 0.5
    dh_dy_down = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * 0.5

    nx = -dh_dx * scale
    ny = dh_dy_down * scale
    nz = np.ones_like(height)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len

    rgba = np.empty((spec.height, spec.width, 4), dtype=np.uint8)
    rgba[:, :, 0] = np.clip(np.rint((nx * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    rgba[:, :, 1] = np.clip(np.rint((ny * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    rgba[:, :, 2] = np.clip(np.rint((nz * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    rgba[:, :, 3] = 255
    return rgba


# ---------------------------------------------------------------------------
# 3. Rear Brass Valve Navy-Blue Enamel "GAS" Medallion (256 x 256)
# ---------------------------------------------------------------------------


def generate_gas_medallion_texture() -> np.ndarray:
    """Generate ``256x256`` circular navy-blue vitreous enamel ``GAS`` cap medallion."""
    spec = TEXTURE_SPECS["gas_cap_medallion"]
    w, h = spec.width, spec.height
    cx, cy = w * 0.5, h * 0.5

    canvas = np.zeros((h, w, 4), dtype=np.float64)
    canvas[:, :, 3] = 255.0

    xs = np.arange(w, dtype=np.float64)[None, :] + 0.5 - cx
    ys = np.arange(h, dtype=np.float64)[:, None] + 0.5 - cy
    rr = np.hypot(xs, ys)

    # Brushed brass outer surround
    canvas[:, :, 0] = 194.0
    canvas[:, :, 1] = 154.0
    canvas[:, :, 2] = 74.0

    # Deep navy-blue vitreous enamel interior (#102652 -> #091736 radial depth)
    enamel_mask = _smoothstep_cov(rr - 114.0, aa=1.4)
    r_norm = np.clip(rr / 114.0, 0.0, 1.0)
    hl = np.exp(-((xs + 28.0) ** 2 + (ys + 32.0) ** 2) / (2.0 * 44.0 * 44.0)) * 22.0
    en_r = np.clip(16.0 - 6.0 * r_norm + hl * 0.65, 0.0, 255.0)
    en_g = np.clip(40.0 - 15.0 * r_norm + hl * 0.85, 0.0, 255.0)
    en_b = np.clip(98.0 - 30.0 * r_norm + hl * 1.15, 0.0, 255.0)
    inv = 1.0 - enamel_mask
    canvas[:, :, 0] = canvas[:, :, 0] * inv + en_r * enamel_mask
    canvas[:, :, 1] = canvas[:, :, 1] * inv + en_g * enamel_mask
    canvas[:, :, 2] = canvas[:, :, 2] * inv + en_b * enamel_mask

    # Crisp chrome/silver inner bezel ring
    ring_buf = np.zeros((h, w), dtype=np.float64)
    stroke_ring_sdf(ring_buf, cx, cy, 113.0, 5.5, aa=1.2)
    _composite_color(canvas, ring_buf, (220.0, 224.0, 232.0), opacity=0.95)

    # Fine decorative white inner hairline
    inner_ring = np.zeros((h, w), dtype=np.float64)
    stroke_ring_sdf(inner_ring, cx, cy, 102.0, 2.0, aa=1.1)
    _composite_color(canvas, inner_ring, (212.0, 222.0, 240.0), opacity=0.55)

    # Centered bold white TrueType industrial "GAS"
    txt_buf = np.zeros((h, w), dtype=np.float64)
    _render_truetype_text_to_alpha(
        txt_buf,
        VALVE_CAP_TEXT,
        font_candidates=_FONT_INDUSTRIAL_BOLD,
        x=cx,
        y_top=cy - 34.0,
        pixel_size=82.0,
        align="center",
        tracking_px=5.0,
        max_width=172.0,
        bold_dilate=1,
        fallback_stroke_radius=5.2,
        fallback_tracking=0.14,
    )
    _composite_color(canvas, txt_buf, (248.0, 249.0, 252.0), opacity=1.0)

    return np.clip(np.rint(canvas), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 4. Bakelite Rotary Dial Graduation Scale Plate (512 x 512)
# ---------------------------------------------------------------------------


def generate_dial_ticks_texture() -> np.ndarray:
    """Generate ``512x512`` anodized dark graduation plate with white radial ticks & numerals."""
    spec = TEXTURE_SPECS["bakelite_dial_ticks"]
    w, h = spec.width, spec.height
    cx, cy = w * 0.5, h * 0.5

    canvas = np.zeros((h, w, 4), dtype=np.float64)
    canvas[:, :, 3] = 255.0

    xs = np.arange(w, dtype=np.float64)[None, :] + 0.5 - cx
    ys = np.arange(h, dtype=np.float64)[:, None] + 0.5 - cy
    rr = np.hypot(xs, ys)

    canvas[:, :, 0] = 20.0
    canvas[:, :, 1] = 22.0
    canvas[:, :, 2] = 26.0

    outer_ring = np.zeros((h, w), dtype=np.float64)
    stroke_ring_sdf(outer_ring, cx, cy, 246.0, 6.0, aa=1.2)
    _composite_color(canvas, outer_ring, (148.0, 152.0, 160.0), opacity=0.85)

    tick_buf = np.zeros((h, w), dtype=np.float64)
    segs: list[tuple[float, float, float, float, float, float]] = []
    num_steps = 20
    for i in range(num_steps + 1):
        frac = i / float(num_steps)
        angle_deg = -135.0 + frac * 270.0
        rad = math.radians(angle_deg)
        dx = math.sin(rad)
        dy = -math.cos(rad)
        is_major = (i % 2) == 0
        r_in = 166.0 if is_major else 178.0
        r_out = 204.0 if is_major else 196.0
        sr = 2.6 if is_major else 1.5
        segs.append((cx + dx * r_in, cy + dy * r_in, cx + dx * r_out, cy + dy * r_out, sr, sr))
    draw_capsules_sdf(tick_buf, segs, aa=1.1)

    for val in (0, 2, 4, 6, 8, 10):
        frac = val / 10.0
        angle_deg = -135.0 + frac * 270.0
        rad = math.radians(angle_deg)
        tx = cx + math.sin(rad) * 224.0
        ty = cy - math.cos(rad) * 224.0 - 12.0
        _render_truetype_text_to_alpha(
            tick_buf,
            str(val),
            font_candidates=_FONT_INDUSTRIAL_BOLD,
            x=tx,
            y_top=ty,
            pixel_size=26.0,
            align="center",
            tracking_px=0.5,
            fallback_stroke_radius=1.65,
            fallback_tracking=0.06,
        )

    inner_shadow = _smoothstep_cov(rr - 156.0, aa=2.0)
    _composite_color(canvas, inner_shadow, (10.0, 11.0, 13.0), opacity=0.75)
    _composite_color(canvas, tick_buf, (238.0, 240.0, 244.0), opacity=0.98)

    return np.clip(np.rint(canvas), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 5. Physically Grounded Heat-Tempered Stainless Oxidation LUT (64 x 256)
# ---------------------------------------------------------------------------


def _linear_to_srgb_u8(val: np.ndarray) -> np.ndarray:
    c = np.clip(val, 0.0, 1.0)
    s = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 1e-12), 1.0 / 2.4) - 0.055)
    return np.clip(np.rint(s * 255.0), 0, 255).astype(np.uint8)


def generate_steel_heat_temper_texture(subtle: bool = False) -> np.ndarray:
    """Generate ``64x256`` sRGB vertical thermal-tempering oxidation ramp.

    Row ``h-1`` corresponds to UV ``V=0.0`` (bottom of barrel); row ``0`` corresponds
    to UV ``V=1.0`` (upper flame-heated end of barrel).
    """
    spec = TEXTURE_SPECS["steel_heat_temper_subtle" if subtle else "steel_heat_temper"]
    w, h = spec.width, spec.height

    if subtle:
        # Realistic muted patina for Argon/Neon lower pedestals (linear RGB stops)
        stops = (
            (0.00, (0.64, 0.66, 0.69)),
            (0.56, (0.62, 0.64, 0.67)),
            (0.74, (0.64, 0.56, 0.42)),  # muted straw
            (0.88, (0.45, 0.42, 0.52)),  # muted slate-plum
            (1.00, (0.34, 0.40, 0.52)),  # tempered cool blue-steel
        )
        seed = 6201
    else:
        # Physically grounded desaturated stainless temper colors (no neon rainbow clipping!)
        # Preserves silver bottom, warm straw/amber mid (R>B+25), and cool steel-blue top (B>R+25)
        stops = (
            (0.00, (0.64, 0.66, 0.69)),  # brushed stainless steel
            (0.44, (0.62, 0.64, 0.67)),  # steel transition
            (0.54, (0.68, 0.60, 0.43)),  # champagne straw (~220 C)
            (0.63, (0.60, 0.44, 0.27)),  # muted warm bronze-amber (~255 C)
            (0.72, (0.42, 0.32, 0.44)),  # smoky plum-violet oxide (~280 C)
            (0.82, (0.28, 0.37, 0.54)),  # tempered steel-blue (~305 C)
            (0.92, (0.24, 0.26, 0.30)),  # gunmetal heat-dulled oxide (~340 C)
            (1.00, (0.21, 0.23, 0.27)),
        )
        seed = 6101

    v_base = 1.0 - (np.arange(h, dtype=np.float64)[:, None] / float(h - 1))
    # Organic azimuthal flame blotching along circumference (seamless horizontally)
    heat_wave = _fbm_tileable(h, w, ((3, 5, 0.55), (8, 12, 0.30), (16, 20, 0.15)), seed)
    v_eff = np.clip(v_base + (heat_wave - 0.5) * 0.068, 0.0, 1.0)

    # Fine turned-steel horizontal lathe micro-scratches + subtle axial heat streaks
    brush = _fbm_tileable(h, w, ((2, 64, 0.55), (4, 128, 0.30), (16, 8, 0.15)), seed + 17)
    brush_mul = 0.89 + 0.20 * brush

    pos = np.array([s[0] for s in stops], dtype=np.float64)
    lin = np.zeros((h, w, 3), dtype=np.float64)
    for ch in range(3):
        vals = np.array([s[1][ch] for s in stops], dtype=np.float64)
        lin[:, :, ch] = np.interp(v_eff, pos, vals) * brush_mul

    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = _linear_to_srgb_u8(lin)
    rgba[:, :, 3] = 255
    return rgba


# ---------------------------------------------------------------------------
# 6. Tileable Dark Charcoal Epoxy Benchtop Albedo & ORM Maps (256 x 256)
# ---------------------------------------------------------------------------


def generate_bench_epoxy_albedo_texture() -> np.ndarray:
    """Generate ``256x256`` tileable deep obsidian-charcoal epoxy sRGB albedo map."""
    spec = TEXTURE_SPECS["bench_epoxy_albedo"]
    w, h = spec.width, spec.height
    mottle = _fbm_tileable(h, w, ((4, 4, 0.50), (12, 12, 0.30), (32, 32, 0.20)), seed=8101)
    # Deep dark charcoal/slate linear RGB centered around (0.011, 0.012, 0.015) -> sRGB ~26..33
    delta = (mottle - 0.5) * 0.0045
    lin = np.empty((h, w, 3), dtype=np.float64)
    lin[:, :, 0] = np.clip(0.011 + delta * 0.9, 0.007, 0.022)
    lin[:, :, 1] = np.clip(0.012 + delta * 1.0, 0.008, 0.024)
    lin[:, :, 2] = np.clip(0.015 + delta * 1.1, 0.010, 0.028)

    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = _linear_to_srgb_u8(lin)
    rgba[:, :, 3] = 255
    return rgba


def generate_bench_epoxy_orm_texture() -> np.ndarray:
    """Generate ``256x256`` tileable glTF ORM map (R=AO 1.0, G=Roughness [0.18..0.34], B=Metallic 0.0)."""
    spec = TEXTURE_SPECS["bench_epoxy_orm"]
    w, h = spec.width, spec.height
    smudge = _fbm_tileable(h, w, ((3, 3, 0.55), (8, 8, 0.30), (24, 24, 0.15)), seed=8201)
    s_min = float(smudge.min())
    s_max = float(smudge.max())
    norm = (smudge - s_min) / max(s_max - s_min, 1e-6)
    rough = 0.18 + norm * (0.335 - 0.18)

    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[:, :, 0] = 255
    rgba[:, :, 1] = np.clip(np.rint(rough * 255.0), 46, 88).astype(np.uint8)
    rgba[:, :, 2] = 0
    rgba[:, :, 3] = 255
    return rgba


# ---------------------------------------------------------------------------
# Unified Catalog Generator & Lazy Blender Method-A Packer
# ---------------------------------------------------------------------------


def generate_all_textures() -> dict[str, np.ndarray]:
    """Generate all 15 procedural RGBA uint8 textures keyed by ``TEXTURE_SPECS``."""
    out: dict[str, np.ndarray] = {
        "plaque_argon": generate_plaque_texture("argon"),
        "plaque_neon": generate_plaque_texture("neon"),
        "plaque_orm": generate_plaque_orm_texture(),
        "tape_crepe_normal": generate_tape_crepe_normal(),
        "gas_cap_medallion": generate_gas_medallion_texture(),
        "bakelite_dial_ticks": generate_dial_ticks_texture(),
        "steel_heat_temper": generate_steel_heat_temper_texture(subtle=False),
        "steel_heat_temper_subtle": generate_steel_heat_temper_texture(subtle=True),
        "bench_epoxy_albedo": generate_bench_epoxy_albedo_texture(),
        "bench_epoxy_orm": generate_bench_epoxy_orm_texture(),
    }
    for tape in TAPE_SPECS:
        out[tape.texture_key] = generate_tape_texture(tape.text, tape.seed)
    return out


def array_to_blender_image(
    name: str,
    rgba: np.ndarray,
    *,
    colorspace: str = "sRGB",
) -> Any:
    """Pack a top-down ``(H, W, 4) uint8`` RGBA array into Blender via Method A ONLY.

    Zero temp files on disk, exact sRGB parity, ``img.packed_file is not None``,
    and clean bare ``name`` with ``filepath == ""`` / ``filepath_raw == ""`` to
    satisfy M1 export confinement checks.
    """
    import bpy  # lazy import so host .venv Python 3.12 never requires bpy

    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError(f"Expected (H, W, 4) uint8 RGBA array, got {rgba.shape} {rgba.dtype}")
    h, w, _ = rgba.shape
    if h <= 0 or w <= 0:
        raise ValueError(f"Expected positive image dimensions, got {w}x{h}")
    existing = bpy.data.images.get(name)
    if existing is not None:
        bpy.data.images.remove(existing)
    img = bpy.data.images.new(name=name, width=w, height=h, alpha=True, float_buffer=False)
    img.colorspace_settings.name = colorspace
    # Flip top-down NumPy image vertically into Blender bottom-up UV space
    flipped = np.ascontiguousarray(rgba[::-1, :, :], dtype=np.float32) * (1.0 / 255.0)
    img.pixels.foreach_set(flipped.ravel())
    img.update()
    img.pack()
    if img.filepath:
        img.filepath = ""
    if img.filepath_raw:
        img.filepath_raw = ""
    return img
