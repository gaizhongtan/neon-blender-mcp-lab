"""Tier 2 opaque-box E2E tests: Elemental VFX, Presets, Cameras & 20-Shot Timeline (F13-F17).

Module 2C covers boundary, edge, negative, spectral-contrast, and temporal
pre/post-ignition invariants for:
  - F13: Argon (Ar) Breakdown Arcs & Striated Blue-Violet Plasma VFX (5 tests)
  - F14: Carbon (CH4) Ignition Latency, C2 Swan Cone & Soot Flame VFX (6 tests)
  - F15: Hydrogen (H2) Starting Vortex Ring & Pale Blue Flame VFX (6 tests)
  - F16: Neon (Ne) Unlit Glass -> Breakdown Arc -> Fiery Crimson Plasma (6 tests)
  - F17: 20-Shot Choreography (S01-S20), Cameras & Gemini 4 Neon End Card (5 tests)

Total: 28 `@pytest.mark.tier2` tests.

STRICT INVARIANTS:
  - Top-level imports strictly Python 3.12 stdlib + `pytest` + relative `.helpers`.
  - Zero internal SUT imports (`blender_addon`, `mcp_server`, `scene_builder`, `workbench_api`).
  - Zero mocks/stubs and zero vacuous test skips or expected-failure markers.
  - Every embedded Blender Python snippet complies 100% with AST Safe Mode
    (imports strictly `bpy`/`math`/`mathutils`, zero blocked builtins, zero dunders,
    zero `bpy.ops.*` calls) and restores `scene.frame_current` on read-only
    `animated_lab_scene` probes.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from .helpers import (
    BuiltLabSceneHandle,
    CanonicalArtifacts,
    McpStdioClient,
    TempArtifactManager,
    check_argon_spectral,
    check_carbon_spectral,
    check_hydrogen_spectral,
    check_hydrogen_vs_carbon,
    check_neon_lit_spectral,
    check_neon_unlit_vs_lit,
    check_s20_end_card,
    compute_roi_stats,
    decode_image_rgb,
    extract_mcp_images,
    extract_mcp_tool_json,
    extract_mcp_tool_text,
    extract_video_frames_rgb,
    frame_mad,
    is_mcp_error_result,
    probe_media_container,
)

# =============================================================================
# Reusable AST-Safe Blender Introspection Building Blocks
# (ZERO os/sys/json/re/array, ZERO getattr/setattr/hasattr/eval/exec/open,
#  ZERO double-underscore dunder tokens, ZERO bpy.ops.* calls.)
# =============================================================================

_TIGHT_BBOX_DEFS = """
def _obj_world_bbox(obj, depsgraph):
    ev = obj.evaluated_get(depsgraph)
    mw = ev.matrix_world
    bmin = [1e18, 1e18, 1e18]
    bmax = [-1e18, -1e18, -1e18]
    found = False
    if ev.type == 'MESH' and ev.data is not None and len(ev.data.vertices) > 0:
        verts = ev.data.vertices
        n = len(verts)
        step = max(1, n // 25000)
        for idx in range(0, n, step):
            co = mw @ verts[idx].co
            for k in range(3):
                v = float(co[k])
                if v < bmin[k]:
                    bmin[k] = v
                if v > bmax[k]:
                    bmax[k] = v
            found = True
    elif ev.type in ('CURVE', 'SURFACE', 'FONT', 'META'):
        mesh = None
        try:
            mesh = ev.to_mesh()
            if mesh is not None and len(mesh.vertices) > 0:
                verts = mesh.vertices
                n = len(verts)
                step = max(1, n // 25000)
                for idx in range(0, n, step):
                    co = mw @ verts[idx].co
                    for k in range(3):
                        v = float(co[k])
                        if v < bmin[k]:
                            bmin[k] = v
                        if v > bmax[k]:
                            bmax[k] = v
                    found = True
        finally:
            if mesh is not None:
                ev.to_mesh_clear()
    if not found:
        for corner in ev.bound_box:
            co = mw @ mathutils.Vector(corner)
            for k in range(3):
                v = float(co[k])
                if v < bmin[k]:
                    bmin[k] = v
                if v > bmax[k]:
                    bmax[k] = v
            found = True
    if not found:
        loc = mw.translation
        bmin = [float(loc.x), float(loc.y), float(loc.z)]
        bmax = [float(loc.x), float(loc.y), float(loc.z)]
    return bmin, bmax
"""

_EMISSION_DEFS = """
import math

def _blackbody_temp_rgb(temp_k):
    if temp_k < 4500.0:
        return [1.0, 0.45, 0.05]
    if temp_k <= 7000.0:
        return [1.0, 0.95, 0.90]
    return [0.70, 0.85, 1.0]

def _eval_scalar_sock(sock, depth=0):
    if sock is None or depth > 10:
        return None
    if not sock.is_linked:
        try:
            return float(sock.default_value)
        except (TypeError, ValueError):
            return None
    fn = sock.links[0].from_node
    bl = fn.bl_idname
    if bl == 'ShaderNodeValue':
        try:
            return float(fn.outputs[0].default_value)
        except (TypeError, ValueError):
            return None
    if bl == 'ShaderNodeValToRGB':
        from_sock = sock.links[0].from_socket
        vals = []
        for elem in fn.color_ramp.elements:
            c = elem.color
            if from_sock.name == 'Alpha':
                vals.append(float(c[3]))
            else:
                vals.append(float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]))
        return max(vals) if vals else None
    if bl == 'ShaderNodeMath':
        a = _eval_scalar_sock(fn.inputs[0], depth + 1) if len(fn.inputs) > 0 else None
        b = _eval_scalar_sock(fn.inputs[1], depth + 1) if len(fn.inputs) > 1 else None
        op = fn.operation
        if op == 'MULTIPLY':
            if (a is not None and abs(a) <= 1e-7) or (b is not None and abs(b) <= 1e-7):
                return 0.0
            if a is not None and b is not None:
                val = a * b
                return max(0.0, min(1.0, val)) if fn.use_clamp else val
            if a is not None or b is not None:
                known = a if a is not None else b
                return max(0.0, min(1.0, known)) if fn.use_clamp else known
            return None
        if op == 'MULTIPLY_ADD':
            c = _eval_scalar_sock(fn.inputs[2], depth + 1) if len(fn.inputs) > 2 else None
            if (a is not None and abs(a) <= 1e-7) or (b is not None and abs(b) <= 1e-7):
                if c is not None:
                    return max(0.0, min(1.0, c)) if fn.use_clamp else c
                return None
            if a is not None and b is not None and c is not None:
                val = a * b + c
                return max(0.0, min(1.0, val)) if fn.use_clamp else val
            if (a is not None or b is not None) and c is not None:
                known = a if a is not None else b
                v0 = c
                v1 = known + c
                if fn.use_clamp:
                    v0 = max(0.0, min(1.0, v0))
                    v1 = max(0.0, min(1.0, v1))
                if v0 <= 0.0 and v1 <= 0.0:
                    return min(v0, v1)
                return max(v0, v1)
            return None
        if a is not None and b is not None:
            if op == 'ADD':
                val = a + b
            elif op == 'SUBTRACT':
                val = a - b
            elif op == 'MAXIMUM':
                val = max(a, b)
            elif op == 'MINIMUM':
                val = min(a, b)
            elif op == 'DIVIDE':
                val = a / b if abs(b) > 1e-12 else 0.0
            elif op == 'POWER':
                val = (a ** b) if (a > 0.0 or (a == 0.0 and b >= 0.0)) else 0.0
            else:
                return None
            return max(0.0, min(1.0, val)) if fn.use_clamp else val
        return None
    if bl == 'ShaderNodeClamp':
        v = _eval_scalar_sock(fn.inputs[0], depth + 1) if len(fn.inputs) > 0 else None
        lo = _eval_scalar_sock(fn.inputs[1], depth + 1) if len(fn.inputs) > 1 else 0.0
        hi = _eval_scalar_sock(fn.inputs[2], depth + 1) if len(fn.inputs) > 2 else 1.0
        if hi is not None and hi <= 1e-7 and (lo is None or lo <= 1e-7):
            return 0.0
        if v is not None and lo is not None and hi is not None:
            return max(lo, min(hi, v))
        if v is None and hi is not None:
            return hi
        return None
    if bl == 'ShaderNodeMapRange':
        to_min = _eval_scalar_sock(fn.inputs['To Min'], depth + 1) if 'To Min' in fn.inputs else None
        to_max = _eval_scalar_sock(fn.inputs['To Max'], depth + 1) if 'To Max' in fn.inputs else None
        if to_min is not None and to_max is not None and abs(to_min) <= 1e-7 and abs(to_max) <= 1e-7:
            return 0.0
        v = _eval_scalar_sock(fn.inputs['Value'], depth + 1) if 'Value' in fn.inputs else None
        fr_min = _eval_scalar_sock(fn.inputs['From Min'], depth + 1) if 'From Min' in fn.inputs else None
        fr_max = _eval_scalar_sock(fn.inputs['From Max'], depth + 1) if 'From Max' in fn.inputs else None
        if None not in (v, fr_min, fr_max, to_min, to_max) and abs(fr_max - fr_min) > 1e-12:
            t = (v - fr_min) / (fr_max - fr_min)
            if fn.clamp:
                t = max(0.0, min(1.0, t))
            return to_min + t * (to_max - to_min)
        if v is None and to_min is not None and to_max is not None:
            if to_min <= 0.0 and to_max <= 0.0:
                return min(to_min, to_max)
            return max(to_min, to_max)
        return None
    if bl == 'ShaderNodeMix':
        try:
            dt = fn.data_type
        except AttributeError:
            dt = ''
        if dt == 'FLOAT':
            fac = _eval_scalar_sock(fn.inputs[0], depth + 1) if len(fn.inputs) > 0 else 0.5
            a = _eval_scalar_sock(fn.inputs[2], depth + 1) if len(fn.inputs) > 2 else None
            b = _eval_scalar_sock(fn.inputs[3], depth + 1) if len(fn.inputs) > 3 else None
            if fac is not None and a is not None and b is not None:
                t = max(0.0, min(1.0, fac)) if fn.clamp_factor else fac
                return a * (1.0 - t) + b * t
            if fac is None and a is not None and b is not None:
                if a <= 0.0 and b <= 0.0:
                    return min(a, b)
                return max(a, b)
    return None

def _eval_scalar_bounds(sock, depth=0):
    if sock is None or depth > 10:
        return None
    if not sock.is_linked:
        if sock.type == 'RGBA':
            try:
                c = sock.default_value
                lum = float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])
                return (lum, lum)
            except (TypeError, ValueError, IndexError):
                return None
        try:
            v = float(sock.default_value)
            return (v, v)
        except (TypeError, ValueError):
            return None
    fn = sock.links[0].from_node
    bl = fn.bl_idname
    if bl == 'ShaderNodeValue':
        try:
            v = float(fn.outputs[0].default_value)
            return (v, v)
        except (TypeError, ValueError):
            return None
    if bl == 'ShaderNodeValToRGB':
        from_sock = sock.links[0].from_socket
        vals = []
        for elem in fn.color_ramp.elements:
            c = elem.color
            if from_sock.name == 'Alpha':
                vals.append(float(c[3]))
            else:
                vals.append(float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]))
        return (min(vals), max(vals)) if vals else None
    if bl == 'ShaderNodeClamp':
        vb = _eval_scalar_bounds(fn.inputs[0], depth + 1) if len(fn.inputs) > 0 else None
        lob = _eval_scalar_bounds(fn.inputs[1], depth + 1) if len(fn.inputs) > 1 else (0.0, 0.0)
        hib = _eval_scalar_bounds(fn.inputs[2], depth + 1) if len(fn.inputs) > 2 else (1.0, 1.0)
        lo_c = lob[0] if (lob is not None and lob[0] is not None and lob[1] is not None and abs(lob[0] - lob[1]) <= 1e-12) else None
        hi_c = hib[0] if (hib is not None and hib[0] is not None and hib[1] is not None and abs(hib[0] - hib[1]) <= 1e-12) else None
        if lo_c is None or hi_c is None:
            lo_min = lob[0] if (lob is not None and lob[0] is not None) else None
            hi_max = hib[1] if (hib is not None and hib[1] is not None) else None
            if lo_min is not None and hi_max is not None:
                return (min(lo_min, hi_max), max(lo_min, hi_max))
            return (lo_min, hi_max) if (lo_min is not None or hi_max is not None) else None
        try:
            ctype = fn.clamp_type
        except AttributeError:
            ctype = 'MINMAX'
        if ctype == 'RANGE' and hi_c < lo_c:
            rlo, rhi = hi_c, lo_c
        else:
            rlo, rhi = lo_c, hi_c
        if vb is not None and vb[0] is not None and vb[1] is not None:
            if ctype == 'MINMAX' and hi_c < lo_c:
                c0 = min(max(vb[0], lo_c), hi_c)
                c1 = min(max(vb[1], lo_c), hi_c)
            else:
                c0 = max(rlo, min(rhi, vb[0]))
                c1 = max(rlo, min(rhi, vb[1]))
            return (min(c0, c1), max(c0, c1))
        if ctype == 'MINMAX' and hi_c < lo_c:
            return (hi_c, hi_c)
        return (min(rlo, rhi), max(rlo, rhi))
    if bl == 'ShaderNodeMapRange':
        t0b = _eval_scalar_bounds(fn.inputs['To Min'], depth + 1) if 'To Min' in fn.inputs else None
        t1b = _eval_scalar_bounds(fn.inputs['To Max'], depth + 1) if 'To Max' in fn.inputs else None
        t0_c = t0b[0] if (t0b is not None and t0b[0] is not None and t0b[1] is not None and abs(t0b[0] - t0b[1]) <= 1e-12) else None
        t1_c = t1b[0] if (t1b is not None and t1b[0] is not None and t1b[1] is not None and abs(t1b[0] - t1b[1]) <= 1e-12) else None
        if t0_c is not None and t1_c is not None and abs(t0_c - t1_c) <= 1e-12:
            return (t0_c, t0_c)
        vb = _eval_scalar_bounds(fn.inputs['Value'], depth + 1) if 'Value' in fn.inputs else None
        f0b = _eval_scalar_bounds(fn.inputs['From Min'], depth + 1) if 'From Min' in fn.inputs else None
        f1b = _eval_scalar_bounds(fn.inputs['From Max'], depth + 1) if 'From Max' in fn.inputs else None
        f0_c = f0b[0] if (f0b is not None and f0b[0] is not None and f0b[1] is not None and abs(f0b[0] - f0b[1]) <= 1e-12) else None
        f1_c = f1b[0] if (f1b is not None and f1b[0] is not None and f1b[1] is not None and abs(f1b[0] - f1b[1]) <= 1e-12) else None
        if vb is not None and vb[0] is not None and vb[1] is not None and None not in (f0_c, f1_c, t0_c, t1_c) and abs(f1_c - f0_c) > 1e-12:
            pts = []
            for vx in (vb[0], vb[1]):
                t = (vx - f0_c) / (f1_c - f0_c)
                if fn.clamp:
                    t = max(0.0, min(1.0, t))
                pts.append(t0_c + t * (t1_c - t0_c))
            return (min(pts), max(pts))
        if t0b is not None and t1b is not None and None not in (t0b[0], t0b[1], t1b[0], t1b[1]):
            return (min(t0b[0], t1b[0]), max(t0b[1], t1b[1]))
        return None
    if bl == 'ShaderNodeMix':
        try:
            dt = fn.data_type
        except AttributeError:
            dt = ''
        if dt == 'FLOAT':
            fb = _eval_scalar_bounds(fn.inputs[0], depth + 1) if len(fn.inputs) > 0 else (0.5, 0.5)
            ab = _eval_scalar_bounds(fn.inputs[2], depth + 1) if len(fn.inputs) > 2 else None
            bb = _eval_scalar_bounds(fn.inputs[3], depth + 1) if len(fn.inputs) > 3 else None
            try:
                c_res = bool(fn.clamp_result)
            except AttributeError:
                c_res = False
            if ab is not None and bb is not None and None not in (ab[0], ab[1], bb[0], bb[1]):
                if fb is not None and fb[0] is not None and fb[1] is not None:
                    pts = []
                    for fx in (fb[0], fb[1]):
                        t = max(0.0, min(1.0, fx)) if fn.clamp_factor else fx
                        for ax in (ab[0], ab[1]):
                            for bx in (bb[0], bb[1]):
                                v = ax * (1.0 - t) + bx * t
                                pts.append(max(0.0, min(1.0, v)) if c_res else v)
                    return (min(pts), max(pts))
                lo = min(ab[0], bb[0])
                hi = max(ab[1], bb[1])
                if c_res:
                    lo = max(0.0, min(1.0, lo))
                    hi = max(0.0, min(1.0, hi))
                return (lo, hi)
        return None
    if bl == 'ShaderNodeMath':
        ab = _eval_scalar_bounds(fn.inputs[0], depth + 1) if len(fn.inputs) > 0 else None
        bb = _eval_scalar_bounds(fn.inputs[1], depth + 1) if len(fn.inputs) > 1 else None
        op = fn.operation
        a_ok = ab is not None and ab[0] is not None and ab[1] is not None
        b_ok = bb is not None and bb[0] is not None and bb[1] is not None
        a_zero = a_ok and abs(ab[0]) <= 1e-7 and abs(ab[1]) <= 1e-7
        b_zero = b_ok and abs(bb[0]) <= 1e-7 and abs(bb[1]) <= 1e-7
        if op == 'MULTIPLY':
            if a_zero or b_zero:
                return (0.0, 0.0)
            if a_ok and b_ok:
                pts = [ab[0] * bb[0], ab[0] * bb[1], ab[1] * bb[0], ab[1] * bb[1]]
            elif a_ok or b_ok:
                kb = ab if a_ok else bb
                pts = [0.0, kb[0], kb[1]]
            else:
                return None
            lo, hi = min(pts), max(pts)
            if fn.use_clamp:
                lo, hi = max(0.0, min(1.0, lo)), max(0.0, min(1.0, hi))
            return (lo, hi)
        if op == 'MULTIPLY_ADD':
            cb = _eval_scalar_bounds(fn.inputs[2], depth + 1) if len(fn.inputs) > 2 else None
            c_ok = cb is not None and cb[0] is not None and cb[1] is not None
            if not c_ok:
                return None
            if a_zero or b_zero:
                lo, hi = cb[0], cb[1]
            elif a_ok and b_ok:
                prods = [ab[0] * bb[0], ab[0] * bb[1], ab[1] * bb[0], ab[1] * bb[1]]
                lo = min(prods) + cb[0]
                hi = max(prods) + cb[1]
            elif a_ok or b_ok:
                kb = ab if a_ok else bb
                pts = [cb[0], cb[1], kb[0] + cb[0], kb[0] + cb[1], kb[1] + cb[0], kb[1] + cb[1]]
                lo, hi = min(pts), max(pts)
            else:
                return None
            if fn.use_clamp:
                lo, hi = max(0.0, min(1.0, lo)), max(0.0, min(1.0, hi))
            return (lo, hi)
        if op == 'SUBTRACT':
            if a_ok and b_ok:
                lo, hi = ab[0] - bb[1], ab[1] - bb[0]
            elif a_ok and bb is None:
                pts = [ab[0], ab[1], ab[0] - 1.0, ab[1] - 1.0]
                lo, hi = min(pts), max(pts)
            elif ab is None and b_ok:
                pts = [0.0 - bb[1], 1.0 - bb[0]]
                lo, hi = min(pts), max(pts)
            else:
                return None
            if fn.use_clamp:
                lo, hi = max(0.0, min(1.0, lo)), max(0.0, min(1.0, hi))
            return (lo, hi)
        if op == 'MAXIMUM':
            if a_ok and b_ok:
                lo, hi = max(ab[0], bb[0]), max(ab[1], bb[1])
            elif a_ok or b_ok:
                kb = ab if a_ok else bb
                lo, hi = max(kb[0], 0.0), max(kb[1], 1.0)
            else:
                return None
            if fn.use_clamp:
                lo, hi = max(0.0, min(1.0, lo)), max(0.0, min(1.0, hi))
            return (lo, hi)
        if op == 'MINIMUM':
            if a_ok and b_ok:
                lo, hi = min(ab[0], bb[0]), min(ab[1], bb[1])
            elif a_ok or b_ok:
                kb = ab if a_ok else bb
                lo, hi = min(kb[0], 0.0), min(kb[1], 1.0)
            else:
                return None
            if fn.use_clamp:
                lo, hi = max(0.0, min(1.0, lo)), max(0.0, min(1.0, hi))
            return (lo, hi)
        if a_ok and b_ok:
            if op == 'ADD':
                lo, hi = ab[0] + bb[0], ab[1] + bb[1]
            elif op == 'DIVIDE':
                if abs(bb[0] - bb[1]) <= 1e-12:
                    if abs(bb[0]) <= 1e-12:
                        lo, hi = 0.0, 0.0
                    else:
                        pts = [ab[0] / bb[0], ab[1] / bb[0]]
                        lo, hi = min(pts), max(pts)
                else:
                    return None
            elif op == 'POWER':
                if abs(ab[0] - ab[1]) <= 1e-12 and abs(bb[0] - bb[1]) <= 1e-12:
                    val = (ab[0] ** bb[0]) if (ab[0] > 0.0 or (ab[0] == 0.0 and bb[0] >= 0.0)) else 0.0
                    lo, hi = val, val
                elif ab[0] >= 0.0 and abs(bb[0] - bb[1]) <= 1e-12 and bb[0] >= 0.0:
                    pts = [ab[0] ** bb[0], ab[1] ** bb[0]]
                    lo, hi = min(pts), max(pts)
                else:
                    return None
            else:
                return None
            if fn.use_clamp:
                lo, hi = max(0.0, min(1.0, lo)), max(0.0, min(1.0, hi))
            return (lo, hi)
        if op == 'POWER' and ab is None and b_ok and abs(bb[0] - bb[1]) <= 1e-12 and bb[0] >= 0.0:
            return (1.0, 1.0) if abs(bb[0]) <= 1e-12 else (0.0, 1.0)
        return None
    if bl == 'ShaderNodeInvert':
        fb = _eval_scalar_bounds(fn.inputs[0], depth + 1) if len(fn.inputs) > 0 else (1.0, 1.0)
        cb = _eval_scalar_bounds(fn.inputs[1], depth + 1) if len(fn.inputs) > 1 else None
        if fb is not None and fb[0] is not None and fb[1] is not None:
            c0, c1 = (cb[0], cb[1]) if (cb is not None and cb[0] is not None and cb[1] is not None) else (0.0, 1.0)
            pts = []
            for fx in (max(0.0, min(1.0, fb[0])), max(0.0, min(1.0, fb[1]))):
                for cx in (c0, c1):
                    pts.append((1.0 - fx) * cx + fx * (1.0 - cx))
            return (min(pts), max(pts))
        return None
    if bl == 'ShaderNodeGamma':
        cb = _eval_scalar_bounds(fn.inputs[0], depth + 1) if len(fn.inputs) > 0 else None
        gb = _eval_scalar_bounds(fn.inputs[1], depth + 1) if len(fn.inputs) > 1 else (1.0, 1.0)
        if cb is not None and cb[0] is not None and cb[1] is not None and gb is not None and gb[0] is not None and gb[1] is not None:
            if cb[0] >= 0.0 and abs(gb[0] - gb[1]) <= 1e-12 and gb[0] >= 0.0:
                pts = [cb[0] ** gb[0], cb[1] ** gb[0]]
                return (min(pts), max(pts))
        return None
    return None

def _collect_emission_scalars(sock, sock_tag, mat_name, out_map, visited, depth=0):
    if sock is None or depth > 10:
        return
    if not sock.is_linked:
        try:
            v = float(sock.default_value)
            if math.isfinite(v):
                out_map[mat_name + '|' + sock_tag] = v
        except (TypeError, ValueError):
            pass
        return
    fn = sock.links[0].from_node
    vkey = mat_name + '|' + fn.name
    if vkey in visited:
        return
    visited.add(vkey)
    bl = fn.bl_idname
    if bl == 'ShaderNodeValue':
        try:
            v = float(fn.outputs[0].default_value)
            if math.isfinite(v):
                out_map[mat_name + '|' + fn.name + '|out0:Value'] = v
        except (TypeError, ValueError):
            pass
        return
    if bl == 'ShaderNodeMath':
        op = fn.operation
        if op in ('MULTIPLY', 'MAXIMUM', 'MINIMUM'):
            for idx in (0, 1):
                if idx < len(fn.inputs):
                    _collect_emission_scalars(fn.inputs[idx], fn.name + '|in' + str(idx), mat_name, out_map, visited, depth + 1)
        elif op == 'MULTIPLY_ADD':
            for idx in (0, 1, 2):
                if idx < len(fn.inputs):
                    _collect_emission_scalars(fn.inputs[idx], fn.name + '|in' + str(idx), mat_name, out_map, visited, depth + 1)
        elif op == 'ADD' and not fn.use_clamp:
            for idx in (0, 1):
                if idx < len(fn.inputs):
                    _collect_emission_scalars(fn.inputs[idx], fn.name + '|in' + str(idx), mat_name, out_map, visited, depth + 1)
        elif op == 'POWER':
            if len(fn.inputs) > 0:
                _collect_emission_scalars(fn.inputs[0], fn.name + '|in0', mat_name, out_map, visited, depth + 1)
        return
    if bl == 'ShaderNodeMapRange':
        for sname in ('To Min', 'To Max'):
            if sname in fn.inputs:
                _collect_emission_scalars(fn.inputs[sname], fn.name + '|' + sname, mat_name, out_map, visited, depth + 1)
        return
    if bl == 'ShaderNodeClamp':
        lo = _eval_scalar_sock(fn.inputs[1], depth + 1) if len(fn.inputs) > 1 else None
        hi = _eval_scalar_sock(fn.inputs[2], depth + 1) if len(fn.inputs) > 2 else None
        for idx in (1, 2):
            if idx < len(fn.inputs):
                _collect_emission_scalars(fn.inputs[idx], fn.name + '|in' + str(idx), mat_name, out_map, visited, depth + 1)
        if len(fn.inputs) > 0 and (lo is None or lo < -1e-6 or hi is None):
            _collect_emission_scalars(fn.inputs[0], fn.name + '|in0', mat_name, out_map, visited, depth + 1)
        return
    if bl == 'ShaderNodeMix':
        try:
            dt = fn.data_type
        except AttributeError:
            dt = ''
        if dt == 'FLOAT':
            for idx in (0, 2, 3):
                if idx < len(fn.inputs):
                    _collect_emission_scalars(fn.inputs[idx], fn.name + '|in' + str(idx), mat_name, out_map, visited, depth + 1)
        return
    if bl == 'ShaderNodeGroup':
        for idx, inp in enumerate(fn.inputs):
            if inp.type == 'VALUE':
                _collect_emission_scalars(inp, fn.name + '|in' + str(idx) + ':' + inp.name, mat_name, out_map, visited, depth + 1)
        if fn.node_tree is not None:
            for gn in fn.node_tree.nodes:
                if gn.bl_idname == 'ShaderNodeValue':
                    try:
                        v = float(gn.outputs[0].default_value)
                        if math.isfinite(v):
                            out_map[mat_name + '|' + fn.name + ':' + gn.name + '|out0:Value'] = v
                    except (TypeError, ValueError):
                        pass

def _collect_colors_from_sock(sock, out_cols, depth=0):
    if sock is None or depth > 10:
        return
    if not sock.is_linked:
        try:
            c = sock.default_value
            rgb = [float(c[0]), float(c[1]), float(c[2])]
            if max(rgb) > 1e-4:
                out_cols.append(rgb)
        except (TypeError, ValueError, IndexError):
            pass
        return
    fn = sock.links[0].from_node
    bl = fn.bl_idname
    if bl == 'ShaderNodeValToRGB':
        for elem in fn.color_ramp.elements:
            rgb = [float(elem.color[0]), float(elem.color[1]), float(elem.color[2])]
            if max(rgb) > 1e-4:
                out_cols.append(rgb)
    elif bl == 'ShaderNodeMix':
        try:
            dt = fn.data_type
        except AttributeError:
            dt = ''
        if dt == 'RGBA':
            for idx in (6, 7):
                if idx < len(fn.inputs):
                    _collect_colors_from_sock(fn.inputs[idx], out_cols, depth + 1)
    elif bl == 'ShaderNodeMixRGB':
        for idx in (1, 2):
            if idx < len(fn.inputs):
                _collect_colors_from_sock(fn.inputs[idx], out_cols, depth + 1)
    elif bl == 'ShaderNodeRGB':
        c = fn.outputs[0].default_value
        rgb = [float(c[0]), float(c[1]), float(c[2])]
        if max(rgb) > 1e-4:
            out_cols.append(rgb)
    elif bl == 'ShaderNodeBlackbody':
        t_sock = fn.inputs['Temperature'] if 'Temperature' in fn.inputs else None
        temp = _eval_scalar_sock(t_sock, depth + 1) if t_sock is not None else 1500.0
        if temp is None and t_sock is not None:
            try:
                temp = float(t_sock.default_value)
            except (TypeError, ValueError):
                temp = 1500.0
        if temp is None:
            temp = 1500.0
        out_cols.append(_blackbody_temp_rgb(temp))
    elif bl in ('ShaderNodeHueSaturation', 'ShaderNodeBrightContrast', 'ShaderNodeGamma'):
        if 'Color' in fn.inputs:
            _collect_colors_from_sock(fn.inputs['Color'], out_cols, depth + 1)

def _color_sock_factor(sock):
    if sock is None:
        return 1.0
    if not sock.is_linked:
        try:
            dv = sock.default_value
            return max(float(dv[0]), float(dv[1]), float(dv[2]))
        except (TypeError, ValueError, IndexError):
            return 1.0
    return 1.0

def _eval_shader_emission(node, colors_acc, meta, mat_name, depth=0):
    if node is None or depth > 12:
        return 0.0
    bl = node.bl_idname
    if bl == 'ShaderNodeBsdfTransparent':
        return 0.0
    if bl == 'ShaderNodeMixShader':
        _collect_emission_scalars(node.inputs[0], node.name + '|Fac', mat_name, meta['raw_scalars'], set(), 0)
        bounds = _eval_scalar_bounds(node.inputs[0], depth + 1)
        e1 = _eval_shader_emission(node.inputs[1].links[0].from_node, colors_acc, meta, mat_name, depth + 1) if node.inputs[1].is_linked else 0.0
        e2 = _eval_shader_emission(node.inputs[2].links[0].from_node, colors_acc, meta, mat_name, depth + 1) if node.inputs[2].is_linked else 0.0
        if bounds is None:
            return max(e1, e2)
        flo, fhi = bounds
        flo = 0.0 if flo is None else max(0.0, min(1.0, flo))
        fhi = 1.0 if fhi is None else max(0.0, min(1.0, fhi))
        return max((1.0 - flo) * e1 + flo * e2, (1.0 - fhi) * e1 + fhi * e2)
    if bl == 'ShaderNodeAddShader':
        e1 = _eval_shader_emission(node.inputs[0].links[0].from_node, colors_acc, meta, mat_name, depth + 1) if node.inputs[0].is_linked else 0.0
        e2 = _eval_shader_emission(node.inputs[1].links[0].from_node, colors_acc, meta, mat_name, depth + 1) if node.inputs[1].is_linked else 0.0
        return e1 + e2
    if bl == 'ShaderNodeEmission':
        st_sock = node.inputs['Strength'] if 'Strength' in node.inputs else None
        _collect_emission_scalars(st_sock, node.name + '|Strength', mat_name, meta['raw_scalars'], set(), 0)
        st = _eval_scalar_sock(st_sock, depth + 1) if st_sock is not None else 1.0
        if st is not None:
            meta['signed_strengths'].append(float(st))
        col_sock = node.inputs['Color'] if 'Color' in node.inputs else None
        _collect_colors_from_sock(col_sock, colors_acc, 0)
        cf = _color_sock_factor(col_sock)
        if cf <= 1e-4:
            return 0.0
        if st is None:
            meta['used_sentinel'] = True
            return 1.0
        return max(0.0, st) * min(1.0, cf)
    if bl == 'ShaderNodeBsdfPrincipled':
        st_sock = node.inputs['Emission Strength'] if 'Emission Strength' in node.inputs else None
        _collect_emission_scalars(st_sock, node.name + '|Emission Strength', mat_name, meta['raw_scalars'], set(), 0)
        st = _eval_scalar_sock(st_sock, depth + 1) if st_sock is not None else 0.0
        if st is not None:
            meta['signed_strengths'].append(float(st))
        alpha = _eval_scalar_sock(node.inputs['Alpha'], depth + 1) if 'Alpha' in node.inputs else 1.0
        if alpha is not None and alpha <= 1e-4:
            return 0.0
        col_sock = node.inputs['Emission Color'] if 'Emission Color' in node.inputs else (node.inputs['Emission'] if 'Emission' in node.inputs else None)
        _collect_colors_from_sock(col_sock, colors_acc, 0)
        cf = _color_sock_factor(col_sock)
        if cf <= 1e-4:
            return 0.0
        if st is None:
            meta['used_sentinel'] = True
            return 1.0
        return max(0.0, st) * min(1.0, cf)
    if bl == 'ShaderNodeVolumePrincipled':
        st_sock = node.inputs['Emission Strength'] if 'Emission Strength' in node.inputs else None
        col_sock = node.inputs['Emission Color'] if 'Emission Color' in node.inputs else None
        bb_sock = node.inputs['Blackbody Intensity'] if 'Blackbody Intensity' in node.inputs else None
        temp_sock = node.inputs['Temperature'] if 'Temperature' in node.inputs else None
        tint_sock = node.inputs['Blackbody Tint'] if 'Blackbody Tint' in node.inputs else None
        _collect_emission_scalars(st_sock, node.name + '|Emission Strength', mat_name, meta['raw_scalars'], set(), 0)
        _collect_emission_scalars(bb_sock, node.name + '|Blackbody Intensity', mat_name, meta['raw_scalars'], set(), 0)
        _collect_colors_from_sock(col_sock, colors_acc, 0)
        st = _eval_scalar_sock(st_sock, depth + 1) if st_sock is not None else 0.0
        if st is not None:
            meta['signed_strengths'].append(float(st))
        cf = _color_sock_factor(col_sock)
        if cf <= 1e-4:
            em_val = 0.0
        elif st is None:
            meta['used_sentinel'] = True
            em_val = 1.0
        else:
            em_val = max(0.0, st) * min(1.0, cf)
        bb = _eval_scalar_sock(bb_sock, depth + 1) if bb_sock is not None else 0.0
        if bb is not None:
            meta['signed_strengths'].append(float(bb))
        bb_cf = _color_sock_factor(tint_sock)
        if bb_cf <= 1e-4:
            bb_val = 0.0
        elif bb is None:
            meta['used_sentinel'] = True
            bb_val = 1.0
        else:
            bb_val = max(0.0, bb) * min(1.0, bb_cf)
        if bb_val > 1e-4:
            temp = _eval_scalar_sock(temp_sock, depth + 1) if temp_sock is not None else 1500.0
            if temp is None and temp_sock is not None:
                try:
                    temp = float(temp_sock.default_value)
                except (TypeError, ValueError):
                    temp = 1500.0
            if temp is None:
                temp = 1500.0
            bb_rgb = _blackbody_temp_rgb(temp)
            if tint_sock is not None and not tint_sock.is_linked:
                try:
                    tc = tint_sock.default_value
                    bb_rgb = [bb_rgb[0] * float(tc[0]), bb_rgb[1] * float(tc[1]), bb_rgb[2] * float(tc[2])]
                except (TypeError, ValueError, IndexError):
                    pass
            if max(bb_rgb) > 1e-4:
                colors_acc.append(bb_rgb)
        return max(em_val, bb_val)
    if bl == 'ShaderNodeGroup' and node.node_tree is not None:
        best = 0.0
        for gnode in node.node_tree.nodes:
            if gnode.bl_idname in ('ShaderNodeEmission', 'ShaderNodeBsdfPrincipled', 'ShaderNodeVolumePrincipled'):
                best = max(best, _eval_shader_emission(gnode, colors_acc, meta, mat_name + ':' + node.name, depth + 1))
        return best
    return 0.0

def _material_effective_emission(mat):
    colors_acc = []
    meta = {'used_sentinel': False, 'raw_scalars': {}, 'signed_strengths': [], 'value_nodes': {}}
    if mat is None or mat.node_tree is None:
        return 0.0, colors_acc, meta
    nt = mat.node_tree
    for n in nt.nodes:
        if n.bl_idname == 'ShaderNodeValue':
            try:
                v = float(n.outputs[0].default_value)
                if math.isfinite(v):
                    meta['value_nodes'][mat.name + '|' + n.name + '|' + (n.label or n.name)] = v
            except (TypeError, ValueError):
                pass
    outs = [n for n in nt.nodes if n.bl_idname == 'ShaderNodeOutputMaterial']
    best = 0.0
    for out in outs:
        if 'Surface' in out.inputs and out.inputs['Surface'].is_linked:
            best = max(best, _eval_shader_emission(out.inputs['Surface'].links[0].from_node, colors_acc, meta, mat.name, 0))
        if 'Volume' in out.inputs and out.inputs['Volume'].is_linked:
            best = max(best, _eval_shader_emission(out.inputs['Volume'].links[0].from_node, colors_acc, meta, mat.name, 0))
    return float(best), colors_acc, meta

def _object_emission_state(obj, depsgraph):
    if obj is None:
        return {
            'exists': False,
            'hide_render': True,
            'max_scale': 0.0,
            'effective_emission': 0.0,
            'is_active': False,
            'emission_colors': [],
            'used_sentinel': False,
            'raw_scalars': {},
            'signed_strengths': [],
            'value_nodes': {},
        }
    ev = obj.evaluated_get(depsgraph)
    wscale = ev.matrix_world.to_scale()
    lscale = obj.scale
    max_scale = min(
        max(abs(float(lscale.x)), abs(float(lscale.y)), abs(float(lscale.z))),
        max(abs(float(wscale.x)), abs(float(wscale.y)), abs(float(wscale.z))),
    )
    hide_r = bool(obj.hide_render)
    eff_em = 0.0
    all_cols = []
    used_sentinel = False
    raw_scalars = {}
    signed_strengths = []
    value_nodes = {}
    if obj.type == 'LIGHT' and obj.data is not None:
        all_cols.append([float(obj.data.color[0]), float(obj.data.color[1]), float(obj.data.color[2])])
        if not hide_r and max_scale > 1e-3:
            eff_em = float(obj.data.energy)
    elif obj.data is not None:
        try:
            mats = list(obj.data.materials)
        except AttributeError:
            mats = []
        for mat in mats:
            em_val, cols, meta = _material_effective_emission(mat)
            all_cols.extend(cols)
            raw_scalars.update(meta['raw_scalars'])
            signed_strengths.extend(meta['signed_strengths'])
            value_nodes.update(meta['value_nodes'])
            if not hide_r and max_scale > 1e-3:
                if meta['used_sentinel']:
                    used_sentinel = True
                eff_em = max(eff_em, em_val)
    is_active = (not hide_r) and (max_scale > 1e-3) and (eff_em > 1e-3)
    return {
        'exists': True,
        'hide_render': hide_r,
        'max_scale': float(max_scale),
        'effective_emission': float(eff_em),
        'is_active': bool(is_active),
        'emission_colors': all_cols,
        'used_sentinel': bool(used_sentinel),
        'raw_scalars': raw_scalars,
        'signed_strengths': signed_strengths,
        'value_nodes': value_nodes,
    }
"""


# =============================================================================
# Local MCP Execution & Preview Render Helpers
# =============================================================================


def _exec_bpy(
    client: McpStdioClient,
    code: str,
    *,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Execute AST-safe Blender Python introspection code and unwrap `_payload`."""
    res = client.call_tool(
        "execute_blender_code",
        {"code": code, "timeout_sec": timeout},
        timeout=timeout + 15.0,
    )
    assert not is_mcp_error_result(res), (
        f"execute_blender_code returned MCP error: {extract_mcp_tool_text(res) or res!r}"
    )
    payload = extract_mcp_tool_json(res)
    if isinstance(payload, str):
        payload = json.loads(payload)
    if isinstance(payload, dict) and "result" in payload:
        inner = payload["result"]
        if isinstance(inner, str):
            try:
                inner = json.loads(inner)
            except ValueError:
                pass
        if isinstance(inner, dict) and (
            "_payload" in inner
            or "status" in payload
            or "stdout" in payload
            or "duration_ms" in payload
        ):
            payload = inner
    if isinstance(payload, dict) and "_payload" in payload:
        payload = payload["_payload"]
    assert isinstance(payload, dict), (
        f"Expected dict payload from execute_blender_code, got {payload!r}"
    )
    return payload


def _render_preview_rgb(
    client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
    *,
    camera: str | None = None,
    frame: int | None = None,
    width: int = 240,
    height: int = 135,
    samples: int = 8,
    glare: bool = True,
    suffix: str = "preview.png",
) -> Any:
    """Render a fast Cycles CPU preview via MCP and return decoded `(H, W, 3)` RGB array."""
    out_name = temp_artifact_name(suffix)
    args: dict[str, Any] = {
        "width": width,
        "height": height,
        "samples": samples,
        "engine": "CYCLES",
        "denoise": True,
        "glare": glare,
        "output_name": out_name,
        "return_image": True,
    }
    if camera is not None:
        args["camera"] = camera
    if frame is not None:
        args["frame"] = frame

    res = client.call_tool("render_preview", args, timeout=180.0)
    assert not is_mcp_error_result(res), (
        f"render_preview({args!r}) returned MCP error: {extract_mcp_tool_text(res) or res!r}"
    )
    images = extract_mcp_images(res)
    assert len(images) >= 1, f"Expected ImageContent PNG from render_preview, got none: {res!r}"
    rgb = decode_image_rgb(images[0][1])
    assert rgb.shape == (height, width, 3), f"Expected preview shape {(height, width, 3)}, got {rgb.shape}"
    return rgb


def _extract_reported_float(
    resp: Mapping[str, Any],
    key: str,
    *,
    station: str | None = None,
) -> float | None:
    """Best-effort extract a numeric field from an MCP tool JSON response (including nested dicts)."""
    try:
        payload = extract_mcp_tool_json(resp)
    except (ValueError, TypeError):
        return None

    def _walk(obj: Any, depth: int = 0) -> float | None:
        if depth > 6 or not isinstance(obj, Mapping):
            return None
        if key in obj:
            val = obj[key]
            if not isinstance(val, bool):
                try:
                    return float(val)
                except (TypeError, ValueError):
                    pass
        if station is not None:
            low_st = station.lower()
            for st_group_key in ("stations", "elements"):
                grp = obj.get(st_group_key)
                if isinstance(grp, Mapping):
                    for k, v in grp.items():
                        if str(k).lower() == low_st:
                            found = _walk(v, depth + 1)
                            if found is not None:
                                return found
            for k, v in obj.items():
                if str(k).lower() == low_st and isinstance(v, Mapping):
                    found = _walk(v, depth + 1)
                    if found is not None:
                        return found
        for wrap_key in ("result", "station", "state", "config", "data", "station_state"):
            sub = obj.get(wrap_key)
            if isinstance(sub, Mapping):
                found = _walk(sub, depth + 1)
                if found is not None:
                    return found
        return None

    return _walk(payload, 0)


def _inspect_objects_and_lights(
    client: McpStdioClient,
    obj_names: tuple[str, ...],
    light_collection: str | None = None,
) -> dict[str, Any]:
    """Query effective emission/active state of named objects and optional station lights."""
    code = (
        "import bpy, mathutils\n"
        + _EMISSION_DEFS
        + f"""
dg = bpy.context.evaluated_depsgraph_get()
names = {obj_names!r}
objs = {{n: _object_emission_state(bpy.data.objects.get(n), dg) for n in names}}
lights = []
col_name = {light_collection!r}
if col_name is not None:
    col = bpy.data.collections.get(col_name)
    if col is not None:
        for o in col.all_objects:
            if o.type == 'LIGHT':
                lights.append({{'name': o.name, 'hide_render': bool(o.hide_render), 'energy': float(o.data.energy)}})
result = {{'_payload': {{'objs': objs, 'lights': lights}}}}
"""
    )
    return _exec_bpy(client, code)


# =============================================================================
# Feature F13: Argon (Ar) Breakdown Arcs & Striated Blue-Violet Plasma VFX (5 Tests)
# =============================================================================


@pytest.mark.tier2
def test_t2_f13_argon_intensity_zero_turns_off_emission(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F13 — configure_element_station(argon, intensity=0.0) extinguishes Argon plasma & lights while keeping Argon_Tube_Glass visible."""
    _ = mutable_lab_scene
    before = _inspect_objects_and_lights(mcp_stdio_client, ("Argon_Plasma_Core",), "Station_Argon")
    assert before["objs"]["Argon_Plasma_Core"]["is_active"] is True
    assert float(before["objs"]["Argon_Plasma_Core"]["effective_emission"]) > 0.1

    resp = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "argon", "enabled": True, "intensity": 0.0},
        timeout=30.0,
    )
    assert not is_mcp_error_result(resp), f"configure_element_station(intensity=0.0) failed: {resp!r}"

    after = _inspect_objects_and_lights(
        mcp_stdio_client,
        ("Argon_Plasma_Core", "Argon_Tube_Glass"),
        "Station_Argon",
    )
    assert after["objs"]["Argon_Plasma_Core"]["is_active"] is False, (
        f"Argon_Plasma_Core remained active at intensity=0.0: {after['objs']['Argon_Plasma_Core']!r}"
    )
    for lt in after["lights"]:
        assert lt["hide_render"] is True or lt["energy"] <= 1e-3, (
            f"Station_Argon light {lt['name']} remained lit at intensity=0.0: {lt!r}"
        )
    assert after["objs"]["Argon_Tube_Glass"]["exists"] is True
    assert after["objs"]["Argon_Tube_Glass"]["hide_render"] is False


@pytest.mark.tier2
def test_t2_f13_argon_negative_intensity_rejected_or_clamped(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F13 — Negative Argon intensity (-0.5) is either rejected via MCP error or strictly clamped to extinguished (0.0) with zero negative shader/light values."""
    _ = mutable_lab_scene
    before = _inspect_objects_and_lights(mcp_stdio_client, ("Argon_Plasma_Core",), "Station_Argon")
    before_core = before["objs"]["Argon_Plasma_Core"]
    before_em = float(before_core["effective_emission"])
    assert before_core["is_active"] is True and math.isfinite(before_em) and before_em > 0.0, (
        f"Argon_Plasma_Core should start active on pristine full_lit scene before negative-intensity test: {before_core!r}"
    )
    before_raw: dict[str, float] = {k: float(v) for k, v in before_core.get("raw_scalars", {}).items()}

    resp = mcp_stdio_client.call_tool_raw(
        "configure_element_station",
        {"element": "argon", "enabled": True, "intensity": -0.5},
        timeout=30.0,
    )
    if is_mcp_error_result(resp):
        health = mcp_stdio_client.call_tool("blender_health", {}, timeout=15.0)
        assert not is_mcp_error_result(health)
        mcp_stdio_client.assert_clean_stdout()
        return

    reported = _extract_reported_float(resp, "intensity", station="argon")
    if reported is not None:
        assert math.isfinite(reported) and 0.0 <= reported <= 1e-6, (
            f"Negative Argon intensity was not clamped to 0.0: reported={reported}"
        )

    after = _inspect_objects_and_lights(mcp_stdio_client, ("Argon_Plasma_Core",), "Station_Argon")
    core = after["objs"]["Argon_Plasma_Core"]
    em = float(core["effective_emission"])
    assert math.isfinite(em)
    assert core["is_active"] is False and em <= 1e-3, (
        f"Unclamped negative Argon intensity left plasma active: {core!r}"
    )

    # Unclamped raw emission-driving shader scalars & signed strengths must NEVER be negative
    # (only exempt unchanged pre-existing static coefficients such as MULTIPLY_ADD(Wave, -0.5, 1.0),
    #  NEVER direct emission-strength sockets, signed_strengths, intensity Value nodes, or lights).
    direct_strength_suffixes = ("|Strength", "|Emission Strength", "|Blackbody Intensity")
    for skey, sval in core["raw_scalars"].items():
        val = float(sval)
        assert math.isfinite(val), (
            f"Non-finite shader emission scalar detected on Argon_Plasma_Core: {skey}={val}"
        )
        if skey.endswith(direct_strength_suffixes):
            assert val >= -1e-6, (
                f"Unclamped negative direct emission-strength scalar on Argon_Plasma_Core: {skey}={val}"
            )
        elif val < -1e-6:
            unchanged_static = (
                skey in before_raw
                and math.isfinite(before_raw[skey])
                and abs(val - before_raw[skey]) <= 1e-7
            )
            assert unchanged_static, (
                f"Unclamped negative shader emission scalar detected on Argon_Plasma_Core: "
                f"{skey}={val} (before={before_raw.get(skey)!r})"
            )
    for signed_st in core["signed_strengths"]:
        val = float(signed_st)
        assert math.isfinite(val) and val >= -1e-6, (
            f"Unclamped negative evaluated emission strength on Argon_Plasma_Core: {val}"
        )
    intensity_kw = ("intens", "strength", "emiss", "power", "bright", "glow", "argon", "plasma")
    for vkey, vval in core["value_nodes"].items():
        if any(w in vkey.lower() for w in intensity_kw):
            val = float(vval)
            assert math.isfinite(val) and val >= -1e-6, (
                f"Unclamped negative emission ShaderNodeValue on Argon_Plasma_Core: {vkey}={val}"
            )

    # Station_Argon lights must be non-negative AND extinguished.
    for lt in after["lights"]:
        energy = float(lt["energy"])
        assert math.isfinite(energy) and energy >= -1e-6, (
            f"Unclamped negative light energy in Station_Argon: {lt!r}"
        )
        assert lt["hide_render"] is True or energy <= 1e-3, (
            f"Station_Argon light {lt['name']} remained lit after negative intensity: {lt!r}"
        )


@pytest.mark.tier2
def test_t2_f13_argon_intensity_above_3_0_rejected_or_clamped(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F13 — Excessive Argon intensity (10.0 > 3.0) is either rejected via MCP error or strictly clamped to the 3.0 ceiling across shader scalars and lights."""
    _ = mutable_lab_scene
    ok3 = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "argon", "enabled": True, "intensity": 3.0},
        timeout=30.0,
    )
    assert not is_mcp_error_result(ok3), f"Argon intensity=3.0 failed: {ok3!r}"
    reported3 = _extract_reported_float(ok3, "intensity", station="argon")

    snap3 = _inspect_objects_and_lights(mcp_stdio_client, ("Argon_Plasma_Core",), "Station_Argon")
    core3 = snap3["objs"]["Argon_Plasma_Core"]
    em3 = float(core3["effective_emission"])
    sent3 = bool(core3["used_sentinel"])
    raw3: dict[str, float] = {k: float(v) for k, v in core3["raw_scalars"].items()}
    vals3: dict[str, float] = {k: float(v) for k, v in core3["value_nodes"].items()}
    lights3: dict[str, float] = {
        lt["name"]: (0.0 if lt["hide_render"] else float(lt["energy"]))
        for lt in snap3["lights"]
    }
    assert core3["is_active"] is True and math.isfinite(em3) and em3 > 0.0, (
        f"Argon_Plasma_Core inactive at intensity=3.0: {core3!r}"
    )

    has_real_em3 = (not sent3) and (em3 > 0.0)
    has_pos_raw3 = any(math.isfinite(v) and v > 1e-4 for v in raw3.values())
    has_pos_val3 = any(math.isfinite(v) and v > 1e-4 for v in vals3.values())
    has_pos_light3 = any(math.isfinite(e) and e > 1e-4 for e in lights3.values())
    has_reported3 = reported3 is not None and math.isfinite(reported3) and reported3 > 0.0
    assert has_real_em3 or has_pos_raw3 or has_pos_val3 or has_pos_light3 or has_reported3, (
        f"No real measurable numeric emission/light/reported signal observed at intensity=3.0 "
        f"(only sentinel fallback): core3={core3!r}, lights3={lights3!r}"
    )

    resp = mcp_stdio_client.call_tool_raw(
        "configure_element_station",
        {"element": "argon", "enabled": True, "intensity": 10.0},
        timeout=30.0,
    )
    if is_mcp_error_result(resp):
        health = mcp_stdio_client.call_tool("blender_health", {}, timeout=15.0)
        assert not is_mcp_error_result(health)
        mcp_stdio_client.assert_clean_stdout()
        return

    reported10 = _extract_reported_float(resp, "intensity", station="argon")
    if reported10 is not None:
        assert math.isfinite(reported10) and reported10 <= 3.0 + 1e-6, (
            f"Argon intensity=10.0 was neither rejected nor clamped to <=3.0: reported={reported10}"
        )

    snap10 = _inspect_objects_and_lights(mcp_stdio_client, ("Argon_Plasma_Core",), "Station_Argon")
    core10 = snap10["objs"]["Argon_Plasma_Core"]
    em10 = float(core10["effective_emission"])
    sent10 = bool(core10["used_sentinel"])
    raw10: dict[str, float] = {k: float(v) for k, v in core10["raw_scalars"].items()}
    vals10: dict[str, float] = {k: float(v) for k, v in core10["value_nodes"].items()}
    lights10: dict[str, float] = {
        lt["name"]: (0.0 if lt["hide_render"] else float(lt["energy"]))
        for lt in snap10["lights"]
    }
    assert math.isfinite(em10)
    if not sent3 and not sent10:
        assert em10 <= em3 * 1.05 + 1e-3, (
            f"Argon intensity=10.0 exceeded 3.0 emission ceiling: em_at_3={em3:.4f}, em_at_10={em10:.4f}"
        )

    # Zero raw emission-driving shader scalar may grow > 5% above its intensity=3.0 value.
    for k, v10 in raw10.items():
        assert math.isfinite(v10), f"Non-finite shader scalar {k} at intensity=10.0"
        if k in raw3 and raw3[k] >= 0.0:
            assert v10 <= raw3[k] * 1.05 + 1e-3, (
                f"Unclamped Argon shader scalar {k!r} grew from {raw3[k]:.4f} (3.0) to {v10:.4f} (10.0)"
            )
    if raw3 and raw10:
        assert max(raw10.values()) <= max(0.0, max(raw3.values())) * 1.05 + 1e-3, (
            f"Max Argon raw shader scalar grew from {max(raw3.values()):.4f} to {max(raw10.values()):.4f}"
        )

    # Zero ShaderNodeValue output on Argon_Plasma_Core may grow > 5% above intensity=3.0.
    for k, v10 in vals10.items():
        assert math.isfinite(v10), f"Non-finite ShaderNodeValue {k} at intensity=10.0"
        if k in vals3 and vals3[k] >= 0.0:
            assert v10 <= vals3[k] * 1.05 + 1e-3, (
                f"Unclamped Argon ShaderNodeValue {k!r} grew from {vals3[k]:.4f} (3.0) to {v10:.4f} (10.0)"
            )

    # Zero Station_Argon light energy may grow > 5% above intensity=3.0.
    for lt in snap10["lights"]:
        raw_e = float(lt["energy"])
        assert math.isfinite(raw_e) and raw_e >= -1e-6, f"Invalid Argon light energy at 10.0: {lt!r}"
        e10 = 0.0 if lt["hide_render"] else raw_e
        if lt["name"] in lights3:
            e3 = lights3[lt["name"]]
            assert e10 <= e3 * 1.05 + 1e-3, (
                f"Unclamped Station_Argon light {lt['name']!r} grew from {e3:.4f} (3.0) to {e10:.4f} (10.0)"
            )
    if lights3 and lights10:
        assert max(lights10.values()) <= max(lights3.values()) * 1.05 + 1e-3, (
            f"Max Station_Argon light energy grew from {max(lights3.values()):.4f} to {max(lights10.values()):.4f}"
        )

    # Anti-vacuity: verify at least one genuine non-sentinel numeric comparison actually ran.
    compared_em = (not sent3) and (not sent10)
    compared_raw = any(raw3[k] > 1e-4 for k in (set(raw3) & set(raw10)))
    compared_val = any(vals3[k] > 1e-4 for k in (set(vals3) & set(vals10)))
    compared_light = any(lights3[k] > 1e-4 for k in (set(lights3) & set(lights10)))
    compared_reported = reported10 is not None
    assert compared_em or compared_raw or compared_val or compared_light or compared_reported, (
        f"No real non-sentinel numeric comparison could be made between intensity=3.0 and 10.0: "
        f"core3={core3!r}, core10={core10!r}, lights3={lights3!r}, lights10={lights10!r}"
    )


@pytest.mark.tier2
def test_t2_f13_argon_invalid_voltage_negative_rejected(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F13 — Negative Argon voltage_kv (-5.0) is rejected cleanly with an MCP error."""
    _ = mutable_lab_scene
    resp = mcp_stdio_client.call_tool_raw(
        "configure_element_station",
        {"element": "argon", "enabled": True, "voltage_kv": -5.0},
        timeout=30.0,
    )
    assert is_mcp_error_result(resp), f"Negative Argon voltage_kv=-5.0 was accepted: {resp!r}"
    health = mcp_stdio_client.call_tool("blender_health", {}, timeout=15.0)
    assert not is_mcp_error_result(health)
    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier2
def test_t2_f13_argon_unlit_vs_lit_render_violet_contrast(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Feature: F13 — Cycles preview of argon_closeup shows clear blue-violet plasma contrast between unlit and lit states."""
    _ = mutable_lab_scene
    cam_res = mcp_stdio_client.call_tool("set_camera_view", {"preset": "argon_closeup"}, timeout=30.0)
    assert not is_mcp_error_result(cam_res)

    off_res = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "argon", "enabled": False, "intensity": 0.0},
        timeout=30.0,
    )
    assert not is_mcp_error_result(off_res)
    unlit_rgb = _render_preview_rgb(
        mcp_stdio_client,
        temp_artifact_name,
        width=240,
        height=135,
        samples=8,
        suffix="argon_unlit.png",
    )

    on_res = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "argon", "enabled": True, "intensity": 1.0},
        timeout=30.0,
    )
    assert not is_mcp_error_result(on_res)
    lit_rgb = _render_preview_rgb(
        mcp_stdio_client,
        temp_artifact_name,
        width=240,
        height=135,
        samples=8,
        suffix="argon_lit.png",
    )

    lit_check = check_argon_spectral(lit_rgb)
    assert lit_check["passed"] is True, f"Lit Argon failed spectral check: {lit_check['reason']}"

    unlit = compute_roi_stats(unlit_rgb)
    lit = lit_check["metrics"]
    assert unlit["color_ratios"]["violet"] < 0.008, (
        f"Unlit Argon still showed strong violet glow: {unlit['color_ratios']['violet']:.4f}"
    )
    unlit_vb = unlit["color_ratios"]["violet"] + unlit["color_ratios"]["blue"]
    lit_vb = lit["color_ratios"]["violet"] + lit["color_ratios"]["blue"]
    assert lit_vb >= unlit_vb * 2.5 + 0.010, (
        f"Insufficient Argon violet+blue gain: unlit={unlit_vb:.4f} -> lit={lit_vb:.4f}"
    )
    assert (
        lit["p95_luma"] > unlit["p95_luma"] + 10.0
        or lit["max_rgb"][2] > unlit["max_rgb"][2] + 40.0
    ), f"Insufficient Argon luminance/blue gain: unlit={unlit!r}, lit={lit!r}"
    assert frame_mad(unlit_rgb, lit_rgb) >= 4.0


# =============================================================================
# Feature F14: Carbon (CH4) Ignition Latency, C2 Swan Cone & Soot Flame VFX (6 Tests)
# =============================================================================


@pytest.mark.tier2
def test_t2_f14_carbon_intensity_zero_and_disabled_extinguishes_both_cone_and_plume(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F14 — Setting Carbon intensity=0.0 or enabled=False extinguishes BOTH Carbon_Flame_Cone and Carbon_Flame_Plume."""
    _ = mutable_lab_scene
    before = _inspect_objects_and_lights(
        mcp_stdio_client,
        ("Carbon_Flame_Cone", "Carbon_Flame_Plume"),
        "Station_Carbon",
    )
    assert before["objs"]["Carbon_Flame_Cone"]["is_active"] is True
    assert before["objs"]["Carbon_Flame_Plume"]["is_active"] is True

    r0 = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "carbon", "enabled": True, "intensity": 0.0},
        timeout=30.0,
    )
    assert not is_mcp_error_result(r0)
    zero_state = _inspect_objects_and_lights(
        mcp_stdio_client,
        ("Carbon_Flame_Cone", "Carbon_Flame_Plume"),
        "Station_Carbon",
    )
    assert zero_state["objs"]["Carbon_Flame_Cone"]["is_active"] is False
    assert zero_state["objs"]["Carbon_Flame_Plume"]["is_active"] is False

    r_on = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "carbon", "enabled": True, "intensity": 1.0},
        timeout=30.0,
    )
    assert not is_mcp_error_result(r_on)
    restored = _inspect_objects_and_lights(
        mcp_stdio_client,
        ("Carbon_Flame_Cone", "Carbon_Flame_Plume"),
        "Station_Carbon",
    )
    assert restored["objs"]["Carbon_Flame_Cone"]["is_active"] is True
    assert restored["objs"]["Carbon_Flame_Plume"]["is_active"] is True

    r_off = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "carbon", "enabled": False, "intensity": 1.0},
        timeout=30.0,
    )
    assert not is_mcp_error_result(r_off)
    off_state = _inspect_objects_and_lights(
        mcp_stdio_client,
        ("Carbon_Flame_Cone", "Carbon_Flame_Plume"),
        "Station_Carbon",
    )
    assert off_state["objs"]["Carbon_Flame_Cone"]["is_active"] is False
    assert off_state["objs"]["Carbon_Flame_Plume"]["is_active"] is False
    for lt in off_state["lights"]:
        assert lt["hide_render"] is True or lt["energy"] <= 1e-3, (
            f"Carbon light {lt['name']} stayed lit when disabled: {lt!r}"
        )


@pytest.mark.tier2
def test_t2_f14_carbon_negative_intensity_and_negative_turbulence_rejected(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F14 — Negative Carbon intensity (-1.0) and negative flame_turbulence (-0.5) are rejected."""
    _ = mutable_lab_scene
    r_int = mcp_stdio_client.call_tool_raw(
        "configure_element_station",
        {"element": "carbon", "enabled": True, "intensity": -1.0},
        timeout=30.0,
    )
    r_turb = mcp_stdio_client.call_tool_raw(
        "configure_element_station",
        {"element": "carbon", "enabled": True, "flame_turbulence": -0.5},
        timeout=30.0,
    )
    assert is_mcp_error_result(r_int), f"Negative Carbon intensity was accepted: {r_int!r}"
    assert is_mcp_error_result(r_turb), f"Negative Carbon flame_turbulence was accepted: {r_turb!r}"
    health = mcp_stdio_client.call_tool("blender_health", {}, timeout=15.0)
    assert not is_mcp_error_result(health)


@pytest.mark.tier2
def test_t2_f14_carbon_extreme_intensity_over_3_0_rejected(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F14 — Carbon intensity strictly exceeding 3.0 (3.5 and 10.0) is rejected."""
    _ = mutable_lab_scene
    for bad_val in (10.0, 3.5):
        resp = mcp_stdio_client.call_tool_raw(
            "configure_element_station",
            {"element": "carbon", "enabled": True, "intensity": bad_val},
            timeout=30.0,
        )
        assert is_mcp_error_result(resp), (
            f"Carbon intensity={bad_val} (> 3.0) was accepted: {resp!r}"
        )


@pytest.mark.tier2
def test_t2_f14_carbon_flame_not_pure_monochrome_orange_must_retain_cyan_cone(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Feature: F14 — Carbon flame retains a distinct lower electric-cyan C2 Swan cone beneath its warm orange soot plume."""
    _ = mutable_lab_scene
    code = (
        "import bpy, mathutils\n"
        + _TIGHT_BBOX_DEFS
        + _EMISSION_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
cone = bpy.data.objects.get('Carbon_Flame_Cone')
plume = bpy.data.objects.get('Carbon_Flame_Plume')
cmin, cmax = _obj_world_bbox(cone, dg)
pmin, pmax = _obj_world_bbox(plume, dg)
result = {'_payload': {
    'cone_z_center': float(0.5 * (cmin[2] + cmax[2])),
    'plume_z_center': float(0.5 * (pmin[2] + pmax[2])),
    'cone': _object_emission_state(cone, dg),
    'plume': _object_emission_state(plume, dg),
}}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    assert data["cone_z_center"] < data["plume_z_center"], (
        f"Carbon_Flame_Cone (Z={data['cone_z_center']:.4f}) must sit below Carbon_Flame_Plume (Z={data['plume_z_center']:.4f})"
    )
    cone_cols = data["cone"]["emission_colors"]
    plume_cols = data["plume"]["emission_colors"]
    assert any(c[1] >= c[0] or c[2] >= c[0] for c in cone_cols), (
        f"Carbon_Flame_Cone lacks cool cyan/blue-green shader component: {cone_cols!r}"
    )
    assert any(c[0] > c[2] * 1.25 for c in plume_cols), (
        f"Carbon_Flame_Plume lacks warm orange/yellow shader component: {plume_cols!r}"
    )

    cam_res = mcp_stdio_client.call_tool("set_camera_view", {"preset": "carbon_closeup"}, timeout=30.0)
    assert not is_mcp_error_result(cam_res)
    carbon_rgb = _render_preview_rgb(
        mcp_stdio_client,
        temp_artifact_name,
        width=240,
        height=135,
        samples=8,
        suffix="carbon_dual_zone.png",
    )
    check = check_carbon_spectral(carbon_rgb, check_stratification=True)
    assert check["passed"] is True, (
        f"Carbon closeup render failed dual-zone cyan+orange stratification check: {check['reason']}"
    )


@pytest.mark.tier2
def test_t2_f14_carbon_pre_ignition_frames_f000_to_f246_stay_extinguished(
    animated_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F14 — Carbon flame stays extinguished from f000 through the 5-frame S08 unlit pause (f242-f246), then ignites by f258/f285."""
    _ = animated_lab_scene
    code = (
        "import bpy, mathutils\n"
        + _EMISSION_DEFS
        + """
scene = bpy.context.scene
orig_frame = scene.frame_current
frames = (0, 80, 150, 210, 242, 244, 246, 258, 285)
timeline = {}
try:
    for f in frames:
        scene.frame_set(f)
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        timeline[str(f)] = {
            'cone': _object_emission_state(bpy.data.objects.get('Carbon_Flame_Cone'), dg),
            'plume': _object_emission_state(bpy.data.objects.get('Carbon_Flame_Plume'), dg),
        }
finally:
    scene.frame_set(orig_frame)
    bpy.context.view_layer.update()

result = {'_payload': {'timeline': timeline}}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    tl = data["timeline"]
    for f in (0, 80, 150, 210, 242, 244, 246):
        entry = tl[str(f)]
        assert entry["cone"]["is_active"] is False, (
            f"Carbon_Flame_Cone ignited prematurely at frame {f}: {entry['cone']!r}"
        )
        assert entry["plume"]["is_active"] is False, (
            f"Carbon_Flame_Plume ignited prematurely at frame {f}: {entry['plume']!r}"
        )
    for f in (258, 285):
        entry = tl[str(f)]
        assert entry["cone"]["is_active"] is True and float(entry["cone"]["effective_emission"]) > 0.1, (
            f"Carbon_Flame_Cone failed to ignite at frame {f}: {entry['cone']!r}"
        )
        assert entry["plume"]["is_active"] is True and float(entry["plume"]["effective_emission"]) > 0.1, (
            f"Carbon_Flame_Plume failed to ignite at frame {f}: {entry['plume']!r}"
        )


@pytest.mark.tier2
def test_t2_f14_carbon_intensity_boundary_max_3_0_succeeds_without_nan(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Feature: F14 — Upper boundary intensity=3.0 with flame_turbulence=1.5 succeeds with finite geometry/shaders and clean render."""
    _ = mutable_lab_scene
    res = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "carbon", "enabled": True, "intensity": 3.0, "flame_turbulence": 1.5},
        timeout=30.0,
    )
    assert not is_mcp_error_result(res), f"Carbon max boundary intensity=3.0 failed: {res!r}"

    code = (
        "import bpy, math, mathutils\n"
        + _EMISSION_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
objs = {}
for name in ('Carbon_Flame_Cone', 'Carbon_Flame_Plume'):
    o = bpy.data.objects.get(name)
    st = _object_emission_state(o, dg)
    bad_verts = 0
    bad_scale = False
    if o is not None:
        bad_scale = not all(math.isfinite(float(s)) for s in o.scale)
        ev = o.evaluated_get(dg)
        if ev.type == 'MESH' and ev.data is not None:
            verts = ev.data.vertices
            step = max(1, len(verts) // 10000)
            for i in range(0, len(verts), step):
                co = verts[i].co
                if not (math.isfinite(co.x) and math.isfinite(co.y) and math.isfinite(co.z)):
                    bad_verts += 1
    st['bad_verts'] = bad_verts
    st['bad_scale'] = bad_scale
    objs[name] = st

lights = []
col = bpy.data.collections.get('Station_Carbon')
if col is not None:
    for o in col.all_objects:
        if o.type == 'LIGHT':
            e = float(o.data.energy)
            lights.append({'name': o.name, 'energy': e, 'finite': math.isfinite(e)})

result = {'_payload': {'objs': objs, 'lights': lights}}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    for name in ("Carbon_Flame_Cone", "Carbon_Flame_Plume"):
        info = data["objs"][name]
        assert info["bad_scale"] is False and info["bad_verts"] == 0, f"{name} produced NaN/Inf: {info!r}"
        em = float(info["effective_emission"])
        assert math.isfinite(em) and em > 0.0, f"{name} emission invalid at intensity=3.0: {info!r}"
    for lt in data["lights"]:
        assert lt["finite"] is True and lt["energy"] >= 0.0

    cam_res = mcp_stdio_client.call_tool("set_camera_view", {"preset": "carbon_closeup"}, timeout=30.0)
    assert not is_mcp_error_result(cam_res)
    rgb = _render_preview_rgb(
        mcp_stdio_client,
        temp_artifact_name,
        width=160,
        height=90,
        samples=4,
        suffix="carbon_max3.png",
    )
    stats = compute_roi_stats(rgb)
    assert stats["max_luma"] > 40.0, f"Carbon intensity=3.0 render unexpectedly dark: {stats!r}"


# =============================================================================
# Feature F15: Hydrogen (H2) Starting Vortex Ring & Pale Blue Flame VFX (6 Tests)
# =============================================================================


@pytest.mark.tier2
def test_t2_f15_hydrogen_dimmer_and_slimmer_than_carbon_in_same_render(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Feature: F15 — In the same hero_wide Cycles frame, Hydrogen flame is spectrally blue, dimmer, and narrower than Carbon (3D mesh & pixels)."""
    _ = mutable_lab_scene
    cam_res = mcp_stdio_client.call_tool("set_camera_view", {"preset": "hero_wide"}, timeout=30.0)
    assert not is_mcp_error_result(cam_res)

    wide_rgb = _render_preview_rgb(
        mcp_stdio_client,
        temp_artifact_name,
        width=320,
        height=180,
        samples=8,
        suffix="wide_h2_vs_c.png",
    )
    check = check_hydrogen_vs_carbon(
        wide_rgb,
        carbon_roi=(0.30, 0.08, 0.50, 0.72),
        hydrogen_roi=(0.50, 0.08, 0.70, 0.72),
    )
    assert check["passed"] is True, (
        f"Hydrogen vs Carbon same-frame comparison failed: {check['reason']}"
    )

    width_code = (
        "import bpy, mathutils\n"
        + _TIGHT_BBOX_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
cp = bpy.data.objects.get('Carbon_Flame_Plume')
hp = bpy.data.objects.get('Hydrogen_Flame_Plume')
cmin, cmax = _obj_world_bbox(cp, dg)
hmin, hmax = _obj_world_bbox(hp, dg)
result = {'_payload': {
    'carbon_x_span': float(cmax[0] - cmin[0]),
    'hydrogen_x_span': float(hmax[0] - hmin[0]),
}}
"""
    )
    widths = _exec_bpy(mcp_stdio_client, width_code)
    assert widths["hydrogen_x_span"] < widths["carbon_x_span"], (
        f"3D Hydrogen_Flame_Plume X span ({widths['hydrogen_x_span']:.4f}) not narrower than "
        f"Carbon_Flame_Plume ({widths['carbon_x_span']:.4f})"
    )


@pytest.mark.tier2
def test_t2_f15_hydrogen_intensity_zero_and_disabled_extinguishes_plume_and_vortex(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F15 — Setting Hydrogen intensity=0.0 or enabled=False extinguishes both Hydrogen_Flame_Plume and Hydrogen_Flame_Vortex."""
    _ = mutable_lab_scene
    before = _inspect_objects_and_lights(
        mcp_stdio_client,
        ("Hydrogen_Flame_Plume", "Hydrogen_Flame_Vortex"),
        "Station_Hydrogen",
    )
    assert before["objs"]["Hydrogen_Flame_Plume"]["is_active"] is True

    r0 = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "hydrogen", "enabled": True, "intensity": 0.0},
        timeout=30.0,
    )
    assert not is_mcp_error_result(r0)
    zero_state = _inspect_objects_and_lights(
        mcp_stdio_client,
        ("Hydrogen_Flame_Plume", "Hydrogen_Flame_Vortex"),
        "Station_Hydrogen",
    )
    assert zero_state["objs"]["Hydrogen_Flame_Plume"]["is_active"] is False
    assert zero_state["objs"]["Hydrogen_Flame_Vortex"]["is_active"] is False
    for lt in zero_state["lights"]:
        assert lt["hide_render"] is True or lt["energy"] <= 1e-3

    r_on = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "hydrogen", "enabled": True, "intensity": 1.0},
        timeout=30.0,
    )
    assert not is_mcp_error_result(r_on)
    restored = _inspect_objects_and_lights(mcp_stdio_client, ("Hydrogen_Flame_Plume",))
    assert restored["objs"]["Hydrogen_Flame_Plume"]["is_active"] is True

    r_off = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "hydrogen", "enabled": False, "intensity": 1.0},
        timeout=30.0,
    )
    assert not is_mcp_error_result(r_off)
    off_state = _inspect_objects_and_lights(
        mcp_stdio_client,
        ("Hydrogen_Flame_Plume", "Hydrogen_Flame_Vortex"),
        "Station_Hydrogen",
    )
    assert off_state["objs"]["Hydrogen_Flame_Plume"]["is_active"] is False
    assert off_state["objs"]["Hydrogen_Flame_Vortex"]["is_active"] is False


@pytest.mark.tier2
def test_t2_f15_hydrogen_negative_and_excessive_intensity_rejected(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F15 — Hydrogen negative (-0.5) and excessive (10.0) intensities are rejected via MCP error."""
    _ = mutable_lab_scene
    for bad_val in (-0.5, 10.0):
        resp = mcp_stdio_client.call_tool_raw(
            "configure_element_station",
            {"element": "hydrogen", "enabled": True, "intensity": bad_val},
            timeout=30.0,
        )
        assert is_mcp_error_result(resp), (
            f"Hydrogen invalid intensity={bad_val} was accepted: {resp!r}"
        )


@pytest.mark.tier2
def test_t2_f15_hydrogen_vortex_dissipates_after_ignition_steady_state(
    animated_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F15 — Hydrogen starting vortex puff appears in S13 (f403-f408) and cleanly dissipates in steady state (f440/f500/f650)."""
    _ = animated_lab_scene
    code = (
        "import bpy, mathutils\n"
        + _EMISSION_DEFS
        + """
scene = bpy.context.scene
orig_frame = scene.frame_current
frames = (395, 403, 404, 405, 406, 407, 408, 440, 500, 650)
timeline = {}
try:
    for f in frames:
        scene.frame_set(f)
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        timeline[str(f)] = {
            'vortex': _object_emission_state(bpy.data.objects.get('Hydrogen_Flame_Vortex'), dg),
            'plume': _object_emission_state(bpy.data.objects.get('Hydrogen_Flame_Plume'), dg),
        }
finally:
    scene.frame_set(orig_frame)
    bpy.context.view_layer.update()

result = {'_payload': {'timeline': timeline}}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    tl = data["timeline"]

    puff_frames = (403, 404, 405, 406, 407, 408)
    puff_ems = [
        float(tl[str(f)]["vortex"]["effective_emission"])
        for f in puff_frames
        if tl[str(f)]["vortex"]["is_active"]
    ]
    assert puff_ems and max(puff_ems) > 0.05, (
        f"Hydrogen_Flame_Vortex never became active during S13 puff window f403-f408: "
        f"{ {f: tl[str(f)]['vortex'] for f in puff_frames}!r }"
    )
    peak_vortex_em = max(puff_ems)

    for f in (440, 500, 650):
        v = tl[str(f)]["vortex"]
        p = tl[str(f)]["plume"]
        v_em = float(v["effective_emission"])
        dissipated = (
            v["hide_render"] is True
            or float(v["max_scale"]) <= 1e-3
            or (v_em <= 0.05 and v_em < peak_vortex_em * 0.15)
        )
        assert dissipated, (
            f"Hydrogen_Flame_Vortex failed to dissipate at steady-state frame {f}: "
            f"vortex={v!r}, peak={peak_vortex_em:.4f}"
        )
        assert p["is_active"] is True and float(p["effective_emission"]) > 0.05, (
            f"Hydrogen_Flame_Plume failed to stay lit at steady-state frame {f}: {p!r}"
        )


@pytest.mark.tier2
def test_t2_f15_hydrogen_not_yellow_orange_soot_color(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Feature: F15 — Hydrogen flame shader and closeup Cycles render are pale sapphire-blue without orange soot contamination."""
    _ = mutable_lab_scene
    snap = _inspect_objects_and_lights(mcp_stdio_client, ("Hydrogen_Flame_Plume",))
    cols = snap["objs"]["Hydrogen_Flame_Plume"]["emission_colors"]
    assert any(c[2] > c[0] * 1.15 for c in cols), (
        f"Hydrogen_Flame_Plume shader emission does not have blue > 1.15 * red: {cols!r}"
    )

    # Isolate Hydrogen station so Carbon's bright orange flame and Neon/Argon do not cast warm crosstalk onto brass hardware.
    for other in ("argon", "carbon", "neon"):
        off_r = mcp_stdio_client.call_tool(
            "configure_element_station",
            {"element": other, "enabled": False, "intensity": 0.0},
            timeout=30.0,
        )
        assert not is_mcp_error_result(off_r), f"Failed disabling {other}: {off_r!r}"
    h2_on = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "hydrogen", "enabled": True, "intensity": 1.0},
        timeout=30.0,
    )
    assert not is_mcp_error_result(h2_on), f"Failed enabling hydrogen: {h2_on!r}"

    cam_res = mcp_stdio_client.call_tool("set_camera_view", {"preset": "hydrogen_closeup"}, timeout=30.0)
    assert not is_mcp_error_result(cam_res)
    h2_rgb = _render_preview_rgb(
        mcp_stdio_client,
        temp_artifact_name,
        width=240,
        height=135,
        samples=8,
        suffix="hydrogen_blue_only.png",
    )
    check = check_hydrogen_spectral(h2_rgb)
    assert check["passed"] is True, f"Hydrogen closeup failed spectral check: {check['reason']}"
    cr = check["metrics"]["color_ratios"]
    assert (cr["blue"] + cr["cyan"]) > (cr["orange"] + cr["crimson"]) * 2.0, (
        f"Hydrogen cool blue+cyan ratio does not strongly dominate warm hues: {cr!r}"
    )

    # Apply the tight anti-soot orange ceiling strictly to the upper flame ROI (above lower brass burner collar/base).
    flame_stats = compute_roi_stats(h2_rgb, 0.15, 0.0, 0.85, 0.65)
    flame_cr = flame_stats["color_ratios"]
    assert (flame_cr["blue"] + flame_cr["cyan"]) >= 0.0015, (
        f"Hydrogen upper flame ROI lacks visible blue/cyan flame pixels: {flame_cr!r}"
    )
    assert flame_cr["orange"] < 0.005, (
        f"Hydrogen upper flame ROI has yellow-orange soot contamination: orange={flame_cr['orange']:.4f}"
    )


@pytest.mark.tier2
def test_t2_f15_hydrogen_pre_ignition_frames_stay_extinguished(
    animated_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F15 — Hydrogen plume and starting vortex stay extinguished through f399, then stay lit at f420/f445/f650."""
    _ = animated_lab_scene
    code = (
        "import bpy, mathutils\n"
        + _EMISSION_DEFS
        + """
scene = bpy.context.scene
orig_frame = scene.frame_current
frames = (0, 120, 260, 340, 370, 399, 420, 445, 650)
timeline = {}
try:
    for f in frames:
        scene.frame_set(f)
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        timeline[str(f)] = {
            'plume': _object_emission_state(bpy.data.objects.get('Hydrogen_Flame_Plume'), dg),
            'vortex': _object_emission_state(bpy.data.objects.get('Hydrogen_Flame_Vortex'), dg),
        }
finally:
    scene.frame_set(orig_frame)
    bpy.context.view_layer.update()

result = {'_payload': {'timeline': timeline}}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    tl = data["timeline"]
    for f in (0, 120, 260, 340, 370, 399):
        assert tl[str(f)]["plume"]["is_active"] is False, (
            f"Hydrogen_Flame_Plume lit prematurely at frame {f}: {tl[str(f)]['plume']!r}"
        )
        assert tl[str(f)]["vortex"]["is_active"] is False, (
            f"Hydrogen_Flame_Vortex active prematurely at frame {f}: {tl[str(f)]['vortex']!r}"
        )
    for f in (420, 445, 650):
        p = tl[str(f)]["plume"]
        assert p["is_active"] is True and float(p["effective_emission"]) > 0.05, (
            f"Hydrogen_Flame_Plume not active post-ignition at frame {f}: {p!r}"
        )


# =============================================================================
# Feature F16: Neon (Ne) Unlit Glass -> Breakdown Arc -> Fiery Crimson Plasma (6 Tests)
# =============================================================================


@pytest.mark.tier2
def test_t2_f16_unlit_neon_clear_glass_vs_lit_crimson_render_contrast(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Feature: F16 — neon_closeup Cycles renders show clear unlit borosilicate glass transitioning dramatically into fiery crimson plasma."""
    _ = mutable_lab_scene
    cam_res = mcp_stdio_client.call_tool("set_camera_view", {"preset": "neon_closeup"}, timeout=30.0)
    assert not is_mcp_error_result(cam_res)

    off_res = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "neon", "enabled": False, "intensity": 0.0},
        timeout=30.0,
    )
    assert not is_mcp_error_result(off_res)
    unlit_rgb = _render_preview_rgb(
        mcp_stdio_client,
        temp_artifact_name,
        width=240,
        height=135,
        samples=8,
        suffix="neon_unlit.png",
    )

    on_res = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "neon", "enabled": True, "intensity": 1.0},
        timeout=30.0,
    )
    assert not is_mcp_error_result(on_res)
    lit_rgb = _render_preview_rgb(
        mcp_stdio_client,
        temp_artifact_name,
        width=240,
        height=135,
        samples=8,
        suffix="neon_lit.png",
    )

    check = check_neon_unlit_vs_lit(
        unlit_rgb,
        lit_rgb,
        unlit_roi=(0.0, 0.0, 1.0, 1.0),
        lit_roi=(0.0, 0.0, 1.0, 1.0),
    )
    assert check["passed"] is True, f"Neon unlit vs lit comparison failed: {check['reason']}"
    assert frame_mad(unlit_rgb, lit_rgb) >= 5.0


@pytest.mark.tier2
def test_t2_f16_neon_hue_is_fiery_crimson_not_cyberpunk_magenta(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Feature: F16 — Neon plasma shader and Cycles render enforce authentic ~585-640 nm fiery crimson/vermilion hue (strict anti-magenta guard)."""
    _ = mutable_lab_scene
    snap = _inspect_objects_and_lights(mcp_stdio_client, ("Neon_Plasma_Core",))
    cols = snap["objs"]["Neon_Plasma_Core"]["emission_colors"]
    assert any(c[0] > c[2] * 1.8 for c in cols), (
        f"Neon_Plasma_Core shader lacks red-dominant fiery crimson emission (R > 1.8 * B): {cols!r}"
    )

    cam_res = mcp_stdio_client.call_tool("set_camera_view", {"preset": "neon_closeup"}, timeout=30.0)
    assert not is_mcp_error_result(cam_res)
    neon_rgb = _render_preview_rgb(
        mcp_stdio_client,
        temp_artifact_name,
        width=240,
        height=135,
        samples=8,
        suffix="neon_crimson.png",
    )
    check = check_neon_lit_spectral(neon_rgb)
    assert check["passed"] is True, (
        f"Neon closeup failed fiery-crimson anti-magenta check: {check['reason']}"
    )


@pytest.mark.tier2
def test_t2_f16_invalid_element_name_rejected_by_configure_station(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F16 — configure_element_station rejects unknown element names cleanly."""
    _ = mutable_lab_scene
    for bad_el in ("krypton", "helium", "", "oxygen"):
        resp = mcp_stdio_client.call_tool_raw(
            "configure_element_station",
            {"element": bad_el, "enabled": True, "intensity": 1.0},
            timeout=30.0,
        )
        assert is_mcp_error_result(resp), (
            f"Unknown element {bad_el!r} was accepted by configure_element_station: {resp!r}"
        )
    health = mcp_stdio_client.call_tool("blender_health", {}, timeout=15.0)
    assert not is_mcp_error_result(health)


@pytest.mark.tier2
def test_t2_f16_neon_intensity_negative_and_above_3_0_rejected(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F16 — Neon negative (-0.5) and above-maximum (5.0 > 3.0) intensities are rejected."""
    _ = mutable_lab_scene
    for bad_val in (-0.5, 5.0):
        resp = mcp_stdio_client.call_tool_raw(
            "configure_element_station",
            {"element": "neon", "enabled": True, "intensity": bad_val},
            timeout=30.0,
        )
        assert is_mcp_error_result(resp), (
            f"Neon invalid intensity={bad_val} was accepted: {resp!r}"
        )


@pytest.mark.tier2
def test_t2_f16_neon_remains_unlit_through_acts_1_2_3(
    animated_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F16 — Neon plasma and Right PSU jewel remain completely off across Acts 1, 2, and 3 (f000-f510) while glass stays visible, then illuminate in Act 4/5."""
    _ = animated_lab_scene
    code = (
        "import bpy, mathutils\n"
        + _EMISSION_DEFS
        + """
scene = bpy.context.scene
orig_frame = scene.frame_current
frames = (0, 90, 130, 260, 290, 410, 445, 490, 510, 560, 585, 650)
timeline = {}
try:
    for f in frames:
        scene.frame_set(f)
        bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        g = bpy.data.objects.get('Neon_Tube_Glass')
        timeline[str(f)] = {
            'core': _object_emission_state(bpy.data.objects.get('Neon_Plasma_Core'), dg),
            'jewel': _object_emission_state(bpy.data.objects.get('PSU_Neon_Jewel'), dg),
            'glass_hidden': bool(g.hide_render) if g is not None else True,
        }
finally:
    scene.frame_set(orig_frame)
    bpy.context.view_layer.update()

result = {'_payload': {'timeline': timeline}}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    tl = data["timeline"]
    for f in (0, 90, 130, 260, 290, 410, 445, 490, 510):
        entry = tl[str(f)]
        assert entry["core"]["is_active"] is False, (
            f"Neon_Plasma_Core lit prematurely at frame {f}: {entry['core']!r}"
        )
        assert entry["glass_hidden"] is False, f"Neon_Tube_Glass hidden at frame {f}"
        assert float(entry["jewel"]["effective_emission"]) <= 0.05, (
            f"PSU_Neon_Jewel lit prematurely at frame {f}: {entry['jewel']!r}"
        )
    for f in (560, 585, 650):
        entry = tl[str(f)]
        assert entry["core"]["is_active"] is True and float(entry["core"]["effective_emission"]) > 0.1, (
            f"Neon_Plasma_Core not lit in Act 4/5 at frame {f}: {entry['core']!r}"
        )
        assert float(entry["jewel"]["effective_emission"]) > 0.1, (
            f"PSU_Neon_Jewel not lit in Act 4/5 at frame {f}: {entry['jewel']!r}"
        )


@pytest.mark.tier2
def test_t2_f16_neon_intensity_zero_extinguishes_plasma_keeps_glass(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F16 — configure_element_station(neon, intensity=0.0) extinguishes Neon plasma & lights while preserving visible refractive Neon_Tube_Glass."""
    _ = mutable_lab_scene
    before = _inspect_objects_and_lights(mcp_stdio_client, ("Neon_Plasma_Core",), "Station_Neon")
    assert before["objs"]["Neon_Plasma_Core"]["is_active"] is True

    resp = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "neon", "enabled": True, "intensity": 0.0},
        timeout=30.0,
    )
    assert not is_mcp_error_result(resp)

    code = (
        "import bpy, mathutils\n"
        + _EMISSION_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
core = _object_emission_state(bpy.data.objects.get('Neon_Plasma_Core'), dg)
g = bpy.data.objects.get('Neon_Tube_Glass')
glass_ok = False
glass_hidden = True
glass_scale_ok = False
if g is not None:
    glass_hidden = bool(g.hide_render)
    glass_scale_ok = all(abs(float(s)) > 1e-4 for s in g.scale)
    for mat in g.data.materials:
        if mat is None or mat.node_tree is None:
            continue
        for node in mat.node_tree.nodes:
            if node.bl_idname == 'ShaderNodeBsdfGlass':
                ior = float(node.inputs['IOR'].default_value) if 'IOR' in node.inputs else 1.45
                if 1.40 <= ior <= 1.55:
                    glass_ok = True
            elif node.bl_idname == 'ShaderNodeBsdfPrincipled':
                tr_sock = node.inputs['Transmission Weight'] if 'Transmission Weight' in node.inputs else (node.inputs['Transmission'] if 'Transmission' in node.inputs else None)
                tr = float(tr_sock.default_value) if tr_sock is not None and not tr_sock.is_linked else 0.0
                ior = float(node.inputs['IOR'].default_value) if 'IOR' in node.inputs else 1.45
                if tr >= 0.70 and 1.40 <= ior <= 1.55:
                    glass_ok = True
lights = []
col = bpy.data.collections.get('Station_Neon')
if col is not None:
    for o in col.all_objects:
        if o.type == 'LIGHT':
            lights.append({'name': o.name, 'hide_render': bool(o.hide_render), 'energy': float(o.data.energy)})
result = {'_payload': {'core': core, 'glass_hidden': glass_hidden, 'glass_scale_ok': glass_scale_ok, 'glass_ok': glass_ok, 'lights': lights}}
"""
    )
    after = _exec_bpy(mcp_stdio_client, code)
    assert after["core"]["is_active"] is False
    for lt in after["lights"]:
        assert lt["hide_render"] is True or lt["energy"] <= 1e-3
    assert after["glass_hidden"] is False
    assert after["glass_scale_ok"] is True
    assert after["glass_ok"] is True, "Neon_Tube_Glass lost its refractive glass shader when Neon intensity=0.0"


# =============================================================================
# Feature F17: 20-Shot Choreography (S01-S20), Cameras & End Card (5 Tests)
# =============================================================================


@pytest.mark.tier2
def test_t2_f17_invalid_camera_preset_name_rejected(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F17 — set_camera_view rejects invalid/out-of-range camera preset names while keeping a valid active scene camera."""
    _ = mutable_lab_scene
    for bad_preset in ("nonexistent_camera_xyz", "S99", "S00", ""):
        resp = mcp_stdio_client.call_tool_raw(
            "set_camera_view",
            {"preset": bad_preset},
            timeout=20.0,
        )
        assert is_mcp_error_result(resp), (
            f"Invalid camera preset {bad_preset!r} was accepted: {resp!r}"
        )

    cam_state = _exec_bpy(
        mcp_stdio_client,
        "import bpy\nresult = {'_payload': {'has_cam': bpy.context.scene.camera is not None}}\n",
    )
    assert cam_state["has_cam"] is True, "scene.camera became None after invalid camera preset calls"


@pytest.mark.tier2
def test_t2_f17_invalid_camera_lens_and_dof_extremes_rejected(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F17 — set_camera_view rejects non-positive/extreme focal lengths and non-positive f-stops."""
    _ = mutable_lab_scene
    bad_cases: list[dict[str, Any]] = [
        {"preset": "hero_wide", "lens_mm": 0.0},
        {"preset": "hero_wide", "lens_mm": -35.0},
        {"preset": "hero_wide", "lens_mm": 50000.0},
        {"preset": "hero_wide", "dof_fstop": 0.0},
        {"preset": "hero_wide", "dof_fstop": -2.8},
    ]
    for args in bad_cases:
        resp = mcp_stdio_client.call_tool_raw("set_camera_view", args, timeout=20.0)
        assert is_mcp_error_result(resp), (
            f"Invalid camera optical params {args!r} were accepted: {resp!r}"
        )

    cam_state = _exec_bpy(
        mcp_stdio_client,
        (
            "import bpy, math\n"
            "cam = bpy.context.scene.camera\n"
            "lens = float(cam.data.lens) if cam and cam.data else 0.0\n"
            "fstop = float(cam.data.dof.aperture_fstop) if cam and cam.data else 0.0\n"
            "result = {'_payload': {'lens': lens, 'fstop': fstop, 'ok': math.isfinite(lens) and lens > 0 and math.isfinite(fstop) and fstop > 0}}\n"
        ),
    )
    assert cam_state["ok"] is True, f"Active camera corrupted after rejected optical params: {cam_state!r}"


@pytest.mark.tier2
def test_t2_f17_degenerate_camera_location_equals_target_handled(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F17 — Degenerate camera location == target either returns a clean MCP error or produces a finite non-singular camera matrix."""
    _ = mutable_lab_scene
    resp = mcp_stdio_client.call_tool_raw(
        "set_camera_view",
        {"location": [0.0, -0.5, 0.3], "target": [0.0, -0.5, 0.3], "lens_mm": 50.0},
        timeout=20.0,
    )
    if not is_mcp_error_result(resp):
        cam_info = _exec_bpy(
            mcp_stdio_client,
            (
                "import bpy, math\n"
                "cam = bpy.context.scene.camera\n"
                "mw = cam.matrix_world\n"
                "vals = [float(mw[r][c]) for r in range(4) for c in range(4)]\n"
                "loc = [float(cam.location.x), float(cam.location.y), float(cam.location.z)]\n"
                "rot = [float(cam.rotation_euler.x), float(cam.rotation_euler.y), float(cam.rotation_euler.z)]\n"
                "det = float(mw.determinant())\n"
                "result = {'_payload': {\n"
                "    'all_finite': all(math.isfinite(v) for v in vals + loc + rot) and math.isfinite(det),\n"
                "    'abs_det': abs(det),\n"
                "}}\n"
            ),
        )
        assert cam_info["all_finite"] is True, f"Degenerate camera produced NaN/Inf matrix: {cam_info!r}"
        assert cam_info["abs_det"] > 1e-4, f"Degenerate camera produced singular matrix: {cam_info!r}"

    recover = mcp_stdio_client.call_tool("set_camera_view", {"preset": "hero_wide"}, timeout=20.0)
    assert not is_mcp_error_result(recover)
    health = mcp_stdio_client.call_tool("blender_health", {}, timeout=15.0)
    assert not is_mcp_error_result(health)


@pytest.mark.tier2
def test_t2_f17_out_of_range_frame_number_in_render_preview_handled(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Feature: F17 — Out-of-range frame numbers (-50, 99999) in render_preview either return an MCP error or render a valid PNG without breaking subsequent renders."""
    _ = mutable_lab_scene
    cam_res = mcp_stdio_client.call_tool("set_camera_view", {"preset": "hero_wide"}, timeout=30.0)
    assert not is_mcp_error_result(cam_res), f"set_camera_view('hero_wide') failed: {cam_res!r}"

    for tag, bad_frame in (("neg50", -50), ("over99999", 99999)):
        out_name = temp_artifact_name(f"oor_{tag}.png")
        resp = mcp_stdio_client.call_tool_raw(
            "render_preview",
            {
                "frame": bad_frame,
                "width": 160,
                "height": 90,
                "samples": 4,
                "output_name": out_name,
                "return_image": True,
            },
            timeout=120.0,
        )
        if not is_mcp_error_result(resp):
            images = extract_mcp_images(resp)
            if images:
                rgb = decode_image_rgb(images[0][1])
            else:
                rgb = decode_image_rgb(temp_artifact_name.path_for(out_name))
            assert rgb.shape == (90, 160, 3), (
                f"Out-of-range frame {bad_frame} produced unexpected image shape {rgb.shape}"
            )

    health = mcp_stdio_client.call_tool("blender_health", {}, timeout=15.0)
    assert not is_mcp_error_result(health)

    ok_rgb = _render_preview_rgb(
        mcp_stdio_client,
        temp_artifact_name,
        frame=0,
        width=160,
        height=90,
        samples=4,
        suffix="inrange_f0.png",
    )
    assert ok_rgb.shape == (90, 160, 3)


@pytest.mark.tier2
def test_t2_f17_s19_fade_to_black_and_s20_end_fade_in_mp4(
    canonical_artifacts: CanonicalArtifacts,
    ffmpeg_bin: Path,
    ffprobe_bin: Path,
) -> None:
    """Feature: F17 — Canonical MP4 shows lit S19 finale fading cleanly to black (f696->f714) and royal-blue Gemini 4 Neon S20 end card fading cleanly to black (f768->f839)."""
    try:
        mp4 = canonical_artifacts.require_mp4()
    except FileNotFoundError as exc:
        pytest.fail(str(exc), pytrace=False)

    meta = probe_media_container(mp4, ffprobe_bin=ffprobe_bin)
    frame_count = int(meta["frame_count"])
    assert 838 <= frame_count <= 842, (
        f"Expected 840 ± 2 frames in canonical MP4, got {frame_count}"
    )
    s20_last = min(839, frame_count - 1)
    indices = [640, 696, 714, 768, 822, s20_last]
    frames = extract_video_frames_rgb(mp4, indices, ffmpeg_bin=ffmpeg_bin)

    s19_mid = compute_roi_stats(frames[640])
    s19_pre_fade = compute_roi_stats(frames[696])
    s19_black = compute_roi_stats(frames[714])
    s20_pre_fade = compute_roi_stats(frames[822])
    s20_black = compute_roi_stats(frames[s20_last])

    assert s19_mid["p95_luma"] >= 25.0 and s19_mid["bright_pixel_ratio"] >= 0.015, (
        f"S19 midpoint f640 appears unlit/dark: {s19_mid!r}"
    )
    assert s19_black["mean_luma"] <= 8.0 and s19_black["p95_luma"] <= 15.0, (
        f"S19 end frame f714 did not fade to black: mean={s19_black['mean_luma']:.2f}, p95={s19_black['p95_luma']:.2f}"
    )
    assert s19_black["mean_luma"] < s19_pre_fade["mean_luma"], (
        f"S19 did not darken between f696 ({s19_pre_fade['mean_luma']:.2f}) and f714 ({s19_black['mean_luma']:.2f})"
    )

    s20_check = check_s20_end_card(frames[768], fade_black_rgb=frames[s20_last])
    assert s20_check["passed"] is True, f"S20 end card / fade check failed: {s20_check['reason']}"
    assert s20_black["mean_luma"] < s20_pre_fade["mean_luma"] * 0.25, (
        f"S20 failed to fade out between f822 ({s20_pre_fade['mean_luma']:.2f}) and f{s20_last} ({s20_black['mean_luma']:.2f})"
    )
