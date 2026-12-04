"""Tier 1 opaque-box E2E tests for Features F07–F12 (Lab Bench, Stations, Props, Tape).

Covers 36 isolated happy-path read-only tests (`@pytest.mark.tier1`) against the
zero-redundancy cached `built_lab_scene` (`"full_lit"` preset), derived strictly
from `PROJECT.md` and `TEST_INFRA.md §3.1`:
- F07 (6): Dark Laboratory Benchtop, Architecture & Bokeh Glassware
- F08 (6): 4-Station Symmetrical Grid & Rear Brass `GAS` Turret Valves + Hoses
- F09 (6): Hero Tirrill Bunsen Burners (`H-4000 / TIRRILL USA`)
- F10 (6): Plücker/Geissler Glass Discharge Tubes & Brass HV Sockets
- F11 (6): Dual Mirrored `CENTRAL SCIENTIFIC CO. MODEL G-5000` HV Power Supplies
- F12 (6): Hand-Torn Crinkled Crepe Masking Tape Bench Labels

All embedded `execute_blender_code` probes strictly obey `BLENDER_MCP_SAFE_MODE=1`
(importing only `bpy`, `math`, `mathutils`; zero banned builtins or dunder access).
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from .helpers import (
    BENCH_BOUNDS,
    CANONICAL_COLLECTIONS,
    CANONICAL_OBJECTS,
    CONNECTED_VALVE_STATIONS,
    PSU_POSITIONS,
    PSU_SPECS,
    STATION_ORDER,
    STATION_POSITIONS,
    STATION_SPACING_M,
    STATION_X,
    TAPE_POSITIONS,
    UNCONNECTED_VALVE_STATIONS,
    VALVE_POSITIONS,
    VERBATIM_INSCRIPTIONS,
    BuiltLabSceneHandle,
    McpStdioClient,
    extract_mcp_tool_json,
    extract_mcp_tool_text,
    is_mcp_error_result,
)

pytestmark = pytest.mark.tier1

# Safe-Mode compliant Blender Python helper prelude (imports ONLY bpy, math, mathutils;
# ZERO getattr/hasattr/setattr/eval/exec/open/type/dunders).
_SAFE_BPY_PRELUDE = """
import bpy
import math
import mathutils

def _luma(rgb):
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]

def _as_float(dv):
    try:
        return float(dv)
    except (TypeError, ValueError):
        return None

def _as_rgb(dv):
    try:
        return [float(dv[0]), float(dv[1]), float(dv[2])]
    except (TypeError, IndexError, KeyError, ValueError):
        return None

def _safe_sock_default(sock):
    try:
        return sock.default_value
    except AttributeError:
        return None

def _in(n, k):
    return n.inputs[k] if k in n.inputs else None

def _ini(n, i):
    return n.inputs[i] if len(n.inputs) > i else None

def _unwrap_reroute_sock(node, from_sock=None, max_hops=64):
    cur, sock, seen, hops = node, from_sock, set(), 0
    while cur is not None and cur.bl_idname in ("NodeReroute", "ShaderNodeReroute"):
        if cur.name in seen:
            return (None, None, "cyclic")
        if hops >= max_hops:
            return (None, None, "limit")
        seen.add(cur.name)
        hops += 1
        if len(cur.inputs) > 0 and cur.inputs[0].is_linked:
            lk = cur.inputs[0].links[0]
            cur, sock = lk.from_node, lk.from_socket
        else:
            return (None, None, "disconnected")
    return (cur, sock, "ok")

def _unwrap_reroute_node(node, max_hops=64):
    return _unwrap_reroute_sock(node, None, max_hops)[0]

def _can_enter_group(fn, gstack):
    if fn.node_tree is None or len(gstack) >= 6:
        return False
    nt_name = fn.node_tree.name
    return all(g.node_tree is None or g.node_tree.name != nt_name for g in gstack)

def _find_group_output_socket(gnode, out_sock=None, want_type=None):
    nt = gnode.node_tree
    if nt is None:
        return None
    gout = None
    for n in nt.nodes:
        if n.bl_idname == "NodeGroupOutput":
            if n.is_active_output:
                gout = n
                break
            if gout is None:
                gout = n
    if gout is None:
        return None
    if out_sock is not None:
        oid = out_sock.identifier
        for s in gout.inputs:
            if s.identifier == oid:
                return s
        for i, osock in enumerate(gnode.outputs):
            if osock == out_sock and i < len(gout.inputs):
                return gout.inputs[i]
        for s in gout.inputs:
            if s.name == out_sock.name and s.bl_idname != "NodeSocketVirtual":
                return s
        return None
    if want_type is not None:
        for s in gout.inputs:
            if s.type == want_type:
                return s
    for s in gout.inputs:
        if s.bl_idname != "NodeSocketVirtual":
            return s
    return None

def _find_group_input_socket(gstack, gin_out_sock):
    if not gstack:
        return (None, ())
    caller, p_gstack = gstack[-1], gstack[:-1]
    if gin_out_sock is not None:
        sid = gin_out_sock.identifier
        for s in caller.inputs:
            if s.identifier == sid:
                return (s, p_gstack)
        gnode_in = gin_out_sock.node
        if gnode_in is not None:
            for i, osock in enumerate(gnode_in.outputs):
                if osock == gin_out_sock and i < len(caller.inputs):
                    return (caller.inputs[i], p_gstack)
        for s in caller.inputs:
            if s.name == gin_out_sock.name:
                return (s, p_gstack)
    return (caller.inputs[0], p_gstack) if len(caller.inputs) > 0 else (None, p_gstack)

def _collect_tree_nodes(nt, gstack=(), acc=None):
    if acc is None:
        acc = []
    if nt is None:
        return acc
    for n in nt.nodes:
        acc.append((n, gstack))
        if n.bl_idname != "ShaderNodeGroup" or not _can_enter_group(n, gstack):
            continue
        for s in n.outputs:
            if s.type == "SHADER" and s.is_linked:
                gsock = _find_group_output_socket(n, s, "SHADER")
                if gsock is not None and gsock.is_linked:
                    _collect_tree_nodes(n.node_tree, gstack + (n,), acc)
                    break
    return acc

def _collection_tree_objects(col_name):
    col = bpy.data.collections.get(col_name)
    if col is None:
        return []
    seen, stack = {}, [col]
    while stack:
        cur = stack.pop()
        for o in cur.objects:
            seen[o.name] = o
        stack.extend(cur.children)
    return list(seen.values())

def _obj_in_collection_tree(obj, col_name):
    return any(o.name == obj.name for o in _collection_tree_objects(col_name))

def _world_bbox(obj):
    mw = obj.matrix_world
    pts = [mw @ mathutils.Vector(c) for c in obj.bound_box]
    bmin = [min(p[i] for p in pts) for i in range(3)]
    bmax = [max(p[i] for p in pts) for i in range(3)]
    return {"bmin": bmin, "bmax": bmax, "center": [(bmin[i] + bmax[i]) * 0.5 for i in range(3)], "dims": [bmax[i] - bmin[i] for i in range(3)]}

def _eval_mesh_counts(obj, depsgraph):
    if obj.type != "MESH":
        return 0, 0
    ev = obj.evaluated_get(depsgraph)
    mesh = None
    try:
        mesh = ev.to_mesh()
        if mesh is None:
            return len(obj.data.vertices), len(obj.data.polygons)
        return len(mesh.vertices), len(mesh.polygons)
    finally:
        if mesh is not None:
            ev.to_mesh_clear()

_UNARY_MATH_OPS = (
    "SQRT", "INVERSE_SQRT", "ABSOLUTE", "SIGN", "ROUND", "FLOOR", "CEIL", "TRUNC", "FRACT",
    "EXPONENT", "SINE", "COSINE", "TANGENT", "ARCSINE", "ARCCOSINE", "ARCTANGENT",
    "SINH", "COSH", "TANH", "RADIANS", "DEGREES",
)
_TERNARY_MATH_OPS = ("MULTIPLY_ADD", "COMPARE", "SMOOTH_MIN", "SMOOTH_MAX", "WRAP")

_BB_LUT = (
    (800.0, 5.4139, 0.0, 0.0), (1000.0, 4.6014, 0.039, 0.0), (1200.0, 3.9655, 0.2279, 0.0),
    (1500.0, 3.2643, 0.434, 0.0), (1800.0, 2.7711, 0.5761, 0.0), (2200.0, 2.3136, 0.7036, 0.0654),
    (2700.0, 1.9351, 0.8035, 0.1917), (3200.0, 1.6794, 0.866, 0.3259), (4000.0, 1.4141, 0.9236, 0.5337),
    (5000.0, 1.2131, 0.9608, 0.7622), (6500.0, 1.0426, 0.9841, 1.0353), (8000.0, 0.9473, 0.9916, 1.2371),
    (10000.0, 0.8714, 0.9949, 1.4305), (12000.0, 0.8263, 0.9945, 1.5663),
)

_WL_LUT = (
    (380.0, 0.0005, 0.0, 0.0028), (400.0, 0.0047, 0.0, 0.0288), (420.0, 0.0427, 0.0, 0.2734),
    (440.0, 0.0882, 0.0, 0.7386), (460.0, 0.0071, 0.0, 0.7017), (480.0, 0.0, 0.0801, 0.3319),
    (500.0, 0.0, 0.2431, 0.088), (520.0, 0.0, 0.5055, 0.0), (540.0, 0.0, 0.5988, 0.0),
    (560.0, 0.1568, 0.5121, 0.0), (580.0, 0.6474, 0.2953, 0.0), (600.0, 0.981, 0.0612, 0.0),
    (620.0, 0.8664, 0.0, 0.0), (640.0, 0.4693, 0.0, 0.0), (660.0, 0.1749, 0.0, 0.0),
    (680.0, 0.0498, 0.0, 0.0), (700.0, 0.0122, 0.0, 0.0), (740.0, 0.0008, 0.0, 0.0),
    (780.0, 0.0, 0.0, 0.0),
)

def _interp_rgb_lut(val, lut, clamp_ends=True):
    if not math.isfinite(val):
        return [0.0, 0.0, 0.0]
    if val <= lut[0][0]:
        return list(lut[0][1:]) if clamp_ends else [0.0, 0.0, 0.0]
    if val >= lut[-1][0]:
        return list(lut[-1][1:]) if clamp_ends else [0.0, 0.0, 0.0]
    for i in range(len(lut) - 1):
        a, b = lut[i], lut[i + 1]
        if a[0] <= val <= b[0]:
            t = (val - a[0]) / (b[0] - a[0]) if abs(b[0] - a[0]) > 1e-9 else 0.0
            return [a[j] + t * (b[j] - a[j]) for j in (1, 2, 3)]
    return [0.0, 0.0, 0.0]

def _rgb_to_hsv(r, g, b):
    mx, mn = max(r, g, b), min(r, g, b)
    df = mx - mn
    s = (df / mx) if abs(mx) > 1e-12 else 0.0
    if abs(df) <= 1e-12:
        return (0.0, s, mx)
    if mx == r:
        h = ((g - b) / df) / 6.0
    elif mx == g:
        h = (2.0 + (b - r) / df) / 6.0
    else:
        h = (4.0 + (r - g) / df) / 6.0
    return (h % 1.0, s, mx)

def _hsv_to_rgb(h, s, v):
    h = h % 1.0
    i = int(math.floor(h * 6.0))
    f = h * 6.0 - i
    p, q, t, m = v * (1.0 - s), v * (1.0 - f * s), v * (1.0 - (1.0 - f) * s), i % 6
    if m == 0:
        return [v, t, p]
    if m == 1:
        return [q, v, p]
    if m == 2:
        return [p, v, t]
    if m == 3:
        return [p, q, v]
    if m == 4:
        return [t, p, v]
    return [v, p, q]

def _apply_huesat_rgb(c, hue, sat, val, fac):
    h, s, v = _rgb_to_hsv(c[0], c[1], c[2])
    adj = _hsv_to_rgb((h + hue + 0.5) % 1.0, max(0.0, min(1.0, s * sat)), v * val)
    return [max(0.0, (1.0 - fac) * c[i] + fac * adj[i]) for i in range(3)]

def _hsl_ch(p, q, t):
    t = t % 1.0
    if t < 1.0 / 6.0:
        return p + (q - p) * 6.0 * t
    if t < 0.5:
        return q
    if t < 2.0 / 3.0:
        return p + (q - p) * (2.0 / 3.0 - t) * 6.0
    return p

def _hsl_to_rgb(h, s, l):
    h = h % 1.0
    if abs(s) <= 1e-9:
        return [l, l, l]
    q = l * (1.0 + s) if l < 0.5 else (l + s - l * s)
    p = 2.0 * l - q
    return [_hsl_ch(p, q, h + 1.0 / 3.0), _hsl_ch(p, q, h), _hsl_ch(p, q, h - 1.0 / 3.0)]

def _safe_gamma_rgb(c, gm, col_linked=False):
    if not math.isfinite(gm):
        return [0.0, 0.0, 0.0]
    if col_linked and gm == 0.0:
        return [1.0, 1.0, 1.0]
    out = []
    for ch in c:
        if not math.isfinite(ch):
            out.append(0.0)
            continue
        if ch <= 0.0:
            out.append(ch if ch < 0.0 else 0.0)
            continue
        try:
            v = ch ** gm
            out.append(0.0 if ((not math.isfinite(v)) or v > 3.4e38) else v)
        except (OverflowError, ValueError):
            out.append(0.0)
    return out

def _safe_pow(a, b):
    if (not math.isfinite(a)) or (not math.isfinite(b)):
        return 0.0
    if b == 0.0:
        return 1.0
    if a == 0.0 or (a < 0.0 and b != math.floor(b)):
        return 0.0
    try:
        res = math.pow(a, b)
    except (OverflowError, ValueError):
        sign = -1.0 if (a < 0.0 and abs(b) < 1e15 and int(b) % 2 != 0) else 1.0
        return sign * 1e30
    return max(-1e30, min(1e30, res)) if math.isfinite(res) else 0.0

def _eval_unary_math_val(op, a):
    if not math.isfinite(a):
        return 0.0
    if op == "SQRT":
        return math.sqrt(a) if a > 0.0 else 0.0
    if op == "INVERSE_SQRT":
        return (1.0 / math.sqrt(a)) if a > 0.0 else 0.0
    if op == "ABSOLUTE":
        return abs(a)
    if op == "SIGN":
        return 1.0 if a > 0.0 else (-1.0 if a < 0.0 else 0.0)
    if op == "ROUND":
        return float(math.floor(a + 0.5))
    if op == "FLOOR":
        return float(math.floor(a))
    if op == "CEIL":
        return float(math.ceil(a))
    if op == "TRUNC":
        return float(math.trunc(a))
    if op == "FRACT":
        return a - math.floor(a)
    if op == "EXPONENT":
        return math.exp(min(a, 50.0)) if a > -700.0 else 0.0
    if op == "SINE":
        return math.sin(a)
    if op == "COSINE":
        return math.cos(a)
    if op == "TANGENT":
        return math.tan(a)
    if op == "ARCSINE":
        return math.asin(max(-1.0, min(1.0, a)))
    if op == "ARCCOSINE":
        return math.acos(max(-1.0, min(1.0, a)))
    if op == "ARCTANGENT":
        return math.atan(a)
    if op == "SINH":
        return math.sinh(max(-50.0, min(50.0, a)))
    if op == "COSH":
        return math.cosh(max(-50.0, min(50.0, a)))
    if op == "TANH":
        return math.tanh(a)
    if op == "RADIANS":
        return math.radians(a)
    if op == "DEGREES":
        return math.degrees(a)
    return 0.0

def _eval_math_op(op, a, b):
    if (not math.isfinite(a)) or (not math.isfinite(b)):
        return 0.0
    if op == "ADD":
        return a + b
    if op == "SUBTRACT":
        return a - b
    if op == "MULTIPLY":
        return a * b
    if op == "DIVIDE":
        return (a / b) if abs(b) > 1e-9 else 0.0
    if op == "POWER":
        return _safe_pow(a, b)
    if op == "LOGARITHM":
        return (math.log(a) / math.log(b)) if (a > 0.0 and b > 0.0 and abs(b - 1.0) > 1e-9) else 0.0
    if op == "MINIMUM":
        return min(a, b)
    if op == "MAXIMUM":
        return max(a, b)
    if op == "LESS_THAN":
        return 1.0 if a < b else 0.0
    if op == "GREATER_THAN":
        return 1.0 if a > b else 0.0
    if op == "MODULO":
        return math.fmod(a, b) if abs(b) > 1e-9 else 0.0
    if op == "FLOORED_MODULO":
        return (a % b) if abs(b) > 1e-9 else 0.0
    if op == "SNAP":
        if abs(b) <= 1e-9:
            return 0.0
        q = a / b
        return (math.floor(q) * b) if math.isfinite(q) else a
    if op == "PINGPONG":
        if abs(b) <= 1e-9:
            return 0.0
        sb = abs(b)
        span = 2.0 * sb
        return (sb - abs((a % span) - sb)) if math.isfinite(span) else abs(a)
    if op == "ARCTAN2":
        return math.atan2(a, b)
    return 0.0

def _eval_ternary_math_op(op, a, b, c):
    if (not math.isfinite(a)) or (not math.isfinite(b)) or (not math.isfinite(c)):
        return 0.0
    if op == "MULTIPLY_ADD":
        return a * b + c
    if op == "COMPARE":
        return 1.0 if abs(a - b) <= max(c, 1.1920929e-7) else 0.0
    if op in ("SMOOTH_MIN", "SMOOTH_MAX"):
        base = min(a, b) if op == "SMOOTH_MIN" else max(a, b)
        if c <= 1e-9:
            return base
        h = max(c - abs(a - b), 0.0) / c
        d = h * h * h * c * (1.0 / 6.0)
        return (base - d) if op == "SMOOTH_MIN" else (base + d)
    if op == "WRAP":
        r = b - c
        if abs(r) <= 1e-9:
            return c
        q = (a - c) / r
        return (a - r * math.floor(q)) if math.isfinite(q) else c
    return 0.0

def _clamp_opt(res, uc):
    if res is not None and not math.isfinite(res):
        return 0.0
    return max(0.0, min(1.0, res)) if (res is not None and uc) else res

def _eval_ternary_math_scalar(op, a, b, c, uc):
    if op == "MULTIPLY_ADD":
        if any(x is not None and not math.isfinite(x) for x in (a, b, c)):
            return 0.0
        if (a is not None and abs(a) <= 1e-9) or (b is not None and abs(b) <= 1e-9):
            return _clamp_opt(c, uc)
        if a is not None and b is not None:
            r = (a * b + c) if c is not None else (a * b)
            return _clamp_opt(r if math.isfinite(r) else 0.0, uc)
        p = a if a is not None else b
        r = (p + (c if c is not None else 0.0)) if p is not None else c
        return _clamp_opt((r if math.isfinite(r) else 0.0) if r is not None else None, uc)
    if a is not None and b is not None and c is not None:
        return _clamp_opt(_eval_ternary_math_op(op, a, b, c), uc)
    if op == "WRAP" and b is not None and c is not None:
        return _clamp_opt(c if abs(b - c) <= 1e-9 else 0.5 * (b + c), uc)
    if op == "SMOOTH_MIN":
        return _clamp_opt(min(a, b) if (a is not None and b is not None) else (a if a is not None else b), uc)
    if op == "SMOOTH_MAX":
        if a is not None and b is not None:
            return _clamp_opt(max(a, b), uc)
        v = a if a is not None else b
        return _clamp_opt(v if (v is not None and v > 1e-9) else None, uc)
    return None

def _eval_math_scalar(fn, depth, gstack=()):
    op, uc = fn.operation, bool(fn.use_clamp)
    a = _eval_scalar_socket(_ini(fn, 0), depth, gstack)
    if op in _UNARY_MATH_OPS:
        return _clamp_opt(_eval_unary_math_val(op, a), uc) if a is not None else None
    b = _eval_scalar_socket(_ini(fn, 1), depth, gstack)
    if op in _TERNARY_MATH_OPS:
        c = _eval_scalar_socket(_ini(fn, 2), depth, gstack) if len(fn.inputs) > 2 else 0.5
        return _eval_ternary_math_scalar(op, a, b, c, uc)
    a0 = a is not None and abs(a) <= 1e-9
    b0 = b is not None and abs(b) <= 1e-9
    if op in ("MULTIPLY", "DIVIDE", "MODULO", "FLOORED_MODULO", "PINGPONG", "SNAP") and (a0 or b0):
        return 0.0
    if op == "LOGARITHM":
        if (b is not None and (b <= 0.0 or abs(b - 1.0) <= 1e-9)) or (a is not None and (a <= 0.0 or abs(a - 1.0) <= 1e-9)):
            return 0.0
    if op == "POWER" and b0:
        return 1.0
    if a is not None and b is not None:
        return _clamp_opt(_eval_math_op(op, a, b), uc)
    if op in ("MULTIPLY", "MINIMUM"):
        return _clamp_opt(a if a is not None else b, uc)
    if op in ("ADD", "MAXIMUM"):
        v = a if a is not None else b
        return _clamp_opt(v if (v is not None and abs(v) > 1e-9) else None, uc)
    if op == "DIVIDE" and a is None and b is not None:
        return _clamp_opt((0.5 / b) if abs(b) > 1e-9 else 0.0, uc)
    if op in ("MODULO", "FLOORED_MODULO", "PINGPONG") and a is None and b is not None:
        return _clamp_opt(0.5 * abs(b), uc)
    return _clamp_opt(a, uc) if op == "SUBTRACT" else None

def _eval_combine_color(fn, depth=0, gstack=()):
    if len(fn.inputs) < 3:
        return None
    vals = []
    for idx in range(3):
        v = _eval_scalar_socket(fn.inputs[idx], depth, gstack)
        if v is None:
            v = _as_float(_safe_sock_default(fn.inputs[idx]))
        if v is None:
            return None
        vals.append(v)
    try:
        mode = fn.mode
    except AttributeError:
        mode = "RGB"
    if mode == "HSV":
        return _hsv_to_rgb(vals[0], vals[1], vals[2])
    if mode == "HSL":
        return _hsl_to_rgb(vals[0], vals[1], vals[2])
    return vals

def _const_ramp_fac(fac_sock):
    if fac_sock is None:
        return None
    if not fac_sock.is_linked:
        return _as_float(_safe_sock_default(fac_sock))
    if len(fac_sock.links) == 1:
        t = _unwrap_reroute_node(fac_sock.links[0].from_node)
        if t is not None and t.bl_idname == "ShaderNodeValue":
            return _as_float(_safe_sock_default(t.outputs[0]))
    return None

def _mix_cfg(n):
    if n.bl_idname == "ShaderNodeMixRGB":
        try:
            cr = bool(n.use_clamp)
        except AttributeError:
            cr = False
        return (1, 2, n.blend_type, True, cr)
    is_rgba = n.data_type == "RGBA"
    try:
        cf = bool(n.clamp_factor)
    except AttributeError:
        cf = True
    try:
        cr = bool(n.clamp_result)
    except AttributeError:
        cr = False
    return ((6, 7, n.blend_type, cf, cr) if is_rgba else (2, 3, "MIX", cf, False))

def _quick_image_mean_rgb(img):
    if img is None:
        return None
    w, h = int(img.size[0]), int(img.size[1])
    if w <= 0 or h <= 0:
        return None
    buf = img.pixels[:]
    if not buf:
        return None
    ch = int(len(buf) // (w * h))
    if ch < 3:
        return None
    rs, gs, bs, cnt = 0.0, 0.0, 0.0, 0
    for iy in range(8):
        py = min(h - 1, int((iy + 0.5) * h / 8))
        for ix in range(8):
            px = min(w - 1, int((ix + 0.5) * w / 8))
            idx = (py * w + px) * ch
            if (float(buf[idx + 3]) if ch >= 4 else 1.0) > 0.5:
                rs += float(buf[idx])
                gs += float(buf[idx + 1])
                bs += float(buf[idx + 2])
                cnt += 1
    return [rs / cnt, gs / cnt, bs / cnt] if cnt > 0 else None

_COLOR_AS_SCALAR_NODES = (
    "ShaderNodeRGB", "ShaderNodeCombineColor", "ShaderNodeBlackbody", "ShaderNodeWavelength",
    "ShaderNodeHueSaturation", "ShaderNodeBrightContrast", "ShaderNodeGamma",
    "ShaderNodeValToRGB", "ShaderNodeTexImage", "ShaderNodeMixRGB",
)

def _eval_scalar_node(fn, depth, gstack=(), from_sock=None):
    fn, from_sock, _ = _unwrap_reroute_sock(fn, from_sock)
    if fn is None:
        return None
    bid = fn.bl_idname
    if bid == "ShaderNodeValue":
        return _as_float(_safe_sock_default(fn.outputs[0]))
    if bid == "ShaderNodeRGBToBW":
        c = _eval_color_socket(_ini(fn, 0), depth, gstack)
        return _luma(c) if c is not None else None
    if bid in _COLOR_AS_SCALAR_NODES or (bid == "ShaderNodeMix" and fn.data_type == "RGBA"):
        c = _eval_color_node(fn, depth, gstack, from_sock)
        return _luma(c) if c is not None else None
    if bid == "ShaderNodeMath":
        return _eval_math_scalar(fn, depth, gstack)
    if bid == "ShaderNodeMapRange":
        to_min = _eval_scalar_socket(_in(fn, "To Min"), depth, gstack) if "To Min" in fn.inputs else 0.0
        to_max = _eval_scalar_socket(_in(fn, "To Max"), depth, gstack) if "To Max" in fn.inputs else 1.0
        if to_min is None or to_max is None:
            return None
        vs = _ini(fn, 0)
        if vs is not None and not vs.is_linked:
            val = _as_float(_safe_sock_default(vs))
            fmin = _eval_scalar_socket(_in(fn, "From Min"), depth, gstack) if "From Min" in fn.inputs else 0.0
            fmax = _eval_scalar_socket(_in(fn, "From Max"), depth, gstack) if "From Max" in fn.inputs else 1.0
            if val is not None and fmin is not None and fmax is not None and abs(fmax - fmin) > 1e-9:
                t = (val - fmin) / (fmax - fmin)
                return to_min + (max(0.0, min(1.0, t)) if fn.clamp else t) * (to_max - to_min)
        return 0.5 * (to_min + to_max)
    if bid == "ShaderNodeClamp":
        v = _eval_scalar_socket(_ini(fn, 0), depth, gstack)
        mn = _eval_scalar_socket(_ini(fn, 1), depth, gstack) if len(fn.inputs) > 1 else 0.0
        mx = _eval_scalar_socket(_ini(fn, 2), depth, gstack) if len(fn.inputs) > 2 else 1.0
        try:
            ctype = fn.clamp_type
        except AttributeError:
            ctype = "MINMAX"
        if mn is not None and mx is not None:
            if ctype == "RANGE" and mn > mx:
                mn, mx = mx, mn
            if mn >= mx:
                return mx
            if v is not None:
                return min(mx, max(mn, v))
        return None
    if bid == "ShaderNodeMix":
        ia, ib, _, cf, cr = _mix_cfg(fn)
        f = _eval_scalar_socket(_ini(fn, 0), depth, gstack)
        a = _eval_scalar_socket(_ini(fn, ia), depth, gstack)
        b = _eval_scalar_socket(_ini(fn, ib), depth, gstack)
        if a is not None and b is not None:
            fc = (max(0.0, min(1.0, f)) if cf else f) if f is not None else 0.5
            return _clamp_opt((1.0 - fc) * a + fc * b, cr)
        return a if a is not None else b
    if bid == "ShaderNodeInvert":
        f = _eval_scalar_socket(_ini(fn, 0), depth, gstack) if len(fn.inputs) > 0 else 1.0
        v = _eval_scalar_socket(_ini(fn, 1), depth, gstack)
        if v is None and len(fn.inputs) > 1:
            c = _eval_color_socket(fn.inputs[1], depth, gstack)
            v = _luma(c) if c is not None else None
        if v is not None:
            fc = max(0.0, min(1.0, 1.0 if f is None else f))
            return (1.0 - fc) * v + fc * (1.0 - v)
        return None
    if bid == "ShaderNodeGroup":
        if not _can_enter_group(fn, gstack):
            return None
        gsock = _find_group_output_socket(fn, from_sock)
        return _eval_scalar_socket(gsock, depth + 1, gstack + (fn,)) if gsock is not None else None
    if bid == "NodeGroupInput":
        outer_sock, p_gstack = _find_group_input_socket(gstack, from_sock)
        if outer_sock is None:
            return _as_float(_safe_sock_default(from_sock)) if from_sock is not None else None
        return _eval_scalar_socket(outer_sock, depth + 1, p_gstack)
    return None

def _eval_scalar_socket(sock, depth=0, gstack=()):
    if sock is None or depth > 14:
        return None
    if not sock.is_linked:
        return _as_float(_safe_sock_default(sock))
    vals = []
    for link in sock.links:
        target, tsock, _ = _unwrap_reroute_sock(link.from_node, link.from_socket)
        if target is None:
            continue
        v = _eval_scalar_node(target, depth + 1, gstack, tsock)
        if v is not None:
            vals.append(v)
    return (sum(vals) / len(vals)) if vals else None

def _mix_blend_ch(bt, f, a, b):
    if bt == "ADD":
        return a + f * b
    if bt == "SUBTRACT":
        return a - f * b
    if bt == "SCREEN":
        return a + f * b - f * a * b
    if bt == "LINEAR_LIGHT":
        return a + f * (2.0 * b - 1.0)
    if bt == "BURN":
        tmp = (1.0 - f) + f * b
        return min(1.0, max(0.0, 1.0 - (1.0 - a) / tmp)) if tmp > 1e-9 else 0.0
    if bt == "DODGE":
        if abs(a) <= 1e-9:
            return 0.0
        tmp = 1.0 - f * b
        return min(1.0, a / tmp) if tmp > 1e-9 else 1.0
    if bt == "EXCLUSION":
        return max(0.0, a + f * (b - 2.0 * a * b))
    v = b
    if bt == "MULTIPLY":
        v = a * b
    if bt == "LIGHTEN":
        v = max(a, b)
    if bt == "DARKEN":
        v = min(a, b)
    if bt == "DIFFERENCE":
        v = abs(a - b)
    if bt == "DIVIDE":
        v = (a / b) if abs(b) > 1e-9 else a
    if bt == "OVERLAY":
        v = (2.0 * a * b) if a < 0.5 else (1.0 - 2.0 * (1.0 - a) * (1.0 - b))
    if bt == "SOFT_LIGHT":
        v = (1.0 - a) * a * b + a * (1.0 - (1.0 - a) * (1.0 - b))
    return (1.0 - f) * a + f * v

def _blend_rgb(ca, cb, fac, bt, cr=False, cf=True):
    if ca is None:
        return cb
    if cb is None:
        return ca
    f = (max(0.0, min(1.0, fac)) if cf else fac) if fac is not None else 0.5
    if bt in ("HUE", "SATURATION", "COLOR", "VALUE"):
        ha, sa, va = _rgb_to_hsv(ca[0], ca[1], ca[2])
        hb, sb, vb = _rgb_to_hsv(cb[0], cb[1], cb[2])
        t = _hsv_to_rgb(ha, sa, vb)
        if bt == "HUE":
            t = _hsv_to_rgb(hb, sa, va) if sb > 1e-9 else ca
        if bt == "SATURATION":
            t = _hsv_to_rgb(ha, sb, va) if sa > 1e-9 else ca
        if bt == "COLOR":
            t = _hsv_to_rgb(hb, sb, va) if sb > 1e-9 else ca
        res = [(1.0 - f) * ca[i] + f * t[i] for i in range(3)]
    else:
        res = [_mix_blend_ch(bt, f, ca[i], cb[i]) for i in range(3)]
    return [max(0.0, min(1.0, v)) for v in res] if cr else res

def _eval_color_node(fn, depth, gstack=(), from_sock=None):
    fn, from_sock, _ = _unwrap_reroute_sock(fn, from_sock)
    if fn is None:
        return None
    bid = fn.bl_idname
    if bid == "ShaderNodeRGB":
        return _as_rgb(_safe_sock_default(fn.outputs[0]))
    if bid == "ShaderNodeCombineColor":
        return _eval_combine_color(fn, depth, gstack)
    if bid == "ShaderNodeBlackbody":
        t = _eval_scalar_socket(_in(fn, "Temperature"), depth, gstack)
        return _interp_rgb_lut(t, _BB_LUT, True) if t is not None else None
    if bid == "ShaderNodeWavelength":
        w = _eval_scalar_socket(_in(fn, "Wavelength"), depth, gstack)
        return _interp_rgb_lut(w, _WL_LUT, False) if w is not None else None
    if bid == "ShaderNodeValToRGB":
        cf = _const_ramp_fac(_ini(fn, 0))
        if cf is not None and len(fn.color_ramp.elements) > 0:
            ev = fn.color_ramp.evaluate(max(0.0, min(1.0, cf)))
            return [float(ev[0]), float(ev[1]), float(ev[2])]
        cs = [c for el in fn.color_ramp.elements for c in [_as_rgb(el.color)] if c is not None]
        return [sum(c[i] for c in cs) / len(cs) for i in range(3)] if cs else None
    if bid in ("ShaderNodeMix", "ShaderNodeMixRGB"):
        if bid == "ShaderNodeMix" and fn.data_type != "RGBA":
            v = _eval_scalar_node(fn, depth, gstack, from_sock)
            return [v, v, v] if v is not None else None
        ia, ib, bt, cf, cr = _mix_cfg(fn)
        fac = _eval_scalar_socket(_ini(fn, 0), depth, gstack)
        ca = _eval_color_socket(_ini(fn, ia), depth, gstack)
        cb = _eval_color_socket(_ini(fn, ib), depth, gstack)
        return _blend_rgb(ca, cb, fac, bt, cr, cf)
    if bid == "ShaderNodeHueSaturation":
        c = _eval_color_socket(_in(fn, "Color"), depth, gstack)
        if c is None:
            return None
        hue = _eval_scalar_socket(_in(fn, "Hue"), depth, gstack)
        sat = _eval_scalar_socket(_in(fn, "Saturation"), depth, gstack)
        val = _eval_scalar_socket(_in(fn, "Value"), depth, gstack)
        fac = _eval_scalar_socket(_in(fn, "Factor") or _in(fn, "Fac"), depth, gstack)
        return _apply_huesat_rgb(c, 0.5 if hue is None else hue, 1.0 if sat is None else sat, 1.0 if val is None else val, 1.0 if fac is None else fac)
    if bid == "ShaderNodeBrightContrast":
        c = _eval_color_socket(_in(fn, "Color"), depth, gstack)
        if c is None:
            return None
        br = _eval_scalar_socket(_in(fn, "Brightness") or _in(fn, "Bright"), depth, gstack)
        co = _eval_scalar_socket(_in(fn, "Contrast"), depth, gstack)
        br, co = (0.0 if br is None else br), (0.0 if co is None else co)
        return [max(0.0, (1.0 + co) * c[i] + br - co * 0.5) for i in range(3)]
    if bid == "ShaderNodeGamma":
        cs = _in(fn, "Color")
        c = _eval_color_socket(cs, depth, gstack)
        gm = _eval_scalar_socket(_in(fn, "Gamma"), depth, gstack)
        return _safe_gamma_rgb(c, gm, bool(cs.is_linked)) if (c is not None and gm is not None) else None
    if bid == "ShaderNodeInvert":
        c = _eval_color_socket(_ini(fn, 1), depth, gstack)
        if c is None:
            return None
        f = _eval_scalar_socket(_ini(fn, 0), depth, gstack)
        fc = max(0.0, min(1.0, 1.0 if f is None else f))
        return [(1.0 - fc) * c[i] + fc * (1.0 - c[i]) for i in range(3)]
    if bid == "ShaderNodeTexImage":
        return _quick_image_mean_rgb(fn.image)
    if bid == "ShaderNodeAmbientOcclusion":
        return _eval_color_socket(_in(fn, "Color"), depth, gstack)
    if bid == "ShaderNodeGroup":
        if not _can_enter_group(fn, gstack):
            return None
        gsock = _find_group_output_socket(fn, from_sock, "RGBA")
        return _eval_color_socket(gsock, depth + 1, gstack + (fn,)) if gsock is not None else None
    if bid == "NodeGroupInput":
        outer_sock, p_gstack = _find_group_input_socket(gstack, from_sock)
        if outer_sock is None:
            return _as_rgb(_safe_sock_default(from_sock)) if from_sock is not None else None
        return _eval_color_socket(outer_sock, depth + 1, p_gstack)
    return None

def _eval_color_socket(sock, depth=0, gstack=()):
    if sock is None or depth > 14:
        return None
    if not sock.is_linked:
        return _as_rgb(_safe_sock_default(sock))
    for link in sock.links:
        target, tsock, _ = _unwrap_reroute_sock(link.from_node, link.from_socket)
        if target is None:
            continue
        c = _eval_color_node(target, depth + 1, gstack, tsock)
        if c is not None:
            return c
    return None

def _apply_rr_clamp(rr, clo, chi):
    if rr is None:
        return None
    lo, hi = rr[0], rr[1]
    if clo is not None:
        lo, hi = max(lo, clo), max(hi, clo)
    if chi is not None:
        lo, hi = min(lo, chi), min(hi, chi)
    return [min(lo, hi), max(lo, hi)]

def _push_links(q, sock, gs, clo, chi):
    if sock is not None and sock.is_linked:
        for lk in sock.links:
            q.append((lk.from_node, lk.from_socket, gs, clo, chi))

def _find_roughness_range(sock, gstack=()):
    if sock is None or not sock.is_linked:
        return None
    q, visited, steps = [], set(), 0
    _push_links(q, sock, gstack, None, None)
    while q and steps < 48:
        cur, fsock, cur_gs, clo, chi = q.pop(0)
        steps += 1
        vkey = (cur.name, len(cur_gs))
        if vkey in visited:
            continue
        visited.add(vkey)
        bid = cur.bl_idname
        if bid == "ShaderNodeMapRange":
            lo = _eval_scalar_socket(_in(cur, "To Min"), 0, cur_gs)
            hi = _eval_scalar_socket(_in(cur, "To Max"), 0, cur_gs)
            if lo is not None and hi is not None:
                return _apply_rr_clamp([min(lo, hi), max(lo, hi)], clo, chi)
        if bid == "ShaderNodeValToRGB":
            cf = _const_ramp_fac(_ini(cur, 0))
            if cf is not None and len(cur.color_ramp.elements) > 0:
                ev = cur.color_ramp.evaluate(max(0.0, min(1.0, cf)))
                lu = _luma([float(ev[0]), float(ev[1]), float(ev[2])])
                return _apply_rr_clamp([lu, lu], clo, chi)
            ls = [_luma(c) for el in cur.color_ramp.elements for c in [_as_rgb(el.color)] if c is not None]
            if ls:
                return _apply_rr_clamp([min(ls), max(ls)], clo, chi)
        if bid == "ShaderNodeMix" and len(cur.inputs) > 0 and cur.inputs[0].is_linked:
            if cur.data_type == "FLOAT":
                a, b = _eval_scalar_socket(_ini(cur, 2), 0, cur_gs), _eval_scalar_socket(_ini(cur, 3), 0, cur_gs)
                if a is not None and b is not None:
                    return _apply_rr_clamp([min(a, b), max(a, b)], clo, chi)
            if cur.data_type == "RGBA" and cur.blend_type == "MIX":
                ca, cb = _eval_color_socket(_ini(cur, 6), 0, cur_gs), _eval_color_socket(_ini(cur, 7), 0, cur_gs)
                if ca is not None and cb is not None:
                    la, lb = _luma(ca), _luma(cb)
                    return _apply_rr_clamp([min(la, lb), max(la, lb)], clo, chi)
        if bid == "ShaderNodeClamp":
            mn = _eval_scalar_socket(_ini(cur, 1), 0, cur_gs) if len(cur.inputs) > 1 else 0.0
            mx = _eval_scalar_socket(_ini(cur, 2), 0, cur_gs) if len(cur.inputs) > 2 else 1.0
            try:
                ctype = cur.clamp_type
            except AttributeError:
                ctype = "MINMAX"
            if mn is not None and mx is not None:
                if ctype == "RANGE" and mn > mx:
                    mn, mx = mx, mn
                if mn >= mx - 1e-9:
                    return _apply_rr_clamp([mx, mx], clo, chi)
            n_clo = max(clo, mn) if (clo is not None and mn is not None) else (mn if mn is not None else clo)
            n_chi = min(chi, mx) if (chi is not None and mx is not None) else (mx if mx is not None else chi)
            _push_links(q, _ini(cur, 0), cur_gs, n_clo, n_chi)
            continue
        if bid in ("NodeReroute", "ShaderNodeReroute", "ShaderNodeRGBToBW"):
            _push_links(q, _ini(cur, 0), cur_gs, clo, chi)
            continue
        if bid == "ShaderNodeGroup" and _can_enter_group(cur, cur_gs):
            _push_links(q, _find_group_output_socket(cur, fsock), cur_gs + (cur,), clo, chi)
            continue
        if bid == "NodeGroupInput":
            outer_sock, p_gs = _find_group_input_socket(cur_gs, fsock)
            _push_links(q, outer_sock, p_gs, clo, chi)
    return None

def _mat_all_colors(m):
    cols = [m["base_color"]] if m.get("base_color") is not None else []
    return cols + m.get("ramp_stops", []) + m.get("mix_colors", []) + m.get("rgb_colors", [])

def _is_dark_material(m, max_luma):
    bc = m.get("base_color")
    if bc is not None:
        return _luma(bc) <= max_luma
    cols = m.get("ramp_stops", []) + m.get("mix_colors", []) + m.get("rgb_colors", [])
    if cols:
        return (sum(_luma(c) for c in cols) / len(cols)) <= max_luma
    return bool(m.get("base_color_linked"))

def _is_brass_material(m, min_met=0.55, r_over_b=1.10, g_over_b=1.02):
    met = m.get("metallic")
    if met is None or met < min_met:
        return False
    return any(c[0] > c[2] * r_over_b and c[1] >= c[2] * g_over_b for c in _mat_all_colors(m))

def _sample_image_stats(img):
    if img is None:
        return None
    w = int(img.size[0])
    h = int(img.size[1])
    if w <= 0 or h <= 0:
        return {"name": img.name, "width": w, "height": h, "pixel_len": 0}
    buf = img.pixels[:]
    n_floats = len(buf)
    if n_floats <= 0:
        return {"name": img.name, "width": w, "height": h, "pixel_len": 0}
    ch = int(n_floats // (w * h))
    if ch < 3:
        return {"name": img.name, "width": w, "height": h, "pixel_len": n_floats}

    gx, gy = 24, 24
    lumas, opaque_lumas, light_rgbs, row_lefts, row_rights = [], [], [], [], []
    dark_cnt = light_cnt = opaque_cnt = trans_cnt = navy_cnt = white_cnt = warm_cnt = cool_cnt = 0
    top_red = top_tot = bot_red = bot_tot = 0

    for iy in range(gy):
        py = min(h - 1, int((iy + 0.5) * h / gy))
        first_opaque = last_opaque = None
        for ix in range(gx):
            px = min(w - 1, int((ix + 0.5) * w / gx))
            idx = (py * w + px) * ch
            r, g, b = float(buf[idx]), float(buf[idx + 1]), float(buf[idx + 2])
            a = float(buf[idx + 3]) if ch >= 4 else 1.0
            lu = _luma([r, g, b])
            lumas.append(lu)
            if a > 0.5:
                opaque_cnt += 1
                opaque_lumas.append(lu)
                if first_opaque is None:
                    first_opaque = ix
                last_opaque = ix
                if lu < 0.35:
                    dark_cnt += 1
                if lu > 0.55:
                    light_cnt += 1
                    light_rgbs.append([r, g, b])
                if b > r * 1.15 and b > g * 1.05 and lu <= 0.45:
                    navy_cnt += 1
                if lu >= 0.60:
                    white_cnt += 1
                if r > b * 1.12 and r >= 0.15:
                    warm_cnt += 1
                if b > r * 1.12 and b >= 0.15:
                    cool_cnt += 1
            else:
                trans_cnt += 1
            is_red = (r > 0.40 and r > g * 1.6 and r > b * 1.6)
            if py >= int(h * 0.60):
                top_tot += 1
                if is_red:
                    top_red += 1
            if py < int(h * 0.40):
                bot_tot += 1
                if is_red:
                    bot_red += 1
        if first_opaque is not None:
            row_lefts.append(first_opaque)
            row_rights.append(last_opaque)

    active = opaque_lumas if opaque_lumas else lumas
    mean_lu = sum(active) / len(active)
    luma_std = math.sqrt(sum((v - mean_lu) ** 2 for v in active) / len(active))

    fp = []
    for fy in range(16):
        py = min(h - 1, int((fy + 0.5) * h / 16))
        for fx in range(16):
            px = min(w - 1, int((fx + 0.5) * w / 16))
            idx = (py * w + px) * ch
            fp.append(round(_luma([float(buf[idx]), float(buf[idx + 1]), float(buf[idx + 2])]), 4))

    mean_light_rgb = [sum(c[i] for c in light_rgbs) / len(light_rgbs) for i in range(3)] if light_rgbs else None
    tot_px, op_den, edge_var = gx * gy, max(1, opaque_cnt), 0.0
    if len(row_lefts) >= 3:
        ml, mr = sum(row_lefts) / len(row_lefts), sum(row_rights) / len(row_rights)
        edge_var = max(sum((x - ml) ** 2 for x in row_lefts) / len(row_lefts), sum((x - mr) ** 2 for x in row_rights) / len(row_rights))

    return {
        "name": img.name, "width": w, "height": h, "pixel_len": n_floats,
        "luma_min": min(active), "luma_max": max(active), "luma_mean": mean_lu, "luma_std": luma_std,
        "dark_ratio": dark_cnt / op_den, "light_ratio": light_cnt / op_den,
        "transparent_ratio": trans_cnt / tot_px, "edge_var": edge_var,
        "navy_ratio": navy_cnt / op_den, "white_ratio": white_cnt / op_den,
        "warm_ratio": warm_cnt / op_den, "cool_ratio": cool_cnt / op_den,
        "top_red_ratio": top_red / max(1, top_tot), "bot_red_ratio": bot_red / max(1, bot_tot),
        "mean_light_rgb": mean_light_rgb, "fingerprint": fp,
    }

def _inspect_material(mat, sample_images=False):
    info = {
        "name": mat.name, "use_nodes": bool(mat.use_nodes), "node_types": [],
        "has_principled": False, "has_glass_bsdf": False, "base_color": None,
        "base_color_linked": False, "metallic": None, "roughness": None,
        "roughness_linked": False, "coat_roughness_linked": False, "normal_linked": False,
        "alpha_linked": False, "ior": None, "transmission": None, "effective_emission": 0.0,
        "emission_colors": [], "ramp_stops": [], "mix_colors": [], "rgb_colors": [],
        "roughness_range": None, "has_bump_or_micro": False, "has_tex_coord_mix": False, "images": [],
    }
    if not mat.use_nodes or mat.node_tree is None:
        return info

    ntypes = []
    for n, gs in _collect_tree_nodes(mat.node_tree):
        bid = n.bl_idname
        ntypes.append(bid)
        if bid in (
            "ShaderNodeBump", "ShaderNodeNormalMap", "ShaderNodeDisplacement", "ShaderNodeTexNoise",
            "ShaderNodeTexVoronoi", "ShaderNodeTexWave", "ShaderNodeTexMusgrave", "ShaderNodeTexBrick",
        ):
            info["has_bump_or_micro"] = True

        if bid in ("ShaderNodeBsdfPrincipled", "ShaderNodeBsdfMetallic", "ShaderNodeBsdfGlass"):
            if bid == "ShaderNodeBsdfPrincipled":
                info["has_principled"] = True
            elif bid == "ShaderNodeBsdfMetallic":
                info["metallic"] = 1.0
            else:
                info["has_glass_bsdf"] = True
            bc_s = _in(n, "Base Color")
            if bc_s is not None:
                info["base_color_linked"] = bool(bc_s.is_linked)
                info["base_color"] = _eval_color_socket(bc_s, 0, gs)
            if bid == "ShaderNodeBsdfPrincipled" and "Metallic" in n.inputs:
                info["metallic"] = _eval_scalar_socket(n.inputs["Metallic"], 0, gs)
            rs = _in(n, "Roughness")
            if rs is not None:
                info["roughness_linked"] = bool(rs.is_linked)
                info["roughness"] = _eval_scalar_socket(rs, 0, gs)
                if rs.is_linked and (bid == "ShaderNodeBsdfPrincipled" or info["roughness_range"] is None):
                    rr = _find_roughness_range(rs, gs)
                    if rr is not None:
                        info["roughness_range"] = rr
            if "Normal" in n.inputs:
                info["normal_linked"] = bool(n.inputs["Normal"].is_linked)
            if bid != "ShaderNodeBsdfMetallic" and "IOR" in n.inputs:
                info["ior"] = _eval_scalar_socket(n.inputs["IOR"], 0, gs)
            if bid == "ShaderNodeBsdfPrincipled":
                if "Coat Roughness" in n.inputs:
                    info["coat_roughness_linked"] = bool(n.inputs["Coat Roughness"].is_linked)
                if "Alpha" in n.inputs:
                    info["alpha_linked"] = bool(n.inputs["Alpha"].is_linked)
                tr_s = _in(n, "Transmission Weight") or _in(n, "Transmission")
                if tr_s is not None:
                    info["transmission"] = _eval_scalar_socket(tr_s, 0, gs)
                es_s = _in(n, "Emission Strength")
                if es_s is not None:
                    es = _eval_scalar_socket(es_s, 0, gs)
                    if es is not None and es > info["effective_emission"]:
                        info["effective_emission"] = es
                    if es is not None and es > 0.0 and "Emission Color" in n.inputs:
                        ec = _eval_color_socket(n.inputs["Emission Color"], 0, gs)
                        if ec is not None:
                            info["emission_colors"].append(ec)
            continue

        if bid in ("ShaderNodeEmission", "ShaderNodeVolumePrincipled"):
            ss = _in(n, "Strength" if bid == "ShaderNodeEmission" else "Emission Strength")
            es = _eval_scalar_socket(ss, 0, gs) if ss is not None else (1.0 if bid == "ShaderNodeEmission" else None)
            if es is not None and es > info["effective_emission"]:
                info["effective_emission"] = es
            cs = _in(n, "Color" if bid == "ShaderNodeEmission" else "Emission Color")
            if cs is not None:
                ec = _eval_color_socket(cs, 0, gs)
                if ec is not None:
                    info["emission_colors"].append(ec)
            continue

        if bid == "ShaderNodeValToRGB":
            for el in n.color_ramp.elements:
                c = _as_rgb(el.color)
                if c is not None:
                    info["ramp_stops"].append(c)
            continue

        if bid in ("ShaderNodeMix", "ShaderNodeMixRGB"):
            if bid == "ShaderNodeMixRGB" or n.data_type == "RGBA":
                for idx in ((1, 2) if bid == "ShaderNodeMixRGB" else (6, 7)):
                    c = _eval_color_socket(_ini(n, idx), 0, gs)
                    if c is not None:
                        info["mix_colors"].append(c)
            continue

        if bid in ("ShaderNodeRGB", "ShaderNodeCombineColor"):
            c = _as_rgb(_safe_sock_default(n.outputs[0])) if bid == "ShaderNodeRGB" else _eval_combine_color(n, 0, gs)
            if c is not None:
                info["rgb_colors"].append(c)
            continue

        if bid == "ShaderNodeTexImage" and n.image is not None:
            img = n.image
            if sample_images:
                st = _sample_image_stats(img)
                if st is not None:
                    info["images"].append(st)
            else:
                info["images"].append({"name": img.name, "width": int(img.size[0]), "height": int(img.size[1])})

    if ("ShaderNodeTexCoord" in ntypes or "ShaderNodeSeparateXYZ" in ntypes) and (
        "ShaderNodeMix" in ntypes or "ShaderNodeMixRGB" in ntypes or "ShaderNodeValToRGB" in ntypes
    ):
        info["has_tex_coord_mix"] = True

    info["node_types"] = sorted(set(ntypes))
    return info
"""


def _exec_bpy(mcp_client: McpStdioClient, body: str, *, timeout: float = 60.0) -> dict[str, Any]:
    """Execute a Safe-Mode compliant Blender Python snippet and return its parsed result dict."""
    code = _SAFE_BPY_PRELUDE + "\n" + body
    res = mcp_client.call_tool("execute_blender_code", {"code": code}, timeout=timeout)
    assert not is_mcp_error_result(res), (
        f"execute_blender_code returned MCP error: {extract_mcp_tool_text(res) or res!r}"
    )
    payload = extract_mcp_tool_json(res)
    if isinstance(payload, dict) and isinstance(payload.get("result"), dict):
        return payload["result"]
    assert isinstance(payload, dict), f"Expected dict result from execute_blender_code, got {payload!r}"
    return payload


def _assert_object_info(mcp_client: McpStdioClient, name: str) -> dict[str, Any]:
    """Call `get_object_info(name)` and assert non-error dict response."""
    res = mcp_client.call_tool("get_object_info", {"name": name}, timeout=30.0)
    assert not is_mcp_error_result(res), (
        f"get_object_info({name!r}) failed: {extract_mcp_tool_text(res) or res!r}"
    )
    data = extract_mcp_tool_json(res)
    assert isinstance(data, dict), f"Expected dict from get_object_info({name!r}), got {data!r}"
    return data


def _rgb_luma(rgb: list[float]) -> float:
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def _mat_colors_py(m: dict[str, Any]) -> list[list[float]]:
    cols: list[list[float]] = []
    bc = m.get("base_color")
    if bc is not None:
        cols.append(bc)
    cols.extend(m.get("ramp_stops", []))
    cols.extend(m.get("mix_colors", []))
    cols.extend(m.get("rgb_colors", []))
    return cols


def _is_dark_mat_py(m: dict[str, Any], max_luma: float) -> bool:
    bc = m.get("base_color")
    if bc is not None:
        return _rgb_luma(bc) <= max_luma
    cols = list(m.get("ramp_stops", [])) + list(m.get("mix_colors", [])) + list(m.get("rgb_colors", []))
    if cols:
        return (sum(_rgb_luma(c) for c in cols) / len(cols)) <= max_luma
    return bool(m.get("base_color_linked"))


def _is_brass_mat(m: dict[str, Any]) -> bool:
    met = m.get("metallic")
    if met is None or met < 0.55:
        return False
    for c in _mat_colors_py(m):
        if c[0] > c[2] * 1.10 and c[1] >= c[2] * 1.02:
            return True
    return False


# =============================================================================
# Feature F07 — Dark Laboratory Benchtop, Architecture & Bokeh Glassware (6 tests)
# =============================================================================


@pytest.mark.tier1
def test_t1_f07_bench_environment_collection_and_canonical_objects(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F07: `Bench_Environment` collection exists and contains `Bench_Top`, `Bench_Backsplash`, `Wall_Panels`."""
    _ = built_lab_scene
    assert "Bench_Environment" in CANONICAL_COLLECTIONS
    scene_res = mcp_stdio_client.call_tool(
        "get_scene_info",
        {"collection": "Bench_Environment", "limit": 100},
        timeout=30.0,
    )
    assert not is_mcp_error_result(scene_res), extract_mcp_tool_text(scene_res)

    arch_names = ("Bench_Top", "Bench_Backsplash", "Wall_Panels")
    for name in arch_names:
        assert name in CANONICAL_OBJECTS
        info = _assert_object_info(mcp_stdio_client, name)
        assert info.get("name") == name

    probe = _exec_bpy(
        mcp_stdio_client,
        """
deps = bpy.context.evaluated_depsgraph_get()
out = {"has_collection": "Bench_Environment" in bpy.data.collections, "objs": {}}
for name in ("Bench_Top", "Bench_Backsplash", "Wall_Panels"):
    o = bpy.data.objects.get(name)
    if o is None:
        out["objs"][name] = None
        continue
    vc, pc = _eval_mesh_counts(o, deps)
    out["objs"][name] = {
        "type": o.type,
        "hide_render": bool(o.hide_render),
        "verts": vc,
        "polys": pc,
        "in_env": _obj_in_collection_tree(o, "Bench_Environment"),
    }
result = out
""",
    )
    assert probe["has_collection"] is True, "Missing canonical collection Bench_Environment"
    for name in arch_names:
        rec = probe["objs"][name]
        assert rec is not None, f"Missing canonical object {name}"
        assert rec["type"] == "MESH"
        assert rec["hide_render"] is False
        assert rec["verts"] >= 4 and rec["polys"] >= 1
        assert rec["in_env"] is True, f"{name} is not inside Bench_Environment collection tree"


@pytest.mark.tier1
def test_t1_f07_benchtop_dimensions_chamfer_and_z_zero_surface(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F07: `Bench_Top` has canonical 2.20m x 0.80m bounds, `Z_top = 0.0 +- 0.005m`, and front chamfer."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
o = bpy.data.objects.get("Bench_Top")
assert o is not None, "Bench_Top missing"
deps = bpy.context.evaluated_depsgraph_get()
bb = _world_bbox(o)
vc, pc = _eval_mesh_counts(o, deps)
has_bevel = any(m.type == "BEVEL" for m in o.modifiers)

ev = o.evaluated_get(deps)
mesh = None
oblique_front_faces = 0
interm_front_verts = 0
try:
    mesh = ev.to_mesh()
    mw = o.matrix_world
    rot_m = mw.to_3x3().normalized()
    bmin_y = bb["bmin"][1]
    bmax_z = bb["bmax"][2]
    for poly in mesh.polygons:
        wc = mw @ poly.center
        wn = (rot_m @ poly.normal).normalized()
        if wc.y <= bmin_y + 0.03 and wc.z >= bmax_z - 0.03 and wn.y < -0.15 and wn.z > 0.15:
            oblique_front_faces += 1
    for v in mesh.vertices:
        wv = mw @ v.co
        if bmin_y - 0.002 <= wv.y <= bmin_y + 0.025 and (bmax_z - 0.025) < wv.z < (bmax_z - 0.0005):
            interm_front_verts += 1
finally:
    if mesh is not None:
        ev.to_mesh_clear()

result = {
    "bbox": bb,
    "verts": vc,
    "polys": pc,
    "has_bevel": has_bevel,
    "oblique_front_faces": oblique_front_faces,
    "interm_front_verts": interm_front_verts,
}
""",
    )
    bmin = probe["bbox"]["bmin"]
    bmax = probe["bbox"]["bmax"]
    width = bmax[0] - bmin[0]
    depth = bmax[1] - bmin[1]
    thickness = bmax[2] - bmin[2]

    assert abs(bmax[2] - BENCH_BOUNDS["z_top"]) <= 0.005, f"Benchtop Z_top={bmax[2]}, expected 0.0 +- 0.005"
    assert abs(width - BENCH_BOUNDS["width_m"]) <= 0.05, f"Benchtop width={width}, expected 2.20 +- 0.05"
    assert abs(bmin[0] - BENCH_BOUNDS["x_min"]) <= 0.05
    assert abs(bmax[0] - BENCH_BOUNDS["x_max"]) <= 0.05
    assert abs(depth - BENCH_BOUNDS["depth_m"]) <= 0.05, f"Benchtop depth={depth}, expected 0.80 +- 0.05"
    assert abs(bmin[1] - BENCH_BOUNDS["y_min"]) <= 0.05
    assert abs(bmax[1] - BENCH_BOUNDS["y_max"]) <= 0.05
    assert 0.03 <= thickness <= 0.12, f"Benchtop thickness={thickness} outside [0.03, 0.12]m"

    assert probe["verts"] > 8, f"Bench_Top appears to be an unchamfered 8-vert box (verts={probe['verts']})"
    assert probe["has_bevel"] or probe["oblique_front_faces"] >= 1 or probe["interm_front_verts"] >= 1, (
        f"Expected chamfered front edge on Bench_Top: {probe!r}"
    )


@pytest.mark.tier1
def test_t1_f07_benchtop_satin_matte_dark_epoxy_shader_and_roughness_variation(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F07: `Bench_Top` uses a dark dielectric satin-matte epoxy shader with micro-roughness variation."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
o = bpy.data.objects.get("Bench_Top")
assert o is not None
mats = [_inspect_material(m, sample_images=True) for m in o.data.materials if m is not None]
result = {"materials": mats}
""",
    )
    mats = probe["materials"]
    assert len(mats) >= 1, "Bench_Top has no assigned material"
    p_mats = [m for m in mats if m["has_principled"]]
    assert p_mats, f"Bench_Top material lacks Principled BSDF: {mats!r}"
    m = p_mats[0]

    assert m["metallic"] is not None and m["metallic"] <= 0.35, (
        f"Epoxy benchtop should be dielectric (metallic={m['metallic']})"
    )

    if not m["base_color_linked"]:
        assert m["base_color"] is not None
        assert _rgb_luma(m["base_color"]) <= 0.12, f"Benchtop base color too bright: {m['base_color']}"
    else:
        if m["base_color"] is not None:
            assert _rgb_luma(m["base_color"]) <= 0.18, f"Benchtop resolved base color too bright: {m['base_color']}"
        else:
            color_samples = m["ramp_stops"] + m.get("mix_colors", []) + m.get("rgb_colors", [])
            stop_lumas = [_rgb_luma(c) for c in color_samples]
            img_lumas = [im["luma_mean"] for im in m["images"] if "luma_mean" in im]
            if stop_lumas:
                assert max(stop_lumas) <= 0.25 and (sum(stop_lumas) / len(stop_lumas)) <= 0.18
            if img_lumas:
                assert max(img_lumas) <= 0.25

    has_linked_rough = m["roughness_linked"] and (
        m["has_bump_or_micro"]
        or bool(m["images"])
        or "ShaderNodeMapRange" in m["node_types"]
        or "ShaderNodeValToRGB" in m["node_types"]
        or (m.get("roughness_range") is not None and (m["roughness_range"][1] - m["roughness_range"][0]) > 1e-4)
    )
    if has_linked_rough:
        rr = m.get("roughness_range")
        if rr is not None:
            assert rr[1] >= 0.04 and rr[0] <= 0.70, f"Roughness MapRange outside satin epoxy band: {rr}"
    else:
        assert m["roughness"] is not None and 0.06 <= m["roughness"] <= 0.65, (
            f"Benchtop unlinked roughness {m['roughness']} outside satin-matte [0.06, 0.65]"
        )
        assert (
            m["coat_roughness_linked"]
            or m["normal_linked"]
            or m["has_bump_or_micro"]
            or m["base_color_linked"]
        ), f"Benchtop lacks micro-roughness/smudge surface variation: {m!r}"


@pytest.mark.tier1
def test_t1_f07_rear_backsplash_curb_position_and_height(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F07: `Bench_Backsplash` sits at `Y ~= +0.46`, height `~0.12m`, behind valves, dark non-emissive."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
o = bpy.data.objects.get("Bench_Backsplash")
assert o is not None, "Bench_Backsplash missing"
mats = [_inspect_material(m) for m in o.data.materials if m is not None]
result = {
    "type": o.type,
    "hide_render": bool(o.hide_render),
    "bbox": _world_bbox(o),
    "materials": mats,
}
""",
    )
    assert probe["type"] == "MESH" and probe["hide_render"] is False
    bmin = probe["bbox"]["bmin"]
    bmax = probe["bbox"]["bmax"]
    cy = probe["bbox"]["center"][1]

    assert abs(cy - BENCH_BOUNDS["backsplash_y"]) <= 0.08, f"Backsplash Y={cy}, expected 0.46 +- 0.08"
    assert bmin[1] > VALVE_POSITIONS["argon"][1] + 0.02, (
        f"Backsplash min_y={bmin[1]} should lie behind rear valve row y={VALVE_POSITIONS['argon'][1]}"
    )
    assert -0.02 <= bmin[2] <= 0.02, f"Backsplash should sit grounded on benchtop: bmin_z={bmin[2]}"
    height_above = bmax[2] - max(0.0, bmin[2])
    assert 0.06 <= height_above <= 0.22, f"Backsplash height={height_above} outside [0.06, 0.22]m"
    assert (bmax[0] - bmin[0]) >= 1.80, f"Backsplash width={bmax[0] - bmin[0]} too narrow"

    assert probe["materials"], "Bench_Backsplash has no material"
    for m in probe["materials"]:
        assert m["effective_emission"] <= 0.01
        if m["base_color"] is not None:
            assert _rgb_luma(m["base_color"]) <= 0.18, f"Backsplash base color too bright: {m['base_color']}"


@pytest.mark.tier1
def test_t1_f07_dark_vertical_paneled_back_wall(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F07: `Wall_Panels` forms a dark matte vertical-paneled back wall behind the backsplash."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
wall = bpy.data.objects.get("Wall_Panels")
bs = bpy.data.objects.get("Bench_Backsplash")
assert wall is not None and bs is not None
deps = bpy.context.evaluated_depsgraph_get()
bs_bb = _world_bbox(bs)

wall_objs = [wall]
for o in _collection_tree_objects("Bench_Environment"):
    if o.name != wall.name and o.type == "MESH" and not o.hide_render:
        obb = _world_bbox(o)
        if obb["center"][1] >= 0.72 and obb["dims"][2] >= 0.50:
            wall_objs.append(o)

all_bmin = [min(_world_bbox(o)["bmin"][i] for o in wall_objs) for i in range(3)]
all_bmax = [max(_world_bbox(o)["bmax"][i] for o in wall_objs) for i in range(3)]
total_verts = sum(_eval_mesh_counts(o, deps)[0] for o in wall_objs)
has_array = any(m.type == "ARRAY" for o in wall_objs for m in o.modifiers)
mats = [_inspect_material(m) for o in wall_objs for m in o.data.materials if m is not None]

result = {
    "type": wall.type,
    "hide_render": bool(wall.hide_render),
    "bmin": all_bmin,
    "bmax": all_bmax,
    "center_y": (all_bmin[1] + all_bmax[1]) * 0.5,
    "bs_max_y": bs_bb["bmax"][1],
    "part_count": len(wall_objs),
    "total_verts": total_verts,
    "has_array": has_array,
    "materials": mats,
}
""",
    )
    assert probe["type"] == "MESH" and probe["hide_render"] is False
    assert 0.65 <= probe["center_y"] <= 1.45, f"Wall_Panels center_y={probe['center_y']} outside [0.65, 1.45]"
    assert probe["bmin"][1] > probe["bs_max_y"], (
        f"Wall min_y={probe['bmin'][1]} must lie strictly behind backsplash max_y={probe['bs_max_y']}"
    )
    assert (probe["bmax"][0] - probe["bmin"][0]) >= 2.20, "Back wall must span full bench width (>= 2.20m)"
    assert probe["bmax"][2] >= 0.80, f"Back wall height max_z={probe['bmax'][2]} too short"

    has_panel_shader = any(
        any(nt in m["node_types"] for nt in ("ShaderNodeTexWave", "ShaderNodeTexBrick", "ShaderNodeTexImage", "ShaderNodeBump"))
        for m in probe["materials"]
    )
    assert probe["total_verts"] >= 16 or probe["part_count"] >= 2 or probe["has_array"] or has_panel_shader, (
        f"Wall_Panels lacks vertical paneling detail: {probe!r}"
    )

    assert probe["materials"], "Wall_Panels has no material"
    for m in probe["materials"]:
        assert m["effective_emission"] <= 0.01
        if m["base_color"] is not None:
            assert _rgb_luma(m["base_color"]) <= 0.18, f"Wall_Panels base color too bright: {m['base_color']}"


@pytest.mark.tier1
def test_t1_f07_background_bokeh_glassware_left_and_right(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F07: Background bokeh glassware clusters exist on both far-left and far-right behind backsplash."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
wall = bpy.data.objects.get("Wall_Panels")
wall_min_y = _world_bbox(wall)["bmin"][1] if wall is not None else 0.95
excluded = {"Bench_Top", "Bench_Backsplash", "Wall_Panels"}
left = []
right = []

for o in bpy.data.objects:
    if o.type != "MESH" or o.hide_render or o.name in excluded:
        continue
    bb = _world_bbox(o)
    cx, cy = bb["center"][0], bb["center"][1]
    if cy < 0.42 or cy > wall_min_y + 0.10:
        continue
    if bb["dims"][0] > 1.0:
        continue
    mats = [_inspect_material(m) for m in o.data.materials if m is not None]
    rec = {"name": o.name, "cx": cx, "cy": cy, "bmax_z": bb["bmax"][2], "dims": bb["dims"], "materials": mats}
    if cx <= -0.65:
        left.append(rec)
    elif cx >= 0.65:
        right.append(rec)

result = {"left": left, "right": right}
""",
    )

    def _is_glassware_or_bottle(rec: dict[str, Any]) -> bool:
        for m in rec["materials"]:
            tr = m.get("transmission")
            ro = m.get("roughness")
            bc = m.get("base_color")
            if m["has_glass_bsdf"] or (tr is not None and tr >= 0.20):
                return True
            if bc is not None and bc[0] > bc[2] * 1.15:
                return True
            if ro is not None and ro <= 0.30:
                return True
        return False

    left_tall = [r for r in probe["left"] if r["bmax_z"] >= 0.05]
    right_tall = [r for r in probe["right"] if r["bmax_z"] >= 0.05]
    assert len(left_tall) >= 1, f"Missing far-left background bokeh glassware: {probe['left']!r}"
    assert len(right_tall) >= 1, f"Missing far-right background bokeh glassware: {probe['right']!r}"
    assert any(_is_glassware_or_bottle(r) for r in left_tall), (
        f"Left background props lack glass/amber/bottle material: {left_tall!r}"
    )
    assert any(_is_glassware_or_bottle(r) for r in right_tall), (
        f"Right background props lack glass/amber/bottle material: {right_tall!r}"
    )


# =============================================================================
# Feature F08 — 4-Station Symmetrical Grid & Rear Brass GAS Valves + Hoses (6 tests)
# =============================================================================


@pytest.mark.tier1
def test_t1_f08_four_station_collections_and_canonical_x_grid(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F08: All 4 station collections exist on the linear Cartesian grid (`0.36m` spacing)."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
anchors = {
    "argon": ("Station_Argon", "Argon_Tube_Glass"),
    "carbon": ("Station_Carbon", "Carbon_Burner_Base"),
    "hydrogen": ("Station_Hydrogen", "Hydrogen_Burner_Base"),
    "neon": ("Station_Neon", "Neon_Tube_Glass"),
}
out = {}
for el, (cname, oname) in anchors.items():
    objs = _collection_tree_objects(cname)
    meshes = [o for o in objs if o.type == "MESH"]
    anchor = bpy.data.objects.get(oname)
    out[el] = {
        "has_col": cname in bpy.data.collections,
        "mesh_count": len(meshes),
        "anchor_exists": anchor is not None,
        "anchor_in_col": _obj_in_collection_tree(anchor, cname) if anchor is not None else False,
        "bbox": _world_bbox(anchor) if anchor is not None else None,
    }
result = out
""",
    )

    xs: list[float] = []
    for el in STATION_ORDER:
        rec = probe[el]
        assert rec["has_col"] is True, f"Missing collection for station {el}"
        assert rec["mesh_count"] >= 2, f"Station {el} collection has too few meshes: {rec['mesh_count']}"
        assert rec["anchor_exists"] is True and rec["anchor_in_col"] is True
        cx, cy, _ = rec["bbox"]["center"]
        assert abs(cx - STATION_X[el]) <= 0.03, f"{el} X={cx:.4f}, expected {STATION_X[el]} +- 0.03"
        assert abs(cy - STATION_POSITIONS[el][1]) <= 0.05, f"{el} Y={cy:.4f}, expected 0.0 +- 0.05"
        xs.append(cx)

    assert xs[0] < xs[1] < xs[2] < xs[3], f"Station X coordinates not strictly monotonic: {xs}"
    for i in range(3):
        dx = xs[i + 1] - xs[i]
        assert abs(dx - STATION_SPACING_M) <= 0.03, (
            f"Spacing between {STATION_ORDER[i]} and {STATION_ORDER[i + 1]} is {dx:.4f}m, expected 0.36 +- 0.03"
        )


@pytest.mark.tier1
def test_t1_f08_four_rear_brass_gas_turret_valves_row(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F08: 4 brushed-brass turret valves align along the rear row (`Y ~= +0.34`) at station Xs."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
col = bpy.data.collections.get("Gas_Plumbing")
objs = _collection_tree_objects("Gas_Plumbing")
items = []
for o in objs:
    if o.type != "MESH" or o.hide_render:
        continue
    bb = _world_bbox(o)
    if 0.22 <= bb["center"][1] <= 0.45 and bb["dims"][1] <= 0.18:
        mats = [_inspect_material(m) for m in o.data.materials if m is not None]
        items.append({"name": o.name, "bbox": bb, "materials": mats})
result = {"has_col": col is not None, "items": items}
""",
    )
    assert probe["has_col"] is True, "Missing Gas_Plumbing collection"

    for el in STATION_ORDER:
        sx = STATION_X[el]
        bucket = [it for it in probe["items"] if abs(it["bbox"]["center"][0] - sx) <= 0.08]
        assert len(bucket) >= 1, f"Missing rear gas turret valve bucket for {el} at X={sx}"
        bmin_x = min(it["bbox"]["bmin"][0] for it in bucket)
        bmax_x = max(it["bbox"]["bmax"][0] for it in bucket)
        bmin_y = min(it["bbox"]["bmin"][1] for it in bucket)
        bmax_y = max(it["bbox"]["bmax"][1] for it in bucket)
        bmin_z = min(it["bbox"]["bmin"][2] for it in bucket)
        bmax_z = max(it["bbox"]["bmax"][2] for it in bucket)
        cx = (bmin_x + bmax_x) * 0.5
        cy = (bmin_y + bmax_y) * 0.5

        assert abs(cx - sx) <= 0.05, f"{el} valve bucket X={cx:.4f}, expected {sx} +- 0.05"
        assert abs(cy - VALVE_POSITIONS[el][1]) <= 0.06, f"{el} valve bucket Y={cy:.4f}, expected 0.34 +- 0.06"
        assert bmin_z <= 0.03, f"{el} valve bucket not grounded near benchtop (bmin_z={bmin_z})"
        assert bmax_z >= 0.04, f"{el} valve bucket too short (bmax_z={bmax_z})"
        assert any(_is_brass_mat(m) for it in bucket for m in it["materials"]), (
            f"{el} rear valve lacks brushed-brass metallic material"
        )


@pytest.mark.tier1
def test_t1_f08_valve_handles_carbon_and_hydrogen_named_and_rotatable(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F08: `Carbon_Valve_Handle` and `Hydrogen_Valve_Handle` sit atop rear turrets and are rotatable brass levers."""
    _ = built_lab_scene
    for handle_name in ("Carbon_Valve_Handle", "Hydrogen_Valve_Handle"):
        info = _assert_object_info(mcp_stdio_client, handle_name)
        assert info.get("name") == handle_name

    probe = _exec_bpy(
        mcp_stdio_client,
        """
deps = bpy.context.evaluated_depsgraph_get()
out = {}
for el, name in (("carbon", "Carbon_Valve_Handle"), ("hydrogen", "Hydrogen_Valve_Handle")):
    o = bpy.data.objects.get(name)
    assert o is not None, name + " missing"
    vc, _ = _eval_mesh_counts(o, deps)
    mats = [_inspect_material(m) for m in o.data.materials if m is not None]
    out[el] = {
        "type": o.type,
        "hide_render": bool(o.hide_render),
        "verts": vc,
        "bbox": _world_bbox(o),
        "lock_rotation": [bool(x) for x in o.lock_rotation],
        "materials": mats,
    }
result = out
""",
    )
    for el in CONNECTED_VALVE_STATIONS:
        rec = probe[el]
        vx, vy, _ = VALVE_POSITIONS[el]
        cx, cy, cz = rec["bbox"]["center"]
        dims = rec["bbox"]["dims"]
        assert rec["type"] == "MESH" and rec["hide_render"] is False
        assert rec["verts"] >= 8
        assert abs(cx - vx) <= 0.08 and abs(cy - vy) <= 0.08
        assert cz >= 0.02
        assert max(dims[0], dims[1]) >= 0.02, f"{el} valve lever too short: dims={dims}"
        assert not all(rec["lock_rotation"]), f"{el} valve handle rotation is completely locked"
        assert any(m["metallic"] is not None and m["metallic"] >= 0.50 for m in rec["materials"]), (
            f"{el} valve handle lacks metallic brass material"
        )


@pytest.mark.tier1
def test_t1_f08_gas_medallion_navy_enamel_material_present(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F08: Recessed navy-blue enamel `GAS` medallions exist atop the rear brass gas turrets."""
    _ = built_lab_scene
    assert VERBATIM_INSCRIPTIONS["gas_valve_cap"] == "GAS"
    probe = _exec_bpy(
        mcp_stdio_client,
        """
candidates = []
for o in _collection_tree_objects("Gas_Plumbing"):
    if o.hide_render:
        continue
    bb = _world_bbox(o)
    if not (0.24 <= bb["center"][1] <= 0.44):
        continue
    if o.type == "FONT":
        candidates.append({
            "name": o.name,
            "type": "FONT",
            "body": str(o.data.body),
            "bbox": bb,
            "materials": [],
        })
    elif o.type == "MESH":
        mats = [_inspect_material(m, sample_images=True) for m in o.data.materials if m is not None]
        candidates.append({
            "name": o.name,
            "type": "MESH",
            "body": "",
            "bbox": bb,
            "materials": mats,
        })
result = {"candidates": candidates}
""",
    )

    navy_hits: list[dict[str, Any]] = []
    for c in probe["candidates"]:
        cz = c["bbox"]["center"][2]
        bmax_z = c["bbox"]["bmax"][2]
        if max(cz, bmax_z) < 0.03:
            continue
        if c["type"] == "FONT" and "GAS" in c["body"].upper():
            navy_hits.append(c)
            continue
        for m in c["materials"]:
            ro = m.get("roughness")
            mat_cols = _mat_colors_py(m)
            if any(
                bc[2] > bc[0] * 1.15 and bc[2] > bc[1] * 1.05 and _rgb_luma(bc) <= 0.45
                for bc in mat_cols
            ):
                if ro is None or ro <= 0.55:
                    navy_hits.append(c)
                    break
            for im in m.get("images", []):
                if im.get("navy_ratio", 0.0) >= 0.15 and im.get("white_ratio", 0.0) >= 0.01:
                    navy_hits.append(c)
                    break
            else:
                name_low = (c["name"] + " " + m["name"]).lower()
                if any(k in name_low for k in ("gas", "medallion", "cap", "enamel")) and any(
                    bc[2] > bc[0] for bc in mat_cols
                ):
                    navy_hits.append(c)
                    break

    assert len(navy_hits) >= 1, (
        f"No navy-blue enamel GAS medallion found on rear gas turret row: {probe['candidates']!r}"
    )


@pytest.mark.tier1
def test_t1_f08_clamped_rubber_hoses_feed_carbon_and_hydrogen_only(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F08: Clamped matte-black rubber hoses feed Carbon and Hydrogen ONLY; Argon and Neon stay unconnected."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
excluded = {"Bench_Top", "Bench_Backsplash", "Wall_Panels"}
for ex_col in ("HV_Power_Supplies", "Bench_Environment", "Tape_Labels", "Cameras", "Lights"):
    for ex_o in _collection_tree_objects(ex_col):
        excluded.add(ex_o.name)
hoses = []
clamps = []
for o in bpy.data.objects:
    if o.hide_render or o.name in excluded or o.type not in ("MESH", "CURVE"):
        continue
    nl = o.name.lower()
    if nl.startswith("psu_") or nl.startswith("hv_cable") or nl.startswith("hv_lead") or "hv_cable" in nl or "hv_lead" in nl:
        continue
    bb = _world_bbox(o)
    cx, cy = bb["center"][0], bb["center"][1]
    mats = [_inspect_material(m) for m in o.data.materials if m is not None]
    if bb["bmax"][1] >= 0.24 and bb["bmin"][1] <= 0.14 and bb["dims"][0] < 0.45:
        hoses.append({"name": o.name, "type": o.type, "bbox": bb, "materials": mats})
    if -0.36 <= cx <= 0.36 and bb["bmin"][1] <= 0.38 and bb["bmax"][1] >= -0.05:
        if any(m["metallic"] is not None and m["metallic"] >= 0.60 for m in mats):
            if _obj_in_collection_tree(o, "Gas_Plumbing") or "clamp" in nl or "hose" in nl or "barb" in nl:
                clamps.append({"name": o.name, "cx": cx, "cy": cy})
result = {"hoses": hoses, "clamps": clamps}
""",
    )
    hoses = probe["hoses"]
    carbon_hoses = [h for h in hoses if -0.36 <= h["bbox"]["center"][0] <= 0.0]
    hydrogen_hoses = [h for h in hoses if 0.0 <= h["bbox"]["center"][0] <= 0.36]
    argon_hoses = [
        h for h in hoses
        if -0.70 <= h["bbox"]["center"][0] < -0.36 and h["bbox"]["bmax"][1] >= 0.25
    ]
    neon_hoses = [
        h for h in hoses
        if 0.36 < h["bbox"]["center"][0] <= 0.70 and h["bbox"]["bmax"][1] >= 0.25
    ]

    assert len(carbon_hoses) >= 1, f"Missing connecting rubber hose for Carbon: {hoses!r}"
    assert len(hydrogen_hoses) >= 1, f"Missing connecting rubber hose for Hydrogen: {hoses!r}"
    assert len(argon_hoses) == 0, f"Argon rear valve must remain unconnected, found hoses: {argon_hoses!r}"
    assert len(neon_hoses) == 0, f"Neon rear valve must remain unconnected, found hoses: {neon_hoses!r}"

    def _has_matte_rubber(hose_list: list[dict[str, Any]]) -> bool:
        for h in hose_list:
            for m in h["materials"]:
                met = m.get("metallic")
                ro = m.get("roughness")
                dark_ok = _is_dark_mat_py(m, 0.15)
                met_ok = met is None or met <= 0.25
                ro_ok = ro is None or ro >= 0.30 or m["roughness_linked"]
                if dark_ok and met_ok and ro_ok:
                    return True
        return False

    assert _has_matte_rubber(carbon_hoses), f"Carbon hose lacks dark matte rubber shader: {carbon_hoses!r}"
    assert _has_matte_rubber(hydrogen_hoses), f"Hydrogen hose lacks dark matte rubber shader: {hydrogen_hoses!r}"
    assert len(probe["clamps"]) >= 1, "Expected metallic hose clamps/barb fittings on Carbon/Hydrogen plumbing"


@pytest.mark.tier1
def test_t1_f08_argon_and_neon_rear_valves_closed_state(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F08: Outer Argon and Neon rear valves remain closed (perpendicular to open Carbon/Hydrogen levers)."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
c_handle = bpy.data.objects.get("Carbon_Valve_Handle")
h_handle = bpy.data.objects.get("Hydrogen_Valve_Handle")
assert c_handle is not None and h_handle is not None
c_bb = _world_bbox(c_handle)
h_bb = _world_bbox(h_handle)
z_lo = min(c_bb["bmin"][2], h_bb["bmin"][2]) - 0.02
z_hi = max(c_bb["bmax"][2], h_bb["bmax"][2]) + 0.02

def _find_outer_handle(sx):
    best = None
    for o in _collection_tree_objects("Gas_Plumbing"):
        if o.type != "MESH" or o.hide_render:
            continue
        bb = _world_bbox(o)
        if abs(bb["center"][0] - sx) > 0.08 or abs(bb["center"][1] - 0.34) > 0.08:
            continue
        nl = o.name.lower()
        is_named = any(k in nl for k in ("handle", "lever", "cock", "tap"))
        is_elev = bb["center"][2] >= z_lo and bb["center"][2] <= z_hi and max(bb["dims"][0], bb["dims"][1]) >= 0.02
        if is_named or is_elev:
            score = (2 if is_named else 0) + max(bb["dims"][0], bb["dims"][1])
            if best is None or score > best[0]:
                best = (score, o, bb)
    if best is None:
        return None
    o = best[1]
    bb = best[2]
    return {
        "name": o.name,
        "bbox": bb,
        "rot_z_deg": math.degrees(o.matrix_world.to_euler().z),
    }

result = {
    "argon": _find_outer_handle(-0.54),
    "neon": _find_outer_handle(0.54),
    "carbon": {"name": c_handle.name, "bbox": c_bb, "rot_z_deg": math.degrees(c_handle.matrix_world.to_euler().z)},
    "hydrogen": {"name": h_handle.name, "bbox": h_bb, "rot_z_deg": math.degrees(h_handle.matrix_world.to_euler().z)},
}
""",
    )
    for el in UNCONNECTED_VALVE_STATIONS:
        assert probe[el] is not None, f"Could not locate rear valve handle for {el}"

    def _angle_diff_180(a: float, b: float) -> float:
        d = abs((a - b) % 180.0)
        return min(d, 180.0 - d)

    ar = probe["argon"]
    ne = probe["neon"]
    ca = probe["carbon"]
    hy = probe["hydrogen"]

    assert _angle_diff_180(ar["rot_z_deg"], ne["rot_z_deg"]) <= 20.0, (
        f"Argon ({ar['rot_z_deg']:.1f} deg) and Neon ({ne['rot_z_deg']:.1f} deg) closed valves disagree"
    )

    rot_deltas = [
        _angle_diff_180(ar["rot_z_deg"], ca["rot_z_deg"]),
        _angle_diff_180(ne["rot_z_deg"], hy["rot_z_deg"]),
    ]
    rot_perp = all(65.0 <= d <= 115.0 for d in rot_deltas)

    ar_x_axis = ar["bbox"]["dims"][0] > ar["bbox"]["dims"][1] * 1.15
    ne_x_axis = ne["bbox"]["dims"][0] > ne["bbox"]["dims"][1] * 1.15
    ca_y_axis = ca["bbox"]["dims"][1] > ca["bbox"]["dims"][0] * 1.15
    hy_y_axis = hy["bbox"]["dims"][1] > hy["bbox"]["dims"][0] * 1.15
    bbox_perp = ar_x_axis and ne_x_axis and ca_y_axis and hy_y_axis

    assert rot_perp or bbox_perp, (
        f"Expected Argon/Neon closed valves perpendicular (~90 deg) to open Carbon/Hydrogen levers: {probe!r}"
    )


# =============================================================================
# Feature F09 — Hero Tirrill Bunsen Burners (`H-4000 / TIRRILL USA`) (6 tests)
# =============================================================================


@pytest.mark.tier1
def test_t1_f09_carbon_and_hydrogen_burner_bases_and_needle_knobs_exist(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F09: Canonical burner bases and `Carbon_Needle_Knob` + Hydrogen needle knob exist at station coords."""
    _ = built_lab_scene
    for cname in ("Carbon_Burner_Base", "Hydrogen_Burner_Base", "Carbon_Needle_Knob"):
        info = _assert_object_info(mcp_stdio_client, cname)
        assert info.get("name") == cname

    probe = _exec_bpy(
        mcp_stdio_client,
        """
out = {}
for name in ("Carbon_Burner_Base", "Hydrogen_Burner_Base", "Carbon_Needle_Knob"):
    o = bpy.data.objects.get(name)
    assert o is not None, name + " missing"
    out[name] = {
        "type": o.type,
        "hide_render": bool(o.hide_render),
        "bbox": _world_bbox(o),
        "in_carbon": _obj_in_collection_tree(o, "Station_Carbon"),
        "in_hydrogen": _obj_in_collection_tree(o, "Station_Hydrogen"),
    }

h_knobs = []
for o in _collection_tree_objects("Station_Hydrogen"):
    if o.type != "MESH" or o.hide_render or o.name == "Hydrogen_Burner_Base":
        continue
    bb = _world_bbox(o)
    nl = o.name.lower()
    mats = [_inspect_material(m) for m in o.data.materials if m is not None]
    is_named = any(k in nl for k in ("needle", "knob", "wheel", "thumb"))
    is_brass_low = (0.005 <= bb["bmin"][2] <= 0.14) and any(
        m["metallic"] is not None and m["metallic"] >= 0.55 for m in mats
    )
    if is_named or is_brass_low:
        h_knobs.append({"name": o.name, "bbox": bb})

out["hydrogen_knobs"] = h_knobs
result = out
""",
    )
    c_base = probe["Carbon_Burner_Base"]
    h_base = probe["Hydrogen_Burner_Base"]
    c_knob = probe["Carbon_Needle_Knob"]

    for rec, sx in ((c_base, STATION_X["carbon"]), (h_base, STATION_X["hydrogen"])):
        assert rec["type"] == "MESH" and rec["hide_render"] is False
        assert abs(rec["bbox"]["center"][0] - sx) <= 0.04
        assert abs(rec["bbox"]["center"][1] - 0.0) <= 0.05
        assert -0.015 <= rec["bbox"]["bmin"][2] <= 0.015

    assert c_knob["type"] == "MESH" and c_knob["hide_render"] is False
    assert c_knob["in_carbon"] is True
    assert abs(c_knob["bbox"]["center"][0] - STATION_X["carbon"]) <= 0.08
    assert c_knob["bbox"]["bmin"][2] >= 0.003 and c_knob["bbox"]["bmax"][2] <= 0.15
    assert len(probe["hydrogen_knobs"]) >= 1, "Missing Hydrogen needle-valve knob/wheel in Station_Hydrogen"


@pytest.mark.tier1
def test_t1_f09_cast_iron_hex_base_and_h4000_tirrill_embossing(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F09: Burner bases use pebbled dark cast iron, compact hex footprint, and `H-4000 / TIRRILL USA` embossing."""
    _ = built_lab_scene
    assert VERBATIM_INSCRIPTIONS["burner_base"] == ("H-4000", "TIRRILL USA")
    probe = _exec_bpy(
        mcp_stdio_client,
        """
deps = bpy.context.evaluated_depsgraph_get()
out = {}
for el, col_name, base_name in (
    ("carbon", "Station_Carbon", "Carbon_Burner_Base"),
    ("hydrogen", "Station_Hydrogen", "Hydrogen_Burner_Base"),
):
    base = bpy.data.objects.get(base_name)
    assert base is not None
    vc, _ = _eval_mesh_counts(base, deps)
    bb = _world_bbox(base)
    mats = [_inspect_material(m, sample_images=True) for m in base.data.materials if m is not None]

    font_texts = []
    emboss_objs = []
    emboss_images = []
    for o in _collection_tree_objects(col_name):
        if o.hide_render:
            continue
        if o.type == "FONT":
            font_texts.append(str(o.data.body))
        elif o.type == "MESH":
            obb = _world_bbox(o)
            nl = o.name.lower()
            if any(k in nl for k in ("h4000", "tirrill", "emboss", "letter", "text", "badge", "plate", "cast")):
                emboss_objs.append(o.name)
            elif o.name != base_name and obb["center"][1] < bb["center"][1] and obb["bmax"][2] <= 0.06:
                emboss_objs.append(o.name)
            for m in o.data.materials:
                if m is not None:
                    mi = _inspect_material(m, sample_images=True)
                    for im in mi["images"]:
                        if im.get("luma_std", 0.0) >= 0.02:
                            emboss_images.append(im["name"])

    out[el] = {
        "verts": vc,
        "bbox": bb,
        "materials": mats,
        "font_texts": font_texts,
        "emboss_objs": emboss_objs,
        "emboss_images": emboss_images,
    }
result = out
""",
    )
    for el in ("carbon", "hydrogen"):
        rec = probe[el]
        dx, dy = rec["bbox"]["dims"][0], rec["bbox"]["dims"][1]
        assert 0.05 <= max(dx, dy) <= 0.18, f"{el} base footprint out of range: dx={dx}, dy={dy}"
        assert min(dx, dy) / max(dx, dy) >= 0.65, f"{el} base not hex-symmetric: dx={dx}, dy={dy}"
        assert rec["verts"] >= 12, f"{el} base mesh too low-detail: verts={rec['verts']}"

        assert rec["materials"], f"{el} burner base has no material"
        has_cast_iron = False
        for m in rec["materials"]:
            ro = m.get("roughness")
            dark_ok = _is_dark_mat_py(m, 0.22)
            rough_ok = (ro is not None and 0.20 <= ro <= 0.95) or m["roughness_linked"]
            pebbled_ok = m["has_bump_or_micro"] or m["normal_linked"] or bool(m["images"])
            if dark_ok and rough_ok and pebbled_ok:
                has_cast_iron = True
        assert has_cast_iron, f"{el} base lacks pebbled dark cast-iron shader: {rec['materials']!r}"

        has_font_inscription = any(
            ("h-4000" in t.lower()) or ("h4000" in t.lower()) or ("tirrill" in t.lower())
            for t in rec["font_texts"]
        )
        assert has_font_inscription or bool(rec["emboss_objs"]) or bool(rec["emboss_images"]), (
            f"{el} burner base lacks H-4000 / TIRRILL USA embossing geometry, font, or texture: {rec!r}"
        )


@pytest.mark.tier1
def test_t1_f09_brass_manifold_and_knurled_needle_valve_wheel(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F09: `Carbon_Needle_Knob` and lower Carbon/Hydrogen manifolds exhibit detailed knurled brass hardware."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
deps = bpy.context.evaluated_depsgraph_get()
knob = bpy.data.objects.get("Carbon_Needle_Knob")
assert knob is not None
k_verts, _ = _eval_mesh_counts(knob, deps)
k_mats = [_inspect_material(m) for m in knob.data.materials if m is not None]

stations = {}
for el, col_name in (("carbon", "Station_Carbon"), ("hydrogen", "Station_Hydrogen")):
    brass_verts = 0
    brass_parts = []
    for o in _collection_tree_objects(col_name):
        if o.type != "MESH" or o.hide_render:
            continue
        bb = _world_bbox(o)
        if bb["bmax"][2] < 0.01 or bb["bmin"][2] > 0.14:
            continue
        mats = [_inspect_material(m) for m in o.data.materials if m is not None]
        if any(_is_brass_material(m) for m in mats):
            vc, _ = _eval_mesh_counts(o, deps)
            brass_verts += vc
            brass_parts.append(o.name)
    stations[el] = {"brass_verts": brass_verts, "brass_parts": brass_parts}

result = {"knob_verts": k_verts, "knob_mats": k_mats, "stations": stations}
""",
    )
    assert any(_is_brass_mat(m) for m in probe["knob_mats"]), (
        f"Carbon_Needle_Knob lacks brass material: {probe['knob_mats']!r}"
    )
    assert probe["knob_verts"] >= 24 or any(m["has_bump_or_micro"] or m["normal_linked"] for m in probe["knob_mats"]), (
        f"Carbon_Needle_Knob lacks diamond-knurled mesh or bump detail: verts={probe['knob_verts']}"
    )
    for el in ("carbon", "hydrogen"):
        st = probe["stations"][el]
        assert st["brass_verts"] >= 48, (
            f"{el} lower brass manifold/needle-valve assembly lacks detail: {st!r}"
        )


@pytest.mark.tier1
def test_t1_f09_rotary_air_collar_configuration_carbon_vs_hydrogen(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F09: Carbon and Hydrogen rotary brass air collars differ measurably and Hydrogen exposes internal spud jet."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
deps = bpy.context.evaluated_depsgraph_get()
def _inspect_station(col_name, sx):
    collars = []
    spuds = []
    for o in _collection_tree_objects(col_name):
        if o.type != "MESH" or o.hide_render:
            continue
        bb = _world_bbox(o)
        nl = o.name.lower()
        mats = [_inspect_material(m) for m in o.data.materials if m is not None]
        is_brass = any(_is_brass_material(m, 0.50, 1.05, 0.98) for m in mats)
        if any(k in nl for k in ("collar", "air", "sleeve", "intake", "port")) or (
            is_brass and 0.03 <= bb["center"][2] <= 0.14 and abs(bb["center"][0] - sx) <= 0.03
        ):
            vc, _ = _eval_mesh_counts(o, deps)
            eul = o.matrix_world.to_euler()
            collars.append({
                "name": o.name,
                "named": any(k in nl for k in ("collar", "air", "sleeve", "intake", "port")),
                "rot_z_deg": math.degrees(eul.z),
                "bbox": bb,
                "verts": vc,
                "scale": [float(s) for s in o.scale],
                "custom_keys": sorted(list(o.keys())),
            })
        if any(k in nl for k in ("spud", "jet", "orifice")) or (
            is_brass and 0.02 <= bb["center"][2] <= 0.13
            and abs(bb["center"][0] - sx) <= 0.02
            and max(bb["dims"][0], bb["dims"][1]) <= 0.025
        ):
            spuds.append({"name": o.name, "bbox": bb})
    return {"collars": collars, "spuds": spuds}

result = {
    "carbon": _inspect_station("Station_Carbon", -0.18),
    "hydrogen": _inspect_station("Station_Hydrogen", 0.18),
}
""",
    )
    c_collars = probe["carbon"]["collars"]
    h_collars = probe["hydrogen"]["collars"]
    assert len(c_collars) >= 1, "Missing rotary brass air collar on Carbon burner"
    assert len(h_collars) >= 1, "Missing rotary brass air collar on Hydrogen burner"
    assert len(probe["hydrogen"]["spuds"]) >= 1, (
        "Missing internal conical brass gas spud/jet in Station_Hydrogen"
    )

    c_pref = [c for c in c_collars if c["named"]] or c_collars
    h_pref = [c for c in h_collars if c["named"]] or h_collars
    c0, h0 = c_pref[0], h_pref[0]

    rot_delta = abs((c0["rot_z_deg"] - h0["rot_z_deg"] + 180.0) % 360.0 - 180.0)
    z_delta = abs(c0["bbox"]["center"][2] - h0["bbox"]["center"][2])
    dim_delta = abs(c0["bbox"]["dims"][2] - h0["bbox"]["dims"][2])
    vert_diff = c0["verts"] != h0["verts"]
    scale_diff = any(abs(a - b) > 0.02 for a, b in zip(c0["scale"], h0["scale"]))
    count_diff = len(c_pref) != len(h_pref)

    assert rot_delta >= 5.0 or z_delta >= 0.002 or dim_delta >= 0.002 or vert_diff or scale_diff or count_diff, (
        f"Carbon and Hydrogen air collars appear identically configured: carbon={c0!r}, hydrogen={h0!r}"
    )


@pytest.mark.tier1
def test_t1_f09_heat_tempered_steel_barrel_with_rainbow_oxidation(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F09: Carbon and Hydrogen burner barrels are metallic steel with rainbow thermal-tempering oxidation."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
out = {}
for el, col_name in (("carbon", "Station_Carbon"), ("hydrogen", "Station_Hydrogen")):
    barrels = []
    for o in _collection_tree_objects(col_name):
        if o.type != "MESH" or o.hide_render:
            continue
        bb = _world_bbox(o)
        horiz = max(bb["dims"][0], bb["dims"][1])
        if bb["dims"][2] >= 0.06 and bb["dims"][2] > horiz * 1.5 and bb["bmax"][2] >= 0.14:
            mats = [_inspect_material(m, sample_images=True) for m in o.data.materials if m is not None]
            if any(m["metallic"] is not None and m["metallic"] >= 0.60 for m in mats):
                barrels.append({"name": o.name, "bbox": bb, "materials": mats})
    out[el] = barrels
result = out
""",
    )

    def _has_rainbow_oxidation(mats: list[dict[str, Any]]) -> bool:
        for m in mats:
            if m["metallic"] is None or m["metallic"] < 0.60:
                continue
            stops = list(m.get("ramp_stops", [])) + list(m.get("mix_colors", [])) + list(m.get("rgb_colors", []))
            if len(stops) >= 3:
                has_warm = any(s[0] > s[2] * 1.05 for s in stops)
                has_cool = any(s[2] >= s[0] * 0.90 for s in stops)
                max_dist = 0.0
                for i in range(len(stops)):
                    for j in range(i + 1, len(stops)):
                        d = math.sqrt(sum((stops[i][k] - stops[j][k]) ** 2 for k in range(3)))
                        if d > max_dist:
                            max_dist = d
                if has_warm and has_cool and max_dist >= 0.20:
                    return True
            for im in m.get("images", []):
                if im.get("warm_ratio", 0.0) >= 0.05 and im.get("cool_ratio", 0.0) >= 0.05:
                    return True
            if m.get("has_tex_coord_mix") and m.get("base_color_linked"):
                return True
        return False

    for el in ("carbon", "hydrogen"):
        assert len(probe[el]) >= 1, f"Missing tall metallic steel burner barrel in Station_{el.title()}"
        assert any(_has_rainbow_oxidation(b["materials"]) for b in probe[el]), (
            f"{el} steel barrel lacks rainbow thermal-tempering oxidation shader: {probe[el]!r}"
        )


@pytest.mark.tier1
def test_t1_f09_slotted_flame_stabilizer_crown_at_nozzle_top(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F09: Slotted stainless-steel flame-stabilizer crowns sit at top of Carbon and Hydrogen nozzles."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
deps = bpy.context.evaluated_depsgraph_get()
out = {}
for el, col_name, flame_name in (
    ("carbon", "Station_Carbon", "Carbon_Flame_Cone"),
    ("hydrogen", "Station_Hydrogen", "Hydrogen_Flame_Plume"),
):
    flame = bpy.data.objects.get(flame_name)
    assert flame is not None, flame_name + " missing"
    flame_min_z = _world_bbox(flame)["bmin"][2]

    crown_objs = []
    top_slice_verts = 0
    top_r_span = 0.0

    for o in _collection_tree_objects(col_name):
        if o.type != "MESH" or o.hide_render or "flame" in o.name.lower():
            continue
        bb = _world_bbox(o)
        mats = [_inspect_material(m) for m in o.data.materials if m is not None]
        is_metal = any(m["metallic"] is not None and m["metallic"] >= 0.60 for m in mats)
        if not is_metal:
            continue
        if abs(bb["bmax"][2] - flame_min_z) <= 0.045:
            vc, _ = _eval_mesh_counts(o, deps)
            crown_objs.append({"name": o.name, "verts": vc, "bmax_z": bb["bmax"][2]})

            ev = o.evaluated_get(deps)
            mesh = None
            try:
                mesh = ev.to_mesh()
                mw = o.matrix_world
                cx, cy = bb["center"][0], bb["center"][1]
                z_cut = bb["bmax"][2] - max(0.015, bb["dims"][2] * 0.20)
                rs = []
                for v in mesh.vertices:
                    wv = mw @ v.co
                    if wv.z >= z_cut:
                        rs.append(math.hypot(wv.x - cx, wv.y - cy))
                if len(rs) > top_slice_verts:
                    top_slice_verts = len(rs)
                if len(rs) >= 8:
                    span = max(rs) - min(rs)
                    if span > top_r_span:
                        top_r_span = span
            finally:
                if mesh is not None:
                    ev.to_mesh_clear()

    out[el] = {
        "flame_min_z": flame_min_z,
        "crown_objs": crown_objs,
        "top_slice_verts": top_slice_verts,
        "top_r_span": top_r_span,
    }
result = out
""",
    )
    for el in ("carbon", "hydrogen"):
        rec = probe[el]
        assert len(rec["crown_objs"]) >= 1, (
            f"Missing metallic flame-stabilizer crown near {el} nozzle top (flame_min_z={rec['flame_min_z']:.4f})"
        )
        total_crown_verts = sum(c["verts"] for c in rec["crown_objs"])
        has_slotted_detail = (
            total_crown_verts >= 48
            or len(rec["crown_objs"]) >= 8
            or (rec["top_slice_verts"] >= 48 and rec["top_r_span"] >= 0.0004)
        )
        assert has_slotted_detail, f"{el} nozzle crown lacks slotted stabilizer geometry: {rec!r}"


# =============================================================================
# Feature F10 — Plücker/Geissler Glass Discharge Tubes & Brass HV Sockets (6 tests)
# =============================================================================


@pytest.mark.tier1
def test_t1_f10_argon_and_neon_tube_glass_and_plasma_cores_exist(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F10: Canonical discharge tubes and nested coaxial plasma cores exist in `Station_Argon` and `Station_Neon`."""
    _ = built_lab_scene
    for cname in ("Argon_Tube_Glass", "Argon_Plasma_Core", "Neon_Tube_Glass", "Neon_Plasma_Core"):
        info = _assert_object_info(mcp_stdio_client, cname)
        assert info.get("name") == cname

    probe = _exec_bpy(
        mcp_stdio_client,
        """
out = {}
for el, col_name, gname, pname in (
    ("argon", "Station_Argon", "Argon_Tube_Glass", "Argon_Plasma_Core"),
    ("neon", "Station_Neon", "Neon_Tube_Glass", "Neon_Plasma_Core"),
):
    g = bpy.data.objects.get(gname)
    p = bpy.data.objects.get(pname)
    assert g is not None and p is not None
    out[el] = {
        "g_type": g.type,
        "p_type": p.type,
        "g_hide": bool(g.hide_render),
        "p_hide": bool(p.hide_render),
        "g_in_col": _obj_in_collection_tree(g, col_name),
        "p_in_col": _obj_in_collection_tree(p, col_name),
        "g_bb": _world_bbox(g),
        "p_bb": _world_bbox(p),
    }
result = out
""",
    )
    for el in ("argon", "neon"):
        rec = probe[el]
        assert rec["g_type"] == "MESH" and rec["p_type"] == "MESH"
        assert rec["g_hide"] is False and rec["p_hide"] is False
        assert rec["g_in_col"] is True and rec["p_in_col"] is True

        g_bb = rec["g_bb"]
        p_bb = rec["p_bb"]
        assert abs(g_bb["center"][0] - STATION_X[el]) <= 0.04
        assert abs(g_bb["center"][1] - 0.0) <= 0.05
        assert g_bb["dims"][2] >= 0.12
        assert g_bb["dims"][2] > max(g_bb["dims"][0], g_bb["dims"][1]) * 2.0

        coax = math.hypot(p_bb["center"][0] - g_bb["center"][0], p_bb["center"][1] - g_bb["center"][1])
        assert coax <= 0.02, f"{el} plasma core not coaxial with glass tube (offset={coax:.4f}m)"
        assert p_bb["bmin"][2] >= g_bb["bmin"][2] - 0.02
        assert p_bb["bmax"][2] <= g_bb["bmax"][2] + 0.02


@pytest.mark.tier1
def test_t1_f10_borosilicate_glass_shader_ior_1_47_and_transmission(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F10: `Argon_Tube_Glass` and `Neon_Tube_Glass` use clear borosilicate glass (`IOR 1.47`, high transmission)."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
out = {}
for name in ("Argon_Tube_Glass", "Neon_Tube_Glass"):
    o = bpy.data.objects.get(name)
    assert o is not None
    out[name] = [_inspect_material(m) for m in o.data.materials if m is not None]
result = out
""",
    )
    for name in ("Argon_Tube_Glass", "Neon_Tube_Glass"):
        mats = probe[name]
        assert mats, f"{name} has no assigned material"
        ok = False
        for m in mats:
            assert m["effective_emission"] <= 0.01, f"{name} glass shader must be non-emissive"
            ior = m.get("ior")
            ro = m.get("roughness")
            tr = m.get("transmission")
            met = m.get("metallic")
            if ior is None or not (1.44 <= ior <= 1.50):
                continue
            if ro is not None and ro > 0.15:
                continue
            if m["has_glass_bsdf"]:
                ok = True
            elif m["has_principled"] and tr is not None and tr >= 0.70 and (met is None or met <= 0.05):
                ok = True
        assert ok, f"{name} lacks clear borosilicate glass shader (IOR 1.47, transmission >= 0.70): {mats!r}"


@pytest.mark.tier1
def test_t1_f10_double_walled_constricted_capillary_plucker_profile(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F10: Plücker discharge tubes have wider electrode chambers, constricted capillary waist, and double wall."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
deps = bpy.context.evaluated_depsgraph_get()
out = {}
for el, col_name, gname in (
    ("argon", "Station_Argon", "Argon_Tube_Glass"),
    ("neon", "Station_Neon", "Neon_Tube_Glass"),
):
    g = bpy.data.objects.get(gname)
    assert g is not None
    bb = _world_bbox(g)
    cx, cy = bb["center"][0], bb["center"][1]
    zmin, zmax = bb["bmin"][2], bb["bmax"][2]
    zspan = max(1e-6, zmax - zmin)

    has_solidify = any(m.type == "SOLIDIFY" and abs(float(m.thickness)) >= 0.0003 for m in g.modifiers)
    has_inner_glass = False
    for o in _collection_tree_objects(col_name):
        if o.name != gname and o.type == "MESH" and not o.hide_render:
            obb = _world_bbox(o)
            if math.hypot(obb["center"][0] - cx, obb["center"][1] - cy) <= 0.015:
                if obb["dims"][2] >= bb["dims"][2] * 0.70:
                    mats = [_inspect_material(m) for m in o.data.materials if m is not None]
                    if any(m["has_glass_bsdf"] or (m["transmission"] is not None and m["transmission"] >= 0.5) for m in mats):
                        has_inner_glass = True

    ev = g.evaluated_get(deps)
    mesh = None
    lower_rs, waist_rs, upper_rs = [], [], []
    thin_waist_rs, thin_lower_rs = [], []
    try:
        mesh = ev.to_mesh()
        mw = g.matrix_world
        for v in mesh.vertices:
            wv = mw @ v.co
            u = (wv.z - zmin) / zspan
            r = math.hypot(wv.x - cx, wv.y - cy)
            if 0.10 <= u <= 0.30:
                lower_rs.append(r)
            if 0.40 <= u <= 0.60:
                waist_rs.append(r)
            if 0.70 <= u <= 0.90:
                upper_rs.append(r)
            if 0.45 <= u <= 0.55:
                thin_waist_rs.append(r)
            if 0.15 <= u <= 0.25:
                thin_lower_rs.append(r)
    finally:
        if mesh is not None:
            ev.to_mesh_clear()

    out[el] = {
        "has_solidify": has_solidify,
        "has_inner_glass": has_inner_glass,
        "lower_max": max(lower_rs) if lower_rs else 0.0,
        "waist_max": max(waist_rs) if waist_rs else 0.0,
        "upper_max": max(upper_rs) if upper_rs else 0.0,
        "thin_waist_min": min(thin_waist_rs) if thin_waist_rs else 0.0,
        "thin_waist_max": max(thin_waist_rs) if thin_waist_rs else 0.0,
        "thin_lower_min": min(thin_lower_rs) if thin_lower_rs else 0.0,
        "thin_lower_max": max(thin_lower_rs) if thin_lower_rs else 0.0,
    }
result = out
""",
    )
    for el in ("argon", "neon"):
        rec = probe[el]
        assert rec["lower_max"] > 0.0 and rec["waist_max"] > 0.0 and rec["upper_max"] > 0.0, (
            f"{el} tube missing radial vertices in bulb/waist bands: {rec!r}"
        )
        assert rec["waist_max"] < rec["lower_max"] * 0.85, (
            f"{el} tube waist ({rec['waist_max']:.5f}) not constricted vs lower bulb ({rec['lower_max']:.5f})"
        )
        assert rec["waist_max"] < rec["upper_max"] * 0.85, (
            f"{el} tube waist ({rec['waist_max']:.5f}) not constricted vs upper bulb ({rec['upper_max']:.5f})"
        )

        waist_shell = (
            rec["thin_waist_max"] > 0.0
            and (rec["thin_waist_max"] - rec["thin_waist_min"]) >= 0.0004
            and 0.45 <= (rec["thin_waist_min"] / rec["thin_waist_max"]) <= 0.97
        )
        lower_shell = (
            rec["thin_lower_max"] > 0.0
            and (rec["thin_lower_max"] - rec["thin_lower_min"]) >= 0.0004
            and 0.45 <= (rec["thin_lower_min"] / rec["thin_lower_max"]) <= 0.97
        )
        assert rec["has_solidify"] or rec["has_inner_glass"] or waist_shell or lower_shell, (
            f"{el} tube lacks double-walled borosilicate thickness: {rec!r}"
        )


@pytest.mark.tier1
def test_t1_f10_machined_brass_hv_socket_adapter_on_tirrill_stand(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F10: Argon and Neon tubes mount via machined brass HV socket adapters atop Tirrill lower stands."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
deps = bpy.context.evaluated_depsgraph_get()
out = {}
for el, col_name, gname in (
    ("argon", "Station_Argon", "Argon_Tube_Glass"),
    ("neon", "Station_Neon", "Neon_Tube_Glass"),
):
    g = bpy.data.objects.get(gname)
    assert g is not None
    g_bb = _world_bbox(g)
    gx = g_bb["center"][0]
    g_min_z = g_bb["bmin"][2]

    has_cast_base = False
    has_stem = False
    socket_verts = 0
    socket_has_bump = False
    socket_objs = []

    for o in _collection_tree_objects(col_name):
        if o.type != "MESH" or o.hide_render or o.name == gname:
            continue
        bb = _world_bbox(o)
        if abs(bb["center"][0] - gx) > 0.06:
            continue
        mats = [_inspect_material(m) for m in o.data.materials if m is not None]
        if -0.015 <= bb["bmin"][2] <= 0.015:
            if any(_is_dark_material(m, 0.22) for m in mats):
                has_cast_base = True
        if bb["bmin"][2] <= g_min_z and bb["bmax"][2] >= 0.06 and bb["dims"][2] >= 0.04:
            if any(m["metallic"] is not None and m["metallic"] >= 0.50 for m in mats):
                has_stem = True
        if bb["bmax"][2] >= g_min_z - 0.06 and bb["bmin"][2] <= g_min_z + 0.05 and abs(bb["center"][0] - gx) <= 0.03:
            if any(_is_brass_material(m) for m in mats):
                vc, _ = _eval_mesh_counts(o, deps)
                socket_verts += vc
                socket_objs.append(o.name)
                if any(m["has_bump_or_micro"] or m["normal_linked"] for m in mats):
                    socket_has_bump = True

    out[el] = {
        "has_cast_base": has_cast_base,
        "has_stem": has_stem,
        "socket_verts": socket_verts,
        "socket_has_bump": socket_has_bump,
        "socket_objs": socket_objs,
    }
result = out
""",
    )
    for el in ("argon", "neon"):
        rec = probe[el]
        assert rec["has_cast_base"] is True, f"{el} discharge stand missing grounded dark cast-iron base"
        assert rec["has_stem"] is True, f"{el} discharge stand missing vertical metal Tirrill stem"
        assert len(rec["socket_objs"]) >= 1 and (rec["socket_verts"] >= 48 or rec["socket_has_bump"]), (
            f"{el} missing detailed machined brass HV socket adapter at glass junction: {rec!r}"
        )


@pytest.mark.tier1
def test_t1_f10_internal_dark_cathode_anode_electrode_cups(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F10: Both Plücker tubes contain internal dark metallic cathode (bottom) and anode (top) cups."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
out = {}
for el, col_name, gname, pname in (
    ("argon", "Station_Argon", "Argon_Tube_Glass", "Argon_Plasma_Core"),
    ("neon", "Station_Neon", "Neon_Tube_Glass", "Neon_Plasma_Core"),
):
    g = bpy.data.objects.get(gname)
    assert g is not None
    g_bb = _world_bbox(g)
    gx, gy = g_bb["center"][0], g_bb["center"][1]
    gw = max(g_bb["dims"][0], g_bb["dims"][1])
    z0, z1 = g_bb["bmin"][2], g_bb["bmax"][2]
    zh = z1 - z0
    lower_hit = False
    upper_hit = False
    hits = []

    for o in _collection_tree_objects(col_name):
        if o.type != "MESH" or o.hide_render or o.name in (gname, pname):
            continue
        bb = _world_bbox(o)
        if math.hypot(bb["center"][0] - gx, bb["center"][1] - gy) > 0.025:
            continue
        if max(bb["dims"][0], bb["dims"][1]) > gw * 1.05:
            continue
        mats = [_inspect_material(m) for m in o.data.materials if m is not None]
        is_dark_metal = any(
            m["metallic"] is not None and m["metallic"] >= 0.35
            and _is_dark_material(m, 0.28)
            and m["effective_emission"] <= 0.05
            for m in mats
        )
        if not is_dark_metal:
            continue
        if bb["bmax"][2] >= z0 - 0.01 and bb["bmin"][2] <= z0 + zh * 0.40:
            lower_hit = True
            hits.append(("lower", o.name))
        if bb["bmin"][2] <= z1 + 0.01 and bb["bmax"][2] >= z1 - zh * 0.40:
            upper_hit = True
            hits.append(("upper", o.name))

    out[el] = {"lower_hit": lower_hit, "upper_hit": upper_hit, "hits": hits}
result = out
""",
    )
    for el in ("argon", "neon"):
        rec = probe[el]
        assert rec["lower_hit"] is True, f"{el} tube missing internal dark metallic lower cathode cup: {rec!r}"
        assert rec["upper_hit"] is True, f"{el} tube missing internal dark metallic upper anode cup: {rec!r}"


@pytest.mark.tier1
def test_t1_f10_rubber_booted_top_hv_clip_and_arched_hv_leads(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F10: Top rubber-booted HV clips and arched black insulated HV leads link both tubes to flanking PSUs."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
out = {}
for el, col_name, gname, is_left in (
    ("argon", "Station_Argon", "Argon_Tube_Glass", True),
    ("neon", "Station_Neon", "Neon_Tube_Glass", False),
):
    g = bpy.data.objects.get(gname)
    assert g is not None
    g_bb = _world_bbox(g)
    gx, gy = g_bb["center"][0], g_bb["center"][1]

    top_clips = []
    cables = []
    pool = _collection_tree_objects(col_name) + _collection_tree_objects("HV_Power_Supplies")
    seen = set()
    for o in pool:
        if o.name in seen or o.hide_render or o.type not in ("MESH", "CURVE"):
            continue
        seen.add(o.name)
        if o.name == gname:
            continue
        bb = _world_bbox(o)
        mats = [_inspect_material(m) for m in o.data.materials if m is not None]
        is_dark = any(_is_dark_material(m, 0.22) for m in mats)

        if (
            o.type == "MESH"
            and math.hypot(bb["center"][0] - gx, bb["center"][1] - gy) <= 0.035
            and bb["bmax"][2] >= g_bb["bmax"][2] - 0.025
            and bb["bmin"][2] >= g_bb["bmax"][2] - 0.07
            and is_dark
        ):
            top_clips.append(o.name)

        spans_gap = (bb["bmin"][0] <= -0.72 and bb["bmax"][0] >= -0.60) if is_left else (
            bb["bmin"][0] <= 0.60 and bb["bmax"][0] >= 0.72
        )
        if spans_gap and is_dark:
            n_splines = 1
            if o.type == "CURVE":
                n_splines = max(1, len(o.data.splines))
            cables.append({
                "name": o.name,
                "bmin_z": bb["bmin"][2],
                "bmax_z": bb["bmax"][2],
                "splines": n_splines,
            })

    out[el] = {
        "g_bmin_z": g_bb["bmin"][2],
        "g_bmax_z": g_bb["bmax"][2],
        "top_clips": top_clips,
        "cables": cables,
    }
result = out
""",
    )
    for el in ("argon", "neon"):
        rec = probe[el]
        assert len(rec["top_clips"]) >= 1, f"{el} tube missing rubber-booted top HV clip: {rec!r}"
        total_leads = sum(c["splines"] for c in rec["cables"])
        assert total_leads >= 2, f"{el} side expected >= 2 arched HV leads between PSU and tube: {rec['cables']!r}"
        max_z = max(c["bmax_z"] for c in rec["cables"])
        min_z = min(c["bmin_z"] for c in rec["cables"])
        assert max_z >= rec["g_bmax_z"] - 0.06, f"{el} HV leads do not reach upper electrode height"
        assert min_z <= rec["g_bmin_z"] + 0.10, f"{el} HV leads do not reach lower socket/insulator height"


# =============================================================================
# Feature F11 — Dual Mirrored `CENTRAL SCIENTIFIC CO. MODEL G-5000` HV PSUs (6 tests)
# =============================================================================


@pytest.mark.tier1
def test_t1_f11_hv_power_supplies_collection_and_canonical_objects(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F11: `HV_Power_Supplies` collection and all 6 canonical PSU objects exist and are visible."""
    _ = built_lab_scene
    scene_res = mcp_stdio_client.call_tool(
        "get_scene_info",
        {"collection": "HV_Power_Supplies", "limit": 100},
        timeout=30.0,
    )
    assert not is_mcp_error_result(scene_res), extract_mcp_tool_text(scene_res)

    psu_names = (
        "PSU_Argon_G5000",
        "PSU_Neon_G5000",
        "PSU_Argon_Toggle",
        "PSU_Neon_Toggle",
        "PSU_Argon_Jewel",
        "PSU_Neon_Jewel",
    )
    for name in psu_names:
        info = _assert_object_info(mcp_stdio_client, name)
        assert info.get("name") == name

    probe = _exec_bpy(
        mcp_stdio_client,
        """
out = {"has_col": "HV_Power_Supplies" in bpy.data.collections, "objs": {}}
for name in (
    "PSU_Argon_G5000", "PSU_Neon_G5000",
    "PSU_Argon_Toggle", "PSU_Neon_Toggle",
    "PSU_Argon_Jewel", "PSU_Neon_Jewel",
):
    o = bpy.data.objects.get(name)
    out["objs"][name] = None if o is None else {
        "type": o.type,
        "hide_render": bool(o.hide_render),
        "in_col": _obj_in_collection_tree(o, "HV_Power_Supplies"),
    }
result = out
""",
    )
    assert probe["has_col"] is True
    for name in psu_names:
        rec = probe["objs"][name]
        assert rec is not None and rec["type"] == "MESH" and rec["hide_render"] is False
        assert rec["in_col"] is True, f"{name} not inside HV_Power_Supplies collection tree"


@pytest.mark.tier1
def test_t1_f11_symmetric_flanking_positions_and_inward_yaw(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F11: Flanking PSUs sit symmetrically at `X = +-0.84, Y = +0.06` with mirrored inward yaw (`~+-12 deg`)."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
deps = bpy.context.evaluated_depsgraph_get()

def _largest_front_normal(obj):
    ev = obj.evaluated_get(deps)
    mesh = None
    best_area = -1.0
    best_n = None
    try:
        mesh = ev.to_mesh()
        if mesh is None:
            return None
        rot_m = obj.matrix_world.to_3x3().normalized()
        for poly in mesh.polygons:
            wn = (rot_m @ poly.normal).normalized()
            if wn.y < -0.5 and abs(wn.z) < 0.3:
                area = float(poly.area)
                if area > best_area:
                    best_area = area
                    best_n = [float(wn.x), float(wn.y)]
    finally:
        if mesh is not None:
            ev.to_mesh_clear()
    return best_n

out = {}
for el, pname, jname, tname in (
    ("argon", "PSU_Argon_G5000", "PSU_Argon_Jewel", "PSU_Argon_Toggle"),
    ("neon", "PSU_Neon_G5000", "PSU_Neon_Jewel", "PSU_Neon_Toggle"),
):
    p = bpy.data.objects.get(pname)
    j = bpy.data.objects.get(jname)
    t = bpy.data.objects.get(tname)
    assert p is not None and j is not None and t is not None
    p_bb = _world_bbox(p)
    j_bb = _world_bbox(j)
    t_bb = _world_bbox(t)
    dj = [j_bb["center"][0] - p_bb["center"][0], j_bb["center"][1] - p_bb["center"][1]]
    dt = [t_bb["center"][0] - p_bb["center"][0], t_bb["center"][1] - p_bb["center"][1]]
    front_hint = [(dj[0] + dt[0]) * 0.5, (dj[1] + dt[1]) * 0.5]
    neg_y = (p.matrix_world.to_3x3() @ mathutils.Vector((0.0, -1.0, 0.0))).normalized()
    cdx = j_bb["center"][0] - t_bb["center"][0]
    cdy = j_bb["center"][1] - t_bb["center"][1]
    cdlen = math.hypot(cdx, cdy)
    ctrl_perp = None
    if cdlen > 1e-4:
        cand = [cdy / cdlen, -cdx / cdlen]
        if cand[0] * front_hint[0] + cand[1] * front_hint[1] < 0.0:
            cand = [-cand[0], -cand[1]]
        ctrl_perp = cand
    out[el] = {
        "bbox": p_bb,
        "dj": dj,
        "dt": dt,
        "neg_y_vec": [float(neg_y.x), float(neg_y.y)],
        "rot_z_deg": math.degrees(p.matrix_world.to_euler().z),
        "front_poly_normal": _largest_front_normal(p),
        "ctrl_perp": ctrl_perp,
    }
result = out
""",
    )
    ar = probe["argon"]
    ne = probe["neon"]
    ax, ay = ar["bbox"]["center"][0], ar["bbox"]["center"][1]
    nx, ny = ne["bbox"]["center"][0], ne["bbox"]["center"][1]

    assert abs(ax - PSU_POSITIONS["argon"][0]) <= 0.05
    assert abs(ay - PSU_POSITIONS["argon"][1]) <= 0.05
    assert -0.015 <= ar["bbox"]["bmin"][2] <= 0.015
    assert ax < STATION_X["argon"] - 0.18

    assert abs(nx - PSU_POSITIONS["neon"][0]) <= 0.05
    assert abs(ny - PSU_POSITIONS["neon"][1]) <= 0.05
    assert -0.015 <= ne["bbox"]["bmin"][2] <= 0.015
    assert nx > STATION_X["neon"] + 0.18

    assert abs(ax + nx) <= 0.04, f"PSUs not X-symmetric: argon={ax:.4f}, neon={nx:.4f}"
    assert abs(ay - ny) <= 0.04, f"PSUs not Y-aligned: argon={ay:.4f}, neon={ny:.4f}"

    def _dot2(a: list[float], b: list[float]) -> float:
        return a[0] * b[0] + a[1] * b[1]

    def _facing_vec(rec: dict[str, Any], label: str) -> list[float]:
        neg_y = rec["neg_y_vec"]
        if abs(rec["rot_z_deg"]) >= 1.0 and neg_y[1] < -0.5:
            assert _dot2(rec["dj"], neg_y) > 0.0 and _dot2(rec["dt"], neg_y) > 0.0, (
                f"{label} PSU front controls (Jewel/Toggle) not on chassis -Y facing side: {rec!r}"
            )
            return neg_y
        for cand in (rec["front_poly_normal"], rec["ctrl_perp"]):
            if cand is not None and cand[1] < -0.5:
                assert _dot2(rec["dj"], cand) > 0.0 and _dot2(rec["dt"], cand) > 0.0, (
                    f"{label} PSU front controls not on baked front-facing side: {rec!r}"
                )
                return cand
        pytest.fail(f"{label} PSU failed to resolve a valid front-facing vector: {rec!r}", pytrace=False)

    def _inward_yaw_deg(vec: list[float]) -> float:
        # Angle from world -Y (0, -1) toward +X
        return math.degrees(math.atan2(vec[0], -vec[1]))

    ar_yaw = _inward_yaw_deg(_facing_vec(ar, "Argon"))
    ne_yaw = _inward_yaw_deg(_facing_vec(ne, "Neon"))
    assert 3.0 <= ar_yaw <= 28.0, f"Argon PSU inward yaw={ar_yaw:.2f} deg (spec ~+{PSU_SPECS['argon']['yaw_deg']})"
    assert -28.0 <= ne_yaw <= -3.0, f"Neon PSU inward yaw={ne_yaw:.2f} deg (spec ~{PSU_SPECS['neon']['yaw_deg']})"
    assert abs(abs(ar_yaw) - abs(ne_yaw)) <= 5.0, f"Asymmetric PSU yaw magnitudes: {ar_yaw:.2f} vs {ne_yaw:.2f}"


@pytest.mark.tier1
def test_t1_f11_horizontally_mirrored_porcelain_insulators(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F11: Top porcelain insulators are horizontally mirrored (shorter white outward, taller maroon inward)."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
out = {}
for el, pname, is_left in (("argon", "PSU_Argon_G5000", True), ("neon", "PSU_Neon_G5000", False)):
    p = bpy.data.objects.get(pname)
    assert p is not None
    p_bb = _world_bbox(p)
    top_z = p_bb["bmax"][2]
    whites = []
    maroons = []
    for o in _collection_tree_objects("HV_Power_Supplies"):
        if o.type != "MESH" or o.hide_render or o.name == pname:
            continue
        bb = _world_bbox(o)
        cx = bb["center"][0]
        if (is_left and cx >= -0.60) or ((not is_left) and cx <= 0.60):
            continue
        if bb["bmax"][2] <= top_z + 0.015 or bb["dims"][0] >= 0.12:
            continue
        mats = [_inspect_material(m) for m in o.data.materials if m is not None]
        matched = False
        for m in mats:
            if m["metallic"] is not None and m["metallic"] >= 0.5:
                continue
            cand_cols = [m["base_color"]] if m["base_color"] is not None else _mat_all_colors(m)
            for bc in cand_cols:
                lu = _luma(bc)
                chroma = max(bc) - min(bc)
                if lu >= 0.45 and chroma <= 0.25:
                    whites.append({"name": o.name, "cx": cx, "bmax_z": bb["bmax"][2]})
                    matched = True
                    break
                if bc[0] > bc[1] * 1.25 and bc[0] > bc[2] * 1.20 and 0.03 <= bc[0] <= 0.70:
                    maroons.append({"name": o.name, "cx": cx, "bmax_z": bb["bmax"][2]})
                    matched = True
                    break
            if matched:
                break
    out[el] = {"top_z": top_z, "whites": whites, "maroons": maroons}
result = out
""",
    )
    for el in ("argon", "neon"):
        assert probe[el]["whites"], f"Missing white porcelain insulator atop {el} PSU: {probe[el]!r}"
        assert probe[el]["maroons"], f"Missing maroon porcelain insulator atop {el} PSU: {probe[el]!r}"

    ar_w = max(probe["argon"]["whites"], key=lambda r: r["bmax_z"])
    ar_m = max(probe["argon"]["maroons"], key=lambda r: r["bmax_z"])
    assert ar_w["cx"] < ar_m["cx"] - 0.01, (
        f"Left PSU insulators not mirrored (white should be outward -X): white={ar_w}, maroon={ar_m}"
    )
    assert ar_m["bmax_z"] > ar_w["bmax_z"] + 0.005, (
        f"Left PSU maroon insulator should be taller than white: white={ar_w}, maroon={ar_m}"
    )

    ne_w = max(probe["neon"]["whites"], key=lambda r: r["bmax_z"])
    ne_m = max(probe["neon"]["maroons"], key=lambda r: r["bmax_z"])
    assert ne_m["cx"] < ne_w["cx"] - 0.01, (
        f"Right PSU insulators not mirrored (maroon should be inward -X): maroon={ne_m}, white={ne_w}"
    )
    assert ne_m["bmax_z"] > ne_w["bmax_z"] + 0.005, (
        f"Right PSU maroon insulator should be taller than white: white={ne_w}, maroon={ne_m}"
    )


@pytest.mark.tier1
def test_t1_f11_g5000_front_plaques_distinct_argon_ch1_and_neon_ch4(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F11: Argon (CH. 1) and Neon (CH. 4) G-5000 front plaques have distinct red-banded high-contrast textures."""
    _ = built_lab_scene
    assert PSU_SPECS["argon"]["channel"] == 1 and PSU_SPECS["neon"]["channel"] == 4
    probe = _exec_bpy(
        mcp_stdio_client,
        """
out = {"argon": [], "neon": []}
for o in _collection_tree_objects("HV_Power_Supplies"):
    if o.type != "MESH" or o.hide_render:
        continue
    cx = _world_bbox(o)["center"][0]
    side = "argon" if cx < -0.50 else ("neon" if cx > 0.50 else None)
    if side is None:
        continue
    for m in o.data.materials:
        if m is None:
            continue
        mi = _inspect_material(m, sample_images=True)
        for im in mi["images"]:
            if im.get("width", 0) >= 256 and im.get("height", 0) >= 128 and im.get("pixel_len", 0) > 0:
                out[side].append(im)
result = out
""",
    )
    assert probe["argon"], "Missing high-resolution front plaque texture on Argon G-5000 PSU"
    assert probe["neon"], "Missing high-resolution front plaque texture on Neon G-5000 PSU"

    def _pick_plaque(imgs: list[dict[str, Any]]) -> dict[str, Any]:
        return max(imgs, key=lambda im: max(im["top_red_ratio"], im["bot_red_ratio"]) + im["luma_std"])

    ar_img = _pick_plaque(probe["argon"])
    ne_img = _pick_plaque(probe["neon"])

    assert ar_img["name"] != ne_img["name"], (
        f"Argon and Neon PSUs share the exact same image datablock: {ar_img['name']!r}"
    )
    for label, im in (("argon", ar_img), ("neon", ne_img)):
        assert im["width"] >= 256 and im["height"] >= 128
        assert im["luma_std"] >= 0.08, f"{label} plaque texture contrast too low: {im['luma_std']:.4f}"
        assert (im["luma_max"] - im["luma_min"]) >= 0.45
        red_band = max(im["top_red_ratio"], im["bot_red_ratio"])
        assert red_band >= 0.02, f"{label} plaque missing red DANGER header band (red_ratio={red_band:.4f})"

    fp_a = ar_img["fingerprint"]
    fp_n = ne_img["fingerprint"]
    assert len(fp_a) == len(fp_n) == 256
    mad = sum(abs(a - b) for a, b in zip(fp_a, fp_n)) / len(fp_a)
    assert mad >= 0.003, (
        f"Argon CH. 1 and Neon CH. 4 plaque textures are visually identical (MAD={mad:.5f})"
    )


@pytest.mark.tier1
def test_t1_f11_toggle_switches_and_faceted_jewel_pilot_lamps(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F11: Chrome SPST toggle switches and lit faceted amethyst/ruby jewel pilot lamps are present."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
deps = bpy.context.evaluated_depsgraph_get()
out = {}
for name in ("PSU_Argon_Toggle", "PSU_Neon_Toggle", "PSU_Argon_Jewel", "PSU_Neon_Jewel"):
    o = bpy.data.objects.get(name)
    assert o is not None, name + " missing"
    vc, pc = _eval_mesh_counts(o, deps)
    mats = [_inspect_material(m) for m in o.data.materials if m is not None]
    out[name] = {
        "verts": vc,
        "polys": pc,
        "bbox": _world_bbox(o),
        "materials": mats,
    }
result = out
""",
    )
    for tname in ("PSU_Argon_Toggle", "PSU_Neon_Toggle"):
        mats = probe[tname]["materials"]
        assert any(
            m["metallic"] is not None and m["metallic"] >= 0.65
            and (m["base_color"] is None or _rgb_luma(m["base_color"]) >= 0.25)
            for m in mats
        ), f"{tname} lacks chrome metallic material: {mats!r}"

    for jname in ("PSU_Argon_Jewel", "PSU_Neon_Jewel"):
        rec = probe[jname]
        assert rec["verts"] >= 12 and rec["polys"] >= 8, f"{jname} not faceted 3D geometry: {rec}"
        assert min(rec["bbox"]["dims"]) >= 0.002, f"{jname} appears flat: dims={rec['bbox']['dims']}"
        max_em = max((m["effective_emission"] for m in rec["materials"]), default=0.0)
        assert max_em > 0.1, f"{jname} should be lit in full_lit preset (emission={max_em})"

    def _jewel_colors(jname: str) -> list[list[float]]:
        cols: list[list[float]] = []
        for m in probe[jname]["materials"]:
            cols.extend(m["emission_colors"])
            cols.extend(_mat_colors_py(m))
        return cols

    ar_cols = _jewel_colors("PSU_Argon_Jewel")
    assert any(c[2] >= c[0] * 0.65 and c[2] >= 0.35 for c in ar_cols), (
        f"PSU_Argon_Jewel lacks amethyst/lavender-blue hue: {ar_cols!r}"
    )
    ne_cols = _jewel_colors("PSU_Neon_Jewel")
    assert any(c[0] > c[2] * 1.35 and c[0] >= 0.40 for c in ne_cols), (
        f"PSU_Neon_Jewel lacks ruby/amber-red hue: {ne_cols!r}"
    )


@pytest.mark.tier1
def test_t1_f11_charcoal_chassis_cooling_louvers_and_bakelite_dial(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F11: Both PSUs have wrinkle charcoal chassis, detailed louvers/flanges, and glossy Bakelite dials."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
deps = bpy.context.evaluated_depsgraph_get()
out = {}
for el, pname, is_left in (("argon", "PSU_Argon_G5000", True), ("neon", "PSU_Neon_G5000", False)):
    p = bpy.data.objects.get(pname)
    assert p is not None
    p_mats = [_inspect_material(m) for m in p.data.materials if m is not None]
    total_polys = 0
    dials = []
    exclude_ctl = {pname, "PSU_Argon_Toggle", "PSU_Neon_Toggle", "PSU_Argon_Jewel", "PSU_Neon_Jewel"}

    for o in _collection_tree_objects("HV_Power_Supplies"):
        if o.type != "MESH" or o.hide_render:
            continue
        bb = _world_bbox(o)
        cx = bb["center"][0]
        if (is_left and cx >= -0.50) or ((not is_left) and cx <= 0.50):
            continue
        vc, pc = _eval_mesh_counts(o, deps)
        total_polys += pc
        if o.name in exclude_ctl:
            continue
        nl = o.name.lower()
        mats = [_inspect_material(m) for m in o.data.materials if m is not None]
        is_dark_gloss = any(
            _is_dark_material(m, 0.22)
            and (m["metallic"] is None or m["metallic"] <= 0.35)
            and (m["roughness"] is None or m["roughness"] <= 0.45)
            for m in mats
        )
        if any(k in nl for k in ("dial", "knob", "bakelite")) or (
            is_dark_gloss and vc >= 16 and bb["center"][1] < _world_bbox(p)["center"][1]
        ):
            dials.append({"name": o.name, "verts": vc, "is_dark_gloss": is_dark_gloss})

    out[el] = {"chassis_mats": p_mats, "total_polys": total_polys, "dials": dials}
result = out
""",
    )
    for el in ("argon", "neon"):
        rec = probe[el]
        assert any(
            _is_dark_mat_py(m, 0.18)
            and (
                (m["roughness"] is not None and 0.20 <= m["roughness"] <= 0.85)
                or m["roughness_linked"]
                or m["has_bump_or_micro"]
            )
            for m in rec["chassis_mats"]
        ), f"{el} PSU chassis lacks dark charcoal powder-coat material: {rec['chassis_mats']!r}"

        assert rec["total_polys"] >= 48, (
            f"{el} PSU assembly polygon count ({rec['total_polys']}) too low for chassis + louvers + screws"
        )
        assert any(d["verts"] >= 16 and d["is_dark_gloss"] for d in rec["dials"]), (
            f"{el} PSU missing glossy scalloped Bakelite rotary dial: {rec['dials']!r}"
        )


# =============================================================================
# Feature F12 — Hand-Torn Crinkled Crepe Masking Tape Bench Labels (6 tests)
# =============================================================================


@pytest.mark.tier1
def test_t1_f12_all_five_canonical_tape_objects_exist(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F12: `Tape_Labels` collection and all 5 canonical masking tape strips exist with strip dimensions."""
    _ = built_lab_scene
    scene_res = mcp_stdio_client.call_tool(
        "get_scene_info",
        {"collection": "Tape_Labels", "limit": 50},
        timeout=30.0,
    )
    assert not is_mcp_error_result(scene_res), extract_mcp_tool_text(scene_res)

    tape_names = tuple(TAPE_POSITIONS.keys())
    for tname in tape_names:
        info = _assert_object_info(mcp_stdio_client, tname)
        assert info.get("name") == tname

    probe = _exec_bpy(
        mcp_stdio_client,
        """
out = {"has_col": "Tape_Labels" in bpy.data.collections, "tapes": {}}
for name in ("Tape_Argon", "Tape_Carbon", "Tape_Carbon_CH4", "Tape_Hydrogen", "Tape_Neon"):
    o = bpy.data.objects.get(name)
    out["tapes"][name] = None if o is None else {
        "type": o.type,
        "hide_render": bool(o.hide_render),
        "in_col": _obj_in_collection_tree(o, "Tape_Labels"),
        "bbox": _world_bbox(o),
    }
result = out
""",
    )
    assert probe["has_col"] is True
    for tname in tape_names:
        rec = probe["tapes"][tname]
        assert rec is not None and rec["type"] == "MESH" and rec["hide_render"] is False
        assert rec["in_col"] is True
        dx, dy = rec["bbox"]["dims"][0], rec["bbox"]["dims"][1]
        assert 0.02 <= dx <= 0.20, f"{tname} width={dx:.4f}m outside [0.02, 0.20]"
        assert 0.008 <= dy <= 0.08, f"{tname} depth={dy:.4f}m outside [0.008, 0.08]"


@pytest.mark.tier1
def test_t1_f12_tape_front_row_alignment_and_bench_surface_contact(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F12: Masking tape strips align along front row `Y ~= -0.155` and rest flat on `Z = 0.0`."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
out = {}
for name in ("Tape_Argon", "Tape_Carbon", "Tape_Carbon_CH4", "Tape_Hydrogen", "Tape_Neon"):
    o = bpy.data.objects.get(name)
    assert o is not None
    out[name] = _world_bbox(o)
result = out
""",
    )
    for tname, (tx, _, _) in TAPE_POSITIONS.items():
        bb = probe[tname]
        cx, cy = bb["center"][0], bb["center"][1]
        assert abs(cx - tx) <= 0.04, f"{tname} X={cx:.4f}, expected {tx} +- 0.04"
        assert -0.001 <= bb["bmin"][2] <= 0.005, f"{tname} bmin_z={bb['bmin'][2]:.5f} not resting on bench"
        assert bb["dims"][2] <= 0.005, f"{tname} too thick ({bb['dims'][2]:.5f}m)"
        assert bb["bmin"][1] > BENCH_BOUNDS["front_edge_y"] - 0.005, (
            f"{tname} overhangs front bench edge (bmin_y={bb['bmin'][1]:.4f})"
        )

    primary = ("Tape_Argon", "Tape_Carbon", "Tape_Hydrogen", "Tape_Neon")
    for tname in primary:
        cy = probe[tname]["center"][1]
        assert abs(cy - (-0.155)) <= 0.04, f"{tname} Y={cy:.4f}, expected -0.155 +- 0.04"

    pxs = [probe[n]["center"][0] for n in primary]
    assert pxs[0] < pxs[1] < pxs[2] < pxs[3], f"Tape labels not strictly ordered left-to-right: {pxs}"


@pytest.mark.tier1
def test_t1_f12_carbon_stacked_double_strip_ch4_sublabel_positioning(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F12: `Tape_Carbon_CH4` sits directly in front of `Tape_Carbon` without overlap or front overhang."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
c = bpy.data.objects.get("Tape_Carbon")
ch4 = bpy.data.objects.get("Tape_Carbon_CH4")
assert c is not None and ch4 is not None
result = {"carbon": _world_bbox(c), "ch4": _world_bbox(ch4)}
""",
    )
    cb = probe["carbon"]
    sb = probe["ch4"]
    assert abs(sb["center"][0] - cb["center"][0]) <= 0.03, "Carbon and (CH4) tapes not horizontally aligned"
    assert sb["center"][1] < cb["center"][1] - 0.015, (
        f"Tape_Carbon_CH4 Y={sb['center'][1]:.4f} must sit in front of Tape_Carbon Y={cb['center'][1]:.4f}"
    )
    assert sb["bmax"][1] <= cb["bmin"][1] + 0.003, (
        f"Tape_Carbon_CH4 overlaps Tape_Carbon: ch4_max_y={sb['bmax'][1]:.4f}, carbon_min_y={cb['bmin'][1]:.4f}"
    )
    assert sb["bmin"][1] > BENCH_BOUNDS["front_edge_y"], (
        f"Tape_Carbon_CH4 extends past front bench edge: bmin_y={sb['bmin'][1]:.4f}"
    )
    assert sb["dims"][0] <= cb["dims"][0] * 1.05, (
        f"Tape_Carbon_CH4 wider than Carbon label: {sb['dims'][0]:.4f} vs {cb['dims'][0]:.4f}"
    )


@pytest.mark.tier1
def test_t1_f12_hand_torn_irregular_silhouette_not_plain_4vert_quad(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F12: All 5 tape strips have jagged hand-torn left/right edges (geometric or alpha cutout), never plain 4-vert quads."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
deps = bpy.context.evaluated_depsgraph_get()
out = {}
for name in ("Tape_Argon", "Tape_Carbon", "Tape_Carbon_CH4", "Tape_Hydrogen", "Tape_Neon"):
    o = bpy.data.objects.get(name)
    assert o is not None
    bb = _world_bbox(o)
    ev = o.evaluated_get(deps)
    mesh = None
    left_xs, right_xs = [], []
    vc = 0
    try:
        mesh = ev.to_mesh()
        vc = len(mesh.vertices)
        mw = o.matrix_world
        x0, x1 = bb["bmin"][0], bb["bmax"][0]
        band = max(0.003, (x1 - x0) * 0.15)
        for v in mesh.vertices:
            wx = (mw @ v.co).x
            if wx <= x0 + band:
                left_xs.append(wx)
            if wx >= x1 - band:
                right_xs.append(wx)
    finally:
        if mesh is not None:
            ev.to_mesh_clear()

    mats = [_inspect_material(m, sample_images=True) for m in o.data.materials if m is not None]
    out[name] = {
        "verts": vc,
        "left_cnt": len(left_xs),
        "left_span": (max(left_xs) - min(left_xs)) if left_xs else 0.0,
        "right_cnt": len(right_xs),
        "right_span": (max(right_xs) - min(right_xs)) if right_xs else 0.0,
        "mats": mats,
    }
result = out
""",
    )
    for tname in TAPE_POSITIONS:
        rec = probe[tname]
        geom_torn = rec["verts"] > 8 and (
            (rec["left_cnt"] >= 3 and rec["left_span"] >= 0.0004)
            or (rec["right_cnt"] >= 3 and rec["right_span"] >= 0.0004)
        )
        alpha_torn = any(
            m["alpha_linked"]
            and any(
                0.02 <= im.get("transparent_ratio", 0.0) <= 0.65 and im.get("edge_var", 0.0) > 0.05
                for im in m["images"]
            )
            for m in rec["mats"]
        )
        assert geom_torn or alpha_torn, (
            f"{tname} lacks jagged hand-torn edge silhouette (verts={rec['verts']}, "
            f"left_span={rec['left_span']:.5f}, right_span={rec['right_span']:.5f})"
        )


@pytest.mark.tier1
def test_t1_f12_crepe_paper_offwhite_beige_and_bump_microtexture(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F12: All 5 tape labels have matte dielectric off-white/beige crepe paper shaders with micro-crinkle relief."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
deps = bpy.context.evaluated_depsgraph_get()
out = {}
for name in ("Tape_Argon", "Tape_Carbon", "Tape_Carbon_CH4", "Tape_Hydrogen", "Tape_Neon"):
    o = bpy.data.objects.get(name)
    assert o is not None
    mats = [_inspect_material(m, sample_images=True) for m in o.data.materials if m is not None]
    ev = o.evaluated_get(deps)
    mesh = None
    zs = []
    try:
        mesh = ev.to_mesh()
        mw = o.matrix_world
        for v in mesh.vertices:
            zs.append(round((mw @ v.co).z, 6))
    finally:
        if mesh is not None:
            ev.to_mesh_clear()
    out[name] = {
        "mats": mats,
        "z_levels": len(set(zs)),
        "z_span": (max(zs) - min(zs)) if zs else 0.0,
    }
result = out
""",
    )
    for tname in TAPE_POSITIONS:
        rec = probe[tname]
        mats = rec["mats"]
        assert mats, f"{tname} has no material"
        m = mats[0]

        assert m["metallic"] is None or m["metallic"] <= 0.15, f"{tname} crepe paper should be non-metallic"
        assert m["roughness_linked"] or (m["roughness"] is not None and m["roughness"] >= 0.40), (
            f"{tname} crepe paper should be matte (roughness={m['roughness']})"
        )

        beige_ok = False
        for bc in _mat_colors_py(m):
            if bc[0] >= 0.50 and bc[1] >= 0.45 and bc[2] >= 0.35 and bc[0] >= bc[2] * 0.95:
                beige_ok = True
                break
        for im in m.get("images", []):
            ml = im.get("mean_light_rgb")
            if ml is not None and ml[0] >= 0.48 and ml[1] >= 0.44 and ml[2] >= 0.32 and ml[0] >= ml[2] * 0.95:
                beige_ok = True
        assert beige_ok, f"{tname} lacks warm off-white/beige crepe paper tone: {m!r}"

        crinkle_ok = (
            m["has_bump_or_micro"]
            or m["normal_linked"]
            or (rec["z_levels"] >= 3 and rec["z_span"] >= 0.0001)
        )
        assert crinkle_ok, f"{tname} lacks crepe paper bump/normal or vertex-crinkle microtexture"


@pytest.mark.tier1
def test_t1_f12_five_distinct_handwritten_label_textures_high_contrast(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F12: All 5 tape strips bind 5 distinct high-contrast felt-tip handwritten label image textures."""
    _ = built_lab_scene
    assert len(VERBATIM_INSCRIPTIONS["tape_labels"]) == 5
    probe = _exec_bpy(
        mcp_stdio_client,
        """
out = {}
for name in ("Tape_Argon", "Tape_Carbon", "Tape_Carbon_CH4", "Tape_Hydrogen", "Tape_Neon"):
    o = bpy.data.objects.get(name)
    assert o is not None
    imgs = []
    for m in o.data.materials:
        if m is not None:
            mi = _inspect_material(m, sample_images=True)
            for im in mi["images"]:
                if im.get("width", 0) >= 128 and im.get("height", 0) >= 32 and im.get("pixel_len", 0) > 0:
                    imgs.append(im)
    out[name] = imgs
result = out
""",
    )
    selected: dict[str, dict[str, Any]] = {}
    for tname in TAPE_POSITIONS:
        imgs = probe[tname]
        assert imgs, f"{tname} lacks a valid handwritten label ShaderNodeTexImage (>= 128x32)"
        im = max(imgs, key=lambda x: x["luma_std"])
        assert im["dark_ratio"] >= 0.005, f"{tname} label texture lacks dark handwritten strokes: {im['dark_ratio']:.4f}"
        assert im["light_ratio"] >= 0.35, f"{tname} label texture lacks bright paper ground: {im['light_ratio']:.4f}"
        assert (im["luma_max"] - im["luma_min"]) >= 0.40
        assert im["luma_std"] >= 0.05
        selected[tname] = im

    img_names = {im["name"] for im in selected.values()}
    assert len(img_names) == 5, (
        f"Expected 5 unique image datablocks across the 5 tape labels, got {len(img_names)}: {img_names!r}"
    )

    keys = list(selected.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            fp_a = selected[keys[i]]["fingerprint"]
            fp_b = selected[keys[j]]["fingerprint"]
            mad = sum(abs(a - b) for a, b in zip(fp_a, fp_b)) / len(fp_a)
            assert mad >= 0.005, (
                f"Tape textures {keys[i]} and {keys[j]} are not visually distinct (MAD={mad:.5f})"
            )
