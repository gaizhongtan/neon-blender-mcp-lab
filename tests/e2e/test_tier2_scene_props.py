"""Tier 2 opaque-box E2E tests: 3D Scene, Benchtop, Apparatus, PSUs & Tape Labels (F07-F12).

Module 2B covers boundary, edge, negative, geometric integrity, and physical
layout invariants for:
  - F07: Dark Lab Benchtop, Architecture & Bokeh Glassware (5 tests)
  - F08: 4-Station Symmetrical Grid & Rear Brass GAS Valves + Hoses (5 tests)
  - F09: Hero Tirrill Bunsen Burners (H-4000 / TIRRILL USA) (6 tests)
  - F10: Plucker/Geissler Glass Discharge Tubes & Brass HV Sockets (5 tests)
  - F11: Dual Mirrored CENTRAL SCIENTIFIC CO. MODEL G-5000 HV PSUs (6 tests)
  - F12: Hand-Torn Crinkled Crepe Masking Tape Bench Labels (5 tests)

Total: 32 `@pytest.mark.tier2` tests.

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
from typing import Any

import pytest

from .helpers import (
    BENCH_BOUNDS,
    CANONICAL_COLLECTIONS,
    CANONICAL_OBJECTS,
    PSU_POSITIONS,
    PSU_SPECS,
    STATION_ORDER,
    STATION_SPACING_M,
    STATION_X,
    TAPE_POSITIONS,
    VALVE_POSITIONS,
    BuiltLabSceneHandle,
    McpStdioClient,
    extract_mcp_tool_json,
    extract_mcp_tool_text,
    is_mcp_error_result,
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

def _merge_bbox(acc, bmin, bmax):
    if acc is None:
        return [bmin[0], bmin[1], bmin[2]], [bmax[0], bmax[1], bmax[2]]
    amin, amax = acc
    for k in range(3):
        if bmin[k] < amin[k]:
            amin[k] = bmin[k]
        if bmax[k] > amax[k]:
            amax[k] = bmax[k]
    return amin, amax
"""

_EMISSION_DEFS = """
def _eval_scalar_sock(sock, depth=0):
    if sock is None or depth > 10:
        return None
    if not sock.is_linked:
        try:
            return float(sock.default_value)
        except (TypeError, ValueError):
            return None
    lnk = sock.links[0]
    fn = lnk.from_node
    bl = fn.bl_idname
    if bl == 'ShaderNodeValue':
        try:
            return float(fn.outputs[0].default_value)
        except (TypeError, ValueError):
            return None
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
    return None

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

def _eval_shader_emission(node, depth=0):
    if node is None or depth > 12:
        return 0.0
    bl = node.bl_idname
    if bl == 'ShaderNodeBsdfTransparent':
        return 0.0
    if bl == 'ShaderNodeMixShader':
        fac = _eval_scalar_sock(node.inputs[0], depth + 1)
        e1 = _eval_shader_emission(node.inputs[1].links[0].from_node, depth + 1) if node.inputs[1].is_linked else 0.0
        e2 = _eval_shader_emission(node.inputs[2].links[0].from_node, depth + 1) if node.inputs[2].is_linked else 0.0
        if fac is None:
            return max(e1, e2)
        f = max(0.0, min(1.0, fac))
        return (1.0 - f) * e1 + f * e2
    if bl == 'ShaderNodeAddShader':
        e1 = _eval_shader_emission(node.inputs[0].links[0].from_node, depth + 1) if node.inputs[0].is_linked else 0.0
        e2 = _eval_shader_emission(node.inputs[1].links[0].from_node, depth + 1) if node.inputs[1].is_linked else 0.0
        return e1 + e2
    if bl == 'ShaderNodeEmission':
        st = _eval_scalar_sock(node.inputs['Strength'], depth + 1) if 'Strength' in node.inputs else 1.0
        cf = _color_sock_factor(node.inputs['Color']) if 'Color' in node.inputs else 1.0
        if cf <= 1e-4:
            return 0.0
        if st is None:
            return 1.0
        return max(0.0, st) * min(1.0, cf)
    if bl == 'ShaderNodeBsdfPrincipled':
        alpha = _eval_scalar_sock(node.inputs['Alpha'], depth + 1) if 'Alpha' in node.inputs else 1.0
        if alpha is not None and alpha <= 1e-4:
            return 0.0
        st_sock = node.inputs['Emission Strength'] if 'Emission Strength' in node.inputs else None
        col_sock = node.inputs['Emission Color'] if 'Emission Color' in node.inputs else (node.inputs['Emission'] if 'Emission' in node.inputs else None)
        st = _eval_scalar_sock(st_sock, depth + 1) if st_sock is not None else 0.0
        cf = _color_sock_factor(col_sock)
        if cf <= 1e-4:
            return 0.0
        if st is None:
            return 1.0
        return max(0.0, st) * min(1.0, cf)
    if bl == 'ShaderNodeVolumePrincipled':
        st_sock = node.inputs['Emission Strength'] if 'Emission Strength' in node.inputs else None
        col_sock = node.inputs['Emission Color'] if 'Emission Color' in node.inputs else None
        bb_sock = node.inputs['Blackbody Intensity'] if 'Blackbody Intensity' in node.inputs else None
        st = _eval_scalar_sock(st_sock, depth + 1) if st_sock is not None else 0.0
        cf = _color_sock_factor(col_sock)
        em_val = 0.0 if cf <= 1e-4 else (1.0 if st is None else max(0.0, st) * min(1.0, cf))
        bb = _eval_scalar_sock(bb_sock, depth + 1) if bb_sock is not None else 0.0
        bb_val = 1.0 if bb is None else max(0.0, bb)
        return max(em_val, bb_val)
    if bl == 'ShaderNodeGroup' and node.node_tree is not None:
        best = 0.0
        for gnode in node.node_tree.nodes:
            if gnode.bl_idname in ('ShaderNodeEmission', 'ShaderNodeBsdfPrincipled', 'ShaderNodeVolumePrincipled'):
                best = max(best, _eval_shader_emission(gnode, depth + 1))
        return best
    return 0.0

def _material_effective_emission(mat):
    if mat is None or mat.node_tree is None:
        return 0.0
    nt = mat.node_tree
    outs = [n for n in nt.nodes if n.bl_idname == 'ShaderNodeOutputMaterial']
    best = 0.0
    for out in outs:
        if 'Surface' in out.inputs and out.inputs['Surface'].is_linked:
            best = max(best, _eval_shader_emission(out.inputs['Surface'].links[0].from_node, 0))
        if 'Volume' in out.inputs and out.inputs['Volume'].is_linked:
            best = max(best, _eval_shader_emission(out.inputs['Volume'].links[0].from_node, 0))
    return float(best)

def _object_emission_state(obj, depsgraph):
    if obj is None:
        return {'exists': False, 'hide_render': True, 'max_scale': 0.0, 'effective_emission': 0.0, 'is_active': False}
    ev = obj.evaluated_get(depsgraph)
    wscale = ev.matrix_world.to_scale()
    lscale = obj.scale
    max_scale = min(
        max(abs(float(lscale.x)), abs(float(lscale.y)), abs(float(lscale.z))),
        max(abs(float(wscale.x)), abs(float(wscale.y)), abs(float(wscale.z))),
    )
    hide_r = bool(obj.hide_render)
    eff_em = 0.0
    if not hide_r and max_scale > 1e-3:
        if obj.type == 'LIGHT' and obj.data is not None:
            eff_em = float(obj.data.energy)
        elif obj.data is not None:
            try:
                mats = list(obj.data.materials)
            except AttributeError:
                mats = []
            for mat in mats:
                eff_em = max(eff_em, _material_effective_emission(mat))
    is_active = (not hide_r) and (max_scale > 1e-3) and (eff_em > 1e-3)
    return {
        'exists': True,
        'hide_render': hide_r,
        'max_scale': float(max_scale),
        'effective_emission': float(eff_em),
        'is_active': bool(is_active),
    }
"""

_IMAGE_SAMPLE_DEFS = """
def _sample_image_grid(img, gx_count=48, gy_count=24):
    w = int(img.size[0])
    h = int(img.size[1])
    ch = int(img.channels)
    if w <= 0 or h <= 0 or ch < 3:
        return None
    px = img.pixels
    if len(px) < w * h * ch:
        return None
    lumas = []
    dark_count = 0
    red_count = 0
    for gy in range(gy_count):
        py = min(h - 1, int((gy + 0.5) * h / gy_count))
        row_base = py * w
        for gx in range(gx_count):
            px_i = min(w - 1, int((gx + 0.5) * w / gx_count))
            base = (row_base + px_i) * ch
            r = float(px[base])
            g = float(px[base + 1])
            b = float(px[base + 2])
            luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
            lumas.append(luma)
            if luma < 0.38:
                dark_count += 1
            if r > 0.45 and r > 1.5 * g and r > 1.5 * b:
                red_count += 1
    n = len(lumas)
    mean_luma = sum(lumas) / n
    var = sum((v - mean_luma) * (v - mean_luma) for v in lumas) / n
    return {
        'name': img.name,
        'width': w,
        'height': h,
        'mean_luma': float(mean_luma),
        'std_luma': float(math.sqrt(max(0.0, var))),
        'min_luma': float(min(lumas)),
        'max_luma': float(max(lumas)),
        'dark_stroke_ratio': float(dark_count / n),
        'red_ratio': float(red_count / n),
        'grid_luma': lumas,
    }
"""

_QUAT_DELTA_DEFS = """
def _quat_delta_deg(qa_vals, qb_vals):
    qa = mathutils.Quaternion(qa_vals)
    qb = mathutils.Quaternion(qb_vals)
    return float(math.degrees(qa.rotation_difference(qb).angle))
"""


# =============================================================================
# Local MCP Execution Helper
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


def _grid_mad(grid_a: list[float], grid_b: list[float]) -> float:
    """Compute Mean Absolute Difference between two equal-length luma grids."""
    assert len(grid_a) == len(grid_b) and len(grid_a) > 0
    return sum(abs(a - b) for a, b in zip(grid_a, grid_b)) / len(grid_a)


def _quat_delta_host_deg(qa: list[float], qb: list[float]) -> float:
    """Compute quaternion angular difference in degrees on the host (pure stdlib math)."""
    dot = abs(sum(a * b for a, b in zip(qa, qb)))
    dot = max(-1.0, min(1.0, dot))
    return math.degrees(2.0 * math.acos(dot))


# =============================================================================
# Feature F07: Dark Lab Benchtop, Architecture & Bokeh Glassware (5 Tests)
# =============================================================================


@pytest.mark.tier2
def test_t2_f07_bench_reset_scene_idempotency_no_duplicate_objects(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F07 — Repeated build_elements_lab(reset_scene=True) produces identical object counts with zero .001 duplicates."""
    _ = mutable_lab_scene
    inspect_code = (
        "import bpy\n"
        "result = {'_payload': {\n"
        "    'objects': sorted(o.name for o in bpy.data.objects),\n"
        "    'collections': sorted(c.name for c in bpy.data.collections),\n"
        "}}\n"
    )

    r1 = mcp_stdio_client.call_tool(
        "build_elements_lab",
        {"preset": "full_lit", "reset_scene": True},
        timeout=180.0,
    )
    assert not is_mcp_error_result(r1), f"First reset build failed: {extract_mcp_tool_text(r1)}"
    snap1 = _exec_bpy(mcp_stdio_client, inspect_code)

    r2 = mcp_stdio_client.call_tool(
        "build_elements_lab",
        {"preset": "full_lit", "reset_scene": True},
        timeout=180.0,
    )
    assert not is_mcp_error_result(r2), f"Second reset build failed: {extract_mcp_tool_text(r2)}"
    snap2 = _exec_bpy(mcp_stdio_client, inspect_code)

    objs1 = set(snap1["objects"])
    objs2 = set(snap2["objects"])
    cols1 = set(snap1["collections"])
    cols2 = set(snap2["collections"])

    assert set(CANONICAL_COLLECTIONS).issubset(cols1), f"Build 1 missing collections: {set(CANONICAL_COLLECTIONS) - cols1}"
    assert set(CANONICAL_COLLECTIONS).issubset(cols2), f"Build 2 missing collections: {set(CANONICAL_COLLECTIONS) - cols2}"
    assert set(CANONICAL_OBJECTS).issubset(objs1), f"Build 1 missing objects: {set(CANONICAL_OBJECTS) - objs1}"
    assert set(CANONICAL_OBJECTS).issubset(objs2), f"Build 2 missing objects: {set(CANONICAL_OBJECTS) - objs2}"
    assert len(snap2["objects"]) == len(snap1["objects"]), (
        f"Object count grew across reset builds: {len(snap1['objects'])} -> {len(snap2['objects'])}"
    )

    for cname in CANONICAL_OBJECTS:
        dups = [o for o in snap2["objects"] if o.startswith(f"{cname}.0")]
        assert not dups, f"Found duplicated canonical object(s) after reset rebuild: {dups}"
    for colname in CANONICAL_COLLECTIONS:
        cdups = [c for c in snap2["collections"] if c.startswith(f"{colname}.0")]
        assert not cdups, f"Found duplicated canonical collection(s) after reset rebuild: {cdups}"
    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier2
def test_t2_f07_benchtop_not_pure_mirror_and_not_pure_matte(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F07 — Bench_Top satin-matte dark epoxy shader sits strictly between mirror and chalky matte."""
    _ = built_lab_scene
    code = (
        "import bpy, math\n"
        + _IMAGE_SAMPLE_DEFS
        + """
def _trace_scalar_range(sock, depth=0):
    if sock is None or depth > 10:
        return []
    if not sock.is_linked:
        if sock.type == 'RGBA':
            try:
                c = sock.default_value
                return [float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])]
            except (TypeError, ValueError, IndexError):
                return []
        try:
            return [float(sock.default_value)]
        except (TypeError, ValueError):
            return []
    fn = sock.links[0].from_node
    bl = fn.bl_idname
    if bl == 'ShaderNodeValue':
        return [float(fn.outputs[0].default_value)]
    if bl == 'ShaderNodeMapRange':
        vals = []
        if 'To Min' in fn.inputs:
            vals.extend(_trace_scalar_range(fn.inputs['To Min'], depth + 1))
        if 'To Max' in fn.inputs:
            vals.extend(_trace_scalar_range(fn.inputs['To Max'], depth + 1))
        return vals
    if bl == 'ShaderNodeValToRGB':
        vals = []
        for elem in fn.color_ramp.elements:
            c = elem.color
            vals.append(float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]))
        return vals
    if bl == 'ShaderNodeMath':
        a = _trace_scalar_range(fn.inputs[0], depth + 1) if len(fn.inputs) > 0 else []
        b = _trace_scalar_range(fn.inputs[1], depth + 1) if len(fn.inputs) > 1 else []
        if a and b:
            out = []
            for x in a:
                for y in b:
                    if fn.operation == 'ADD':
                        v = x + y
                    elif fn.operation == 'MULTIPLY':
                        v = x * y
                    elif fn.operation == 'SUBTRACT':
                        v = x - y
                    elif fn.operation == 'MAXIMUM':
                        v = max(x, y)
                    elif fn.operation == 'MINIMUM':
                        v = min(x, y)
                    else:
                        v = x
                    out.append(max(0.0, min(1.0, v)) if fn.use_clamp else v)
            return out
        return a or b
    if bl == 'ShaderNodeClamp':
        vals = _trace_scalar_range(fn.inputs[0], depth + 1) if len(fn.inputs) > 0 else []
        lo = float(fn.inputs[1].default_value) if len(fn.inputs) > 1 and not fn.inputs[1].is_linked else 0.0
        hi = float(fn.inputs[2].default_value) if len(fn.inputs) > 2 and not fn.inputs[2].is_linked else 1.0
        return [max(lo, min(hi, v)) for v in vals] if vals else [lo, hi]
    if bl == 'ShaderNodeTexImage' and fn.image is not None:
        s = _sample_image_grid(fn.image, 24, 12)
        if s is not None:
            return [s['min_luma'], s['mean_luma'], s['max_luma']]
    if bl == 'ShaderNodeRGB':
        try:
            c = fn.outputs[0].default_value
            return [float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])]
        except (TypeError, ValueError, IndexError):
            return []
    if bl == 'ShaderNodeMix':
        try:
            dt = fn.data_type
        except AttributeError:
            dt = 'FLOAT'
        idxs = (6, 7) if dt == 'RGBA' else ((2, 3) if dt == 'FLOAT' else ())
        vals = []
        for idx in idxs:
            if idx < len(fn.inputs):
                vals.extend(_trace_scalar_range(fn.inputs[idx], depth + 1))
        return vals
    if bl == 'ShaderNodeMixRGB':
        vals = []
        for idx in (1, 2):
            if idx < len(fn.inputs):
                vals.extend(_trace_scalar_range(fn.inputs[idx], depth + 1))
        return vals
    if bl == 'ShaderNodeInvert':
        col_sock = fn.inputs['Color'] if 'Color' in fn.inputs else (fn.inputs[1] if len(fn.inputs) > 1 else None)
        fac_sock = fn.inputs[0] if len(fn.inputs) > 0 else None
        c_vals = _trace_scalar_range(col_sock, depth + 1) if col_sock is not None else []
        if not c_vals:
            return []
        f_vals = _trace_scalar_range(fac_sock, depth + 1) if fac_sock is not None else [1.0]
        if not f_vals:
            f_vals = [1.0]
        out = []
        for f in f_vals:
            fc = max(0.0, min(1.0, f))
            for v in c_vals:
                out.append(max(0.0, min(1.0, (1.0 - fc) * v + fc * (1.0 - v))))
        return out
    return []

def _trace_base_luma(sock, depth=0):
    if sock is None or depth > 10:
        return []
    if not sock.is_linked:
        try:
            c = sock.default_value
            return [float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])]
        except (TypeError, ValueError, IndexError):
            return []
    fn = sock.links[0].from_node
    bl = fn.bl_idname
    if bl == 'ShaderNodeValToRGB':
        return [float(0.2126 * e.color[0] + 0.7152 * e.color[1] + 0.0722 * e.color[2]) for e in fn.color_ramp.elements]
    if bl == 'ShaderNodeTexImage' and fn.image is not None:
        s = _sample_image_grid(fn.image, 24, 12)
        if s is not None:
            return [s['mean_luma']]
    if bl == 'ShaderNodeMix':
        try:
            dt = fn.data_type
        except AttributeError:
            dt = ''
        vals = []
        if dt == 'RGBA':
            for idx in (6, 7):
                if idx < len(fn.inputs):
                    vals.extend(_trace_base_luma(fn.inputs[idx], depth + 1))
        elif dt == 'FLOAT':
            for idx in (2, 3):
                if idx < len(fn.inputs):
                    vals.extend(_trace_scalar_range(fn.inputs[idx], depth + 1))
        return vals
    if bl == 'ShaderNodeMixRGB':
        vals = []
        for idx in (1, 2):
            if idx < len(fn.inputs):
                vals.extend(_trace_base_luma(fn.inputs[idx], depth + 1))
        return vals
    return []

bench = bpy.data.objects.get('Bench_Top')
out = {'exists': bench is not None, 'principled_count': 0, 'metallic': None, 'base_luma': None, 'r_min': None, 'r_max': None, 'r_mean': None}
if bench is not None and bench.data is not None:
    for mat in bench.data.materials:
        if mat is None or mat.node_tree is None:
            continue
        for node in mat.node_tree.nodes:
            if node.bl_idname == 'ShaderNodeBsdfPrincipled':
                out['principled_count'] += 1
                m_vals = _trace_scalar_range(node.inputs['Metallic']) if 'Metallic' in node.inputs else [0.0]
                r_vals = _trace_scalar_range(node.inputs['Roughness']) if 'Roughness' in node.inputs else [0.5]
                b_vals = _trace_base_luma(node.inputs['Base Color']) if 'Base Color' in node.inputs else [0.1]
                if not m_vals:
                    m_vals = [float(node.inputs['Metallic'].default_value)]
                if not r_vals:
                    r_vals = [float(node.inputs['Roughness'].default_value)]
                if not b_vals:
                    c = node.inputs['Base Color'].default_value
                    b_vals = [float(0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])]
                out['metallic'] = max(m_vals)
                out['base_luma'] = sum(b_vals) / len(b_vals)
                out['r_min'] = min(r_vals)
                out['r_max'] = max(r_vals)
                out['r_mean'] = sum(r_vals) / len(r_vals)
                break
result = {'_payload': out}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    assert data["exists"] is True, "Bench_Top object missing"
    assert data["principled_count"] >= 1, f"Bench_Top missing Principled BSDF shader: {data!r}"
    assert data["metallic"] is not None and data["metallic"] <= 0.50, (
        f"Bench_Top should be dielectric dark epoxy, got metallic={data['metallic']}"
    )
    assert data["base_luma"] is not None and data["base_luma"] <= 0.25, (
        f"Bench_Top should be dark charcoal/slate epoxy, got base_luma={data['base_luma']}"
    )
    assert data["r_min"] is not None and data["r_min"] >= 0.05, (
        f"Bench_Top roughness too mirror-like (r_min={data['r_min']} < 0.05)"
    )
    assert data["r_max"] is not None and data["r_max"] <= 0.85, (
        f"Bench_Top roughness too chalky matte (r_max={data['r_max']} > 0.85)"
    )
    assert data["r_mean"] is not None and data["r_mean"] <= 0.72, (
        f"Bench_Top mean roughness too chalky matte (r_mean={data['r_mean']} > 0.72)"
    )


@pytest.mark.tier2
def test_t2_f07_no_station_base_penetrates_below_bench_surface(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F07 — Benchtop top surface sits at Z=0 and no station geometry penetrates below it."""
    _ = built_lab_scene
    code = (
        "import bpy, mathutils\n"
        + _TIGHT_BBOX_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
bench = bpy.data.objects.get('Bench_Top')
bench_bmin, bench_bmax = _obj_world_bbox(bench, dg) if bench is not None else ([0,0,0], [0,0,0])
stations = {}
for col_name in ('Station_Argon', 'Station_Carbon', 'Station_Hydrogen', 'Station_Neon'):
    col = bpy.data.collections.get(col_name)
    entries = []
    if col is not None:
        for obj in col.all_objects:
            if obj.hide_render or obj.type not in ('MESH', 'CURVE'):
                continue
            bmin, bmax = _obj_world_bbox(obj, dg)
            entries.append({'name': obj.name, 'z_min': bmin[2], 'z_max': bmax[2]})
    stations[col_name] = entries

bases = {}
for bname in ('Carbon_Burner_Base', 'Hydrogen_Burner_Base'):
    o = bpy.data.objects.get(bname)
    if o is not None:
        bmin, bmax = _obj_world_bbox(o, dg)
        bases[bname] = {'z_min': bmin[2], 'z_max': bmax[2]}

result = {'_payload': {'bench_z_top': bench_bmax[2], 'stations': stations, 'bases': bases}}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    z_top = float(data["bench_z_top"])
    assert abs(z_top - BENCH_BOUNDS["z_top"]) <= 0.005, (
        f"Bench_Top z_top={z_top:.5f} deviates from Z=0.000 ± 0.005"
    )

    for col_name, entries in data["stations"].items():
        assert len(entries) >= 1, f"Collection {col_name} has no visible mesh/curve objects"
        for item in entries:
            assert item["z_min"] >= z_top - 0.008, (
                f"{col_name}/{item['name']} penetrates below bench surface: "
                f"z_min={item['z_min']:.5f} < {z_top - 0.008:.5f}"
            )
        station_min_z = min(item["z_min"] for item in entries)
        assert z_top - 0.008 <= station_min_z <= z_top + 0.015, (
            f"{col_name} lowest stand geometry does not rest on benchtop: "
            f"station_min_z={station_min_z:.5f}, z_top={z_top:.5f}"
        )

    for bname in ("Carbon_Burner_Base", "Hydrogen_Burner_Base"):
        assert bname in data["bases"], f"Canonical object {bname} missing"
        bz = float(data["bases"][bname]["z_min"])
        assert z_top - 0.005 <= bz <= z_top + 0.015, (
            f"{bname} z_min={bz:.5f} out of contact with benchtop z_top={z_top:.5f}"
        )


@pytest.mark.tier2
def test_t2_f07_background_wall_and_bokeh_behind_backsplash(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F07 — Wall_Panels and left/right background bokeh glassware sit strictly behind Bench_Backsplash."""
    _ = built_lab_scene
    code = (
        "import bpy, mathutils\n"
        + _TIGHT_BBOX_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
bs = bpy.data.objects.get('Bench_Backsplash')
wall = bpy.data.objects.get('Wall_Panels')
bs_min, bs_max = _obj_world_bbox(bs, dg) if bs is not None else ([0,0,0],[0,0,0])
w_min, w_max = _obj_world_bbox(wall, dg) if wall is not None else ([0,0,0],[0,0,0])

excluded = {'Bench_Top', 'Bench_Backsplash', 'Wall_Panels'}
arch_words = ('wall', 'panel', 'bench', 'backsplash', 'curb', 'floor', 'ceiling', 'backdrop')
env_col = bpy.data.collections.get('Bench_Environment')
bokeh = []
seen = set()
candidates = list(env_col.all_objects) if env_col is not None else []
for obj in bpy.data.objects:
    if obj.name not in seen and obj not in candidates:
        candidates.append(obj)

for obj in candidates:
    if obj.name in seen or obj.name in excluded or obj.hide_render:
        continue
    if obj.type not in ('MESH', 'CURVE'):
        continue
    if obj.parent is not None and obj.parent.name in excluded:
        continue
    low = obj.name.lower()
    if any(w in low for w in arch_words):
        continue
    seen.add(obj.name)
    bmin, bmax = _obj_world_bbox(obj, dg)
    cx = 0.5 * (bmin[0] + bmax[0])
    cy = 0.5 * (bmin[1] + bmax[1])
    in_env = env_col is not None and obj.name in {o.name for o in env_col.all_objects}
    if in_env or (cy > bs_min[1] + 0.02 and abs(cx) > 0.60 and cy < w_max[1] + 0.05):
        bokeh.append({
            'name': obj.name,
            'x_center': cx,
            'y_min': bmin[1],
            'y_center': cy,
            'y_max': bmax[1],
        })

result = {'_payload': {
    'has_bs': bs is not None,
    'has_wall': wall is not None,
    'bs_min': bs_min,
    'bs_max': bs_max,
    'wall_min': w_min,
    'wall_max': w_max,
    'bokeh': bokeh,
}}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    assert data["has_bs"] is True, "Bench_Backsplash missing"
    assert data["has_wall"] is True, "Wall_Panels missing"

    bs_y_min = float(data["bs_min"][1])
    bs_y_max = float(data["bs_max"][1])
    bs_y_center = 0.5 * (bs_y_min + bs_y_max)
    wall_y_min = float(data["wall_min"][1])
    wall_y_max = float(data["wall_max"][1])
    wall_y_center = 0.5 * (wall_y_min + wall_y_max)

    assert abs(bs_y_center - BENCH_BOUNDS["backsplash_y"]) <= 0.08, (
        f"Bench_Backsplash Y={bs_y_center:.3f} deviates from {BENCH_BOUNDS['backsplash_y']}"
    )
    assert wall_y_min > bs_y_max - 0.02, (
        f"Wall_Panels (y_min={wall_y_min:.3f}) not behind Bench_Backsplash (y_max={bs_y_max:.3f})"
    )
    assert wall_y_center >= BENCH_BOUNDS["backsplash_y"] + 0.25, (
        f"Wall_Panels center Y={wall_y_center:.3f} too close to backsplash"
    )

    if wall_y_min > bs_y_max + 0.15:
        bokeh_objs = [
            b
            for b in data["bokeh"]
            if b["y_center"] > bs_y_min and abs(b["x_center"]) > 0.60 and b["y_center"] < wall_y_min + 0.02
        ]
    else:
        bokeh_objs = [b for b in data["bokeh"] if b["y_center"] > bs_y_min and abs(b["x_center"]) > 0.60]
    left_bokeh = [b for b in bokeh_objs if b["x_center"] < -0.60]
    right_bokeh = [b for b in bokeh_objs if b["x_center"] > 0.60]
    assert len(left_bokeh) >= 1, f"Expected >= 1 left background bokeh glassware object, found {data['bokeh']}"
    assert len(right_bokeh) >= 1, f"Expected >= 1 right background bokeh glassware object, found {data['bokeh']}"

    for item in bokeh_objs:
        assert item["y_center"] > bs_y_min, f"Bokeh {item['name']} not behind backsplash: {item}"
        assert item["y_min"] >= BENCH_BOUNDS["backsplash_y"] - 0.03, (
            f"Bokeh {item['name']} protrudes in front of backsplash line: {item}"
        )
        if wall_y_min > bs_y_max + 0.15:
            assert item["y_center"] < wall_y_min + 0.02, (
                f"Bokeh {item['name']} placed at/behind back wall plane "
                f"(y_center={item['y_center']:.3f}, wall_y_min={wall_y_min:.3f})"
            )
        else:
            assert item["y_center"] < wall_y_max + 0.05, (
                f"Bokeh {item['name']} placed behind back wall: {item}"
            )


@pytest.mark.tier2
def test_t2_f07_world_background_dark_studio_low_ambient(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F07 — World background is configured as a dark studio (strictly darker than Blender default grey)."""
    _ = built_lab_scene
    code = """
import bpy
world = bpy.context.scene.world
eff_luma = 0.0
has_sky = False
bg_strength = 0.0
if world is not None:
    if world.node_tree is not None:
        nt = world.node_tree
        for n in nt.nodes:
            if n.bl_idname == 'ShaderNodeTexSky':
                has_sky = True
        outs = [n for n in nt.nodes if n.bl_idname == 'ShaderNodeOutputWorld']
        found_bg = False
        for out in outs:
            surf = out.inputs['Surface'] if 'Surface' in out.inputs else None
            if surf is not None and surf.is_linked:
                bg = surf.links[0].from_node
                if bg.bl_idname == 'ShaderNodeBackground':
                    found_bg = True
                    st = float(bg.inputs['Strength'].default_value) if 'Strength' in bg.inputs and not bg.inputs['Strength'].is_linked else 1.0
                    c = bg.inputs['Color'].default_value if 'Color' in bg.inputs and not bg.inputs['Color'].is_linked else (0.5, 0.5, 0.5, 1.0)
                    bg_strength = max(bg_strength, st)
                    eff_luma = max(eff_luma, st * (0.2126 * float(c[0]) + 0.7152 * float(c[1]) + 0.0722 * float(c[2])))
        if not found_bg:
            c = world.color
            eff_luma = 0.2126 * float(c[0]) + 0.7152 * float(c[1]) + 0.0722 * float(c[2])
    else:
        c = world.color
        eff_luma = 0.2126 * float(c[0]) + 0.7152 * float(c[1]) + 0.0722 * float(c[2])
result = {'_payload': {'eff_luma': float(eff_luma), 'has_sky': bool(has_sky), 'bg_strength': float(bg_strength)}}
"""
    data = _exec_bpy(mcp_stdio_client, code)
    # Blender's untouched default world grey (0.0509, 0.0509, 0.0509) at strength 1.0 has eff_luma=0.0509.
    assert data["eff_luma"] <= 0.035, (
        f"World background too bright for dark studio lab: eff_luma={data['eff_luma']:.5f} (> 0.035)"
    )
    assert not (data["has_sky"] and data["bg_strength"] >= 0.5), (
        f"Bright Sky texture found in dark studio world: {data!r}"
    )


# =============================================================================
# Feature F08: 4-Station Symmetrical Grid & Rear Brass GAS Valves + Hoses (5 Tests)
# =============================================================================


@pytest.mark.tier2
def test_t2_f08_invalid_station_preset_name_rejected(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F08 — build_elements_lab rejects invalid preset names cleanly without crashing Blender."""
    _ = mutable_lab_scene
    for bad_preset in ("nonexistent_preset_xyz", "", "FULL_LIT_INVALID"):
        resp = mcp_stdio_client.call_tool_raw(
            "build_elements_lab",
            {"preset": bad_preset, "reset_scene": True},
            timeout=30.0,
        )
        assert is_mcp_error_result(resp), (
            f"Invalid preset {bad_preset!r} was accepted by build_elements_lab: {resp!r}"
        )

    health = mcp_stdio_client.call_tool("blender_health", {}, timeout=15.0)
    assert not is_mcp_error_result(health)
    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier2
def test_t2_f08_no_horizontal_bbox_overlap_between_adjacent_stations(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F08 — All 4 stations follow the canonical 0.36m X-grid with strictly non-overlapping horizontal bounding boxes."""
    _ = built_lab_scene
    code = (
        "import bpy, mathutils\n"
        + _TIGHT_BBOX_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
cable_words = ('cable', 'wire', 'lead', 'cord', 'hose', 'spark', 'arc')
station_cols = (
    ('argon', 'Station_Argon', 'Argon_Tube_Glass'),
    ('carbon', 'Station_Carbon', 'Carbon_Burner_Base'),
    ('hydrogen', 'Station_Hydrogen', 'Hydrogen_Burner_Base'),
    ('neon', 'Station_Neon', 'Neon_Tube_Glass'),
)
out = {}
for key, col_name, anchor_name in station_cols:
    col = bpy.data.collections.get(col_name)
    acc = None
    if col is not None:
        for obj in col.all_objects:
            if obj.hide_render or obj.type != 'MESH':
                continue
            low = obj.name.lower()
            if any(w in low for w in cable_words):
                continue
            bmin, bmax = _obj_world_bbox(obj, dg)
            acc = _merge_bbox(acc, bmin, bmax)
    anchor = bpy.data.objects.get(anchor_name)
    if anchor is not None:
        amin, amax = _obj_world_bbox(anchor, dg)
        anchor_x = 0.5 * (amin[0] + amax[0])
    elif acc is not None:
        anchor_x = 0.5 * (acc[0][0] + acc[1][0])
    else:
        anchor_x = None
    out[key] = {
        'x_min': acc[0][0] if acc is not None else None,
        'x_max': acc[1][0] if acc is not None else None,
        'anchor_x': anchor_x,
    }
result = {'_payload': out}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    centers: list[float] = []
    for el in STATION_ORDER:
        info = data[el]
        assert info["x_min"] is not None and info["x_max"] is not None and info["anchor_x"] is not None, (
            f"Station {el} missing visible mesh geometry: {info!r}"
        )
        cx = float(info["anchor_x"])
        assert abs(cx - STATION_X[el]) <= 0.03, (
            f"Station {el} X={cx:.4f} outside {STATION_X[el]} ± 0.03 m"
        )
        centers.append(cx)

    assert centers[0] < centers[1] < centers[2] < centers[3], (
        f"Stations not strictly monotonic left-to-right: {centers}"
    )
    for i in range(3):
        spacing = centers[i + 1] - centers[i]
        assert abs(spacing - STATION_SPACING_M) <= 0.03, (
            f"Spacing between {STATION_ORDER[i]} and {STATION_ORDER[i + 1]} = {spacing:.4f}m "
            f"(expected {STATION_SPACING_M} ± 0.03m)"
        )

    assert data["argon"]["x_max"] < data["carbon"]["x_min"], (
        f"Argon overlaps Carbon in X: {data['argon']} vs {data['carbon']}"
    )
    assert data["carbon"]["x_max"] < data["hydrogen"]["x_min"], (
        f"Carbon overlaps Hydrogen in X: {data['carbon']} vs {data['hydrogen']}"
    )
    assert data["hydrogen"]["x_max"] < data["neon"]["x_min"], (
        f"Hydrogen overlaps Neon in X: {data['hydrogen']} vs {data['neon']}"
    )


@pytest.mark.tier2
def test_t2_f08_rear_valves_strictly_behind_apparatus_and_in_front_of_backsplash(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F08 — All 4 rear brass GAS valves align at Y~0.34 strictly behind the apparatus row and in front of Bench_Backsplash."""
    _ = built_lab_scene
    code = (
        "import bpy, mathutils\n"
        + _TIGHT_BBOX_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
bs = bpy.data.objects.get('Bench_Backsplash')
bs_min, bs_max = _obj_world_bbox(bs, dg) if bs is not None else ([0, 0.46, 0], [0, 0.50, 0.12])

app_y_max = -1e9
for name in ('Carbon_Burner_Base', 'Hydrogen_Burner_Base', 'Argon_Tube_Glass', 'Neon_Tube_Glass'):
    o = bpy.data.objects.get(name)
    if o is not None:
        _, bmax = _obj_world_bbox(o, dg)
        if bmax[1] > app_y_max:
            app_y_max = bmax[1]

col = bpy.data.collections.get('Gas_Plumbing')
station_xs = {'argon': -0.54, 'carbon': -0.18, 'hydrogen': 0.18, 'neon': 0.54}
valves = {k: [] for k in station_xs}
if col is not None:
    for obj in col.all_objects:
        if obj.hide_render or obj.type not in ('MESH', 'CURVE'):
            continue
        bmin, bmax = _obj_world_bbox(obj, dg)
        y_span = bmax[1] - bmin[1]
        if y_span > 0.14 and bmin[1] < 0.15:
            continue  # bridging hose
        cx = 0.5 * (bmin[0] + bmax[0])
        cy = 0.5 * (bmin[1] + bmax[1])
        if cy <= 0.15:
            continue
        for k, sx in station_xs.items():
            if abs(cx - sx) <= 0.08:
                valves[k].append({'name': obj.name, 'cx': cx, 'cy': cy, 'y_min': bmin[1], 'y_max': bmax[1]})

handles = {}
for hname in ('Carbon_Valve_Handle', 'Hydrogen_Valve_Handle'):
    h = bpy.data.objects.get(hname)
    if h is not None:
        bmin, bmax = _obj_world_bbox(h, dg)
        handles[hname] = {'cy': 0.5 * (bmin[1] + bmax[1]), 'y_min': bmin[1], 'y_max': bmax[1]}

result = {'_payload': {
    'bs_y_min': bs_min[1],
    'app_y_max': app_y_max,
    'valves': valves,
    'handles': handles,
}}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    bs_y_min = float(data["bs_y_min"])
    app_y_max = float(data["app_y_max"])
    assert app_y_max > -1.0, f"Apparatus reference objects missing: app_y_max={app_y_max}"

    for el in STATION_ORDER:
        entries = data["valves"][el]
        assert len(entries) >= 1, f"Missing rear GAS valve geometry for station {el}"
        avg_x = sum(e["cx"] for e in entries) / len(entries)
        avg_y = sum(e["cy"] for e in entries) / len(entries)
        min_y = min(e["y_min"] for e in entries)
        vx, vy, _ = VALVE_POSITIONS[el]
        assert abs(avg_x - vx) <= 0.05, f"{el} valve X={avg_x:.4f} deviates from {vx}"
        assert abs(avg_y - vy) <= 0.08, f"{el} valve Y={avg_y:.4f} deviates from {vy}"
        assert min_y > app_y_max - 0.01 and avg_y > app_y_max, (
            f"{el} valve not strictly behind apparatus row: "
            f"min_y={min_y:.4f}, avg_y={avg_y:.4f}, app_y_max={app_y_max:.4f}"
        )
        assert avg_y < bs_y_min + 0.02, (
            f"{el} valve penetrates behind backsplash: avg_y={avg_y:.4f} >= bs_y_min+0.02 ({bs_y_min + 0.02:.4f})"
        )

    for hname in ("Carbon_Valve_Handle", "Hydrogen_Valve_Handle"):
        assert hname in data["handles"], f"Canonical valve handle {hname} missing"
        hy = float(data["handles"][hname]["cy"])
        assert max(0.20, app_y_max) < hy < bs_y_min + 0.02, (
            f"{hname} Y={hy:.4f} outside ({max(0.20, app_y_max):.4f}, {bs_y_min + 0.02:.4f})"
        )


@pytest.mark.tier2
def test_t2_f08_argon_and_neon_valves_never_open_during_animation(
    animated_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F08 — Argon and Neon rear valves remain closed and unconnected across the full 20-shot timeline while Carbon/Hydrogen valves actuate ~90 deg."""
    _ = animated_lab_scene
    code = (
        "import bpy, math, mathutils\n"
        + _TIGHT_BBOX_DEFS
        + _QUAT_DELTA_DEFS
        + """
scene = bpy.context.scene
orig_frame = scene.frame_current
frames = (0, 60, 130, 185, 212, 260, 345, 369, 440, 520, 585, 650)
try:
    scene.frame_set(0)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    col = bpy.data.collections.get('Gas_Plumbing')
    ar_objs = []
    ne_objs = []
    ar_ne_hoses = []
    if col is not None:
        for obj in col.all_objects:
            if obj.hide_render or obj.type not in ('MESH', 'CURVE'):
                continue
            bmin, bmax = _obj_world_bbox(obj, dg)
            cx = 0.5 * (bmin[0] + bmax[0])
            cy = 0.5 * (bmin[1] + bmax[1])
            if (abs(cx - (-0.54)) <= 0.12 or abs(cx - 0.54) <= 0.12) and bmax[1] > 0.22 and bmin[1] < 0.12:
                ar_ne_hoses.append(obj.name)
            if cy > 0.20 and abs(cx - (-0.54)) <= 0.08:
                ar_objs.append(obj.name)
            elif cy > 0.20 and abs(cx - 0.54) <= 0.08:
                ne_objs.append(obj.name)

    tracked = list(dict.fromkeys(ar_objs + ne_objs + ['Carbon_Valve_Handle', 'Hydrogen_Valve_Handle']))
    quats = {name: {} for name in tracked}
    for f in frames:
        scene.frame_set(f)
        bpy.context.view_layer.update()
        for name in tracked:
            o = bpy.data.objects.get(name)
            if o is not None:
                q = o.matrix_world.to_quaternion()
                quats[name][f] = [float(q.w), float(q.x), float(q.y), float(q.z)]

    max_deltas = {}
    for name, fmap in quats.items():
        if 0 in fmap:
            q0 = fmap[0]
            max_deltas[name] = max(_quat_delta_deg(q0, qv) for qv in fmap.values())
finally:
    scene.frame_set(orig_frame)
    bpy.context.view_layer.update()

result = {'_payload': {
    'argon_valve_objs': ar_objs,
    'neon_valve_objs': ne_objs,
    'ar_ne_hoses': ar_ne_hoses,
    'max_deltas': max_deltas,
}}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    max_deltas = data["max_deltas"]
    assert "Carbon_Valve_Handle" in max_deltas and "Hydrogen_Valve_Handle" in max_deltas, (
        f"Missing canonical gas valve handles: {max_deltas!r}"
    )
    assert 60.0 <= float(max_deltas["Carbon_Valve_Handle"]) <= 120.0, (
        f"Positive control failed: Carbon_Valve_Handle max rotation={max_deltas['Carbon_Valve_Handle']:.2f} deg"
    )
    assert 60.0 <= float(max_deltas["Hydrogen_Valve_Handle"]) <= 120.0, (
        f"Positive control failed: Hydrogen_Valve_Handle max rotation={max_deltas['Hydrogen_Valve_Handle']:.2f} deg"
    )

    assert len(data["argon_valve_objs"]) >= 1, "No Argon rear valve objects found in Gas_Plumbing"
    assert len(data["neon_valve_objs"]) >= 1, "No Neon rear valve objects found in Gas_Plumbing"
    for name in data["argon_valve_objs"] + data["neon_valve_objs"]:
        delta = float(max_deltas.get(name, 0.0))
        assert delta <= 2.0, (
            f"Unconnected rear valve object {name!r} unexpectedly rotated by {delta:.2f} deg"
        )
    assert data["ar_ne_hoses"] == [], (
        f"Argon/Neon stations must not have gas hoses bridging rear valves: {data['ar_ne_hoses']}"
    )


@pytest.mark.tier2
def test_t2_f08_carbon_and_hydrogen_hoses_stay_above_benchtop(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F08 — Carbon and Hydrogen flexible gas hoses bridge rear valves to burners without clipping below benchtop."""
    _ = built_lab_scene
    code = (
        "import bpy, mathutils\n"
        + _TIGHT_BBOX_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
bench = bpy.data.objects.get('Bench_Top')
_, bench_max = _obj_world_bbox(bench, dg) if bench is not None else ([0,0,0],[0,0,0])

candidates = []
seen = set()
for cname in ('Gas_Plumbing', 'Station_Carbon', 'Station_Hydrogen'):
    col = bpy.data.collections.get(cname)
    if col is None:
        continue
    for obj in col.all_objects:
        if obj.name in seen or obj.hide_render or obj.type not in ('MESH', 'CURVE'):
            continue
        seen.add(obj.name)
        bmin, bmax = _obj_world_bbox(obj, dg)
        cx = 0.5 * (bmin[0] + bmax[0])
        if bmax[1] > 0.22 and bmin[1] < 0.15:
            candidates.append({
                'name': obj.name,
                'cx': cx,
                'z_min': bmin[2],
                'z_max': bmax[2],
                'y_min': bmin[1],
                'y_max': bmax[1],
            })

carbon_hoses = [h for h in candidates if abs(h['cx'] - (-0.18)) <= 0.12]
hydrogen_hoses = [h for h in candidates if abs(h['cx'] - 0.18) <= 0.12]
result = {'_payload': {
    'bench_z_top': bench_max[2],
    'carbon_hoses': carbon_hoses,
    'hydrogen_hoses': hydrogen_hoses,
}}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    z_top = float(data["bench_z_top"])
    assert len(data["carbon_hoses"]) >= 1, "No bridging rubber hose found for Carbon station"
    assert len(data["hydrogen_hoses"]) >= 1, "No bridging rubber hose found for Hydrogen station"

    for hose in data["carbon_hoses"] + data["hydrogen_hoses"]:
        assert float(hose["z_min"]) >= z_top - 0.008, (
            f"Gas hose {hose['name']} dips below benchtop: z_min={hose['z_min']:.5f}, z_top={z_top:.5f}"
        )
        assert float(hose["z_max"]) > z_top + 0.005, (
            f"Gas hose {hose['name']} lacks 3D thickness above benchtop: z_max={hose['z_max']:.5f}"
        )


# =============================================================================
# Feature F09: Hero Tirrill Bunsen Burners (H-4000 / TIRRILL USA) (6 Tests)
# =============================================================================


@pytest.mark.tier2
def test_t2_f09_carbon_and_hydrogen_burners_distinct_air_collar_states(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F09 — Carbon (partially closed) and Hydrogen (open, exposing spud jet) Tirrill burners have distinct air-collar geometry/orientation."""
    _ = built_lab_scene
    code = (
        "import bpy, math, mathutils\n"
        + _TIGHT_BBOX_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
exclude_names = {'Carbon_Needle_Knob', 'Carbon_Burner_Base', 'Hydrogen_Burner_Base'}
exclude_words = ('flame', 'cone', 'plume', 'vortex', 'smoke', 'hose', 'cable', 'light', 'needle', 'knob', 'wheel')
collar_words = ('collar', 'air', 'sleeve', 'port', 'slot', 'jet', 'spud', 'nozzle', 'vent')

def _inspect_station(col_name, base_name):
    col = bpy.data.collections.get(col_name)
    zone_objs = []
    collar_objs = []
    total_verts = 0
    if col is not None:
        for obj in col.all_objects:
            if obj.hide_render or obj.type != 'MESH' or obj.name in exclude_names:
                continue
            low = obj.name.lower()
            if any(w in low for w in exclude_words):
                continue
            bmin, bmax = _obj_world_bbox(obj, dg)
            if bmax[2] < 0.02 or bmin[2] > 0.16:
                continue
            ev = obj.evaluated_get(dg)
            vcount = len(ev.data.vertices) if ev.data is not None else 0
            total_verts += vcount
            q = obj.matrix_world.to_quaternion()
            eul = obj.matrix_world.to_euler()
            entry = {
                'name': obj.name,
                'vcount': vcount,
                'local_x_span': float(bmax[0] - bmin[0]),
                'local_y_span': float(bmax[1] - bmin[1]),
                'z_min': float(bmin[2]),
                'z_max': float(bmax[2]),
                'rot_z_deg': float(math.degrees(eul.z)),
                'quat': [float(q.w), float(q.x), float(q.y), float(q.z)],
                'is_collar_kw': any(w in low for w in collar_words),
                'is_spud_kw': ('spud' in low or 'jet' in low),
            }
            zone_objs.append(entry)
            if entry['is_collar_kw']:
                collar_objs.append(entry)
    if len(zone_objs) == 0:
        base = bpy.data.objects.get(base_name)
        if base is not None and not base.hide_render and base.type == 'MESH':
            ev = base.evaluated_get(dg)
            if ev.data is not None and len(ev.data.vertices) > 0:
                mw = ev.matrix_world
                s_xs = []
                s_ys = []
                s_zs = []
                for v in ev.data.vertices:
                    co = mw @ v.co
                    if 0.04 <= co.z <= 0.14:
                        s_xs.append(float(co.x))
                        s_ys.append(float(co.y))
                        s_zs.append(float(co.z))
                if s_zs:
                    q = mw.to_quaternion()
                    eul = mw.to_euler()
                    vcount = len(s_zs)
                    total_verts = vcount
                    zone_objs.append({
                        'name': base.name + ':collar_slice',
                        'vcount': vcount,
                        'local_x_span': float(max(s_xs) - min(s_xs)),
                        'local_y_span': float(max(s_ys) - min(s_ys)),
                        'z_min': float(min(s_zs)),
                        'z_max': float(max(s_zs)),
                        'rot_z_deg': float(math.degrees(eul.z)),
                        'quat': [float(q.w), float(q.x), float(q.y), float(q.z)],
                        'is_collar_kw': False,
                        'is_spud_kw': False,
                    })
    return {
        'zone_count': len(zone_objs),
        'total_verts': total_verts,
        'zone_objs': zone_objs,
        'collar_objs': collar_objs,
    }

result = {'_payload': {
    'carbon': _inspect_station('Station_Carbon', 'Carbon_Burner_Base'),
    'hydrogen': _inspect_station('Station_Hydrogen', 'Hydrogen_Burner_Base'),
}}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    c_info = data["carbon"]
    h_info = data["hydrogen"]
    assert c_info["zone_count"] >= 1 and c_info["total_verts"] > 0, (
        "Station_Carbon missing mechanical burner geometry in air-collar band Z in [0.02, 0.16]"
    )
    assert h_info["zone_count"] >= 1 and h_info["total_verts"] > 0, (
        "Station_Hydrogen missing mechanical burner geometry in air-collar band Z in [0.02, 0.16]"
    )

    c_spud = any(o["is_spud_kw"] for o in c_info["zone_objs"])
    h_spud = any(o["is_spud_kw"] for o in h_info["zone_objs"])
    spud_diff = h_spud and not c_spud

    angle_diff = False
    for co in c_info["collar_objs"] or c_info["zone_objs"]:
        for ho in h_info["collar_objs"] or h_info["zone_objs"]:
            if abs(co["z_min"] - ho["z_min"]) < 0.04 and abs(co["z_max"] - ho["z_max"]) < 0.04:
                if _quat_delta_host_deg(co["quat"], ho["quat"]) >= 5.0:
                    angle_diff = True
                    break
        if angle_diff:
            break

    vert_diff = c_info["total_verts"] != h_info["total_verts"]
    count_diff = len(c_info["collar_objs"]) != len(h_info["collar_objs"]) or c_info["zone_count"] != h_info["zone_count"]

    # Also check bbox differences across sorted collar-band objects
    c_sig = sorted((round(o["local_x_span"], 4), round(o["local_y_span"], 4), round(o["z_min"], 4), round(o["z_max"], 4), o["vcount"]) for o in c_info["zone_objs"])
    h_sig = sorted((round(o["local_x_span"], 4), round(o["local_y_span"], 4), round(o["z_min"], 4), round(o["z_max"], 4), o["vcount"]) for o in h_info["zone_objs"])
    geom_diff = c_sig != h_sig

    assert spud_diff or angle_diff or vert_diff or count_diff or geom_diff, (
        "Carbon and Hydrogen burners appear copy-pasted identically in air-collar zone Z=[0.02, 0.16] "
        f"(carbon={c_info!r}, hydrogen={h_info!r})"
    )


@pytest.mark.tier2
def test_t2_f09_burner_bases_non_zero_scale_and_valid_normals_no_nan(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F09 — Burner bases, needle knob, and station meshes have non-zero finite scale, valid normals, and zero NaN/Inf vertices."""
    _ = built_lab_scene
    code = """
import bpy, math
dg = bpy.context.evaluated_depsgraph_get()
checked = {}
targets = []
seen = set()
for cname in ('Carbon_Burner_Base', 'Hydrogen_Burner_Base', 'Carbon_Needle_Knob'):
    o = bpy.data.objects.get(cname)
    if o is not None and o.name not in seen:
        targets.append(o)
        seen.add(o.name)
for col_name in ('Station_Carbon', 'Station_Hydrogen'):
    col = bpy.data.collections.get(col_name)
    if col is None:
        continue
    for o in col.all_objects:
        if o.name not in seen and not o.hide_render and o.type == 'MESH':
            targets.append(o)
            seen.add(o.name)

for obj in targets:
    ev = obj.evaluated_get(dg)
    sc = [float(obj.scale.x), float(obj.scale.y), float(obj.scale.z)]
    dims = [float(obj.dimensions.x), float(obj.dimensions.y), float(obj.dimensions.z)]
    bad_verts = 0
    bad_norms = 0
    valid_norms = 0
    vcount = 0
    pcount = 0
    if ev.type == 'MESH' and ev.data is not None:
        verts = ev.data.vertices
        polys = ev.data.polygons
        vcount = len(verts)
        pcount = len(polys)
        vstep = max(1, vcount // 25000)
        for i in range(0, vcount, vstep):
            co = verts[i].co
            if not (math.isfinite(co.x) and math.isfinite(co.y) and math.isfinite(co.z)):
                bad_verts += 1
        pstep = max(1, pcount // 25000)
        sampled_p = 0
        for i in range(0, pcount, pstep):
            n = polys[i].normal
            sampled_p += 1
            if not (math.isfinite(n.x) and math.isfinite(n.y) and math.isfinite(n.z)):
                bad_norms += 1
            elif n.length > 0.5:
                valid_norms += 1
        valid_ratio = (valid_norms / sampled_p) if sampled_p > 0 else 0.0
    else:
        valid_ratio = 0.0
    checked[obj.name] = {
        'scale': sc,
        'dims': dims,
        'vcount': vcount,
        'pcount': pcount,
        'bad_verts': bad_verts,
        'bad_norms': bad_norms,
        'valid_norm_ratio': float(valid_ratio),
    }

result = {'_payload': {'checked': checked}}
"""
    data = _exec_bpy(mcp_stdio_client, code)
    checked = data["checked"]
    for cname in ("Carbon_Burner_Base", "Hydrogen_Burner_Base", "Carbon_Needle_Knob"):
        assert cname in checked, f"Canonical burner object {cname} missing"
        info = checked[cname]
        assert all(math.isfinite(s) and abs(s) > 1e-4 for s in info["scale"]), (
            f"{cname} has invalid/zero scale: {info['scale']}"
        )
        assert max(info["dims"]) > 0.002, f"{cname} has degenerate dimensions: {info['dims']}"

    for name, info in checked.items():
        assert info["vcount"] > 0 and info["pcount"] > 0, f"{name} has empty mesh: {info!r}"
        assert info["bad_verts"] == 0, f"{name} contains NaN/Inf vertices: {info!r}"
        assert info["bad_norms"] == 0, f"{name} contains NaN/Inf polygon normals: {info!r}"
        assert info["valid_norm_ratio"] >= 0.99, (
            f"{name} has degenerate polygon normals (valid_ratio={info['valid_norm_ratio']:.4f})"
        )


@pytest.mark.tier2
def test_t2_f09_carbon_needle_knob_closed_vs_open_angle_bounds(
    animated_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F09 — Carbon_Needle_Knob stays closed before S07 (f213), rotates 35 deg +/- 15 deg during S07, and stays open afterward."""
    _ = animated_lab_scene
    code = (
        "import bpy, math, mathutils\n"
        + _QUAT_DELTA_DEFS
        + """
scene = bpy.context.scene
orig_frame = scene.frame_current
frames = (0, 180, 213, 227, 241, 260, 650)
quats = {}
exists = bpy.data.objects.get('Carbon_Needle_Knob') is not None
try:
    if exists:
        for f in frames:
            scene.frame_set(f)
            bpy.context.view_layer.update()
            obj = bpy.data.objects['Carbon_Needle_Knob']
            q = obj.matrix_world.to_quaternion()
            quats[f] = [float(q.w), float(q.x), float(q.y), float(q.z)]
finally:
    scene.frame_set(orig_frame)
    bpy.context.view_layer.update()

deltas = {}
if exists:
    deltas['d_0_213'] = _quat_delta_deg(quats[0], quats[213])
    deltas['d_213_241'] = _quat_delta_deg(quats[213], quats[241])
    deltas['d_0_241'] = _quat_delta_deg(quats[0], quats[241])
    deltas['d_0_260'] = _quat_delta_deg(quats[0], quats[260])
    deltas['d_0_650'] = _quat_delta_deg(quats[0], quats[650])
result = {'_payload': {'exists': exists, 'deltas': deltas}}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    assert data["exists"] is True, "Carbon_Needle_Knob missing"
    d = data["deltas"]
    assert float(d["d_0_213"]) <= 2.0, (
        f"Carbon_Needle_Knob rotated prematurely before S07 (f0->f213={d['d_0_213']:.2f} deg)"
    )
    turn_deg = max(float(d["d_213_241"]), float(d["d_0_260"]))
    assert 20.0 <= turn_deg <= 50.0, (
        f"Carbon_Needle_Knob S07 actuation angle {turn_deg:.2f} deg outside 35 ± 15 deg ({d!r})"
    )
    assert 20.0 <= float(d["d_0_650"]) <= 55.0, (
        f"Carbon_Needle_Knob failed to stay open at f650: {d['d_0_650']:.2f} deg"
    )


@pytest.mark.tier2
def test_t2_f09_tirrill_stands_present_under_argon_and_neon_tubes_too(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F09 — Both Argon and Neon discharge tubes sit elevated atop physical Tirrill burner stands and HV sockets."""
    _ = built_lab_scene
    code = (
        "import bpy, mathutils\n"
        + _TIGHT_BBOX_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
skip_words = ('cable', 'wire', 'lead', 'cord', 'spark', 'arc', 'plasma')
out = {}
for key, col_name, glass_name, core_name in (
    ('argon', 'Station_Argon', 'Argon_Tube_Glass', 'Argon_Plasma_Core'),
    ('neon', 'Station_Neon', 'Neon_Tube_Glass', 'Neon_Plasma_Core'),
):
    glass = bpy.data.objects.get(glass_name)
    if glass is None:
        out[key] = {'has_glass': False}
        continue
    g_min, g_max = _obj_world_bbox(glass, dg)
    col = bpy.data.collections.get(col_name)
    stand_verts = 0
    stand_z_min = 1e9
    stand_z_max = -1e9
    if col is not None:
        for obj in col.all_objects:
            if obj.hide_render or obj.type != 'MESH':
                continue
            if obj.name in (glass_name, core_name):
                continue
            low = obj.name.lower()
            if any(w in low for w in skip_words):
                continue
            bmin, bmax = _obj_world_bbox(obj, dg)
            if bmin[2] < g_min[2] + 0.02:
                ev = obj.evaluated_get(dg)
                stand_verts += len(ev.data.vertices) if ev.data is not None else 0
                if bmin[2] < stand_z_min:
                    stand_z_min = bmin[2]
                if bmax[2] > stand_z_max:
                    stand_z_max = bmax[2]
    out[key] = {
        'has_glass': True,
        'glass_z_min': float(g_min[2]),
        'stand_verts': int(stand_verts),
        'stand_z_min': float(stand_z_min),
        'stand_z_max': float(stand_z_max),
    }
result = {'_payload': out}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    for key in ("argon", "neon"):
        info = data[key]
        assert info["has_glass"] is True, f"{key} glass tube missing"
        assert info["glass_z_min"] >= 0.08, (
            f"{key} glass tube not elevated on Tirrill stand: glass_z_min={info['glass_z_min']:.4f}"
        )
        assert info["stand_verts"] >= 50, (
            f"{key} missing Tirrill stand/socket mesh under glass tube: verts={info['stand_verts']}"
        )
        assert info["stand_z_min"] <= 0.015, (
            f"{key} stand does not reach benchtop: stand_z_min={info['stand_z_min']:.4f}"
        )
        assert info["stand_z_max"] >= info["glass_z_min"] - 0.02, (
            f"{key} stand top ({info['stand_z_max']:.4f}) does not meet glass bottom ({info['glass_z_min']:.4f})"
        )


@pytest.mark.tier2
def test_t2_f09_burner_barrels_preserve_heat_bluing_across_all_4_stands(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F09 — All 4 station stands preserve thermal heat-bluing / rainbow oxidation shading on their metallic barrels."""
    _ = built_lab_scene
    code = (
        "import bpy, math, mathutils\n"
        + _TIGHT_BBOX_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
exclude_names = {'Carbon_Burner_Base', 'Hydrogen_Burner_Base', 'Carbon_Needle_Knob'}
skip_words = (
    'glass', 'plasma', 'flame', 'cone', 'plume', 'vortex', 'cable', 'wire', 'lead',
    'spark', 'arc', 'hose', 'base', 'knob', 'needle', 'wheel', 'valve', 'screw',
    'nut', 'clip', 'boot', 'electrode', 'cathode', 'anode', 'clamp', 'plaque',
    'tape', 'label',
)
barrel_words = ('barrel', 'chimney', 'stem', 'shaft', 'bluing', 'temper')

def _is_cool_ox(rgb):
    r, g, b = rgb
    return (b > g * 1.05 and (b - min(r, g)) >= 0.04) or (b > r * 1.08 and (b - r) >= 0.04)

def _is_warm_ox(rgb):
    r, g, b = rgb
    return r > b * 1.15 and (max(r, g) - b) >= 0.06

def _max_col_diff(cols):
    best = 0.0
    for c1 in cols:
        for c2 in cols:
            d = abs(c1[0] - c2[0]) + abs(c1[1] - c2[1]) + abs(c1[2] - c2[2])
            if d > best:
                best = d
    return best

def _img_has_cool_ox(img):
    w = int(img.size[0])
    h = int(img.size[1])
    ch = int(img.channels)
    if w <= 0 or h <= 0 or ch < 3:
        return False
    px = img.pixels
    if len(px) < w * h * ch:
        return False
    lumas = []
    cool = 0
    gx_c = 24
    gy_c = 12
    for gy in range(gy_c):
        py = min(h - 1, int((gy + 0.5) * h / gy_c))
        rb = py * w
        for gx in range(gx_c):
            pi = min(w - 1, int((gx + 0.5) * w / gx_c))
            base = (rb + pi) * ch
            r = float(px[base])
            g = float(px[base + 1])
            b = float(px[base + 2])
            lumas.append(0.2126 * r + 0.7152 * g + 0.0722 * b)
            if _is_cool_ox((r, g, b)):
                cool += 1
    n = len(lumas)
    mean_l = sum(lumas) / n
    var = sum((v - mean_l) * (v - mean_l) for v in lumas) / n
    return math.sqrt(max(0.0, var)) >= 0.02 and (cool / n) >= 0.01

def _trace_bluing_base_color(sock, visited, depth=0):
    if sock is None or depth > 12:
        return False, []
    if not sock.is_linked:
        try:
            c = sock.default_value
            return False, [(float(c[0]), float(c[1]), float(c[2]))]
        except (TypeError, ValueError, IndexError):
            return False, []
    fn = sock.links[0].from_node
    if fn.name in visited:
        return False, []
    visited.add(fn.name)
    bl = fn.bl_idname
    if bl == 'ShaderNodeValToRGB':
        cols = [(float(e.color[0]), float(e.color[1]), float(e.color[2])) for e in fn.color_ramp.elements]
        if len(cols) >= 3 and _max_col_diff(cols) >= 0.15 and any(_is_cool_ox(c) for c in cols):
            return True, cols
        return False, cols
    if bl == 'ShaderNodeTexImage':
        if fn.image is not None and _img_has_cool_ox(fn.image):
            return True, []
        return False, []
    if bl == 'ShaderNodeMix':
        try:
            dt = fn.data_type
        except AttributeError:
            dt = 'FLOAT'
        if dt != 'RGBA':
            return False, []
        all_cols = []
        for idx in (6, 7):
            if idx < len(fn.inputs):
                ok, sub = _trace_bluing_base_color(fn.inputs[idx], visited, depth + 1)
                all_cols.extend(sub)
                if ok:
                    return True, all_cols
        if any(_is_cool_ox(c) for c in all_cols) and _max_col_diff(all_cols) >= 0.12:
            return True, all_cols
        return False, all_cols
    if bl == 'ShaderNodeMixRGB':
        all_cols = []
        for idx in (1, 2):
            if idx < len(fn.inputs):
                ok, sub = _trace_bluing_base_color(fn.inputs[idx], visited, depth + 1)
                all_cols.extend(sub)
                if ok:
                    return True, all_cols
        if any(_is_cool_ox(c) for c in all_cols) and _max_col_diff(all_cols) >= 0.12:
            return True, all_cols
        return False, all_cols
    if bl == 'ShaderNodeHueSaturation':
        if 'Hue' in fn.inputs and fn.inputs['Hue'].is_linked:
            return True, []
        if 'Color' in fn.inputs:
            return _trace_bluing_base_color(fn.inputs['Color'], visited, depth + 1)
        return False, []
    if bl in ('ShaderNodeBrightContrast', 'ShaderNodeGamma'):
        if 'Color' in fn.inputs:
            return _trace_bluing_base_color(fn.inputs['Color'], visited, depth + 1)
        return False, []
    if bl in ('ShaderNodeAttribute', 'ShaderNodeVertexColor'):
        return True, []
    if bl == 'ShaderNodeRGB':
        try:
            c = fn.outputs[0].default_value
            return False, [(float(c[0]), float(c[1]), float(c[2]))]
        except (TypeError, ValueError, IndexError):
            return False, []
    if bl == 'ShaderNodeGroup':
        all_cols = []
        for inp in fn.inputs:
            if inp.type == 'RGBA' and inp.is_linked:
                ok, sub = _trace_bluing_base_color(inp, visited, depth + 1)
                all_cols.extend(sub)
                if ok:
                    return True, all_cols
        if fn.node_tree is not None:
            for gn in fn.node_tree.nodes:
                if gn.bl_idname == 'ShaderNodeValToRGB':
                    cols = [(float(e.color[0]), float(e.color[1]), float(e.color[2])) for e in gn.color_ramp.elements]
                    all_cols.extend(cols)
                    if len(cols) >= 3 and _max_col_diff(cols) >= 0.15 and any(_is_cool_ox(c) for c in cols):
                        return True, all_cols
                elif gn.bl_idname == 'ShaderNodeTexImage' and gn.image is not None:
                    if _img_has_cool_ox(gn.image):
                        return True, all_cols
                elif gn.bl_idname == 'ShaderNodeMix':
                    try:
                        gdt = gn.data_type
                    except AttributeError:
                        gdt = 'FLOAT'
                    if gdt == 'RGBA':
                        gcols = []
                        for idx in (6, 7):
                            if idx < len(gn.inputs) and not gn.inputs[idx].is_linked:
                                c = gn.inputs[idx].default_value
                                gcols.append((float(c[0]), float(c[1]), float(c[2])))
                        all_cols.extend(gcols)
                        if any(_is_cool_ox(c) for c in gcols) and _max_col_diff(gcols) >= 0.12:
                            return True, all_cols
                elif gn.bl_idname == 'ShaderNodeMixRGB':
                    gcols = []
                    for idx in (1, 2):
                        if idx < len(gn.inputs) and not gn.inputs[idx].is_linked:
                            c = gn.inputs[idx].default_value
                            gcols.append((float(c[0]), float(c[1]), float(c[2])))
                    all_cols.extend(gcols)
                    if any(_is_cool_ox(c) for c in gcols) and _max_col_diff(gcols) >= 0.12:
                        return True, all_cols
        return False, all_cols
    return False, []

def _mat_has_heat_bluing(mat):
    if mat is None or mat.node_tree is None:
        return False, False, []
    nt = mat.node_tree
    is_metal = False
    found_bluing = False
    cols = []
    for n in nt.nodes:
        if n.bl_idname == 'ShaderNodeBsdfPrincipled':
            m_sock = n.inputs['Metallic'] if 'Metallic' in n.inputs else None
            if m_sock is not None and (m_sock.is_linked or float(m_sock.default_value) >= 0.35):
                is_metal = True
                if 'Base Color' in n.inputs:
                    ok, sub = _trace_bluing_base_color(n.inputs['Base Color'], set(), 0)
                    cols.extend(sub)
                    if ok:
                        found_bluing = True
    return is_metal, found_bluing, cols

out = {}
for key, col_name in (
    ('argon', 'Station_Argon'),
    ('carbon', 'Station_Carbon'),
    ('hydrogen', 'Station_Hydrogen'),
    ('neon', 'Station_Neon'),
):
    col = bpy.data.collections.get(col_name)
    barrel_candidates = []
    zone_candidates = []
    if col is not None:
        for obj in col.all_objects:
            if obj.hide_render or obj.type != 'MESH' or obj.name in exclude_names:
                continue
            low = obj.name.lower()
            if any(w in low for w in skip_words):
                continue
            bmin, bmax = _obj_world_bbox(obj, dg)
            if bmax[2] < 0.05 or bmin[2] > 0.25:
                continue
            if any(w in low for w in barrel_words):
                barrel_candidates.append(obj)
            else:
                zone_candidates.append(obj)

    has_bluing = False
    metal_colors = set()
    metal_mats = []
    for group in (barrel_candidates, zone_candidates):
        if has_bluing:
            break
        for obj in group:
            for mat in obj.data.materials:
                is_m, blu, rgb_list = _mat_has_heat_bluing(mat)
                if is_m:
                    metal_mats.append(mat.name)
                    for rgb in rgb_list:
                        metal_colors.add((round(rgb[0], 3), round(rgb[1], 3), round(rgb[2], 3)))
                    if blu:
                        has_bluing = True
    has_cool_band = any(_is_cool_ox(c) for c in metal_colors)
    has_warm_band = any(_is_warm_ox(c) for c in metal_colors)
    if has_cool_band and has_warm_band:
        has_bluing = True
    out[key] = {
        'has_bluing': has_bluing,
        'metal_mats': sorted(set(metal_mats)),
        'metal_color_count': len(metal_colors),
    }

result = {'_payload': out}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    for el in STATION_ORDER:
        info = data[el]
        assert info["has_bluing"] is True, (
            f"Station {el} metallic barrel/stand lacks heat-bluing thermal oxidation shader: {info!r}"
        )


@pytest.mark.tier2
def test_t2_f09_set_material_on_missing_burner_object_returns_is_error(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F09 — set_material on a nonexistent burner object returns an MCP error without altering Carbon_Burner_Base."""
    _ = mutable_lab_scene
    mat_code = (
        "import bpy\n"
        "o = bpy.data.objects.get('Carbon_Burner_Base')\n"
        "mats = [m.name if m else None for m in o.data.materials] if o and o.data else []\n"
        "result = {'_payload': {'exists': o is not None, 'mats': mats}}\n"
    )
    before = _exec_bpy(mcp_stdio_client, mat_code)
    assert before["exists"] is True

    resp = mcp_stdio_client.call_tool_raw(
        "set_material",
        {
            "object_name": "Nonexistent_Burner_Base_XYZ",
            "material_name": "E2E_Ghost_Mat",
            "base_color": [0.2, 0.2, 0.2, 1.0],
        },
        timeout=20.0,
    )
    assert is_mcp_error_result(resp), f"set_material on missing object must error: {resp!r}"

    after = _exec_bpy(mcp_stdio_client, mat_code)
    assert after["exists"] is True
    assert after["mats"] == before["mats"], (
        f"Carbon_Burner_Base materials changed unexpectedly: {before['mats']} -> {after['mats']}"
    )
    mcp_stdio_client.assert_clean_stdout()


# =============================================================================
# Feature F10: Plucker/Geissler Glass Discharge Tubes & Brass HV Sockets (5 Tests)
# =============================================================================


@pytest.mark.tier2
def test_t2_f10_unlit_neon_tube_remains_clear_refractive_glass_not_opaque_black(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F10 — In triptych_unlit_neon preset, Neon_Tube_Glass stays visible clear borosilicate (IOR ~1.47) while Neon_Plasma_Core is extinguished."""
    mutable_lab_scene.rebuild("triptych_unlit_neon")
    code = (
        "import bpy, mathutils\n"
        + _EMISSION_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
glass = bpy.data.objects.get('Neon_Tube_Glass')
core = bpy.data.objects.get('Neon_Plasma_Core')
glass_info = {'exists': glass is not None, 'hide_render': True, 'verts': 0, 'scale_ok': False, 'refractive': False, 'details': []}
if glass is not None:
    ev = glass.evaluated_get(dg)
    glass_info['hide_render'] = bool(glass.hide_render)
    glass_info['verts'] = len(ev.data.vertices) if ev.type == 'MESH' and ev.data is not None else 0
    glass_info['scale_ok'] = all(abs(float(s)) > 1e-4 for s in glass.scale)
    for mat in glass.data.materials:
        if mat is None or mat.node_tree is None:
            continue
        for node in mat.node_tree.nodes:
            bl = node.bl_idname
            if bl == 'ShaderNodeBsdfGlass':
                ior = float(node.inputs['IOR'].default_value) if 'IOR' in node.inputs else 1.45
                rough = float(node.inputs['Roughness'].default_value) if 'Roughness' in node.inputs else 0.0
                c = node.inputs['Color'].default_value if 'Color' in node.inputs else (1, 1, 1, 1)
                rgb = [float(c[0]), float(c[1]), float(c[2])]
                glass_info['details'].append({'type': bl, 'ior': ior, 'rough': rough, 'rgb': rgb, 'trans': 1.0})
                if 1.40 <= ior <= 1.55 and rough <= 0.15 and max(rgb) >= 0.70 and (sum(rgb) / 3.0) >= 0.65:
                    glass_info['refractive'] = True
            elif bl == 'ShaderNodeBsdfPrincipled':
                tr_sock = node.inputs['Transmission Weight'] if 'Transmission Weight' in node.inputs else (node.inputs['Transmission'] if 'Transmission' in node.inputs else None)
                tr = float(tr_sock.default_value) if tr_sock is not None and not tr_sock.is_linked else 0.0
                ior = float(node.inputs['IOR'].default_value) if 'IOR' in node.inputs else 1.45
                rough = float(node.inputs['Roughness'].default_value) if 'Roughness' in node.inputs else 0.5
                c = node.inputs['Base Color'].default_value if 'Base Color' in node.inputs else (1, 1, 1, 1)
                rgb = [float(c[0]), float(c[1]), float(c[2])]
                glass_info['details'].append({'type': bl, 'ior': ior, 'rough': rough, 'rgb': rgb, 'trans': tr})
                if tr >= 0.70 and 1.40 <= ior <= 1.55 and rough <= 0.15 and max(rgb) >= 0.70 and (sum(rgb) / 3.0) >= 0.65:
                    glass_info['refractive'] = True

result = {'_payload': {'glass': glass_info, 'core': _object_emission_state(core, dg)}}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    g = data["glass"]
    assert g["exists"] is True, "Neon_Tube_Glass missing"
    assert g["hide_render"] is False, "Neon_Tube_Glass must remain visible when Neon is unlit"
    assert g["scale_ok"] is True and g["verts"] > 50, f"Neon_Tube_Glass geometry degenerate: {g!r}"
    assert g["refractive"] is True, (
        f"Neon_Tube_Glass must be clear refractive borosilicate (IOR ~1.47, bright clear tint), got: {g['details']!r}"
    )
    assert data["core"]["is_active"] is False, (
        f"Neon_Plasma_Core should be unlit in triptych_unlit_neon preset: {data['core']!r}"
    )


@pytest.mark.tier2
def test_t2_f10_plasma_core_contained_strictly_inside_glass_tube_bounds(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F10 — Argon and Neon plasma cores are concentric and contained inside their enclosing glass tubes."""
    _ = built_lab_scene
    code = (
        "import bpy, mathutils\n"
        + _TIGHT_BBOX_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
out = {}
for key, gname, pname in (
    ('argon', 'Argon_Tube_Glass', 'Argon_Plasma_Core'),
    ('neon', 'Neon_Tube_Glass', 'Neon_Plasma_Core'),
):
    g = bpy.data.objects.get(gname)
    p = bpy.data.objects.get(pname)
    if g is None or p is None:
        out[key] = {'present': False}
        continue
    gmin, gmax = _obj_world_bbox(g, dg)
    pmin, pmax = _obj_world_bbox(p, dg)
    out[key] = {'present': True, 'gmin': gmin, 'gmax': gmax, 'pmin': pmin, 'pmax': pmax}
result = {'_payload': out}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    for key in ("argon", "neon"):
        info = data[key]
        assert info["present"] is True, f"{key} tube glass or plasma core missing"
        gmin, gmax = info["gmin"], info["gmax"]
        pmin, pmax = info["pmin"], info["pmax"]
        assert (pmax[2] - pmin[2]) >= 0.05, f"{key} plasma core height too small: {pmax[2] - pmin[2]:.4f}"
        assert pmin[0] >= gmin[0] - 0.003 and pmax[0] <= gmax[0] + 0.003, (
            f"{key} plasma X [{pmin[0]:.4f}, {pmax[0]:.4f}] escapes glass [{gmin[0]:.4f}, {gmax[0]:.4f}]"
        )
        assert pmin[1] >= gmin[1] - 0.003 and pmax[1] <= gmax[1] + 0.003, (
            f"{key} plasma Y [{pmin[1]:.4f}, {pmax[1]:.4f}] escapes glass [{gmin[1]:.4f}, {gmax[1]:.4f}]"
        )
        assert pmin[2] >= gmin[2] - 0.005 and pmax[2] <= gmax[2] + 0.005, (
            f"{key} plasma Z [{pmin[2]:.4f}, {pmax[2]:.4f}] escapes glass [{gmin[2]:.4f}, {gmax[2]:.4f}]"
        )
        g_cx = 0.5 * (gmin[0] + gmax[0])
        g_cy = 0.5 * (gmin[1] + gmax[1])
        p_cx = 0.5 * (pmin[0] + pmax[0])
        p_cy = 0.5 * (pmin[1] + pmax[1])
        assert abs(p_cx - g_cx) <= 0.015 and abs(p_cy - g_cy) <= 0.015, (
            f"{key} plasma core not concentric with glass tube: delta=({p_cx - g_cx:.4f}, {p_cy - g_cy:.4f})"
        )
        assert (pmax[0] - pmin[0]) <= (gmax[0] - gmin[0]) + 0.002
        assert (pmax[1] - pmin[1]) <= (gmax[1] - gmin[1]) + 0.002


@pytest.mark.tier2
def test_t2_f10_discharge_tube_glass_no_degenerate_zero_thickness(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F10 — Argon and Neon Plucker glass tubes have finite double-wall thickness (never zero-thickness shell or NaN mesh)."""
    _ = built_lab_scene
    code = """
import bpy, math, mathutils
dg = bpy.context.evaluated_depsgraph_get()
out = {}
for key, gname in (('argon', 'Argon_Tube_Glass'), ('neon', 'Neon_Tube_Glass')):
    obj = bpy.data.objects.get(gname)
    if obj is None or obj.type != 'MESH':
        out[key] = {'exists': False}
        continue
    solidify_th = 0.0
    for mod in obj.modifiers:
        if mod.type == 'SOLIDIFY' and mod.show_render:
            solidify_th = max(solidify_th, abs(float(mod.thickness)))
    ev = obj.evaluated_get(dg)
    mw = ev.matrix_world
    verts = ev.data.vertices
    n = len(verts)
    nan_count = 0
    pts = []
    step = max(1, n // 30000)
    for idx in range(0, n, step):
        co = mw @ verts[idx].co
        if not (math.isfinite(co.x) and math.isfinite(co.y) and math.isfinite(co.z)):
            nan_count += 1
            continue
        pts.append((float(co.x), float(co.y), float(co.z)))
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    z_min = min(zs) if zs else 0.0
    z_max = max(zs) if zs else 0.0
    height = z_max - z_min
    cx = 0.5 * (min(xs) + max(xs)) if xs else 0.0
    cy = 0.5 * (min(ys) + max(ys)) if ys else 0.0
    band_lo = z_min + 0.30 * height
    band_hi = z_min + 0.70 * height
    slices = {}
    for x, y, z in pts:
        if band_lo <= z <= band_hi:
            sidx = int((z - band_lo) / 0.005)
            r = math.hypot(x - cx, y - cy)
            if sidx not in slices:
                slices[sidx] = [r, r]
            else:
                if r < slices[sidx][0]:
                    slices[sidx][0] = r
                if r > slices[sidx][1]:
                    slices[sidx][1] = r
    thick_slices = 0
    for rmin, rmax in slices.values():
        if (rmax - rmin) >= 0.0004 and rmin >= 0.001:
            thick_slices += 1
    out[key] = {
        'exists': True,
        'vcount': n,
        'nan_count': nan_count,
        'height': float(height),
        'solidify_th': float(solidify_th),
        'thick_slices': int(thick_slices),
        'slice_count': len(slices),
    }
result = {'_payload': out}
"""
    data = _exec_bpy(mcp_stdio_client, code)
    for key in ("argon", "neon"):
        info = data[key]
        assert info["exists"] is True, f"{key} glass tube missing"
        assert info["vcount"] >= 100, f"{key} glass tube vertex count too low: {info['vcount']}"
        assert info["nan_count"] == 0, f"{key} glass tube has NaN/Inf vertices"
        assert info["height"] >= 0.10, f"{key} glass tube height too short: {info['height']:.4f}"
        assert info["solidify_th"] >= 0.0005 or info["thick_slices"] >= 2, (
            f"{key} glass tube appears single-walled / zero-thickness: {info!r}"
        )


@pytest.mark.tier2
def test_t2_f10_hv_cables_do_not_cross_between_left_and_right_stations(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F10 — HV leads stay strictly on their own side (Argon < Carbon X, Neon > Hydrogen X) and above the benchtop."""
    _ = built_lab_scene
    code = (
        "import bpy, mathutils\n"
        + _TIGHT_BBOX_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
bench = bpy.data.objects.get('Bench_Top')
_, bench_max = _obj_world_bbox(bench, dg) if bench is not None else ([0,0,0],[0,0,0])

kw = ('cable', 'wire', 'lead', 'cord')
exclude = (
    'PSU_Argon_G5000', 'PSU_Neon_G5000', 'PSU_Argon_Toggle', 'PSU_Neon_Toggle',
    'PSU_Argon_Jewel', 'PSU_Neon_Jewel', 'Argon_Tube_Glass', 'Neon_Tube_Glass',
    'Argon_Plasma_Core', 'Neon_Plasma_Core',
)
non_cable_words = (
    'socket', 'insulator', 'chassis', 'box', 'plaque', 'stand', 'adapter',
    'collar', 'nut', 'screw', 'dial', 'toggle', 'jewel', 'louver', 'finial',
    'boot', 'clip', 'ring', 'rim', 'base', 'barrel',
)
leads = []
seen = set()
for cname in ('Station_Argon', 'Station_Neon', 'HV_Power_Supplies'):
    col = bpy.data.collections.get(cname)
    if col is None:
        continue
    for obj in col.all_objects:
        if obj.name in seen or obj.hide_render or obj.type not in ('MESH', 'CURVE'):
            continue
        if obj.name in exclude:
            continue
        seen.add(obj.name)
        bmin, bmax = _obj_world_bbox(obj, dg)
        low = obj.name.lower()
        is_kw = any(w in low for w in kw)
        if not is_kw and any(w in low for w in non_cable_words):
            continue
        spans_left = (bmin[0] < -0.62 and bmax[0] > -0.60 and (bmax[0] - bmin[0]) >= 0.08)
        spans_right = (bmax[0] > 0.62 and bmin[0] < 0.60 and (bmax[0] - bmin[0]) >= 0.08)
        if is_kw or obj.type == 'CURVE' or spans_left or spans_right:
            leads.append({
                'name': obj.name,
                'x_min': float(bmin[0]),
                'x_max': float(bmax[0]),
                'x_center': float(0.5 * (bmin[0] + bmax[0])),
                'z_min': float(bmin[2]),
            })

result = {'_payload': {'bench_z_top': float(bench_max[2]), 'leads': leads}}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    z_top = float(data["bench_z_top"])
    left_leads = [c for c in data["leads"] if c["x_center"] < 0.0]
    right_leads = [c for c in data["leads"] if c["x_center"] > 0.0]
    assert len(left_leads) >= 1, f"No Argon-side HV leads found: {data['leads']}"
    assert len(right_leads) >= 1, f"No Neon-side HV leads found: {data['leads']}"

    for c in left_leads:
        assert c["x_max"] < STATION_X["carbon"], (
            f"Left HV lead {c['name']} crosses into Carbon station: x_max={c['x_max']:.4f}"
        )
        assert c["z_min"] >= z_top - 0.01, f"Left HV lead {c['name']} clips below bench: {c}"

    for c in right_leads:
        assert c["x_min"] > STATION_X["hydrogen"], (
            f"Right HV lead {c['name']} crosses into Hydrogen station: x_min={c['x_min']:.4f}"
        )
        assert c["z_min"] >= z_top - 0.01, f"Right HV lead {c['name']} clips below bench: {c}"


@pytest.mark.tier2
def test_t2_f10_unlit_argon_and_neon_zero_emission_in_all_off_preset(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F10 — In all_off preset, Argon/Neon plasmas, station lights, and Carbon/Hydrogen flames are extinguished while glass tubes remain visible."""
    mutable_lab_scene.rebuild("all_off")
    code = (
        "import bpy, mathutils\n"
        + _EMISSION_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
objs = {}
for name in (
    'Argon_Plasma_Core',
    'Neon_Plasma_Core',
    'Carbon_Flame_Cone',
    'Carbon_Flame_Plume',
    'Hydrogen_Flame_Plume',
    'Hydrogen_Flame_Vortex',
):
    objs[name] = _object_emission_state(bpy.data.objects.get(name), dg)

glass = {}
for gname in ('Argon_Tube_Glass', 'Neon_Tube_Glass'):
    g = bpy.data.objects.get(gname)
    glass[gname] = {'exists': g is not None, 'hide_render': bool(g.hide_render) if g is not None else True}

lights = {}
for col_name in ('Station_Argon', 'Station_Neon'):
    col = bpy.data.collections.get(col_name)
    col_lights = []
    if col is not None:
        for o in col.all_objects:
            if o.type == 'LIGHT':
                col_lights.append({'name': o.name, 'hide_render': bool(o.hide_render), 'energy': float(o.data.energy)})
    lights[col_name] = col_lights

result = {'_payload': {'objs': objs, 'glass': glass, 'lights': lights}}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    for name in (
        "Argon_Plasma_Core",
        "Neon_Plasma_Core",
        "Carbon_Flame_Cone",
        "Carbon_Flame_Plume",
        "Hydrogen_Flame_Plume",
        "Hydrogen_Flame_Vortex",
    ):
        st = data["objs"][name]
        assert st["exists"] is True, f"Canonical VFX object {name} missing in all_off preset"
        assert st["is_active"] is False, f"{name} remained active in all_off preset: {st!r}"

    for gname in ("Argon_Tube_Glass", "Neon_Tube_Glass"):
        assert data["glass"][gname]["exists"] is True
        assert data["glass"][gname]["hide_render"] is False, (
            f"{gname} must stay visible in all_off preset"
        )

    for col_name, col_lights in data["lights"].items():
        for lt in col_lights:
            assert lt["hide_render"] is True or lt["energy"] <= 1e-3, (
                f"{col_name} light {lt['name']} stayed lit in all_off preset: {lt!r}"
            )


# =============================================================================
# Feature F11: Dual Mirrored CENTRAL SCIENTIFIC CO. MODEL G-5000 HV PSUs (6 Tests)
# =============================================================================


@pytest.mark.tier2
def test_t2_f11_insulator_mirroring_prevents_crossed_hv_leads(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F11 — Top porcelain insulators are horizontally mirrored (taller maroon inward, shorter white outward) on left and right G-5000 PSUs."""
    _ = built_lab_scene
    code = (
        "import bpy, mathutils\n"
        + _TIGHT_BBOX_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()

def _mat_tint(mat):
    if mat is None:
        return None
    if mat.node_tree is not None:
        for n in mat.node_tree.nodes:
            if n.bl_idname == 'ShaderNodeBsdfPrincipled' and 'Base Color' in n.inputs:
                c = n.inputs['Base Color'].default_value
                return (float(c[0]), float(c[1]), float(c[2]))
    c = mat.diffuse_color
    return (float(c[0]), float(c[1]), float(c[2]))

def _classify_color(name_low, rgb):
    if any(w in name_low for w in ('maroon', 'brown', 'red', 'dark', 'inner', 'tall')):
        return 'maroon'
    if any(w in name_low for w in ('white', 'ivory', 'cream', 'outer', 'short')):
        return 'white'
    if rgb is not None:
        r, g, b = rgb
        luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
        if luma >= 0.45 and abs(r - b) < 0.25:
            return 'white'
        if r > g * 1.15 and r > b * 1.15 and luma < 0.55:
            return 'maroon'
    return 'unknown'

def _find_side_insulators(side_sign, psu_name):
    psu = bpy.data.objects.get(psu_name)
    if psu is None:
        return {'found': False}
    pmin, pmax = _obj_world_bbox(psu, dg)
    pcx = 0.5 * (pmin[0] + pmax[0])
    # Strategy A: separate insulator objects in HV_Power_Supplies
    col = bpy.data.collections.get('HV_Power_Supplies')
    ins_words = ('insulator', 'porcelain', 'ceramic', 'shed', 'bushing', 'finial', 'terminal')
    skip_words = ('cable', 'wire', 'lead', 'cord', 'toggle', 'jewel', 'dial', 'plaque', 'label', 'knob', 'screw', 'louver')
    buckets = {'white': [], 'maroon': [], 'other': []}
    if col is not None:
        for obj in col.all_objects:
            if obj.hide_render or obj.type != 'MESH' or obj.name == psu_name:
                continue
            bmin, bmax = _obj_world_bbox(obj, dg)
            cx = 0.5 * (bmin[0] + bmax[0])
            if (cx < 0.0) != (side_sign < 0):
                continue
            if abs(cx - pcx) > 0.28:
                continue
            low = obj.name.lower()
            if any(w in low for w in skip_words):
                continue
            if any(w in low for w in ins_words) or bmax[2] > pmax[2] - 0.02:
                rgb = None
                for mat in obj.data.materials:
                    t = _mat_tint(mat)
                    if t is not None:
                        rgb = t
                        break
                cls = _classify_color(low, rgb)
                rec = {'name': obj.name, 'cx': cx, 'z_min': bmin[2], 'z_max': bmax[2], 'rgb': rgb}
                buckets[cls if cls in ('white', 'maroon') else 'other'].append(rec)

    if buckets['white'] and buckets['maroon']:
        w_cx = sum(r['cx'] for r in buckets['white']) / len(buckets['white'])
        w_z = max(r['z_max'] for r in buckets['white'])
        m_cx = sum(r['cx'] for r in buckets['maroon']) / len(buckets['maroon'])
        m_z = max(r['z_max'] for r in buckets['maroon'])
        return {'found': True, 'strategy': 'objects_colored', 'white_x': w_cx, 'white_z_max': w_z, 'maroon_x': m_cx, 'maroon_z_max': m_z}

    all_sep = buckets['white'] + buckets['maroon'] + buckets['other']
    if len(all_sep) >= 2:
        # Cluster into two X groups (left vs right relative to median X)
        xs = sorted(r['cx'] for r in all_sep)
        mid_x = 0.5 * (xs[0] + xs[-1])
        g1 = [r for r in all_sep if r['cx'] <= mid_x]
        g2 = [r for r in all_sep if r['cx'] > mid_x]
        if g1 and g2:
            z1 = max(r['z_max'] for r in g1)
            z2 = max(r['z_max'] for r in g2)
            x1 = sum(r['cx'] for r in g1) / len(g1)
            x2 = sum(r['cx'] for r in g2) / len(g2)
            if z1 >= z2:
                return {'found': True, 'strategy': 'objects_height', 'maroon_x': x1, 'maroon_z_max': z1, 'white_x': x2, 'white_z_max': z2}
            return {'found': True, 'strategy': 'objects_height', 'maroon_x': x2, 'maroon_z_max': z2, 'white_x': x1, 'white_z_max': z1}

    # Strategy B: insulators merged inside PSU mesh — inspect top polygons grouped by material or X
    ev = psu.evaluated_get(dg)
    mw = ev.matrix_world
    if ev.type == 'MESH' and ev.data is not None and len(ev.data.polygons) > 0:
        polys = ev.data.polygons
        mats = ev.data.materials
        z_thresh = pmin[2] + 0.65 * (pmax[2] - pmin[2])
        w_xs, w_zs, m_xs, m_zs = [], [], [], []
        top_pts = []
        pstep = max(1, len(polys) // 20000)
        for idx in range(0, len(polys), pstep):
            poly = polys[idx]
            wc = mw @ poly.center
            if float(wc.z) < z_thresh:
                continue
            top_pts.append((float(wc.x), float(wc.z)))
            mat = mats[poly.material_index] if poly.material_index < len(mats) else None
            mname = mat.name.lower() if mat is not None else ''
            cls = _classify_color(mname, _mat_tint(mat))
            if cls == 'white':
                w_xs.append(float(wc.x))
                w_zs.append(float(wc.z))
            elif cls == 'maroon':
                m_xs.append(float(wc.x))
                m_zs.append(float(wc.z))
        if w_xs and m_xs:
            return {
                'found': True,
                'strategy': 'merged_materials',
                'white_x': sum(w_xs) / len(w_xs),
                'white_z_max': max(w_zs),
                'maroon_x': sum(m_xs) / len(m_xs),
                'maroon_z_max': max(m_zs),
            }
        if len(top_pts) >= 4:
            xs = sorted(p[0] for p in top_pts)
            mid_x = 0.5 * (xs[0] + xs[-1])
            g1 = [p for p in top_pts if p[0] <= mid_x]
            g2 = [p for p in top_pts if p[0] > mid_x]
            if g1 and g2:
                z1 = max(p[1] for p in g1)
                z2 = max(p[1] for p in g2)
                x1 = sum(p[0] for p in g1) / len(g1)
                x2 = sum(p[0] for p in g2) / len(g2)
                if z1 >= z2:
                    return {'found': True, 'strategy': 'merged_height', 'maroon_x': x1, 'maroon_z_max': z1, 'white_x': x2, 'white_z_max': z2}
                return {'found': True, 'strategy': 'merged_height', 'maroon_x': x2, 'maroon_z_max': z2, 'white_x': x1, 'white_z_max': z1}
    return {'found': False}

result = {'_payload': {
    'left': _find_side_insulators(-1, 'PSU_Argon_G5000'),
    'right': _find_side_insulators(1, 'PSU_Neon_G5000'),
}}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    left = data["left"]
    right = data["right"]
    assert left.get("found") is True, f"Could not resolve top insulators on Left PSU: {left!r}"
    assert right.get("found") is True, f"Could not resolve top insulators on Right PSU: {right!r}"

    # Left PSU: maroon inward (+X), white outward (-X)
    assert PSU_SPECS["argon"]["maroon_insulator_side"] == "+X"
    assert left["maroon_x"] > left["white_x"], (
        f"Left PSU insulators not oriented with tall maroon inward (+X): {left!r}"
    )
    # Right PSU: maroon inward (-X), white outward (+X)
    assert PSU_SPECS["neon"]["maroon_insulator_side"] == "-X"
    assert right["maroon_x"] < right["white_x"], (
        f"Right PSU insulators not horizontally mirrored (tall maroon must be inward -X): {right!r}"
    )
    # Horizontal mirror symmetry
    assert abs(abs(left["maroon_x"]) - abs(right["maroon_x"])) <= 0.06, (
        f"Maroon insulators not horizontally mirrored: left={left['maroon_x']:.4f}, right={right['maroon_x']:.4f}"
    )
    assert abs(abs(left["white_x"]) - abs(right["white_x"])) <= 0.06, (
        f"White insulators not horizontally mirrored: left={left['white_x']:.4f}, right={right['white_x']:.4f}"
    )
    # Taller maroon than shorter white on both sides
    assert left["maroon_z_max"] > left["white_z_max"] + 0.005, (
        f"Left maroon insulator not taller than white: {left!r}"
    )
    assert right["maroon_z_max"] > right["white_z_max"] + 0.005, (
        f"Right maroon insulator not taller than white: {right!r}"
    )


@pytest.mark.tier2
def test_t2_f11_psu_off_state_dark_jewel_and_toggle_down(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F11 — Switching from full_lit to all_off extinguishes both PSU jewels and flips both toggle handles by >= 15 deg."""
    snap_code = (
        "import bpy, mathutils\n"
        + _EMISSION_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
out = {}
for side, tname, jname in (
    ('argon', 'PSU_Argon_Toggle', 'PSU_Argon_Jewel'),
    ('neon', 'PSU_Neon_Toggle', 'PSU_Neon_Jewel'),
):
    t = bpy.data.objects.get(tname)
    j = bpy.data.objects.get(jname)
    tq = t.evaluated_get(dg).matrix_world.to_quaternion() if t is not None else None
    out[side] = {
        'toggle_exists': t is not None,
        'toggle_quat': [float(tq.w), float(tq.x), float(tq.y), float(tq.z)] if tq is not None else None,
        'jewel': _object_emission_state(j, dg),
    }
result = {'_payload': out}
"""
    )
    on_state = _exec_bpy(mcp_stdio_client, snap_code)
    mutable_lab_scene.rebuild("all_off")
    off_state = _exec_bpy(mcp_stdio_client, snap_code)

    for side in ("argon", "neon"):
        assert on_state[side]["toggle_exists"] is True and off_state[side]["toggle_exists"] is True
        on_em = float(on_state[side]["jewel"]["effective_emission"])
        off_em = float(off_state[side]["jewel"]["effective_emission"])
        assert on_em > 0.1, f"{side} PSU jewel not lit in full_lit preset: {on_state[side]}"
        assert off_em <= 0.05 and off_em < on_em * 0.25, (
            f"{side} PSU jewel failed to go dark in all_off: on={on_em:.4f}, off={off_em:.4f}"
        )
        angle = _quat_delta_host_deg(on_state[side]["toggle_quat"], off_state[side]["toggle_quat"])
        assert angle >= 15.0, (
            f"{side} PSU toggle handle did not change angle between ON and OFF: delta={angle:.2f} deg"
        )


@pytest.mark.tier2
def test_t2_f11_triptych_unlit_neon_keeps_neon_psu_off_while_argon_psu_on(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F11 — triptych_unlit_neon keeps Argon/Carbon/Hydrogen active with Left PSU ON, while Neon plasma and Right PSU remain OFF."""
    toggle_snap_code = (
        "import bpy, mathutils\n"
        "dg = bpy.context.evaluated_depsgraph_get()\n"
        "at = bpy.data.objects.get('PSU_Argon_Toggle')\n"
        "nt = bpy.data.objects.get('PSU_Neon_Toggle')\n"
        "aq = at.evaluated_get(dg).matrix_world.to_quaternion() if at is not None else None\n"
        "nq = nt.evaluated_get(dg).matrix_world.to_quaternion() if nt is not None else None\n"
        "result = {'_payload': {\n"
        "    'argon_toggle_q': [float(aq.w), float(aq.x), float(aq.y), float(aq.z)] if aq else None,\n"
        "    'neon_toggle_q': [float(nq.w), float(nq.x), float(nq.y), float(nq.z)] if nq else None,\n"
        "}}\n"
    )
    before_toggles = _exec_bpy(mcp_stdio_client, toggle_snap_code)
    assert before_toggles["argon_toggle_q"] is not None and before_toggles["neon_toggle_q"] is not None, (
        f"PSU toggle objects missing in full_lit baseline: {before_toggles!r}"
    )

    mutable_lab_scene.rebuild("triptych_unlit_neon")
    code = (
        "import bpy, mathutils\n"
        + _EMISSION_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
at = bpy.data.objects.get('PSU_Argon_Toggle')
nt = bpy.data.objects.get('PSU_Neon_Toggle')
aq = at.evaluated_get(dg).matrix_world.to_quaternion() if at is not None else None
nq = nt.evaluated_get(dg).matrix_world.to_quaternion() if nt is not None else None
result = {'_payload': {
    'argon_core': _object_emission_state(bpy.data.objects.get('Argon_Plasma_Core'), dg),
    'argon_jewel': _object_emission_state(bpy.data.objects.get('PSU_Argon_Jewel'), dg),
    'neon_core': _object_emission_state(bpy.data.objects.get('Neon_Plasma_Core'), dg),
    'neon_jewel': _object_emission_state(bpy.data.objects.get('PSU_Neon_Jewel'), dg),
    'carbon_plume': _object_emission_state(bpy.data.objects.get('Carbon_Flame_Plume'), dg),
    'hydrogen_plume': _object_emission_state(bpy.data.objects.get('Hydrogen_Flame_Plume'), dg),
    'argon_toggle_q': [float(aq.w), float(aq.x), float(aq.y), float(aq.z)] if aq else None,
    'neon_toggle_q': [float(nq.w), float(nq.x), float(nq.y), float(nq.z)] if nq else None,
}}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    assert data["argon_core"]["is_active"] is True and data["argon_core"]["effective_emission"] > 0.1
    assert data["argon_jewel"]["effective_emission"] > 0.1
    assert data["neon_core"]["is_active"] is False
    ne_em = float(data["neon_jewel"]["effective_emission"])
    ar_em = float(data["argon_jewel"]["effective_emission"])
    assert ne_em <= 0.05 and ne_em < ar_em * 0.25, (
        f"Right PSU jewel stayed lit in triptych_unlit_neon: neon={ne_em:.4f}, argon={ar_em:.4f}"
    )
    assert data["argon_toggle_q"] is not None and data["neon_toggle_q"] is not None
    argon_delta = _quat_delta_host_deg(before_toggles["argon_toggle_q"], data["argon_toggle_q"])
    neon_delta = _quat_delta_host_deg(before_toggles["neon_toggle_q"], data["neon_toggle_q"])
    assert argon_delta <= 2.0, (
        f"PSU_Argon_Toggle should stay ON in triptych_unlit_neon, but rotated by {argon_delta:.2f} deg"
    )
    assert neon_delta >= 15.0, (
        f"PSU_Neon_Toggle should flip OFF in triptych_unlit_neon (>= 15 deg), got {neon_delta:.2f} deg"
    )
    assert data["carbon_plume"]["is_active"] is True
    assert data["hydrogen_plume"]["is_active"] is True


@pytest.mark.tier2
def test_t2_f11_argon_solo_preset_keeps_right_psu_and_burners_off(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F11 — argon_solo preset activates only Argon + Left PSU while Right PSU and Carbon/Hydrogen burners remain off."""
    mutable_lab_scene.rebuild("argon_solo")
    code = (
        "import bpy, mathutils\n"
        + _EMISSION_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
names = (
    'Argon_Plasma_Core',
    'PSU_Argon_Jewel',
    'Neon_Plasma_Core',
    'PSU_Neon_Jewel',
    'Carbon_Flame_Cone',
    'Carbon_Flame_Plume',
    'Hydrogen_Flame_Plume',
    'Hydrogen_Flame_Vortex',
)
result = {'_payload': {n: _object_emission_state(bpy.data.objects.get(n), dg) for n in names}}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    assert data["Argon_Plasma_Core"]["is_active"] is True
    assert float(data["PSU_Argon_Jewel"]["effective_emission"]) > 0.1
    assert data["Neon_Plasma_Core"]["is_active"] is False
    assert float(data["PSU_Neon_Jewel"]["effective_emission"]) <= 0.05
    assert data["Carbon_Flame_Cone"]["is_active"] is False
    assert data["Carbon_Flame_Plume"]["is_active"] is False
    assert data["Hydrogen_Flame_Plume"]["is_active"] is False
    assert data["Hydrogen_Flame_Vortex"]["is_active"] is False


@pytest.mark.tier2
def test_t2_f11_psu_plaques_not_identical_copy_pasted_texture(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F11 — Left (CH. 1 ARGON) and Right (CH. 4 NEON) G-5000 front plaques carry distinct non-blank DANGER textures or inscriptions."""
    _ = built_lab_scene
    code = (
        "import bpy, math, mathutils\n"
        + _TIGHT_BBOX_DEFS
        + _IMAGE_SAMPLE_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
col = bpy.data.collections.get('HV_Power_Supplies')
left_imgs = {}
right_imgs = {}
left_fonts = []
right_fonts = []
if col is not None:
    for obj in col.all_objects:
        if obj.hide_render:
            continue
        bmin, bmax = _obj_world_bbox(obj, dg)
        cx = 0.5 * (bmin[0] + bmax[0])
        is_left = cx < 0.0
        if obj.type == 'FONT' and obj.data is not None:
            txt = str(obj.data.body)
            if is_left:
                left_fonts.append(txt)
            else:
                right_fonts.append(txt)
        if obj.type == 'MESH' and obj.data is not None:
            for mat in obj.data.materials:
                if mat is None or mat.node_tree is None:
                    continue
                for n in mat.node_tree.nodes:
                    if n.bl_idname == 'ShaderNodeTexImage' and n.image is not None:
                        img = n.image
                        if int(img.size[0]) >= 128 and int(img.size[1]) >= 64:
                            target = left_imgs if is_left else right_imgs
                            if img.name not in target:
                                s = _sample_image_grid(img, 48, 24)
                                if s is not None:
                                    target[img.name] = s

result = {'_payload': {
    'left_imgs': list(left_imgs.values()),
    'right_imgs': list(right_imgs.values()),
    'left_fonts': left_fonts,
    'right_fonts': right_fonts,
}}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    left_imgs = data["left_imgs"]
    right_imgs = data["right_imgs"]
    left_fonts = " ".join(data["left_fonts"])
    right_fonts = " ".join(data["right_fonts"])

    if left_imgs and right_imgs:
        # Pick the primary plaque texture (prefer one with red DANGER band)
        l_plaque = max(left_imgs, key=lambda x: (x["red_ratio"], x["width"] * x["height"]))
        r_plaque = max(right_imgs, key=lambda x: (x["red_ratio"], x["width"] * x["height"]))
        assert l_plaque["name"] != r_plaque["name"], (
            f"Left and right PSUs share identical plaque datablock {l_plaque['name']!r}"
        )
        assert l_plaque["std_luma"] >= 0.04 and r_plaque["std_luma"] >= 0.04, (
            f"PSU plaque texture appears blank: left_std={l_plaque['std_luma']:.4f}, right_std={r_plaque['std_luma']:.4f}"
        )
        assert l_plaque["red_ratio"] >= 0.01 and r_plaque["red_ratio"] >= 0.01, (
            f"PSU plaque textures missing red DANGER header band: left={l_plaque['red_ratio']:.4f}, right={r_plaque['red_ratio']:.4f}"
        )
        mad = _grid_mad(l_plaque["grid_luma"], r_plaque["grid_luma"])
        assert mad > 0.002, (
            f"Argon and Neon PSU plaque textures are pixel-identical copy-paste (MAD={mad:.6f})"
        )
    else:
        assert left_fonts.strip() and right_fonts.strip(), (
            f"Neither plaque image textures nor FONT inscriptions found on G-5000 PSUs: {data!r}"
        )
        assert left_fonts != right_fonts, "Left and right PSU FONT inscriptions are identical"


@pytest.mark.tier2
def test_t2_f11_psu_flanks_do_not_collide_with_outer_discharge_tubes(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F11 — Flanking Left/Right G-5000 PSU chassis sit near X=+/-0.84, rest on benchtop, and never collide with Argon/Neon tubes or stands."""
    _ = built_lab_scene
    code = (
        "import bpy, mathutils\n"
        + _TIGHT_BBOX_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
bench = bpy.data.objects.get('Bench_Top')
_, bench_max = _obj_world_bbox(bench, dg) if bench is not None else ([0,0,0],[0,0,0])
cable_words = ('cable', 'wire', 'lead', 'cord', 'spark', 'arc')

def _station_stand_x(col_name):
    col = bpy.data.collections.get(col_name)
    acc = None
    if col is not None:
        for o in col.all_objects:
            if o.hide_render or o.type != 'MESH':
                continue
            if any(w in o.name.lower() for w in cable_words):
                continue
            bmin, bmax = _obj_world_bbox(o, dg)
            acc = _merge_bbox(acc, bmin, bmax)
    return acc

psu_l = bpy.data.objects.get('PSU_Argon_G5000')
psu_r = bpy.data.objects.get('PSU_Neon_G5000')
ar_g = bpy.data.objects.get('Argon_Tube_Glass')
ne_g = bpy.data.objects.get('Neon_Tube_Glass')

pl_min, pl_max = _obj_world_bbox(psu_l, dg)
pr_min, pr_max = _obj_world_bbox(psu_r, dg)
ag_min, ag_max = _obj_world_bbox(ar_g, dg)
ng_min, ng_max = _obj_world_bbox(ne_g, dg)
ar_stand = _station_stand_x('Station_Argon')
ne_stand = _station_stand_x('Station_Neon')

result = {'_payload': {
    'bench_z_top': float(bench_max[2]),
    'psu_l': {'min': pl_min, 'max': pl_max, 'cx': 0.5 * (pl_min[0] + pl_max[0])},
    'psu_r': {'min': pr_min, 'max': pr_max, 'cx': 0.5 * (pr_min[0] + pr_max[0])},
    'ar_g_xmin': float(ag_min[0]),
    'ne_g_xmax': float(ng_max[0]),
    'ar_stand_xmin': float(ar_stand[0][0]),
    'ne_stand_xmax': float(ne_stand[1][0]),
}}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    z_top = float(data["bench_z_top"])
    pl = data["psu_l"]
    pr = data["psu_r"]

    assert pl["max"][0] < data["ar_g_xmin"] - 0.01, (
        f"Left PSU collides with Argon glass tube: psu_xmax={pl['max'][0]:.4f}, glass_xmin={data['ar_g_xmin']:.4f}"
    )
    assert pl["max"][0] <= data["ar_stand_xmin"] + 0.002, (
        f"Left PSU collides with Argon stand: psu_xmax={pl['max'][0]:.4f}, stand_xmin={data['ar_stand_xmin']:.4f}"
    )
    assert pr["min"][0] > data["ne_g_xmax"] + 0.01, (
        f"Right PSU collides with Neon glass tube: psu_xmin={pr['min'][0]:.4f}, glass_xmax={data['ne_g_xmax']:.4f}"
    )
    assert pr["min"][0] >= data["ne_stand_xmax"] - 0.002, (
        f"Right PSU collides with Neon stand: psu_xmin={pr['min'][0]:.4f}, stand_xmax={data['ne_stand_xmax']:.4f}"
    )
    assert pl["min"][2] >= z_top - 0.008 and pr["min"][2] >= z_top - 0.008, (
        f"PSU penetrates below benchtop: left_z={pl['min'][2]:.4f}, right_z={pr['min'][2]:.4f}"
    )
    assert abs(pl["cx"] - PSU_POSITIONS["argon"][0]) <= 0.06, (
        f"Left PSU center X={pl['cx']:.4f} deviates from {PSU_POSITIONS['argon'][0]}"
    )
    assert abs(pr["cx"] - PSU_POSITIONS["neon"][0]) <= 0.06, (
        f"Right PSU center X={pr['cx']:.4f} deviates from {PSU_POSITIONS['neon'][0]}"
    )


# =============================================================================
# Feature F12: Hand-Torn Crinkled Crepe Masking Tape Bench Labels (5 Tests)
# =============================================================================


@pytest.mark.tier2
def test_t2_f12_tape_labels_no_z_fighting_below_benchtop(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F12 — All 5 masking tape labels sit strictly above Bench_Top (zero Z-fighting) and remain flat (< 10 mm)."""
    _ = built_lab_scene
    code = (
        "import bpy, mathutils\n"
        + _TIGHT_BBOX_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
bench = bpy.data.objects.get('Bench_Top')
_, bmax = _obj_world_bbox(bench, dg)
tapes = {}
for tname in ('Tape_Argon', 'Tape_Carbon', 'Tape_Carbon_CH4', 'Tape_Hydrogen', 'Tape_Neon'):
    o = bpy.data.objects.get(tname)
    if o is not None:
        tmin, tmax = _obj_world_bbox(o, dg)
        tapes[tname] = {'z_min': float(tmin[2]), 'z_max': float(tmax[2])}
result = {'_payload': {'bench_z_top': float(bmax[2]), 'tapes': tapes}}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    z_top = float(data["bench_z_top"])
    for tname in TAPE_POSITIONS:
        assert tname in data["tapes"], f"Canonical tape label {tname} missing"
        zmin = float(data["tapes"][tname]["z_min"])
        zmax = float(data["tapes"][tname]["z_max"])
        assert zmin >= z_top + 0.00005, (
            f"{tname} risks Z-fighting / penetrates benchtop: z_min={zmin:.6f} vs z_top={z_top:.6f}"
        )
        assert zmax <= z_top + 0.010, (
            f"{tname} floats too high above benchtop: z_max={zmax:.6f} vs z_top={z_top:.6f}"
        )


@pytest.mark.tier2
def test_t2_f12_carbon_and_ch4_tapes_do_not_overlap_each_other(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F12 — Stacked Tape_Carbon and Tape_Carbon_CH4 align on Carbon X without overlapping each other in Y."""
    _ = built_lab_scene
    code = (
        "import bpy, mathutils\n"
        + _TIGHT_BBOX_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
out = {}
for tname in ('Tape_Carbon', 'Tape_Carbon_CH4'):
    o = bpy.data.objects.get(tname)
    if o is not None:
        tmin, tmax = _obj_world_bbox(o, dg)
        out[tname] = {
            'cx': float(0.5 * (tmin[0] + tmax[0])),
            'cy': float(0.5 * (tmin[1] + tmax[1])),
            'y_min': float(tmin[1]),
            'y_max': float(tmax[1]),
        }
result = {'_payload': out}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    assert "Tape_Carbon" in data and "Tape_Carbon_CH4" in data
    tc = data["Tape_Carbon"]
    ch4 = data["Tape_Carbon_CH4"]
    assert ch4["cy"] < tc["cy"], (
        f"Tape_Carbon_CH4 (Y={ch4['cy']:.4f}) must sit in front of Tape_Carbon (Y={tc['cy']:.4f})"
    )
    assert ch4["y_max"] <= tc["y_min"] + 0.001, (
        f"Tape_Carbon_CH4 overlaps Tape_Carbon: ch4_y_max={ch4['y_max']:.4f} > carbon_y_min={tc['y_min']:.4f}"
    )
    assert abs(tc["cx"] - STATION_X["carbon"]) <= 0.04
    assert abs(ch4["cx"] - STATION_X["carbon"]) <= 0.04


@pytest.mark.tier2
def test_t2_f12_tape_labels_remain_inside_front_bench_edge(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F12 — All 5 tape strips remain safely behind the front chamfered bench edge and inside the benchtop width."""
    _ = built_lab_scene
    code = (
        "import bpy, mathutils\n"
        + _TIGHT_BBOX_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
bench = bpy.data.objects.get('Bench_Top')
bmin, bmax = _obj_world_bbox(bench, dg)
tapes = {}
for tname in ('Tape_Argon', 'Tape_Carbon', 'Tape_Carbon_CH4', 'Tape_Hydrogen', 'Tape_Neon'):
    o = bpy.data.objects.get(tname)
    if o is not None:
        tmin, tmax = _obj_world_bbox(o, dg)
        tapes[tname] = {'x_min': float(tmin[0]), 'x_max': float(tmax[0]), 'y_min': float(tmin[1]), 'y_max': float(tmax[1])}
result = {'_payload': {'bench_min': bmin, 'bench_max': bmax, 'tapes': tapes}}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    b_xmin, b_ymin = float(data["bench_min"][0]), float(data["bench_min"][1])
    b_xmax = float(data["bench_max"][0])

    for tname in TAPE_POSITIONS:
        assert tname in data["tapes"], f"Tape {tname} missing"
        t = data["tapes"][tname]
        assert t["y_min"] > b_ymin + 0.008, (
            f"{tname} overhangs or clips front bench chamfer: tape_ymin={t['y_min']:.4f}, bench_ymin={b_ymin:.4f}"
        )
        assert t["x_min"] > b_xmin + 0.05 and t["x_max"] < b_xmax - 0.05, (
            f"{tname} too close to bench side edges: [{t['x_min']:.4f}, {t['x_max']:.4f}] vs [{b_xmin:.4f}, {b_xmax:.4f}]"
        )


@pytest.mark.tier2
def test_t2_f12_tape_textures_all_five_distinct_non_blank(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F12 — All 5 masking tape labels have distinct, non-blank, high-contrast handwritten label textures."""
    _ = built_lab_scene
    code = (
        "import bpy, math\n"
        + _IMAGE_SAMPLE_DEFS
        + """
def _collect_base_color_images(sock, found, visited, depth=0, via_factor=False):
    if sock is None or depth > 12 or not sock.is_linked:
        return
    fn = sock.links[0].from_node
    visit_key = (fn.name, bool(via_factor))
    if visit_key in visited:
        return
    visited.add(visit_key)
    bl = fn.bl_idname
    if bl == 'ShaderNodeTexImage':
        if fn.image is not None:
            found.append((fn.image, bool(via_factor)))
    elif bl == 'ShaderNodeMix':
        try:
            dt = fn.data_type
        except AttributeError:
            dt = 'RGBA'
        idxs = (0, 6, 7) if dt == 'RGBA' else ((0, 2, 3) if dt == 'FLOAT' else ())
        for idx in idxs:
            if idx < len(fn.inputs):
                _collect_base_color_images(
                    fn.inputs[idx], found, visited, depth + 1, via_factor or (idx == 0)
                )
    elif bl == 'ShaderNodeMixRGB':
        for idx in (0, 1, 2):
            if idx < len(fn.inputs):
                _collect_base_color_images(
                    fn.inputs[idx], found, visited, depth + 1, via_factor or (idx == 0)
                )
    elif bl in (
        'ShaderNodeHueSaturation', 'ShaderNodeBrightContrast', 'ShaderNodeGamma',
        'ShaderNodeInvert', 'ShaderNodeRGBCurve', 'ShaderNodeValToRGB',
    ):
        for sname in ('Color', 'Fac', 'Factor'):
            if sname in fn.inputs:
                _collect_base_color_images(
                    fn.inputs[sname],
                    found,
                    visited,
                    depth + 1,
                    via_factor or (sname in ('Fac', 'Factor')),
                )
    elif bl in (
        'ShaderNodeMath', 'ShaderNodeMapRange', 'ShaderNodeClamp',
        'ShaderNodeRGBToBW', 'ShaderNodeSeparateColor',
    ) and via_factor:
        for inp in fn.inputs:
            if inp.is_linked:
                _collect_base_color_images(inp, found, visited, depth + 1, True)
    elif bl == 'ShaderNodeGroup':
        for inp in fn.inputs:
            if inp.type in ('RGBA', 'VALUE') and inp.is_linked:
                inp_fac = via_factor or (
                    inp.type == 'VALUE' and inp.name.lower() in ('fac', 'factor', 'mask')
                )
                _collect_base_color_images(inp, found, visited, depth + 1, inp_fac)
        if fn.node_tree is not None:
            for gn in fn.node_tree.nodes:
                if gn.bl_idname == 'ShaderNodeTexImage' and gn.image is not None:
                    found.append((gn.image, bool(via_factor)))

def _is_utility_only_img_node(img_node):
    util_nodes = ('ShaderNodeBump', 'ShaderNodeNormalMap', 'ShaderNodeDisplacement')
    util_socks = ('Normal', 'Roughness', 'Height', 'Bump', 'Metallic', 'Coat Normal', 'Specular IOR Level')
    has_any_link = False
    for out_s in img_node.outputs:
        for lnk in out_s.links:
            has_any_link = True
            tn = lnk.to_node
            ts = lnk.to_socket
            if tn.bl_idname in util_nodes:
                continue
            if tn.bl_idname == 'ShaderNodeBsdfPrincipled' and ts.name in util_socks:
                continue
            return False
    return has_any_link

def _sample_rank(s):
    r = s['dark_stroke_ratio']
    eff_stroke = min(r, 1.0 - r) if s.get('via_factor') else r
    has_ink = (
        (s['min_luma'] <= 0.40)
        and ((s['max_luma'] - s['min_luma']) >= 0.25)
        and (0.005 <= eff_stroke <= 0.80)
    )
    return (1 if has_ink else 0, s['std_luma'], s['width'] * s['height'])

out = {}
for tname in ('Tape_Argon', 'Tape_Carbon', 'Tape_Carbon_CH4', 'Tape_Hydrogen', 'Tape_Neon'):
    o = bpy.data.objects.get(tname)
    base_imgs = []
    fallback_imgs = []
    if o is not None and o.data is not None:
        for mat in o.data.materials:
            if mat is None or mat.node_tree is None:
                continue
            nt = mat.node_tree
            for n in nt.nodes:
                if n.bl_idname == 'ShaderNodeBsdfPrincipled' and 'Base Color' in n.inputs:
                    _collect_base_color_images(n.inputs['Base Color'], base_imgs, set(), 0, False)
                elif n.bl_idname in ('ShaderNodeBsdfDiffuse', 'ShaderNodeEmission') and 'Color' in n.inputs:
                    _collect_base_color_images(n.inputs['Color'], base_imgs, set(), 0, False)
            for n in nt.nodes:
                if n.bl_idname == 'ShaderNodeTexImage' and n.image is not None:
                    if not _is_utility_only_img_node(n):
                        fallback_imgs.append((n.image, False))
    candidates = base_imgs if base_imgs else fallback_imgs
    cand_map = {}
    for img, is_fac in candidates:
        if img.name not in cand_map:
            cand_map[img.name] = [img, bool(is_fac)]
        elif is_fac:
            cand_map[img.name][1] = True
    best = None
    for img, is_fac in cand_map.values():
        s = _sample_image_grid(img, 48, 24)
        if s is not None:
            s['via_factor'] = bool(is_fac)
            if best is None or _sample_rank(s) > _sample_rank(best):
                best = s
    out[tname] = best
result = {'_payload': out}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    tape_names = list(TAPE_POSITIONS.keys())
    img_names: set[str] = set()
    for tname in tape_names:
        s = data[tname]
        assert s is not None, f"{tname} has no valid ShaderNodeTexImage texture"
        assert s["width"] >= 64 and s["height"] >= 16, f"{tname} texture too small: {s['width']}x{s['height']}"
        assert s["std_luma"] >= 0.035, f"{tname} texture appears blank (std_luma={s['std_luma']:.4f})"
        assert (s["max_luma"] - s["min_luma"]) >= 0.25, (
            f"{tname} texture lacks handwritten ink contrast: range={s['max_luma'] - s['min_luma']:.4f}"
        )
        assert s["min_luma"] <= 0.40, f"{tname} texture lacks dark marker strokes: min_luma={s['min_luma']:.4f}"
        r = float(s["dark_stroke_ratio"])
        if s.get("via_factor"):
            stroke_coverage = min(r, 1.0 - r)
            assert 0.005 <= stroke_coverage <= 0.80, (
                f"{tname} factor-mask stroke coverage={stroke_coverage:.4f} (dark_ratio={r:.4f}) out of plausible range"
            )
        else:
            assert 0.005 <= r <= 0.80, (
                f"{tname} dark_stroke_ratio={r:.4f} out of plausible range"
            )
        img_names.add(s["name"])

    assert len(img_names) == 5, f"Expected 5 distinct tape texture datablocks, got {len(img_names)}: {img_names}"

    # All 10 pairwise luma-grid MADs must be strictly distinct.
    for i in range(len(tape_names)):
        for j in range(i + 1, len(tape_names)):
            a, b = tape_names[i], tape_names[j]
            mad = _grid_mad(data[a]["grid_luma"], data[b]["grid_luma"])
            assert mad > 0.005, (
                f"Tape textures {a} and {b} appear duplicated (grid MAD={mad:.6f} <= 0.005)"
            )


@pytest.mark.tier2
def test_t2_f12_tape_strips_do_not_clip_into_hex_bases(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F12 — None of the 5 front-row tape strips clip into their station's hexagonal cast-iron stand base."""
    _ = built_lab_scene
    code = (
        "import bpy, mathutils\n"
        + _TIGHT_BBOX_DEFS
        + """
dg = bpy.context.evaluated_depsgraph_get()
skip_words = ('cable', 'wire', 'lead', 'cord', 'spark', 'arc', 'plasma', 'glass', 'flame', 'cone', 'plume', 'vortex')

def _base_ymin_for_station(col_name, direct_obj_name):
    if direct_obj_name is not None:
        o = bpy.data.objects.get(direct_obj_name)
        if o is not None:
            bmin, _ = _obj_world_bbox(o, dg)
            return float(bmin[1])
    col = bpy.data.collections.get(col_name)
    best_ymin = None
    if col is not None:
        for o in col.all_objects:
            if o.hide_render or o.type != 'MESH':
                continue
            if any(w in o.name.lower() for w in skip_words):
                continue
            bmin, bmax = _obj_world_bbox(o, dg)
            if bmin[2] < 0.05:
                if best_ymin is None or bmin[1] < best_ymin:
                    best_ymin = float(bmin[1])
    return best_ymin

pairs = (
    ('Tape_Argon', 'Station_Argon', None),
    ('Tape_Carbon', 'Station_Carbon', 'Carbon_Burner_Base'),
    ('Tape_Carbon_CH4', 'Station_Carbon', 'Carbon_Burner_Base'),
    ('Tape_Hydrogen', 'Station_Hydrogen', 'Hydrogen_Burner_Base'),
    ('Tape_Neon', 'Station_Neon', None),
)
out = {}
for tname, col_name, direct in pairs:
    t = bpy.data.objects.get(tname)
    _, tmax = _obj_world_bbox(t, dg) if t is not None else ([0,0,0],[0,0,0])
    out[tname] = {
        'tape_exists': t is not None,
        'tape_y_max': float(tmax[1]),
        'base_y_min': _base_ymin_for_station(col_name, direct),
    }
result = {'_payload': out}
"""
    )
    data = _exec_bpy(mcp_stdio_client, code)
    for tname, info in data.items():
        assert info["tape_exists"] is True, f"{tname} missing"
        assert info["base_y_min"] is not None, f"Station hex base missing for {tname}"
        assert float(info["tape_y_max"]) < float(info["base_y_min"]) + 0.002, (
            f"{tname} clips into station hex base: tape_y_max={info['tape_y_max']:.4f}, "
            f"base_y_min={info['base_y_min']:.4f}"
        )
