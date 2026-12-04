"""Tier 1 opaque-box E2E tests for Features F13–F17 (Elemental VFX & 20-Shot Choreography).

Covers 28 isolated happy-path tests (`@pytest.mark.tier1`) derived strictly from
`PROJECT.md` and `TEST_INFRA.md §3.1`:
- F13 (5): Argon (`Ar`) Breakdown Arcs & Striated Blue-Violet Plasma VFX
- F14 (6): Carbon (`CH4`) Ignition Latency, C2 Swan Cone & Soot Flame VFX
- F15 (5): Hydrogen (`H2`) Starting Vortex Ring & Pale Blue Flame VFX
- F16 (6): Neon (`Ne`) Unlit Glass -> Breakdown Arc -> Fiery Crimson Plasma VFX
- F17 (6): 20-Shot Choreography (`S01-S20`), Actuation & `Gemini 4 Neon` End Card

Geometry, camera, timeline, and actuation probes execute via `execute_blender_code`
strictly under `BLENDER_MCP_SAFE_MODE=1` (importing only `bpy`, `math`, `mathutils`).
Material radiance, spectral color, and modulation probes export the live daemon scene
via MCP `export_scene(format="blend")` (`copy=True`, jailed to `artifacts/` and
auto-cleaned) and evaluate real Blender 5.2.5 LTS Cycles CPU 32-bit float `OPEN_EXR`
renders via `run_blender_background(..., ["--disable-autoexec", ...])`.
Read-only animation probes restore `scene.frame_set(orig_frame)` in `finally:`.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any

import pytest

from .helpers import (
    BLEND_INSPECT_SENTINEL,
    CAMERA_NAMED_PRESETS,
    CAMERA_SHOT_PRESETS,
    FILM_DURATION_SEC,
    FILM_END_FRAME,
    FILM_FPS,
    FILM_FRAME_COUNT,
    FILM_START_FRAME,
    KEY_ANIMATION_FRAMES,
    STATION_X,
    STORYBOARD_SHOTS,
    BuiltLabSceneHandle,
    CanonicalArtifacts,
    McpStdioClient,
    TempArtifactManager,
    check_argon_spectral,
    check_carbon_spectral,
    check_hydrogen_spectral,
    check_neon_lit_spectral,
    check_s20_end_card,
    compute_roi_stats,
    decode_image_rgb,
    extract_mcp_images,
    extract_mcp_tool_json,
    extract_mcp_tool_text,
    is_mcp_error_result,
    parse_png_header,
    run_blender_background,
)

pytestmark = pytest.mark.tier1

# Minimal Safe-Mode compliant Blender Python prelude (406 AST nodes, raw_depth = 8)
# for non-material geometry, camera, timeline, and mechanical actuation probes.
_SAFE_VFX_PRELUDE = """
import bpy
import math
import mathutils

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
    pts = [obj.matrix_world @ mathutils.Vector(c) for c in obj.bound_box]
    bmin = [min(p[i] for p in pts) for i in range(3)]
    bmax = [max(p[i] for p in pts) for i in range(3)]
    return {
        "bmin": bmin,
        "bmax": bmax,
        "center": [(a + b) * 0.5 for a, b in zip(bmin, bmax)],
        "dims": [b - a for a, b in zip(bmin, bmax)],
    }

def _station_light_energy(col_name, x_center):
    total, seen = 0.0, set()
    objs = _collection_tree_objects(col_name) + _collection_tree_objects("Lights")
    for o in objs:
        if o.name in seen or o.type != "LIGHT" or o.hide_render:
            continue
        seen.add(o.name)
        tr = o.matrix_world.translation
        tx = float(tr.x)
        dx = abs(tx - x_center)
        in_col = _obj_in_collection_tree(o, col_name)
        if in_col or dx <= 0.22:
            od = o.data
            en = float(od.energy)
            total += max(0.0, en)
    return total
"""

# Host-side real Blender 5.2.5 LTS Cycles CPU 32-bit float OPEN_EXR material oracle
# executed inside `run_blender_background` (`--disable-autoexec`) on a jailed `.blend`
# snapshot exported via MCP `export_scene(format="blend")`.
_VFX_ORACLE_PRELUDE = """
import atexit
import bmesh
import bpy
import colorsys
import json
import math
import mathutils
import os
import sys
import tempfile

_E = 1e-6
_TURB_NODES = frozenset(("ShaderNodeTexWave", "ShaderNodeTexNoise", "ShaderNodeTexVoronoi", "ShaderNodeTexMusgrave"))
_TRANS_NODES = frozenset((
    "ShaderNodeBsdfTransparent", "ShaderNodeMixShader", "ShaderNodeAddShader",
    "ShaderNodeVolumeScatter", "ShaderNodeVolumePrincipled", "ShaderNodeVolumeCoefficients",
))
_PERIODIC_OPS = frozenset(("SINE", "COSINE", "PINGPONG", "MODULO", "FLOORED_MODULO", "WRAP", "FRACT"))
_EM_NODES = frozenset(("ShaderNodeEmission", "ShaderNodeBackground", "ShaderNodeBsdfPrincipled", "ShaderNodeVolumePrincipled"))
_NON_EMITTING_SHADERS = frozenset((
    "ShaderNodeMixShader", "ShaderNodeAddShader", "ShaderNodeGroup",
    "ShaderNodeBsdfTransparent", "ShaderNodeBsdfGlass", "ShaderNodeBsdfRefraction",
    "ShaderNodeBsdfDiffuse", "ShaderNodeBsdfGlossy", "ShaderNodeBsdfTranslucent",
    "ShaderNodeBsdfAnisotropic", "ShaderNodeBsdfSheen", "ShaderNodeBsdfToon",
    "ShaderNodeBsdfHair", "ShaderNodeBsdfHairPrincipled", "ShaderNodeBsdfMetallic",
    "ShaderNodeBsdfRayPortal", "ShaderNodeSubsurfaceScattering", "ShaderNodeHoldout",
    "ShaderNodeEeveeSpecular", "ShaderNodeVolumeScatter", "ShaderNodeVolumeAbsorption",
))
_OBJ_DEP_NODES = frozenset(("ShaderNodeObjectInfo", "ShaderNodeAttribute", "ShaderNodeVertexColor", "ShaderNodeNewGeometry"))

_ORACLE_RIG = None
_ORACLE_CACHE = {}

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
    pts = [obj.matrix_world @ mathutils.Vector(c) for c in obj.bound_box]
    if not pts:
        loc = [float(v) for v in obj.matrix_world.translation]
        return {"bmin": list(loc), "bmax": list(loc), "center": list(loc), "dims": [0.0, 0.0, 0.0]}
    bmin = [min(p[i] for p in pts) for i in range(3)]
    bmax = [max(p[i] for p in pts) for i in range(3)]
    return {
        "bmin": bmin,
        "bmax": bmax,
        "center": [(a + b) * 0.5 for a, b in zip(bmin, bmax)],
        "dims": [b - a for a, b in zip(bmin, bmax)],
    }

def _station_light_energy(col_name, x_center):
    total, seen = 0.0, set()
    for o in _collection_tree_objects(col_name) + _collection_tree_objects("Lights"):
        if o.name in seen or o.type != "LIGHT" or o.hide_render:
            continue
        seen.add(o.name)
        if _obj_in_collection_tree(o, col_name) or abs(float(o.matrix_world.translation.x) - x_center) <= 0.22:
            total += max(0.0, float(o.data.energy))
    return total

def _as_float(dv):
    try:
        v = float(dv)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None

def _as_rgb(dv):
    try:
        c = [float(dv[0]), float(dv[1]), float(dv[2])]
        return c if all(math.isfinite(x) for x in c) else None
    except (TypeError, IndexError, KeyError, ValueError):
        return None

def _in(n, *ks):
    for k in ks:
        if k in n.inputs:
            return n.inputs[k]
    return None

def _is_muted(n):
    return hasattr(n, "mute") and bool(n.mute)

def _can_enter_group(fn, gstack):
    if fn.node_tree is None or len(gstack) >= 6:
        return False
    nt_name = fn.node_tree.name
    return all(g.node_tree is None or g.node_tree.name != nt_name for g in gstack)

def _match_sock(ts, rs, rss=None):
    for s in ts:
        if s.identifier == rs.identifier:
            return s
    if rss is not None:
        for i, x in enumerate(rss):
            if x == rs and i < len(ts):
                return ts[i]
    for s in ts:
        if s.name == rs.name and s.bl_idname != "NodeSocketVirtual":
            return s
    return None

def _find_group_output_socket(gnode, out_sock=None):
    nt = gnode.node_tree
    if nt is None:
        return None
    gouts = [n for n in nt.nodes if n.bl_idname == "NodeGroupOutput"]
    gout = ([n for n in gouts if n.is_active_output] or gouts or [None])[0]
    if gout is None:
        return None
    if out_sock is not None:
        return _match_sock(gout.inputs, out_sock, gnode.outputs)
    cand = [s for s in gout.inputs if s.bl_idname != "NodeSocketVirtual"]
    return cand[0] if cand else None

def _find_group_input_socket(gstack, gin_out_sock):
    if not gstack:
        return (None, ())
    caller, p_gstack = gstack[-1], gstack[:-1]
    if gin_out_sock is not None:
        gn = gin_out_sock.node
        m = _match_sock(caller.inputs, gin_out_sock, gn.outputs if gn is not None else None)
        if m is not None:
            return (m, p_gstack)
    return (caller.inputs[0], p_gstack) if len(caller.inputs) > 0 else (None, p_gstack)

def _resolve_shader_leaf(sock, gstack=(), depth=0, seen=None):
    if sock is None or not sock.is_linked:
        return (None, False)
    if depth > 32:
        return (None, True)
    seen = set() if seen is None else seen
    lk = sock.links[0]
    cur, fs = lk.from_node, lk.from_socket
    while cur is not None:
        key = (id(cur), fs.identifier if fs is not None else "", tuple(g.name for g in gstack))
        if key in seen:
            return (None, False)
        seen.add(key)
        if _is_muted(cur):
            found = None
            for il in cur.internal_links:
                if fs is None or il.to_socket == fs:
                    found = il.from_socket
                    break
            if found is not None and found.is_linked:
                lk = found.links[0]
                cur, fs = lk.from_node, lk.from_socket
                continue
            return (None, False)
        bid = cur.bl_idname
        if bid in ("NodeReroute", "ShaderNodeReroute"):
            if len(cur.inputs) > 0 and cur.inputs[0].is_linked:
                lk = cur.inputs[0].links[0]
                cur, fs = lk.from_node, lk.from_socket
                continue
            return (None, False)
        if bid == "ShaderNodeGroup":
            if not _can_enter_group(cur, gstack):
                return (None, True)
            gsock = _find_group_output_socket(cur, fs)
            return _resolve_shader_leaf(gsock, gstack + (cur,), depth + 1, seen)
        if bid == "NodeGroupInput":
            outer, p_gs = _find_group_input_socket(gstack, fs)
            return _resolve_shader_leaf(outer, p_gs, depth + 1, seen)
        return (cur, True)
    return (None, False)

def _simple_scalar(sock, gstack=(), depth=0):
    if sock is None or depth > 12:
        return None
    if not sock.is_linked:
        return _as_float(sock.default_value) if hasattr(sock, "default_value") else None
    lk = sock.links[0]
    fn, fs = lk.from_node, lk.from_socket
    hops, seen = 0, set()
    while fn is not None and fn.bl_idname in ("NodeReroute", "ShaderNodeReroute"):
        if fn.name in seen or hops >= 32:
            return None
        seen.add(fn.name)
        hops += 1
        if len(fn.inputs) > 0 and fn.inputs[0].is_linked:
            fn, fs = fn.inputs[0].links[0].from_node, fn.inputs[0].links[0].from_socket
        else:
            return None
    if fn is None:
        return None
    if _is_muted(fn):
        for il in fn.internal_links:
            if il.to_socket == fs:
                return _simple_scalar(il.from_socket, gstack, depth + 1)
        return None
    bid = fn.bl_idname
    if bid == "ShaderNodeValue":
        return _as_float(fn.outputs[0].default_value)
    if bid == "ShaderNodeGroup" and _can_enter_group(fn, gstack):
        return _simple_scalar(_find_group_output_socket(fn, fs), gstack + (fn,), depth + 1)
    if bid == "NodeGroupInput":
        outer, p_gs = _find_group_input_socket(gstack, fs)
        return _simple_scalar(outer, p_gs, depth + 1) if outer is not None else _as_float(fs.default_value)
    if bid == "ShaderNodeClamp":
        v = _simple_scalar(fn.inputs[0], gstack, depth + 1)
        lo = _simple_scalar(fn.inputs[1], gstack, depth + 1)
        hi = _simple_scalar(fn.inputs[2], gstack, depth + 1)
        if v is None or lo is None or hi is None:
            return None
        if fn.clamp_type == "RANGE" and lo > hi:
            lo, hi = hi, lo
        return max(lo, min(hi, v))
    if bid == "ShaderNodeMapRange" and getattr(fn, "data_type", "FLOAT") == "FLOAT" and fn.interpolation_type == "LINEAR":
        v = _simple_scalar(fn.inputs[0], gstack, depth + 1)
        fm = _simple_scalar(fn.inputs[1], gstack, depth + 1)
        fx = _simple_scalar(fn.inputs[2], gstack, depth + 1)
        tm = _simple_scalar(fn.inputs[3], gstack, depth + 1)
        tx = _simple_scalar(fn.inputs[4], gstack, depth + 1)
        if None in (v, fm, fx, tm, tx):
            return None
        if abs(fx - fm) <= 1e-12:
            return 0.0
        t = (v - fm) / (fx - fm)
        if fn.clamp:
            t = max(0.0, min(1.0, t))
        res = tm + t * (tx - tm)
        return res if math.isfinite(res) else None
    if bid == "ShaderNodeMath":
        a = _simple_scalar(fn.inputs[0], gstack, depth + 1)
        b = _simple_scalar(fn.inputs[1], gstack, depth + 1) if len(fn.inputs) > 1 else None
        op = fn.operation
        if op == "ABSOLUTE" and a is not None:
            res = abs(a)
        elif a is not None and b is not None:
            if op == "ADD":
                res = a + b
            elif op == "SUBTRACT":
                res = a - b
            elif op == "MULTIPLY":
                res = a * b
            elif op == "DIVIDE":
                res = (a / b) if abs(b) > 1e-12 else 0.0
            elif op == "MINIMUM":
                res = min(a, b)
            elif op == "MAXIMUM":
                res = max(a, b)
            elif op == "POWER":
                try:
                    res = (a ** b) if (a >= 0.0 or float(b).is_integer()) else 0.0
                except (OverflowError, ValueError, ZeroDivisionError):
                    return None
            else:
                return None
        else:
            return None
        if not math.isfinite(res):
            return None
        return max(0.0, min(1.0, res)) if fn.use_clamp else res
    return None

def _collect_active_nodes(active_out):
    if active_out is None:
        return []
    acc = []
    visited_edge = set()
    recorded = set()

    def _walk_sock(sock, gstack, sh_ctx, depth):
        if sock is None or not sock.is_linked or depth > 64:
            return
        for lk in sock.links:
            _walk_node(lk.from_node, lk.from_socket, gstack, sh_ctx, depth + 1)

    def _walk_node(node, out_sock, gstack, sh_ctx, depth):
        if node is None or depth > 64:
            return
        gkey = tuple(g.name for g in gstack)
        ekey = (id(node), out_sock.identifier if out_sock is not None else "", gkey, sh_ctx)
        if ekey in visited_edge:
            return
        visited_edge.add(ekey)
        if _is_muted(node):
            for il in node.internal_links:
                if out_sock is None or il.to_socket == out_sock:
                    _walk_sock(il.from_socket, gstack, sh_ctx, depth + 1)
            return
        bid = node.bl_idname
        if bid in ("NodeReroute", "ShaderNodeReroute"):
            if len(node.inputs) > 0:
                _walk_sock(node.inputs[0], gstack, sh_ctx, depth + 1)
            return
        if bid == "NodeGroupInput":
            outer, p_gs = _find_group_input_socket(gstack, out_sock)
            if outer is not None:
                _walk_sock(outer, p_gs, sh_ctx, depth + 1)
            return
        rkey = (id(node), gkey, sh_ctx)
        if rkey not in recorded:
            recorded.add(rkey)
            acc.append((node, gstack, sh_ctx))
        if bid == "ShaderNodeGroup":
            if _can_enter_group(node, gstack):
                gsock = _find_group_output_socket(node, out_sock)
                if gsock is not None and gsock.is_linked:
                    next_sh = sh_ctx and (out_sock is None or out_sock.type == "SHADER")
                    _walk_sock(gsock, gstack + (node,), next_sh, depth + 1)
            return
        if bid == "ShaderNodeMixShader":
            if len(node.inputs) > 0:
                _walk_sock(node.inputs[0], gstack, False, depth + 1)
            fv = _simple_scalar(node.inputs[0], gstack) if len(node.inputs) > 0 else None
            if fv is not None and fv <= 1e-9:
                if len(node.inputs) > 1:
                    _walk_sock(node.inputs[1], gstack, sh_ctx, depth + 1)
            elif fv is not None and fv >= 1.0 - 1e-9:
                if len(node.inputs) > 2:
                    _walk_sock(node.inputs[2], gstack, sh_ctx, depth + 1)
            else:
                if len(node.inputs) > 1:
                    _walk_sock(node.inputs[1], gstack, sh_ctx, depth + 1)
                if len(node.inputs) > 2:
                    _walk_sock(node.inputs[2], gstack, sh_ctx, depth + 1)
            return
        for in_s in node.inputs:
            if in_s.is_linked:
                next_sh = sh_ctx and (bid == "ShaderNodeAddShader") and (in_s.type == "SHADER")
                _walk_sock(in_s, gstack, next_sh, depth + 1)

    for sn in ("Surface", "Volume", "Displacement"):
        sk = _in(active_out, sn)
        if sk is not None and sk.is_linked:
            _walk_sock(sk, (), sn in ("Surface", "Volume"), 0)
    return acc

def _get_oracle_rig():
    global _ORACLE_RIG
    if _ORACLE_RIG is not None:
        return _ORACLE_RIG
    if "--" in sys.argv and sys.argv.index("--") + 1 < len(sys.argv):
        exr_path = sys.argv[sys.argv.index("--") + 1]
    else:
        td = tempfile.TemporaryDirectory(prefix="e2e_vfx_exr_")
        atexit.register(td.cleanup)
        exr_path = os.path.join(td.name, "swatch.exr")

    eval_scene = bpy.data.scenes.new("__e2e_vfx_eval_scene__")
    world = bpy.data.worlds.new("__e2e_vfx_world__")
    world.use_nodes = True
    world.node_tree.nodes.clear()
    bg = world.node_tree.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    bg.inputs["Strength"].default_value = 0.0
    wo = world.node_tree.nodes.new("ShaderNodeOutputWorld")
    world.node_tree.links.new(bg.outputs["Background"], wo.inputs["Surface"])
    eval_scene.world = world

    eval_scene.render.engine = "CYCLES"
    eval_scene.cycles.device = "CPU"
    eval_scene.cycles.samples = 4
    eval_scene.cycles.use_adaptive_sampling = False
    eval_scene.cycles.use_denoising = False
    eval_scene.cycles.use_animated_seed = False
    eval_scene.cycles.seed = 0
    eval_scene.cycles.pixel_filter_type = "BOX"
    eval_scene.cycles.filter_width = 0.01
    eval_scene.cycles.volume_biased = True
    eval_scene.cycles.volume_step_rate = 5.0
    eval_scene.cycles.volume_max_steps = 64
    eval_scene.cycles.max_bounces = 2
    eval_scene.cycles.diffuse_bounces = 0
    eval_scene.cycles.glossy_bounces = 0
    eval_scene.cycles.transmission_bounces = 2
    eval_scene.cycles.volume_bounces = 0
    eval_scene.cycles.transparent_max_bounces = 4
    eval_scene.cycles.sample_clamp_direct = 0.0
    eval_scene.cycles.sample_clamp_indirect = 0.0

    eval_scene.render.resolution_x = 24
    eval_scene.render.resolution_y = 24
    eval_scene.render.resolution_percentage = 100
    eval_scene.render.use_compositing = False
    eval_scene.render.use_sequencer = False
    eval_scene.render.film_transparent = False
    eval_scene.render.dither_intensity = 0.0
    eval_scene.render.image_settings.file_format = "OPEN_EXR"
    eval_scene.render.image_settings.color_mode = "RGBA"
    eval_scene.render.image_settings.color_depth = "32"
    eval_scene.render.image_settings.exr_codec = "NONE"
    eval_scene.view_settings.view_transform = "Raw"
    eval_scene.view_settings.look = "None"
    eval_scene.view_settings.exposure = 0.0
    eval_scene.view_settings.gamma = 1.0
    eval_scene.view_settings.use_curve_mapping = False
    eval_scene.render.filepath = exr_path

    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=32, radius=1.0)
    uv_lay = bm.loops.layers.uv.new("UVMap")
    for face in bm.faces:
        face.smooth = True
        for lp in face.loops:
            co = lp.vert.co
            lp[uv_lay].uv = (co.x * 0.5 + 0.5, co.z * 0.5 + 0.5)
    m_sph = bpy.data.meshes.new("__e2e_vfx_sph_mesh__")
    bm.to_mesh(m_sph)
    bm.free()

    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    uv_lay = bm.loops.layers.uv.new("UVMap")
    for face in bm.faces:
        for lp in face.loops:
            co = lp.vert.co
            lp[uv_lay].uv = (co.x * 0.5 + 0.5, co.z * 0.5 + 0.5)
    m_cub = bpy.data.meshes.new("__e2e_vfx_cub_mesh__")
    bm.to_mesh(m_cub)
    bm.free()

    eval_obj = bpy.data.objects.new("__e2e_vfx_eval_obj__", m_sph)
    eval_obj.scale = (0.5, 0.5, 0.5)
    eval_scene.collection.objects.link(eval_obj)

    cam_d = bpy.data.cameras.new("__e2e_vfx_eval_cam__")
    cam_d.type = "ORTHO"
    cam_d.ortho_scale = 1.0
    cam_d.clip_start = 0.01
    cam_d.clip_end = 100.0
    cam_o = bpy.data.objects.new("__e2e_vfx_eval_cam__", cam_d)
    cam_o.location = (0.0, -3.0, 0.25)
    cam_o.rotation_euler = (math.pi * 0.5, 0.0, 0.0)
    eval_scene.collection.objects.link(cam_o)
    eval_scene.camera = cam_o

    _ORACLE_RIG = {
        "scene": eval_scene,
        "obj": eval_obj,
        "cam_obj": cam_o,
        "cam_data": cam_d,
        "m_sph": m_sph,
        "m_cub": m_cub,
        "exr_path": exr_path,
    }
    return _ORACLE_RIG

def _extract_cycles_radiance(px_flat, w, h, sphere_mask=True):
    r_eval = 0.49
    r_mod = 0.5 - 0.85 / float(min(w, h))
    eval_rgbs, mod_rgbs = [], []
    for iy in range(h):
        v = (iy + 0.5) / h - 0.5
        for ix in range(w):
            u = (ix + 0.5) / w - 0.5
            r2 = u * u + v * v
            if sphere_mask and r2 > r_eval * r_eval:
                continue
            idx = (iy * w + ix) * 4
            r, g, b = px_flat[idx], px_flat[idx + 1], px_flat[idx + 2]
            if not (math.isfinite(r) and math.isfinite(g) and math.isfinite(b)):
                continue
            rgb = (r, g, b)
            eval_rgbs.append(rgb)
            if (not sphere_mask) or (r2 <= r_mod * r_mod):
                mod_rgbs.append(rgb)
    if not eval_rgbs:
        return (0.0, [], False, False)
    peaks = [max(0.0, r, g, b) for (r, g, b) in eval_rgbs]
    eff_em = max(peaks)
    if eff_em <= _E:
        return (0.0, [], False, False)

    thresh = max(_E, 0.02 * eff_em)
    best_px, best_pk = None, -1.0
    sat_px, sat_s = None, -1.0
    buckets = {}
    for (r, g, b), pk in zip(eval_rgbs, peaks):
        if pk <= thresh:
            continue
        nr, ng, nb = max(0.0, r) / pk, max(0.0, g) / pk, max(0.0, b) / pk
        nc = (nr, ng, nb)
        if pk > best_pk:
            best_pk, best_px = pk, nc
        hv, sv, _ = colorsys.rgb_to_hsv(nr, ng, nb)
        if sv > sat_s:
            sat_s, sat_px = sv, nc
        hb = -1 if sv < 0.08 else int(hv * 12.0) % 12
        sb = 0 if sv < 0.08 else (1 if sv < 0.35 else (2 if sv < 0.70 else 3))
        key = (hb, sb)
        sc = pk * (0.20 + sv)
        prev = buckets.get(key)
        if prev is None or sc > prev[0]:
            buckets[key] = (sc, nc)

    out_cols = []
    ranked = [nc for _, nc in sorted(buckets.values(), reverse=True)]
    for c in [best_px, sat_px] + ranked:
        if c is None or len(out_cols) >= 8:
            continue
        if all(math.sqrt((c[0] - e[0]) ** 2 + (c[1] - e[1]) ** 2 + (c[2] - e[2]) ** 2) >= 0.08 for e in out_cols):
            out_cols.append([round(c[0], 4), round(c[1], 4), round(c[2], 4)])

    m_peaks = [max(0.0, r, g, b) for (r, g, b) in mod_rgbs]
    m_max = max(m_peaks) if m_peaks else 0.0
    rel_spread = ((m_max - min(m_peaks)) / max(m_max, _E)) if m_peaks and m_max > _E else 0.0
    m_norms = [
        (max(0.0, r) / pk, max(0.0, g) / pk, max(0.0, b) / pk)
        for (r, g, b), pk in zip(mod_rgbs, m_peaks)
        if pk > max(_E, 0.02 * m_max)
    ]
    col_spread = 0.0
    if m_norms:
        for i in range(3):
            vs = [c[i] for c in m_norms]
            col_spread = max(col_spread, max(vs) - min(vs))
    return (float(eff_em), out_cols, rel_spread > 0.05, col_spread > 0.05)

def _sample_attr_palette(items, max_n=64):
    n = len(items)
    if n == 0:
        return []
    if n <= max_n:
        return list(items)
    step = (n - 1) / float(max_n - 1)
    return [items[int(round(i * step))] for i in range(max_n)]

def _transfer_obj_attributes(obj, eval_obj, mesh, active_nodes):
    added_attrs = []
    added_props = []
    if obj is None:
        return (added_attrs, added_props)
    geom_names = set()
    obj_prop_names = set()
    vcol_names = set()
    for n, _, _ in active_nodes:
        bid = n.bl_idname
        if bid == "ShaderNodeAttribute":
            an = getattr(n, "attribute_name", "")
            at = getattr(n, "attribute_type", "GEOMETRY")
            if an:
                if at == "OBJECT":
                    obj_prop_names.add(an)
                else:
                    geom_names.add(an)
        elif bid == "ShaderNodeVertexColor":
            vcol_names.add(getattr(n, "layer_name", ""))
    for pk in obj_prop_names:
        if pk in obj and pk not in eval_obj:
            try:
                eval_obj[pk] = obj[pk]
                added_props.append(pk)
            except (TypeError, ValueError):
                pass
    if obj.type != "MESH" or obj.data is None or not hasattr(obj.data, "attributes"):
        return (added_attrs, added_props)
    resolved_vcols = set()
    default_vcol_name = None
    for vn in vcol_names:
        if vn:
            resolved_vcols.add(vn)
        else:
            ca = getattr(obj.data, "color_attributes", None)
            nm = (ca.default_color_name or ca.active_color_name) if ca is not None else ""
            if nm:
                resolved_vcols.add(nm)
                default_vcol_name = nm
    skip_builtin = frozenset(("position", "UVMap", ".edge_verts", ".corner_vert", ".corner_edge"))
    for aname in sorted(geom_names | resolved_vcols):
        if not aname or aname in skip_builtin or aname in mesh.attributes:
            continue
        src = obj.data.attributes.get(aname)
        if src is None or len(src.data) == 0:
            continue
        dtype = src.data_type
        if dtype in ("FLOAT", "INT", "BOOLEAN"):
            vals = []
            for d in src.data:
                fv = _as_float(d.value)
                if fv is not None:
                    vals.append(fv)
            if not vals:
                continue
            lo, hi = min(vals), max(vals)
            dst = mesh.attributes.new(name=aname, type="FLOAT", domain="POINT")
            for i, v in enumerate(mesh.vertices):
                t = max(0.0, min(1.0, (float(v.co.z) + 1.0) * 0.5))
                dst.data[i].value = lo + t * (hi - lo)
            added_attrs.append(aname)
        elif dtype in ("FLOAT_COLOR", "BYTE_COLOR"):
            cols = []
            for d in src.data:
                try:
                    c = tuple(float(d.color[j]) for j in range(4))
                    if all(math.isfinite(x) for x in c):
                        cols.append(c)
                except (TypeError, IndexError, ValueError):
                    pass
            if not cols:
                continue
            pal = _sample_attr_palette(cols, 64)
            dst = mesh.attributes.new(name=aname, type="FLOAT_COLOR", domain="POINT")
            n_pal = len(pal)
            for i, v in enumerate(mesh.vertices):
                t = max(0.0, min(1.0, (float(v.co.z) + 1.0) * 0.5))
                dst.data[i].color = pal[min(n_pal - 1, int(t * n_pal))]
            if aname in resolved_vcols and hasattr(mesh, "color_attributes"):
                idx = mesh.color_attributes.find(aname)
                if idx >= 0:
                    mesh.color_attributes.active_color_index = idx
                    if aname == default_vcol_name or not mesh.color_attributes.default_color_name:
                        mesh.color_attributes.default_color_name = aname
            added_attrs.append(aname)
        elif dtype == "FLOAT_VECTOR":
            vecs = []
            for d in src.data:
                try:
                    vc = tuple(float(d.vector[j]) for j in range(3))
                    if all(math.isfinite(x) for x in vc):
                        vecs.append(vc)
                except (TypeError, IndexError, ValueError):
                    pass
            if not vecs:
                continue
            pal = _sample_attr_palette(vecs, 64)
            dst = mesh.attributes.new(name=aname, type="FLOAT_VECTOR", domain="POINT")
            n_pal = len(pal)
            for i, v in enumerate(mesh.vertices):
                t = max(0.0, min(1.0, (float(v.co.z) + 1.0) * 0.5))
                dst.data[i].vector = pal[min(n_pal - 1, int(t * n_pal))]
            added_attrs.append(aname)
    return (added_attrs, added_props)

def _sock_fp_val(s):
    if s.is_linked:
        lk = s.links[0]
        return ("L", lk.from_node.name, lk.from_socket.identifier)
    if not hasattr(s, "default_value"):
        return ("N",)
    dv = s.default_value
    fv = _as_float(dv)
    if fv is not None:
        return ("F", round(fv, 6))
    try:
        vals = tuple(round(float(x), 6) if math.isfinite(float(x)) else "NF" for x in dv)
        return ("V", vals)
    except (TypeError, ValueError):
        return ("S", str(dv))

def _mat_fingerprint(mat, active_nodes, is_vol):
    nt = mat.node_tree
    parts = [bool(mat.use_nodes), bool(is_vol), len(nt.nodes), len(nt.links)]
    for n, _, sh_ctx in active_nodes:
        bid = n.bl_idname
        extra = ()
        if bid == "ShaderNodeMath":
            extra = (n.operation, bool(n.use_clamp))
        elif bid in ("ShaderNodeMix", "ShaderNodeMixRGB"):
            extra = (
                getattr(n, "data_type", ""),
                getattr(n, "blend_type", ""),
                bool(getattr(n, "clamp_factor", False)),
                bool(getattr(n, "clamp_result", False)),
                getattr(n, "factor_mode", ""),
            )
        elif bid == "ShaderNodeMapRange":
            extra = (getattr(n, "data_type", ""), n.interpolation_type, bool(n.clamp))
        elif bid == "ShaderNodeClamp":
            extra = (n.clamp_type,)
        elif bid == "ShaderNodeValToRGB":
            cr = n.color_ramp
            extra = (
                cr.color_mode,
                cr.interpolation,
                tuple((round(float(e.position), 6), tuple(round(float(c), 6) for c in e.color)) for e in cr.elements),
            )
        elif bid == "ShaderNodeValue":
            fv = _as_float(n.outputs[0].default_value)
            extra = (round(fv, 6) if fv is not None else "NF",)
        elif bid == "ShaderNodeRGB":
            extra = (tuple(round(float(c), 6) for c in n.outputs[0].default_value),)
        elif bid == "ShaderNodeTexImage":
            extra = (n.image.name if n.image is not None else "",)
        elif bid == "ShaderNodeTexWave":
            extra = (n.wave_type, n.bands_direction, n.wave_profile)
        elif bid == "ShaderNodeAttribute":
            extra = (n.attribute_type, n.attribute_name)
        elif bid == "ShaderNodeVertexColor":
            extra = (n.layer_name,)
        ins = tuple(_sock_fp_val(s) for s in n.inputs)
        parts.append((n.name, bid, bool(sh_ctx), _is_muted(n), extra, ins))
    return tuple(parts)

def _eval_cycles_exr(mat, obj, is_vol, active_nodes):
    rig = _get_oracle_rig()
    orig_scene = bpy.context.scene
    orig_frame = orig_scene.frame_current
    eval_scene = rig["scene"]
    eval_obj = rig["obj"]
    cam_o = rig["cam_obj"]
    cam_d = rig["cam_data"]
    mesh = rig["m_cub"] if is_vol else rig["m_sph"]
    exr_path = rig["exr_path"]

    center = (0.0, 0.0, 0.25)
    if obj is not None:
        bb_c = _world_bbox(obj)["center"]
        if all(math.isfinite(v) for v in bb_c):
            center = (float(bb_c[0]), float(bb_c[1]), float(bb_c[2]))
    cx, cy, cz = center

    eval_obj.data = mesh
    mesh.materials.clear()
    mesh.materials.append(mat)
    eval_obj.location = (cx, cy, cz)
    eval_obj.scale = (0.5, 0.5, 0.5)
    eval_obj.color = tuple(float(c) for c in obj.color) if obj is not None else (1.0, 1.0, 1.0, 1.0)
    eval_obj.pass_index = int(obj.pass_index) if obj is not None else 0

    cam_o.location = (cx, cy - 3.0, cz)
    cam_o.rotation_euler = (math.pi * 0.5, 0.0, 0.0)
    cam_d.ortho_scale = 0.98 if is_vol else 1.0

    added_attrs, added_props = _transfer_obj_attributes(obj, eval_obj, mesh, active_nodes)
    try:
        eval_scene.frame_set(orig_frame)
        eval_scene.view_layers[0].update()
        bpy.ops.render.render(write_still=True, scene=eval_scene.name)
        img = bpy.data.images.load(exr_path, check_existing=False)
        try:
            px = list(img.pixels)
        finally:
            bpy.data.images.remove(img)
        return _extract_cycles_radiance(px, 24, 24, sphere_mask=not is_vol)
    finally:
        for aname in added_attrs:
            attr = mesh.attributes.get(aname)
            if attr is not None:
                mesh.attributes.remove(attr)
        if added_attrs and hasattr(mesh, "color_attributes"):
            mesh.color_attributes.default_color_name = ""
            mesh.color_attributes.active_color_name = ""
        for pk in added_props:
            if pk in eval_obj:
                del eval_obj[pk]
        mesh.materials.clear()
        orig_scene.frame_set(orig_frame)

def _inspect_vfx_material(mat, obj=None):
    if mat is None:
        return {
            "name": "", "node_types": [], "effective_emission": 0.0,
            "blackbody_intensity": 0.0, "blackbody_temps": [], "emission_colors": [],
            "ramp_stops": [], "emission_modulated": False, "has_wave": False,
            "has_periodic_z": False, "has_turbulence_node": False, "has_translucency": False,
            "has_glass_bsdf": False, "ior": None, "transmission": None, "alpha": None,
            "noise_params": [],
        }

    nt = mat.node_tree if mat.use_nodes else None
    active_out = nt.get_output_node("CYCLES") if nt is not None else None
    active_nodes = _collect_active_nodes(active_out)

    nset, sh_nset = set(), set()
    has_trig, has_multi_ramp, em_mod_link, has_tr = False, False, False, False
    has_linked_bb, has_other_em = False, False
    bbi = 0.0
    ior_glass = ior_any = tr = al = None
    bt, rs, np_vals = [], [], []

    for n, gs, sh_ctx in active_nodes:
        bid = n.bl_idname
        nset.add(bid)
        if sh_ctx:
            sh_nset.add(bid)
            if bid not in _NON_EMITTING_SHADERS and bid not in _EM_NODES and bid != "ShaderNodeVolumeCoefficients":
                has_other_em = True
        if bid in _EM_NODES:
            is_pr = bid.endswith("Principled")
            ss = _in(n, "Emission Strength" if is_pr else "Strength")
            cs = _in(n, "Emission Color" if is_pr else "Color")
            if (ss is not None and ss.is_linked) or (cs is not None and cs.is_linked):
                em_mod_link = True
            if bid == "ShaderNodeBsdfPrincipled" and sh_ctx:
                al_s = _in(n, "Alpha")
                v_ior = _simple_scalar(_in(n, "IOR"), gs)
                v_tr = _simple_scalar(_in(n, "Transmission Weight", "Transmission"), gs)
                v_al = _simple_scalar(al_s, gs)
                em_v = _simple_scalar(ss, gs)
                if em_v is None or em_v > _E:
                    has_other_em = True
                if v_tr is not None:
                    tr = v_tr if tr is None else max(tr, v_tr)
                if v_al is not None:
                    al = v_al if al is None else min(al, v_al)
                if v_ior is not None:
                    ior_any = v_ior
                    if v_tr is not None and v_tr >= 0.50:
                        ior_glass = v_ior
                if (al_s is not None and al_s.is_linked) or (v_al is not None and v_al < 0.85) or (v_tr is not None and v_tr > 0.20):
                    has_tr = True
            elif bid == "ShaderNodeVolumePrincipled" and sh_ctx:
                bb_s = _in(n, "Blackbody Intensity")
                v_bbi = _simple_scalar(bb_s, gs)
                t = _simple_scalar(_in(n, "Temperature"), gs)
                em_v = _simple_scalar(ss, gs)
                if v_bbi is not None and v_bbi > bbi and (t is None or t > _E):
                    bbi = v_bbi
                elif v_bbi is None and bb_s is not None and bb_s.is_linked and (t is None or t > _E) and (em_v is not None and em_v <= _E):
                    has_linked_bb = True
                if em_v is None or em_v > _E:
                    has_other_em = True
                if t is not None:
                    bt.append(t)
            elif sh_ctx:
                em_v = _simple_scalar(ss, gs)
                if em_v is None or em_v > _E:
                    has_other_em = True
        elif bid == "ShaderNodeVolumeCoefficients" and sh_ctx:
            ec = _in(n, "Emission Coefficients")
            ec_rgb = _as_rgb(ec.default_value) if (ec is not None and not ec.is_linked and hasattr(ec, "default_value")) else None
            if ec is None or ec.is_linked or ec_rgb is None or max(ec_rgb) > _E:
                has_other_em = True
        elif bid == "ShaderNodeBsdfGlass" and sh_ctx:
            v_ior = _simple_scalar(_in(n, "IOR"), gs)
            if v_ior is not None:
                ior_glass = v_ior
                ior_any = v_ior
        elif bid == "ShaderNodeBlackbody":
            t = _simple_scalar(_in(n, "Temperature"), gs)
            if t is not None:
                bt.append(t)
        elif bid == "ShaderNodeValToRGB":
            has_multi_ramp |= len(n.color_ramp.elements) >= 3
            rs.extend(c for el in n.color_ramp.elements for c in [_as_rgb(el.color)] if c is not None)
        elif bid in _TURB_NODES:
            ks = ("Scale",) if bid == "ShaderNodeTexWave" else ("Scale", "Detail", "Distortion", "Roughness")
            np_vals.extend(round(sv, 5) for k in ks for sv in [_simple_scalar(_in(n, k), gs)] if sv is not None)
        elif bid == "ShaderNodeMath" and n.operation in _PERIODIC_OPS:
            has_trig = True

    if active_out is None:
        eff_em, cyc_cols, cyc_lum_mod, cyc_col_mod = (0.0, [], False, False)
    else:
        surf_node, surf_active = _resolve_shader_leaf(_in(active_out, "Surface"))
        vol_node, vol_active = _resolve_shader_leaf(_in(active_out, "Volume"))
        if (not surf_active) and (not vol_active):
            eff_em, cyc_cols, cyc_lum_mod, cyc_col_mod = (0.0, [], False, False)
        else:
            is_vol = vol_active and (
                (not surf_active)
                or (surf_node is not None and surf_node.bl_idname == "ShaderNodeBsdfTransparent")
            )
            has_drivers = bool(
                (mat.animation_data and mat.animation_data.drivers)
                or (nt is not None and nt.animation_data and nt.animation_data.drivers)
            )
            has_attr_nodes = bool(nset & {"ShaderNodeAttribute", "ShaderNodeVertexColor"})
            is_obj_dep = bool(nset & _OBJ_DEP_NODES)
            cache_key = None
            if (not has_drivers) and (not has_attr_nodes):
                cur_frame = bpy.context.scene.frame_current
                fp = _mat_fingerprint(mat, active_nodes, is_vol)
                if not is_obj_dep:
                    cache_key = (mat.name, cur_frame, fp)
                else:
                    oc = tuple(round(float(c), 4) for c in obj.color) if obj is not None else None
                    op = int(obj.pass_index) if obj is not None else 0
                    ocenter = tuple(round(float(v), 4) for v in _world_bbox(obj)["center"]) if obj is not None else (0.0, 0.0, 0.25)
                    cache_key = (mat.name, cur_frame, fp, obj.name if obj is not None else None, oc, op, ocenter)
            if cache_key is not None and cache_key in _ORACLE_CACHE:
                eff_em, cyc_cols, cyc_lum_mod, cyc_col_mod = _ORACLE_CACHE[cache_key]
            else:
                res_exr = _eval_cycles_exr(mat, obj, is_vol, active_nodes)
                eff_em, cyc_cols, cyc_lum_mod, cyc_col_mod = res_exr
                if cache_key is not None:
                    _ORACLE_CACHE[cache_key] = res_exr

    off = eff_em <= _E
    if (not off) and has_linked_bb and (not has_other_em) and bbi <= _E:
        bbi = max(1.0, float(eff_em))
    cyc_mod = cyc_col_mod or (cyc_lum_mod and not has_tr)
    return {
        "name": mat.name,
        "node_types": sorted(nset),
        "effective_emission": 0.0 if off else float(eff_em),
        "blackbody_intensity": 0.0 if off else float(bbi),
        "blackbody_temps": bt,
        "emission_colors": [] if off else cyc_cols,
        "ramp_stops": [] if (off or cyc_cols) else rs,
        "emission_modulated": False if off else bool(cyc_mod or em_mod_link),
        "has_wave": "ShaderNodeTexWave" in nset,
        "has_periodic_z": bool(
            (nset & {"ShaderNodeTexCoord", "ShaderNodeNewGeometry"})
            and ("ShaderNodeSeparateXYZ" in nset)
            and (has_trig or has_multi_ramp or ("ShaderNodeTexImage" in nset))
        ),
        "has_turbulence_node": bool(nset & _TURB_NODES),
        "has_translucency": has_tr or bool(sh_nset & _TRANS_NODES),
        "has_glass_bsdf": "ShaderNodeBsdfGlass" in sh_nset,
        "ior": ior_glass if ior_glass is not None else ior_any,
        "transmission": tr,
        "alpha": al,
        "noise_params": np_vals,
    }

def _obj_vfx_state(obj):
    if obj is None:
        return None
    slot_mats = []
    if obj.type in ("MESH", "CURVE"):
        if hasattr(obj, "material_slots") and obj.material_slots:
            slot_mats = [s.material for s in obj.material_slots if s.material is not None]
        elif obj.data and hasattr(obj.data, "materials"):
            slot_mats = [m for m in obj.data.materials if m is not None]
    mats = [_inspect_vfx_material(m, obj) for m in slot_mats]
    max_em = max((m["effective_emission"] for m in mats), default=0.0)
    max_bb = max((m["blackbody_intensity"] for m in mats), default=0.0)
    scale_max = max((abs(float(s)) for s in obj.scale), default=0.0)
    active = (not bool(obj.hide_render)) and (scale_max > 0.02) and ((max_em > 0.05) or (max_bb > 0.05))
    return {
        "name": obj.name,
        "hide_render": bool(obj.hide_render),
        "scale_max": scale_max,
        "effective_emission": max_em,
        "blackbody_intensity": max_bb,
        "active": active,
        "bbox": _world_bbox(obj),
        "materials": mats,
    }
"""

_VFX_ORACLE_SEQ = 0


def _exec_bpy(mcp_client: McpStdioClient, body: str, *, timeout: float = 60.0) -> dict[str, Any]:
    """Execute a Safe-Mode compliant Blender Python snippet and return its parsed result dict."""
    code = _SAFE_VFX_PRELUDE + "\n" + body
    res = mcp_client.call_tool("execute_blender_code", {"code": code}, timeout=timeout)
    assert not is_mcp_error_result(res), (
        f"execute_blender_code failed: {extract_mcp_tool_text(res) or res!r}"
    )
    payload = extract_mcp_tool_json(res)
    if isinstance(payload, dict) and isinstance(payload.get("result"), dict):
        return payload["result"]
    assert isinstance(payload, dict), f"Expected dict result from execute_blender_code, got {payload!r}"
    return payload


def _resolve_exported_blend(
    payload: Any,
    temp_artifact_name: TempArtifactManager,
    expected_rel: str,
) -> Path:
    """Resolve an exported `.blend` strictly inside `realpath(artifacts_dir)`."""
    artifacts_dir = temp_artifact_name.artifacts_dir
    real_root = artifacts_dir.resolve()
    candidates: list[Path] = []
    if isinstance(payload, dict):
        for key in ("path", "output_path", "filepath", "file_path", "saved_path", "blend_path"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                p = Path(val.strip())
                if p.is_absolute():
                    candidates.append(p)
                else:
                    candidates.append(artifacts_dir / p)
                    candidates.append(artifacts_dir.parent / p)
    candidates.append(temp_artifact_name.path_for(expected_rel))
    for cand in candidates:
        if cand.is_file():
            resolved = cand.resolve()
            if real_root not in resolved.parents:
                raise AssertionError(
                    f"Exported blend {resolved} escaped artifacts jail {real_root}"
                )
            return resolved
    raise AssertionError(
        f"Exported .blend for {expected_rel!r} not found; checked {[str(c) for c in candidates]} "
        f"(payload={payload!r})"
    )


def _exec_vfx_cycles_probe(
    mcp_client: McpStdioClient,
    blender_bin: Path,
    temp_artifact_name: TempArtifactManager,
    body: str,
    *,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Export live daemon scene to jailed `.blend` and run the real Cycles CPU EXR VFX oracle."""
    global _VFX_ORACLE_SEQ
    _VFX_ORACLE_SEQ += 1
    out_name = temp_artifact_name(f"vfx_oracle_{_VFX_ORACLE_SEQ}.blend")
    exp_res = mcp_client.call_tool(
        "export_scene",
        {"format": "blend", "output_name": out_name},
        timeout=timeout,
    )
    assert not is_mcp_error_result(exp_res), (
        f"export_scene('blend') failed: {extract_mcp_tool_text(exp_res) or exp_res!r}"
    )
    try:
        exp_payload = extract_mcp_tool_json(exp_res)
    except (ValueError, TypeError):
        exp_payload = {}
    blend_path = _resolve_exported_blend(exp_payload, temp_artifact_name, out_name)

    with tempfile.TemporaryDirectory(prefix="e2e_vfx_oracle_") as tmpdir:
        tmp_path = Path(tmpdir)
        script_path = tmp_path / "oracle_script.py"
        exr_path = tmp_path / "swatch.exr"
        script_src = (
            _VFX_ORACLE_PRELUDE
            + "\n"
            + body
            + "\n"
            + f"print({BLEND_INSPECT_SENTINEL!r} + json.dumps(result, allow_nan=False))\n"
        )
        script_path.write_text(script_src, encoding="utf-8")

        proc = run_blender_background(
            blender_bin,
            [
                "--disable-autoexec",
                str(blend_path),
                "--python-exit-code",
                "1",
                "--python",
                str(script_path),
                "--",
                str(exr_path),
            ],
            timeout=timeout,
            text=True,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"Cycles VFX oracle exited with rc={proc.returncode} for {blend_path.name}\n"
                f"stderr:\n{(proc.stderr or '')[-4096:]}\n"
                f"stdout:\n{(proc.stdout or '')[-4096:]}"
            )

        for line in reversed((proc.stdout or "").splitlines()):
            if line.startswith(BLEND_INSPECT_SENTINEL):
                payload = json.loads(line[len(BLEND_INSPECT_SENTINEL) :])
                if not isinstance(payload, dict):
                    raise AssertionError(
                        f"Expected dict result from Cycles VFX oracle, got {payload!r}"
                    )
                return payload

        raise AssertionError(
            f"Cycles VFX oracle did not emit {BLEND_INSPECT_SENTINEL!r} for {blend_path.name}\n"
            f"stderr:\n{(proc.stderr or '')[-4096:]}\n"
            f"stdout:\n{(proc.stdout or '')[-4096:]}"
        )


def _assert_object_info(mcp_client: McpStdioClient, name: str) -> dict[str, Any]:
    res = mcp_client.call_tool("get_object_info", {"name": name}, timeout=30.0)
    assert not is_mcp_error_result(res), f"get_object_info({name!r}) failed: {extract_mcp_tool_text(res)}"
    data = extract_mcp_tool_json(res)
    assert isinstance(data, dict)
    return data


def _collect_shader_colors(mats: list[dict[str, Any]]) -> list[list[float]]:
    cols: list[list[float]] = []
    for m in mats:
        cols.extend(m.get("emission_colors", []))
        cols.extend(m.get("ramp_stops", []))
    return cols


def _render_closeup_rgb(
    mcp_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
    camera_preset: str,
    suffix: str,
) -> Any:
    """Switch camera preset, render fast 320x180 8-sample Cycles preview, verify PNG, return RGB array."""
    cam_res = mcp_client.call_tool("set_camera_view", {"preset": camera_preset}, timeout=30.0)
    assert not is_mcp_error_result(cam_res), (
        f"set_camera_view({camera_preset!r}) failed: {extract_mcp_tool_text(cam_res)}"
    )

    out_name = temp_artifact_name(suffix)
    res = mcp_client.call_tool(
        "render_preview",
        {
            "width": 320,
            "height": 180,
            "samples": 8,
            "engine": "CYCLES",
            "denoise": True,
            "glare": True,
            "output_name": out_name,
            "return_image": True,
        },
        timeout=180.0,
    )
    assert not is_mcp_error_result(res), (
        f"render_preview({camera_preset!r}) failed: {extract_mcp_tool_text(res)}"
    )
    images = extract_mcp_images(res)
    assert len(images) >= 1, f"Expected PNG ImageContent from render_preview({camera_preset!r})"
    mime, png_bytes = images[0]
    assert mime == "image/png"
    hdr = parse_png_header(png_bytes)
    assert hdr["valid"] is True and hdr["width"] == 320 and hdr["height"] == 180
    return decode_image_rgb(png_bytes)


# =============================================================================
# Feature F13 — Argon (`Ar`) Breakdown Arcs & Striated Blue-Violet Plasma (5 tests)
# =============================================================================


@pytest.mark.tier1
def test_t1_f13_argon_plasma_core_blue_violet_spectral_shader(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    blender_bin: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F13: `Argon_Plasma_Core` is visible with active royal blue-violet / lavender plasma emission."""
    _ = built_lab_scene
    probe = _exec_vfx_cycles_probe(
        mcp_stdio_client,
        blender_bin,
        temp_artifact_name,
        """
o = bpy.data.objects.get("Argon_Plasma_Core")
assert o is not None, "Argon_Plasma_Core missing"
result = _obj_vfx_state(o)
""",
    )
    assert probe["hide_render"] is False
    assert probe["scale_max"] >= 0.1
    assert probe["effective_emission"] > 0.5, f"Argon plasma emission too weak: {probe['effective_emission']}"

    cols = _collect_shader_colors(probe["materials"])
    assert cols, f"Argon plasma shader missing emission color/ramp stops: {probe['materials']!r}"
    assert any(
        c[2] >= 0.45 and c[2] > c[1] * 1.15 and c[2] >= c[0] * 0.90 and c[0] >= c[1] * 0.80
        for c in cols
    ), f"Argon plasma emission lacks royal blue-violet/lavender spectrum: {cols!r}"


@pytest.mark.tier1
def test_t1_f13_argon_horizontal_striation_wave_modulation(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    blender_bin: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F13: Argon plasma column has horizontal striation wave modulation or physical striation bands."""
    _ = built_lab_scene
    probe = _exec_vfx_cycles_probe(
        mcp_stdio_client,
        blender_bin,
        temp_artifact_name,
        """
core = bpy.data.objects.get("Argon_Plasma_Core")
glass = bpy.data.objects.get("Argon_Tube_Glass")
assert core is not None and glass is not None
g_bb = _world_bbox(glass)
mats = [_inspect_vfx_material(m, core) for m in core.data.materials if m is not None]

band_count = 0
for o in _collection_tree_objects("Station_Argon"):
    if o.type != "MESH" or o.hide_render or o.name in ("Argon_Tube_Glass", "Argon_Plasma_Core"):
        continue
    obb = _world_bbox(o)
    if (
        math.hypot(obb["center"][0] - g_bb["center"][0], obb["center"][1] - g_bb["center"][1]) <= 0.025
        and obb["bmin"][2] >= g_bb["bmin"][2] - 0.01
        and obb["bmax"][2] <= g_bb["bmax"][2] + 0.01
    ):
        omats = [_inspect_vfx_material(m, o) for m in o.data.materials if m is not None]
        if any(m["effective_emission"] > 0.2 for m in omats):
            band_count += 1
            mats.extend(omats)

result = {"mats": mats, "band_count": band_count}
""",
    )
    mats = probe["mats"]
    has_shader_striation = any(m["has_wave"] or m["has_periodic_z"] for m in mats)
    has_modulated_em = any(m["emission_modulated"] or m["has_wave"] or m["has_periodic_z"] for m in mats)
    assert (has_shader_striation and has_modulated_em) or probe["band_count"] >= 4, (
        f"Argon plasma lacks horizontal striation wave modulation or stacked bands: {probe!r}"
    )


@pytest.mark.tier1
def test_t1_f13_argon_breakdown_spark_active_during_s03_f080(
    animated_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    blender_bin: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F13: Argon breakdown spark activates during S03 `f078-f085` (off at `f040`, steady plasma by `f130`)."""
    _ = animated_lab_scene
    f_arc_lo, f_arc_hi = KEY_ANIMATION_FRAMES["argon_breakdown_arc"]
    assert f_arc_lo <= 80 <= f_arc_hi
    assert STORYBOARD_SHOTS["S03"]["start_frame"] <= 80 <= STORYBOARD_SHOTS["S03"]["end_frame"]

    probe = _exec_vfx_cycles_probe(
        mcp_stdio_client,
        blender_bin,
        temp_artifact_name,
        """
scene = bpy.context.scene
orig_frame = scene.frame_current
samples = {}
try:
    glass = bpy.data.objects.get("Argon_Tube_Glass")
    core = bpy.data.objects.get("Argon_Plasma_Core")
    assert glass is not None and core is not None
    g_bb = _world_bbox(glass)

    scene.frame_set(80)
    bpy.context.view_layer.update()
    named_sparks = []
    unnamed_sparks = []
    for o in _collection_tree_objects("Station_Argon"):
        if o.type not in ("MESH", "CURVE") or o.name in ("Argon_Tube_Glass", "Argon_Plasma_Core"):
            continue
        nl = o.name.lower()
        if any(k in nl for k in ("spark", "arc", "bolt", "breakdown", "filament")):
            named_sparks.append(o)
            continue
        if any(k in nl for k in ("band", "striation", "plasma")):
            continue
        obb = _world_bbox(o)
        inside_x = abs(obb["center"][0] - g_bb["center"][0]) <= 0.04
        if inside_x and o.data is not None:
            has_em = any(_inspect_vfx_material(m, o)["effective_emission"] > 0.1 for m in o.data.materials if m is not None)
            if has_em:
                unnamed_sparks.append(o)
    spark_objs = named_sparks if named_sparks else unnamed_sparks

    for fr in (40, 78, 80, 82, 85, 130):
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        sp_states = [_obj_vfx_state(s) for s in spark_objs]
        samples[str(fr)] = {
            "core": _obj_vfx_state(core),
            "sparks": sp_states,
        }
finally:
    scene.frame_set(orig_frame)
    bpy.context.view_layer.update()

result = {"samples": samples, "has_spark_objs": len(spark_objs) > 0}
""",
    )
    s40 = probe["samples"]["40"]
    s80 = probe["samples"]["80"]
    s130 = probe["samples"]["130"]

    assert s40["core"]["active"] is False, f"Argon plasma should be OFF at f=40 (S01): {s40['core']!r}"
    assert all(not sp["active"] for sp in s40["sparks"]), f"Argon spark should be OFF at f=40: {s40['sparks']!r}"

    spark_active_80 = any(
        (not sp["hide_render"]) and sp["scale_max"] >= 0.05 and sp["effective_emission"] > 0.5
        for sp in s80["sparks"]
    )
    arc_window_ems = [probe["samples"][str(f)]["core"]["effective_emission"] for f in (78, 80, 82, 85)]
    core_breakdown_80 = s80["core"]["active"] and (max(arc_window_ems) > 0.5)
    assert spark_active_80 or core_breakdown_80, (
        f"Expected Argon breakdown arc/spark active at S03 f=80: {s80!r}"
    )

    assert s130["core"]["hide_render"] is False and s130["core"]["effective_emission"] > 0.5, (
        f"Argon plasma core should be steady ON at S04 f=130: {s130['core']!r}"
    )
    if spark_active_80:
        max_sp_80 = max(sp["effective_emission"] for sp in s80["sparks"] if sp["active"])
        active_sp_130 = [sp["effective_emission"] for sp in s130["sparks"] if sp["active"]]
        assert (not active_sp_130) or max(active_sp_130) < max_sp_80, (
            f"Transient breakdown spark did not subside by f=130: f80={s80['sparks']!r}, f130={s130['sparks']!r}"
        )


@pytest.mark.tier1
def test_t1_f13_argon_configure_station_toggle_and_intensity(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    blender_bin: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F13: `configure_element_station('argon', enabled, intensity)` toggles and scales Argon emission."""
    _ = mutable_lab_scene

    def _measure_argon() -> dict[str, Any]:
        return _exec_vfx_cycles_probe(
            mcp_stdio_client,
            blender_bin,
            temp_artifact_name,
            """
core = bpy.data.objects.get("Argon_Plasma_Core")
assert core is not None
st = _obj_vfx_state(core)
st["light_energy"] = _station_light_energy("Station_Argon", -0.54)
result = st
""",
        )

    r_off = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "argon", "enabled": False},
        timeout=30.0,
    )
    assert not is_mcp_error_result(r_off), extract_mcp_tool_text(r_off)
    off_st = _measure_argon()
    assert off_st["active"] is False, f"Argon should be OFF after enabled=False: {off_st!r}"

    r_low = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "argon", "enabled": True, "intensity": 0.5},
        timeout=30.0,
    )
    assert not is_mcp_error_result(r_low), extract_mcp_tool_text(r_low)
    low_st = _measure_argon()
    assert low_st["hide_render"] is False and low_st["effective_emission"] > 0.1

    r_high = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "argon", "enabled": True, "intensity": 2.0},
        timeout=30.0,
    )
    assert not is_mcp_error_result(r_high), extract_mcp_tool_text(r_high)
    high_st = _measure_argon()
    assert high_st["hide_render"] is False

    low_total = low_st["effective_emission"] + low_st["light_energy"]
    high_total = high_st["effective_emission"] + high_st["light_energy"]
    assert high_total > low_total * 1.15, (
        f"Argon intensity scaling 0.5 -> 2.0 did not increase luminous output: low={low_st!r}, high={high_st!r}"
    )


@pytest.mark.tier1
def test_t1_f13_argon_closeup_cycles_preview_shows_violet_plasma_and_bench_spill(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F13: Cycles CPU `argon_closeup` preview shows royal blue-violet plasma and cool violet benchtop spill."""
    _ = mutable_lab_scene
    rgb = _render_closeup_rgb(mcp_stdio_client, temp_artifact_name, "argon_closeup", "t1_f13_argon.png")
    spec = check_argon_spectral(rgb)
    assert spec["passed"], f"Argon closeup failed spectral check: {spec['reason']} (metrics={spec['metrics']})"

    bench = compute_roi_stats(rgb, 0.05, 0.65, 0.95, 0.98)
    assert bench["max_rgb"][2] >= 30.0 and bench["p95_luma"] >= 8.0, (
        f"Argon closeup benchtop lacks visible specular spill: {bench!r}"
    )
    cool_ratio = bench["color_ratios"]["violet"] + bench["color_ratios"]["blue"]
    assert cool_ratio >= 0.002 or bench["mean_rgb"][2] >= bench["mean_rgb"][1] * 0.95, (
        f"Argon benchtop spill lacks cool violet/blue hue: {bench!r}"
    )


# =============================================================================
# Feature F14 — Carbon (`CH4`) Ignition Latency, C2 Swan Cone & Soot Flame (6 tests)
# =============================================================================


@pytest.mark.tier1
def test_t1_f14_carbon_flame_cone_and_plume_canonical_objects_present(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F14: `Carbon_Flame_Cone` and `Carbon_Flame_Plume` exist in `Station_Carbon` with vertical stratification."""
    _ = built_lab_scene
    for cname in ("Carbon_Flame_Cone", "Carbon_Flame_Plume"):
        info = _assert_object_info(mcp_stdio_client, cname)
        assert info.get("name") == cname

    probe = _exec_bpy(
        mcp_stdio_client,
        """
out = {}
for name in ("Carbon_Flame_Cone", "Carbon_Flame_Plume"):
    o = bpy.data.objects.get(name)
    assert o is not None
    out[name] = {
        "type": o.type,
        "hide_render": bool(o.hide_render),
        "in_col": _obj_in_collection_tree(o, "Station_Carbon"),
        "bbox": _world_bbox(o),
    }
result = out
""",
    )
    cone = probe["Carbon_Flame_Cone"]
    plume = probe["Carbon_Flame_Plume"]
    for rec in (cone, plume):
        assert rec["type"] == "MESH" and rec["hide_render"] is False and rec["in_col"] is True
        assert abs(rec["bbox"]["center"][0] - STATION_X["carbon"]) <= 0.04
        assert abs(rec["bbox"]["center"][1] - 0.0) <= 0.05

    assert plume["bbox"]["bmax"][2] > cone["bbox"]["bmax"][2] + 0.02, (
        f"Carbon soot plume must rise above inner cone: plume={plume['bbox']}, cone={cone['bbox']}"
    )
    assert cone["bbox"]["bmin"][2] <= plume["bbox"]["bmin"][2] + 0.03
    assert plume["bbox"]["dims"][2] >= 0.08
    assert plume["bbox"]["dims"][2] > cone["bbox"]["dims"][2] * 1.25


@pytest.mark.tier1
def test_t1_f14_carbon_c2_swan_cone_cyan_turquoise_emission(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    blender_bin: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F14: `Carbon_Flame_Cone` exhibits bright electric cyan-turquoise C2 Swan-band emission."""
    _ = built_lab_scene
    probe = _exec_vfx_cycles_probe(
        mcp_stdio_client,
        blender_bin,
        temp_artifact_name,
        """
o = bpy.data.objects.get("Carbon_Flame_Cone")
assert o is not None
result = _obj_vfx_state(o)
""",
    )
    assert probe["hide_render"] is False
    assert probe["effective_emission"] > 0.5, f"Carbon inner cone emission too weak: {probe['effective_emission']}"

    cols = _collect_shader_colors(probe["materials"])
    assert cols, f"Carbon_Flame_Cone missing emission color/ramp stops: {probe['materials']!r}"
    assert any(
        c[1] >= 0.25 and c[2] >= 0.25 and c[1] >= c[0] * 1.10 and c[2] >= c[0] * 1.10
        for c in cols
    ), f"Carbon_Flame_Cone lacks electric cyan-turquoise C2 Swan hue: {cols!r}"


@pytest.mark.tier1
def test_t1_f14_carbon_luminous_soot_plume_warm_orange_yellow_emission(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    blender_bin: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F14: `Carbon_Flame_Plume` exhibits warm golden-orange soot emission with turbulence modulation."""
    _ = built_lab_scene
    probe = _exec_vfx_cycles_probe(
        mcp_stdio_client,
        blender_bin,
        temp_artifact_name,
        """
o = bpy.data.objects.get("Carbon_Flame_Plume")
assert o is not None
st = _obj_vfx_state(o)
st["has_turb_mod"] = any(m.type in ("DISPLACE", "WAVE") for m in o.modifiers)
result = st
""",
    )
    assert probe["hide_render"] is False
    assert probe["effective_emission"] > 0.5 or probe["blackbody_intensity"] > 0.1

    cols = _collect_shader_colors(probe["materials"])
    temps = [t for m in probe["materials"] for t in m.get("blackbody_temps", [])]
    warm_rgb = any(c[0] >= 0.45 and c[0] > c[2] * 1.50 and c[1] >= c[2] * 1.10 for c in cols)
    warm_bb = any(1100.0 <= t <= 3200.0 for t in temps)
    assert warm_rgb or warm_bb, (
        f"Carbon_Flame_Plume lacks warm yellow-orange soot spectrum: cols={cols!r}, temps={temps!r}"
    )

    has_turb = probe["has_turb_mod"] or any(m["has_turbulence_node"] for m in probe["materials"])
    assert has_turb, f"Carbon_Flame_Plume lacks procedural turbulence/flicker modulation: {probe['materials']!r}"


@pytest.mark.tier1
def test_t1_f14_carbon_ignition_latency_unlit_f244_then_lit_f258(
    animated_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    blender_bin: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F14: Carbon burner stays unlit during 5-frame gas-travel pause (`f244`) then erupts full flame by `f258`."""
    _ = animated_lab_scene
    p_lo, p_hi = KEY_ANIMATION_FRAMES["carbon_unlit_pause"]
    i_lo, i_hi = KEY_ANIMATION_FRAMES["carbon_ignition"]
    assert p_lo <= 244 <= p_hi and i_lo <= 258 <= i_hi

    probe = _exec_vfx_cycles_probe(
        mcp_stdio_client,
        blender_bin,
        temp_artifact_name,
        """
scene = bpy.context.scene
orig_frame = scene.frame_current
samples = {}
try:
    cone = bpy.data.objects.get("Carbon_Flame_Cone")
    plume = bpy.data.objects.get("Carbon_Flame_Plume")
    assert cone is not None and plume is not None
    for fr in (244, 258):
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        samples[str(fr)] = {
            "cone": _obj_vfx_state(cone),
            "plume": _obj_vfx_state(plume),
        }
finally:
    scene.frame_set(orig_frame)
    bpy.context.view_layer.update()
result = samples
""",
    )
    assert probe["244"]["cone"]["active"] is False, f"Carbon cone should be unlit at f=244: {probe['244']['cone']!r}"
    assert probe["244"]["plume"]["active"] is False, f"Carbon plume should be unlit at f=244: {probe['244']['plume']!r}"

    c258 = probe["258"]["cone"]
    p258 = probe["258"]["plume"]
    assert c258["hide_render"] is False and c258["scale_max"] >= 0.2 and c258["effective_emission"] > 0.5
    assert p258["hide_render"] is False and p258["scale_max"] >= 0.2 and (
        p258["effective_emission"] > 0.5 or p258["blackbody_intensity"] > 0.1
    )


@pytest.mark.tier1
def test_t1_f14_carbon_configure_station_intensity_and_turbulence(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    blender_bin: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F14: `configure_element_station('carbon', enabled, intensity, flame_turbulence)` scales and toggles flame."""
    _ = mutable_lab_scene

    def _measure_carbon() -> dict[str, Any]:
        return _exec_vfx_cycles_probe(
            mcp_stdio_client,
            blender_bin,
            temp_artifact_name,
            """
cone = bpy.data.objects.get("Carbon_Flame_Cone")
plume = bpy.data.objects.get("Carbon_Flame_Plume")
assert cone is not None and plume is not None
c_st = _obj_vfx_state(cone)
p_st = _obj_vfx_state(plume)
disp_str = [float(m.strength) for m in plume.modifiers if m.type == "DISPLACE"]
noise_vals = [v for m in p_st["materials"] for v in m["noise_params"]]
result = {
    "cone": c_st,
    "plume": p_st,
    "light_energy": _station_light_energy("Station_Carbon", -0.18),
    "disp_str": disp_str,
    "noise_vals": noise_vals,
}
""",
        )

    r_low = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "carbon", "enabled": True, "intensity": 0.5, "flame_turbulence": 0.4},
        timeout=30.0,
    )
    assert not is_mcp_error_result(r_low), extract_mcp_tool_text(r_low)
    low = _measure_carbon()

    r_high = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "carbon", "enabled": True, "intensity": 2.0, "flame_turbulence": 2.0},
        timeout=30.0,
    )
    assert not is_mcp_error_result(r_high), extract_mcp_tool_text(r_high)
    high_payload = extract_mcp_tool_json(r_high)
    high = _measure_carbon()

    low_out = low["cone"]["effective_emission"] + low["plume"]["effective_emission"] + low["light_energy"]
    high_out = high["cone"]["effective_emission"] + high["plume"]["effective_emission"] + high["light_energy"]
    assert high_out > low_out * 1.15, (
        f"Carbon intensity scaling 0.5 -> 2.0 did not increase output: low={low_out:.3f}, high={high_out:.3f}"
    )

    turb_changed = (
        low["noise_vals"] != high["noise_vals"]
        or low["disp_str"] != high["disp_str"]
        or ("flame_turbulence" in str(high_payload))
    )
    assert turb_changed, f"flame_turbulence update not reflected in scene or tool response: {high_payload!r}"

    r_off = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "carbon", "enabled": False},
        timeout=30.0,
    )
    assert not is_mcp_error_result(r_off), extract_mcp_tool_text(r_off)
    off = _measure_carbon()
    assert off["cone"]["active"] is False and off["plume"]["active"] is False


@pytest.mark.tier1
def test_t1_f14_carbon_closeup_cycles_preview_shows_cyan_cone_and_amber_plume(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F14: Cycles CPU `carbon_closeup` preview shows stratified cyan C2 Swan cone and amber soot plume."""
    _ = mutable_lab_scene
    rgb = _render_closeup_rgb(mcp_stdio_client, temp_artifact_name, "carbon_closeup", "t1_f14_carbon.png")
    spec = check_carbon_spectral(rgb, check_stratification=True)
    assert spec["passed"], f"Carbon closeup failed spectral check: {spec['reason']} (metrics={spec['metrics']})"


# =============================================================================
# Feature F15 — Hydrogen (`H2`) Starting Vortex Ring & Pale Blue Flame (5 tests)
# =============================================================================


@pytest.mark.tier1
def test_t1_f15_hydrogen_flame_vortex_and_plume_canonical_objects(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F15: `Hydrogen_Flame_Vortex` and `Hydrogen_Flame_Plume` exist in `Station_Hydrogen` above the nozzle."""
    _ = built_lab_scene
    for cname in ("Hydrogen_Flame_Vortex", "Hydrogen_Flame_Plume"):
        info = _assert_object_info(mcp_stdio_client, cname)
        assert info.get("name") == cname

    probe = _exec_bpy(
        mcp_stdio_client,
        """
out = {}
for name in ("Hydrogen_Flame_Vortex", "Hydrogen_Flame_Plume"):
    o = bpy.data.objects.get(name)
    assert o is not None
    out[name] = {
        "type": o.type,
        "hide_render": bool(o.hide_render),
        "in_col": _obj_in_collection_tree(o, "Station_Hydrogen"),
        "bbox": _world_bbox(o),
    }
result = out
""",
    )
    vortex = probe["Hydrogen_Flame_Vortex"]
    plume = probe["Hydrogen_Flame_Plume"]
    for rec in (vortex, plume):
        assert rec["type"] == "MESH" and rec["in_col"] is True
        assert abs(rec["bbox"]["center"][0] - STATION_X["hydrogen"]) <= 0.04
        assert abs(rec["bbox"]["center"][1] - 0.0) <= 0.05

    assert plume["hide_render"] is False
    assert plume["bbox"]["bmin"][2] >= 0.12
    assert plume["bbox"]["dims"][2] >= 0.06


@pytest.mark.tier1
def test_t1_f15_hydrogen_pale_sapphire_blue_low_luminosity_shader(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    blender_bin: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F15: `Hydrogen_Flame_Plume` uses translucent pale sapphire-blue shader dimmer than Carbon's soot plume."""
    _ = built_lab_scene
    probe = _exec_vfx_cycles_probe(
        mcp_stdio_client,
        blender_bin,
        temp_artifact_name,
        """
h = bpy.data.objects.get("Hydrogen_Flame_Plume")
c = bpy.data.objects.get("Carbon_Flame_Plume")
assert h is not None and c is not None
result = {
    "hydrogen": _obj_vfx_state(h),
    "carbon": _obj_vfx_state(c),
    "h_light": _station_light_energy("Station_Hydrogen", 0.18),
    "c_light": _station_light_energy("Station_Carbon", -0.18),
}
""",
    )
    h = probe["hydrogen"]
    c = probe["carbon"]
    assert h["hide_render"] is False and h["effective_emission"] > 0.1

    cols = _collect_shader_colors(h["materials"])
    assert cols, f"Hydrogen_Flame_Plume missing emission color/ramp stops: {h['materials']!r}"
    assert any(col[2] >= 0.35 and col[2] > col[0] * 1.25 and col[2] >= col[1] * 1.00 for col in cols), (
        f"Hydrogen flame lacks pale sapphire/cobalt-blue spectrum: {cols!r}"
    )

    assert any(m["has_translucency"] for m in h["materials"]), (
        f"Hydrogen flame shader lacks translucent blending/volume nodes: {h['materials']!r}"
    )
    assert (h["effective_emission"] < c["effective_emission"]) or (probe["h_light"] < probe["c_light"]), (
        f"Hydrogen flame must be dimmer than Carbon soot plume: "
        f"h_em={h['effective_emission']:.3f}, c_em={c['effective_emission']:.3f}, "
        f"h_light={probe['h_light']:.3f}, c_light={probe['c_light']:.3f}"
    )


@pytest.mark.tier1
def test_t1_f15_hydrogen_slender_geometry_narrower_than_carbon(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F15: `Hydrogen_Flame_Plume` is slender and strictly narrower than Carbon's billowing soot plume."""
    _ = built_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
h = bpy.data.objects.get("Hydrogen_Flame_Plume")
c = bpy.data.objects.get("Carbon_Flame_Plume")
assert h is not None and c is not None
result = {"h_dims": _world_bbox(h)["dims"], "c_dims": _world_bbox(c)["dims"]}
""",
    )
    hd = probe["h_dims"]
    cd = probe["c_dims"]
    h_w = max(hd[0], hd[1])
    c_w = max(cd[0], cd[1])
    h_area = hd[0] * hd[1]
    c_area = cd[0] * cd[1]

    assert hd[2] > h_w * 2.0, f"Hydrogen flame not slender: dims={hd}"
    assert h_w < c_w * 0.92 and h_area < c_area * 0.85, (
        f"Hydrogen flame not strictly narrower than Carbon: h_dims={hd}, c_dims={cd}"
    )
    assert hd[2] <= cd[2] * 1.05, f"Hydrogen height ({hd[2]:.4f}) exceeds Carbon soot height ({cd[2]:.4f})"


@pytest.mark.tier1
def test_t1_f15_hydrogen_starting_vortex_ring_active_at_s13_f405(
    animated_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    blender_bin: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F15: `Hydrogen_Flame_Vortex` starting puff activates at S13 `f405` (off at `f350`, steady plume by `f450`)."""
    _ = animated_lab_scene
    v_lo, v_hi = KEY_ANIMATION_FRAMES["hydrogen_vortex_puff"]
    assert v_lo <= 405 <= v_hi
    assert STORYBOARD_SHOTS["S13"]["start_frame"] <= 405 <= STORYBOARD_SHOTS["S13"]["end_frame"]

    probe = _exec_vfx_cycles_probe(
        mcp_stdio_client,
        blender_bin,
        temp_artifact_name,
        """
scene = bpy.context.scene
orig_frame = scene.frame_current
samples = {}
try:
    vortex = bpy.data.objects.get("Hydrogen_Flame_Vortex")
    plume = bpy.data.objects.get("Hydrogen_Flame_Plume")
    assert vortex is not None and plume is not None
    for fr in (350, 405, 450):
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        samples[str(fr)] = {
            "vortex": _obj_vfx_state(vortex),
            "plume": _obj_vfx_state(plume),
        }
finally:
    scene.frame_set(orig_frame)
    bpy.context.view_layer.update()
result = samples
""",
    )
    assert probe["350"]["vortex"]["active"] is False
    assert probe["350"]["plume"]["active"] is False

    v405 = probe["405"]["vortex"]
    assert v405["hide_render"] is False and v405["scale_max"] >= 0.1 and v405["effective_emission"] > 0.1, (
        f"Hydrogen_Flame_Vortex should be active at S13 f=405: {v405!r}"
    )
    assert v405["bbox"]["bmin"][2] >= 0.12

    p450 = probe["450"]["plume"]
    assert p450["hide_render"] is False and p450["scale_max"] >= 0.2 and p450["effective_emission"] > 0.1, (
        f"Hydrogen_Flame_Plume should be steady active at S14 f=450: {p450!r}"
    )


@pytest.mark.tier1
def test_t1_f15_hydrogen_closeup_cycles_preview_shows_pale_blue_flame(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F15: Cycles CPU `hydrogen_closeup` preview renders translucent pale sapphire-blue flame."""
    _ = mutable_lab_scene
    rgb = _render_closeup_rgb(mcp_stdio_client, temp_artifact_name, "hydrogen_closeup", "t1_f15_hydrogen.png")
    spec = check_hydrogen_spectral(rgb)
    assert spec["passed"], f"Hydrogen closeup failed spectral check: {spec['reason']} (metrics={spec['metrics']})"


# =============================================================================
# Feature F16 — Neon (`Ne`) Unlit Glass -> Breakdown Arc -> Crimson Plasma (6 tests)
# =============================================================================


@pytest.mark.tier1
def test_t1_f16_neon_unlit_preset_triptych_disables_plasma_keeps_glass(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    blender_bin: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F16: `build_elements_lab('triptych_unlit_neon')` disables Neon plasma while keeping clear glass & flames lit."""
    _ = mutable_lab_scene
    res = mcp_stdio_client.call_tool(
        "build_elements_lab",
        {"preset": "triptych_unlit_neon", "reset_scene": True},
        timeout=180.0,
    )
    assert not is_mcp_error_result(res), extract_mcp_tool_text(res)

    probe = _exec_vfx_cycles_probe(
        mcp_stdio_client,
        blender_bin,
        temp_artifact_name,
        """
glass = bpy.data.objects.get("Neon_Tube_Glass")
plasma = bpy.data.objects.get("Neon_Plasma_Core")
c_plume = bpy.data.objects.get("Carbon_Flame_Plume")
h_plume = bpy.data.objects.get("Hydrogen_Flame_Plume")
assert glass is not None and plasma is not None and c_plume is not None and h_plume is not None
result = {
    "glass": _obj_vfx_state(glass),
    "plasma": _obj_vfx_state(plasma),
    "neon_light": _station_light_energy("Station_Neon", 0.54),
    "carbon": _obj_vfx_state(c_plume),
    "hydrogen": _obj_vfx_state(h_plume),
}
""",
    )
    assert probe["glass"]["hide_render"] is False
    glass_ok = any(
        (m["ior"] is not None and 1.44 <= m["ior"] <= 1.50)
        and (m["has_glass_bsdf"] or (m["transmission"] is not None and m["transmission"] >= 0.70))
        for m in probe["glass"]["materials"]
    )
    assert glass_ok, f"Unlit Neon glass lost refractive borosilicate shader: {probe['glass']['materials']!r}"

    p = probe["plasma"]
    assert p["hide_render"] is True or p["scale_max"] <= 0.02 or p["effective_emission"] <= 0.01, (
        f"Neon_Plasma_Core must be disabled in triptych_unlit_neon: {p!r}"
    )
    assert probe["neon_light"] <= 0.01, f"Neon station light must be off in triptych_unlit_neon: {probe['neon_light']}"
    assert probe["carbon"]["active"] is True and probe["hydrogen"]["active"] is True


@pytest.mark.tier1
def test_t1_f16_neon_lit_crimson_vermilion_spectral_shader(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    blender_bin: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F16: `Neon_Plasma_Core` emits fiery crimson/vermilion-red (passing strict anti-magenta guard)."""
    _ = built_lab_scene
    probe = _exec_vfx_cycles_probe(
        mcp_stdio_client,
        blender_bin,
        temp_artifact_name,
        """
o = bpy.data.objects.get("Neon_Plasma_Core")
assert o is not None
result = _obj_vfx_state(o)
""",
    )
    assert probe["hide_render"] is False
    assert probe["effective_emission"] > 0.5

    cols = _collect_shader_colors(probe["materials"])
    assert cols, f"Neon_Plasma_Core missing emission colors/ramp stops: {probe['materials']!r}"
    assert any(
        c[0] >= 0.50 and c[0] > c[1] * 1.35 and c[0] > c[2] * 2.00 and c[2] <= c[1] * 1.15 + 0.12
        for c in cols
    ), f"Neon plasma color is not fiery crimson/vermilion (or drifts magenta): {cols!r}"


@pytest.mark.tier1
def test_t1_f16_neon_horizontal_striations_present(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    blender_bin: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F16: Neon plasma column exhibits horizontal ionization striations."""
    _ = built_lab_scene
    probe = _exec_vfx_cycles_probe(
        mcp_stdio_client,
        blender_bin,
        temp_artifact_name,
        """
core = bpy.data.objects.get("Neon_Plasma_Core")
glass = bpy.data.objects.get("Neon_Tube_Glass")
assert core is not None and glass is not None
g_bb = _world_bbox(glass)
mats = [_inspect_vfx_material(m, core) for m in core.data.materials if m is not None]

band_count = 0
for o in _collection_tree_objects("Station_Neon"):
    if o.type != "MESH" or o.hide_render or o.name in ("Neon_Tube_Glass", "Neon_Plasma_Core"):
        continue
    obb = _world_bbox(o)
    if (
        math.hypot(obb["center"][0] - g_bb["center"][0], obb["center"][1] - g_bb["center"][1]) <= 0.025
        and obb["bmin"][2] >= g_bb["bmin"][2] - 0.01
        and obb["bmax"][2] <= g_bb["bmax"][2] + 0.01
    ):
        omats = [_inspect_vfx_material(m, o) for m in o.data.materials if m is not None]
        if any(m["effective_emission"] > 0.2 for m in omats):
            band_count += 1
            mats.extend(omats)

result = {"mats": mats, "band_count": band_count}
""",
    )
    mats = probe["mats"]
    has_shader_striation = any(m["has_wave"] or m["has_periodic_z"] for m in mats)
    assert has_shader_striation or probe["band_count"] >= 4, (
        f"Neon plasma lacks horizontal striation wave modulation or bands: {probe!r}"
    )


@pytest.mark.tier1
def test_t1_f16_neon_breakdown_arc_filament_at_s17_f540(
    animated_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    blender_bin: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F16: Neon breakdown arc filament fires at S17 `f540` (unlit at `f450`, steady crimson by `f585`)."""
    _ = animated_lab_scene
    n_lo, n_hi = KEY_ANIMATION_FRAMES["neon_breakdown_arc"]
    assert n_lo <= 540 <= n_hi
    assert STORYBOARD_SHOTS["S17"]["start_frame"] <= 540 <= STORYBOARD_SHOTS["S17"]["end_frame"]

    probe = _exec_vfx_cycles_probe(
        mcp_stdio_client,
        blender_bin,
        temp_artifact_name,
        """
scene = bpy.context.scene
orig_frame = scene.frame_current
samples = {}
try:
    glass = bpy.data.objects.get("Neon_Tube_Glass")
    core = bpy.data.objects.get("Neon_Plasma_Core")
    assert glass is not None and core is not None
    g_bb = _world_bbox(glass)

    scene.frame_set(540)
    bpy.context.view_layer.update()
    named_arcs = []
    unnamed_arcs = []
    for o in _collection_tree_objects("Station_Neon"):
        if o.type not in ("MESH", "CURVE") or o.name in ("Neon_Tube_Glass", "Neon_Plasma_Core"):
            continue
        nl = o.name.lower()
        if any(k in nl for k in ("spark", "arc", "bolt", "breakdown", "filament")):
            named_arcs.append(o)
            continue
        if any(k in nl for k in ("band", "striation", "plasma")):
            continue
        obb = _world_bbox(o)
        inside_x = abs(obb["center"][0] - g_bb["center"][0]) <= 0.04
        if inside_x and o.data is not None:
            has_em = any(_inspect_vfx_material(m, o)["effective_emission"] > 0.1 for m in o.data.materials if m is not None)
            if has_em:
                unnamed_arcs.append(o)
    arc_objs = named_arcs if named_arcs else unnamed_arcs

    for fr in (450, 536, 540, 544, 585):
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        samples[str(fr)] = {
            "core": _obj_vfx_state(core),
            "arcs": [_obj_vfx_state(a) for a in arc_objs],
        }
finally:
    scene.frame_set(orig_frame)
    bpy.context.view_layer.update()
result = samples
""",
    )
    assert probe["450"]["core"]["active"] is False, f"Neon should stay unlit at f=450: {probe['450']!r}"
    assert all(not a["active"] for a in probe["450"]["arcs"])

    s540 = probe["540"]
    arc_active_540 = any(
        (not a["hide_render"]) and a["scale_max"] >= 0.05 and a["effective_emission"] > 0.5
        for a in s540["arcs"]
    )
    core_active_540 = s540["core"]["active"] and s540["core"]["effective_emission"] > 0.5
    assert arc_active_540 or core_active_540, f"Expected Neon breakdown filament active at S17 f=540: {s540!r}"

    s585 = probe["585"]
    assert s585["core"]["hide_render"] is False and s585["core"]["effective_emission"] > 0.5, (
        f"Neon plasma should be steady ON at S18 f=585: {s585['core']!r}"
    )
    if arc_active_540:
        max_arc_540 = max(a["effective_emission"] for a in s540["arcs"] if a["active"])
        active_585 = [a["effective_emission"] for a in s585["arcs"] if a["active"]]
        assert (not active_585) or max(active_585) < max_arc_540


@pytest.mark.tier1
def test_t1_f16_neon_configure_station_voltage_and_toggle(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    blender_bin: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F16: `configure_element_station('neon', enabled, intensity, voltage_kv)` toggles plasma and scales output."""
    _ = mutable_lab_scene

    def _measure_neon() -> dict[str, Any]:
        return _exec_vfx_cycles_probe(
            mcp_stdio_client,
            blender_bin,
            temp_artifact_name,
            """
glass = bpy.data.objects.get("Neon_Tube_Glass")
core = bpy.data.objects.get("Neon_Plasma_Core")
assert glass is not None and core is not None
result = {
    "glass_hide": bool(glass.hide_render),
    "core": _obj_vfx_state(core),
    "light_energy": _station_light_energy("Station_Neon", 0.54),
}
""",
        )

    r_off = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "neon", "enabled": False},
        timeout=30.0,
    )
    assert not is_mcp_error_result(r_off), extract_mcp_tool_text(r_off)
    off = _measure_neon()
    assert off["glass_hide"] is False
    assert off["core"]["active"] is False

    r_low = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "neon", "enabled": True, "intensity": 0.6, "voltage_kv": 3.5},
        timeout=30.0,
    )
    assert not is_mcp_error_result(r_low), extract_mcp_tool_text(r_low)
    low = _measure_neon()
    low_out = low["core"]["effective_emission"] + low["light_energy"]
    assert low["core"]["hide_render"] is False and low_out > 0.1

    r_high = mcp_stdio_client.call_tool(
        "configure_element_station",
        {"element": "neon", "enabled": True, "intensity": 1.8, "voltage_kv": 5.0},
        timeout=30.0,
    )
    assert not is_mcp_error_result(r_high), extract_mcp_tool_text(r_high)
    high = _measure_neon()
    high_out = high["core"]["effective_emission"] + high["light_energy"]
    assert high_out > low_out * 1.15, (
        f"Neon intensity/voltage increase did not scale luminous output: low={low_out:.3f}, high={high_out:.3f}"
    )


@pytest.mark.tier1
def test_t1_f16_neon_closeup_cycles_preview_shows_crimson_glow(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F16: Cycles CPU `neon_closeup` preview renders fiery crimson Neon glow (passing anti-magenta check)."""
    _ = mutable_lab_scene
    rgb = _render_closeup_rgb(mcp_stdio_client, temp_artifact_name, "neon_closeup", "t1_f16_neon.png")
    spec = check_neon_lit_spectral(rgb)
    assert spec["passed"], f"Neon closeup failed crimson spectral check: {spec['reason']} (metrics={spec['metrics']})"


# =============================================================================
# Feature F17 — 20-Shot Choreography (`S01-S20`), Actuation & End Card (6 tests)
# =============================================================================


@pytest.mark.tier1
def test_t1_f17_timeline_24fps_840_frames_35_0s_configured(
    animated_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F17: `animated_20shot` configures exact 24.0 fps, 840-frame (`0-839`, 35.0s) animated timeline."""
    _ = animated_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
scene = bpy.context.scene
fps = float(scene.render.fps) / float(scene.render.fps_base or 1.0)
kf_frames = []

for act in bpy.data.actions:
    try:
        layers = act.layers
    except AttributeError:
        layers = []
    for layer in layers:
        try:
            strips = layer.strips
        except AttributeError:
            strips = []
        for strip in strips:
            try:
                bags = strip.channelbags
            except AttributeError:
                bags = []
            for bag in bags:
                for fc in bag.fcurves:
                    for kp in fc.keyframe_points:
                        kf_frames.append(float(kp.co[0]))
    try:
        legacy_fcs = act.fcurves
    except AttributeError:
        legacy_fcs = []
    for fc in legacy_fcs:
        for kp in fc.keyframe_points:
            kf_frames.append(float(kp.co[0]))

result = {
    "frame_start": int(scene.frame_start),
    "frame_end": int(scene.frame_end),
    "fps": fps,
    "action_count": len(bpy.data.actions),
    "keyframe_count": len(kf_frames),
    "min_kf": min(kf_frames) if kf_frames else None,
    "max_kf": max(kf_frames) if kf_frames else None,
}
""",
    )
    assert probe["frame_start"] == FILM_START_FRAME
    assert probe["frame_end"] == FILM_END_FRAME
    frame_count = probe["frame_end"] - probe["frame_start"] + 1
    assert frame_count == FILM_FRAME_COUNT
    assert abs(probe["fps"] - FILM_FPS) <= 0.01
    assert abs((frame_count / probe["fps"]) - FILM_DURATION_SEC) <= 0.05
    assert probe["action_count"] >= 1
    assert probe["keyframe_count"] >= 20, f"Too few animation keyframes: {probe!r}"
    assert probe["min_kf"] is not None and probe["min_kf"] <= 100.0
    assert probe["max_kf"] is not None and probe["max_kf"] >= 604.0


@pytest.mark.tier1
def test_t1_f17_all_19_3d_shot_cameras_and_presets_selectable(
    animated_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F17: All 7 named camera presets and all 19 3D storyboard shots (`S01-S19`) are selectable via MCP."""
    try:
        for preset in CAMERA_NAMED_PRESETS:
            res = mcp_stdio_client.call_tool("set_camera_view", {"preset": preset}, timeout=30.0)
            assert not is_mcp_error_result(res), f"set_camera_view({preset!r}) failed: {extract_mcp_tool_text(res)}"
            data = extract_mcp_tool_json(res)
            assert isinstance(data, dict) and len(data) >= 1

        shot_positions: list[list[float]] = []
        for shot_id in CAMERA_SHOT_PRESETS:
            res = mcp_stdio_client.call_tool("set_camera_view", {"preset": shot_id}, timeout=30.0)
            assert not is_mcp_error_result(res), f"set_camera_view({shot_id!r}) failed: {extract_mcp_tool_text(res)}"
            data = extract_mcp_tool_json(res)
            assert isinstance(data, dict) and len(data) >= 1

            cam_probe = _exec_bpy(
                mcp_stdio_client,
                """
cam = bpy.context.scene.camera
assert cam is not None, "Active scene.camera is None after set_camera_view"
loc = cam.matrix_world.translation
result = {"loc": [float(loc.x), float(loc.y), float(loc.z)], "has_cameras_col": "Cameras" in bpy.data.collections}
""",
            )
            assert cam_probe["has_cameras_col"] is True
            shot_positions.append(cam_probe["loc"])

        distinct: list[list[float]] = []
        for pos in shot_positions:
            if all(
                math.sqrt(sum((pos[i] - d[i]) ** 2 for i in range(3))) >= 0.02
                for d in distinct
            ):
                distinct.append(pos)
        assert len(distinct) >= 10, (
            f"Expected >= 10 spatially distinct shot camera positions across S01-S19, got {len(distinct)}"
        )
    finally:
        animated_lab_scene.mark_dirty()


@pytest.mark.tier1
def test_t1_f17_psu_toggles_and_jewels_actuate_at_s02_and_s16(
    animated_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    blender_bin: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F17: Left/Right PSU toggle switches flip and jewels illuminate at S02 (Argon) and S16 (Neon)."""
    _ = animated_lab_scene
    probe = _exec_vfx_cycles_probe(
        mcp_stdio_client,
        blender_bin,
        temp_artifact_name,
        """
scene = bpy.context.scene
orig_frame = scene.frame_current
samples = {}
try:
    objs = {
        "ar_tog": bpy.data.objects.get("PSU_Argon_Toggle"),
        "ar_jwl": bpy.data.objects.get("PSU_Argon_Jewel"),
        "ne_tog": bpy.data.objects.get("PSU_Neon_Toggle"),
        "ne_jwl": bpy.data.objects.get("PSU_Neon_Jewel"),
    }
    assert all(v is not None for v in objs.values()), "Missing canonical PSU toggle/jewel objects"
    quats = {}
    for fr in (45, 73, 502, 529):
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        quats[fr] = {
            "ar": objs["ar_tog"].matrix_world.to_quaternion().copy(),
            "ne": objs["ne_tog"].matrix_world.to_quaternion().copy(),
        }
        samples[str(fr)] = {
            "ar_jwl": _obj_vfx_state(objs["ar_jwl"]),
            "ne_jwl": _obj_vfx_state(objs["ne_jwl"]),
        }
    ar_delta_deg = math.degrees(quats[45]["ar"].rotation_difference(quats[73]["ar"]).angle)
    ne_delta_deg = math.degrees(quats[502]["ne"].rotation_difference(quats[529]["ne"]).angle)
finally:
    scene.frame_set(orig_frame)
    bpy.context.view_layer.update()

result = {
    "ar_toggle_delta_deg": ar_delta_deg,
    "ne_toggle_delta_deg": ne_delta_deg,
    "samples": samples,
}
""",
    )
    assert 15.0 <= probe["ar_toggle_delta_deg"] <= 120.0, (
        f"PSU_Argon_Toggle did not flip at S02: delta={probe['ar_toggle_delta_deg']:.2f} deg"
    )
    assert 15.0 <= probe["ne_toggle_delta_deg"] <= 120.0, (
        f"PSU_Neon_Toggle did not flip at S16: delta={probe['ne_toggle_delta_deg']:.2f} deg"
    )

    ar45 = probe["samples"]["45"]["ar_jwl"]
    ar73 = probe["samples"]["73"]["ar_jwl"]
    ne73 = probe["samples"]["73"]["ne_jwl"]
    ne502 = probe["samples"]["502"]["ne_jwl"]
    ne529 = probe["samples"]["529"]["ne_jwl"]

    assert ar45["hide_render"] is True or ar45["effective_emission"] <= 0.1
    assert ar73["hide_render"] is False and ar73["effective_emission"] > max(0.5, ar45["effective_emission"] * 2.0)
    assert ne73["hide_render"] is True or ne73["effective_emission"] <= 0.1
    assert ne502["hide_render"] is True or ne502["effective_emission"] <= 0.1
    assert ne529["hide_render"] is False and ne529["effective_emission"] > max(0.5, ne502["effective_emission"] * 2.0)


@pytest.mark.tier1
def test_t1_f17_gas_valves_90deg_and_carbon_needle_knob_35deg_actuation(
    animated_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F17: Carbon/Hydrogen valves turn `90 deg +- 20 deg` and Carbon needle knob turns `35 deg +- 15 deg`."""
    _ = animated_lab_scene
    c_v0, c_v1 = KEY_ANIMATION_FRAMES["carbon_valve_turn"]
    c_n0, c_n1 = KEY_ANIMATION_FRAMES["carbon_needle_turn"]
    h_v0, h_v1 = KEY_ANIMATION_FRAMES["hydrogen_valve_turn"]

    probe = _exec_bpy(
        mcp_stdio_client,
        f"""
scene = bpy.context.scene
orig_frame = scene.frame_current
try:
    cv = bpy.data.objects.get("Carbon_Valve_Handle")
    cn = bpy.data.objects.get("Carbon_Needle_Knob")
    hv = bpy.data.objects.get("Hydrogen_Valve_Handle")
    assert cv is not None and cn is not None and hv is not None

    def _q_at(obj, fr):
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        return obj.matrix_world.to_quaternion().copy()

    cv_deg = math.degrees(_q_at(cv, {c_v0}).rotation_difference(_q_at(cv, {c_v1})).angle)
    cn_deg = math.degrees(_q_at(cn, {c_n0}).rotation_difference(_q_at(cn, {c_n1})).angle)
    hv_deg = math.degrees(_q_at(hv, {h_v0}).rotation_difference(_q_at(hv, {h_v1})).angle)
    hv_pre_deg = math.degrees(_q_at(hv, {c_v0}).rotation_difference(_q_at(hv, 340)).angle)
finally:
    scene.frame_set(orig_frame)
    bpy.context.view_layer.update()

result = {{
    "cv_deg": cv_deg,
    "cn_deg": cn_deg,
    "hv_deg": hv_deg,
    "hv_pre_deg": hv_pre_deg,
}}
""",
    )
    assert 70.0 <= probe["cv_deg"] <= 110.0, f"Carbon valve turn {probe['cv_deg']:.2f} deg outside 90 +- 20 deg"
    assert 20.0 <= probe["cn_deg"] <= 50.0, f"Carbon needle knob turn {probe['cn_deg']:.2f} deg outside 35 +- 15 deg"
    assert 70.0 <= probe["hv_deg"] <= 110.0, f"Hydrogen valve turn {probe['hv_deg']:.2f} deg outside 90 +- 20 deg"
    assert probe["hv_pre_deg"] <= 5.0, (
        f"Hydrogen valve moved prematurely before Act 3 S11: {probe['hv_pre_deg']:.2f} deg"
    )


@pytest.mark.tier1
def test_t1_f17_continuous_camera_motion_and_s19_slow_dolly_out(
    animated_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F17: Continuous intra-shot camera motion, shallow macro DOF, and S19 symmetrical slow dolly-out."""
    _ = animated_lab_scene
    probe = _exec_bpy(
        mcp_stdio_client,
        """
scene = bpy.context.scene
orig_frame = scene.frame_current
try:
    def _cam_pose(fr):
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        cam = scene.camera
        if cam is None:
            return None
        loc = cam.matrix_world.translation.copy()
        quat = cam.matrix_world.to_quaternion().copy()
        return loc, quat

    pairs = [(2, 38), (116, 146), (244, 264), (372, 397), (426, 462), (574, 601)]
    pair_stats = []
    any_none = False
    for f0, f1 in pairs:
        p0 = _cam_pose(f0)
        p1 = _cam_pose(f1)
        if p0 is None or p1 is None:
            any_none = True
            pair_stats.append({"f0": f0, "f1": f1, "disp": 0.0, "rot_deg": 0.0})
            continue
        disp = (p1[0] - p0[0]).length
        rot_deg = math.degrees(p0[1].rotation_difference(p1[1]).angle)
        pair_stats.append({"f0": f0, "f1": f1, "disp": float(disp), "rot_deg": float(rot_deg)})

    s19 = {}
    for fr in (606, 650, 694):
        p = _cam_pose(fr)
        if p is None:
            any_none = True
            s19[str(fr)] = None
        else:
            s19[str(fr)] = [float(p[0].x), float(p[0].y), float(p[0].z)]

    dof_cams = 0
    total_cams = len(bpy.data.cameras)
    for cd in bpy.data.cameras:
        if cd.dof.use_dof and 0.5 <= float(cd.dof.aperture_fstop) <= 8.0:
            dof_cams += 1
finally:
    scene.frame_set(orig_frame)
    bpy.context.view_layer.update()

result = {
    "any_none": any_none,
    "pair_stats": pair_stats,
    "s19": s19,
    "dof_cams": dof_cams,
    "total_cams": total_cams,
}
""",
    )
    assert probe["any_none"] is False, "Active scene.camera was None on at least one storyboard frame"

    moving = sum(1 for ps in probe["pair_stats"] if ps["disp"] >= 0.002 or ps["rot_deg"] >= 0.15)
    assert moving >= 5, f"Expected continuous camera motion in >= 5/6 Act 1-4 shots, got {moving}: {probe['pair_stats']}"

    p606 = probe["s19"]["606"]
    p650 = probe["s19"]["650"]
    p694 = probe["s19"]["694"]
    assert p606 is not None and p650 is not None and p694 is not None

    def _dist_target(p: list[float]) -> float:
        return math.sqrt((p[0] - 0.0) ** 2 + (p[1] - 0.0) ** 2 + (p[2] - 0.15) ** 2)

    d606, d650, d694 = _dist_target(p606), _dist_target(p650), _dist_target(p694)
    dolly_dist = (d694 > d650 > d606) and ((d694 - d606) >= 0.05)
    dolly_y = (p694[1] < p650[1] < p606[1]) and ((p606[1] - p694[1]) >= 0.05)
    assert dolly_dist or dolly_y, f"S19 camera lacks slow dolly-out pullback: f606={p606}, f650={p650}, f694={p694}"
    assert abs(p650[0]) <= 0.15, f"S19 wide camera not horizontally centered: x={p650[0]:.4f}"

    assert probe["dof_cams"] >= 4 or (probe["total_cams"] > 0 and probe["dof_cams"] >= probe["total_cams"] * 0.5), (
        f"Expected shallow macro DOF enabled across scene cameras: {probe['dof_cams']}/{probe['total_cams']}"
    )


@pytest.mark.tier1
def test_t1_f17_s20_end_card_hero_still_royal_blue_gemini_4_neon(
    canonical_artifacts: CanonicalArtifacts,
) -> None:
    """F17: Canonical `S20` hero still exists (>= 1280x720 16:9) and passes royal-blue `Gemini 4 Neon` check."""
    s20_path = canonical_artifacts.find_hero_render("S20")
    if s20_path is None:
        pytest.fail(
            f"Canonical S20 end-card hero still missing under {canonical_artifacts.renders_dir} (M3/F17).",
            pytrace=False,
        )

    hdr = parse_png_header(s20_path)
    assert hdr["valid"] is True
    assert hdr["width"] >= 1280 and hdr["height"] >= 720, f"S20 hero still below 720p HD: {hdr!r}"
    assert abs((hdr["width"] / hdr["height"]) - (16.0 / 9.0)) < 0.03

    rgb = decode_image_rgb(s20_path)
    res = check_s20_end_card(rgb)
    assert res["passed"], f"S20 end card failed visual check: {res['reason']} (metrics={res['metrics']})"
