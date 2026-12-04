"""Real headless Blender 5.2.5 LTS integration tests for Milestone M2 (F07-F12).

Uses a single module-scoped headless Blender subprocess writing strictly inside
pytest ``tmp_path`` (NEVER touching repo ``artifacts/``) to stay fast & reliable
on 2-vCPU hardware.
"""

from __future__ import annotations

import io
import json
import math
import os
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from scene_builder import (
    BENCH_SPEC,
    CANONICAL_COLLECTIONS,
    CANONICAL_M2_OBJECTS,
    M3_RESERVED_VFX_OBJECTS,
    config,
    textures,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _blender_bin() -> str:
    return os.environ.get("BLENDER_BIN") or shutil.which("blender") or "/usr/local/bin/blender"


_DRIVER_SCRIPT = r'''
import json
import math
import sys
import warnings
from pathlib import Path

warnings.simplefilter("error", DeprecationWarning)

repo_root = Path(sys.argv[sys.argv.index("--") + 1])
out_dir = Path(sys.argv[sys.argv.index("--") + 2])
sys.path.insert(0, str(repo_root))

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from scene_builder import build_base_lab_scene, config as sb_config, textures as sb_textures

manifest = build_base_lab_scene(reset=True, include_default_camera_and_lights=True)
bpy.context.view_layer.update()

def world_bbox(obj):
    if obj.type == "MESH" and len(obj.data.vertices) > 0:
        mw = obj.matrix_world
        pts = [mw @ v.co for v in obj.data.vertices]
    else:
        mw = obj.matrix_world
        pts = [mw @ Vector(c) for c in obj.bound_box]
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    zs = [p.z for p in pts]
    return {
        "min": [min(xs), min(ys), min(zs)],
        "max": [max(xs), max(ys), max(zs)],
    }

def radial_shells_at_z(obj, z_lo, z_hi):
    mw = obj.matrix_world
    cx, cy = obj.location.x, obj.location.y
    rs = []
    for v in obj.data.vertices:
        wco = mw @ v.co
        if z_lo <= wco.z <= z_hi:
            r = math.hypot(wco.x - cx, wco.y - cy)
            if r > 0.001:
                rs.append(round(r, 5))
    if not rs:
        return {"min_r": 0.0, "max_r": 0.0, "unique_count": 0}
    r_min, r_max = min(rs), max(rs)
    mid = 0.5 * (r_min + r_max)
    inner_cnt = sum(1 for r in rs if r < mid)
    outer_cnt = sum(1 for r in rs if r > mid)
    return {
        "min_r": r_min,
        "max_r": r_max,
        "thickness": r_max - r_min,
        "inner_count": inner_cnt,
        "outer_count": outer_cnt,
    }

def tape_edge_stats(obj):
    verts = obj.data.vertices
    xs = [v.co.x for v in verts]
    x_min, x_max = min(xs), max(xs)
    left_xs = [v.co.x for v in verts if v.co.x < x_min + 0.008]
    right_xs = [v.co.x for v in verts if v.co.x > x_max - 0.008]
    # Take extreme x per distinct y row to inspect tear jaggedness along edge
    def _edge_std(subset, is_left):
        by_y = {}
        for v in verts:
            if (is_left and v.co.x < x_min + 0.007) or ((not is_left) and v.co.x > x_max - 0.007):
                yk = round(v.co.y, 3)
                if yk not in by_y:
                    by_y[yk] = v.co.x
                else:
                    by_y[yk] = min(by_y[yk], v.co.x) if is_left else max(by_y[yk], v.co.x)
        vals = list(by_y.values())
        if len(vals) < 3:
            return 0.0
        mean = sum(vals) / len(vals)
        return math.sqrt(sum((x - mean) ** 2 for x in vals) / len(vals))
    return {
        "vertex_count": len(verts),
        "poly_count": len(obj.data.polygons),
        "uv_layers": [uv.name for uv in obj.data.uv_layers],
        "left_edge_std": _edge_std(left_xs, True),
        "right_edge_std": _edge_std(right_xs, False),
    }

def cable_endpoints_and_sep(upper_obj, lower_obj):
    mw_u = upper_obj.matrix_world
    mw_l = lower_obj.matrix_world
    pts_u = [mw_u @ v.co for v in upper_obj.data.vertices]
    pts_l = [mw_l @ v.co for v in lower_obj.data.vertices]
    # Subsample smoothly to compute exact minimum 3D separation between upper & lower cables
    step_u = max(1, len(pts_u) // 160)
    step_l = max(1, len(pts_l) // 160)
    su = pts_u[::step_u]
    sl = pts_l[::step_l]
    min_d = min((a - b).length for a in su for b in sl)
    def _min_dist_to(pts, target):
        tv = Vector(target)
        return min((p - tv).length for p in pts)
    return {
        "min_3d_sep": min_d,
        "upper_z_min": min(p.z for p in pts_u),
        "upper_z_max": max(p.z for p in pts_u),
        "lower_z_min": min(p.z for p in pts_l),
        "lower_z_max": max(p.z for p in pts_l),
        "pts_u": pts_u,
        "pts_l": pts_l,
        "_min_dist_to": _min_dist_to,
    }

# External path & datablock hygiene audit
external_unpacked = []
def _visit(id_block, attr_name, path, is_packed):
    if path and not is_packed:
        external_unpacked.append([type(id_block).__name__, id_block.name, attr_name, path])
bpy.data.file_path_foreach(_visit)

# Material glTF parity audit
procedural_bad_links = []
dual_outputs = []
removed_rgb_nodes = []
material_props = {}
for mat in bpy.data.materials:
    nt = mat.node_tree
    outs = [n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial"]
    if len(outs) != 1:
        dual_outputs.append([mat.name, len(outs)])
    for n in nt.nodes:
        if n.bl_idname in ("ShaderNodeSeparateRGB", "ShaderNodeCombineRGB"):
            removed_rgb_nodes.append([mat.name, n.bl_idname])
    bsdf = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if bsdf is not None:
        for sock_name in ("Base Color", "Roughness"):
            sock = bsdf.inputs[sock_name]
            if sock.is_linked:
                src = sock.links[0].from_node
                if src.bl_idname in ("ShaderNodeTexNoise", "ShaderNodeTexVoronoi", "ShaderNodeValToRGB"):
                    procedural_bad_links.append([mat.name, sock_name, src.bl_idname])
        direct_out = False
        if outs and outs[0].inputs["Surface"].is_linked:
            direct_out = outs[0].inputs["Surface"].links[0].from_node == bsdf
        material_props[mat.name] = {
            "base_color": list(bsdf.inputs["Base Color"].default_value),
            "metallic": float(bsdf.inputs["Metallic"].default_value),
            "roughness": float(bsdf.inputs["Roughness"].default_value),
            "ior": float(bsdf.inputs["IOR"].default_value),
            "transmission": float(bsdf.inputs["Transmission Weight"].default_value),
            "thin_wall": bool(bsdf.inputs["Thin Wall"].default_value),
            "emission_strength": float(bsdf.inputs["Emission Strength"].default_value),
            "direct_bsdf_to_output": direct_out,
        }

objects_info = {}
for obj in bpy.data.objects:
    entry = {
        "type": obj.type,
        "location": [obj.location.x, obj.location.y, obj.location.z],
        "world_location": [obj.matrix_world.translation.x, obj.matrix_world.translation.y, obj.matrix_world.translation.z],
        "rotation_euler": [obj.rotation_euler.x, obj.rotation_euler.y, obj.rotation_euler.z],
        "collections": sorted(c.name for c in obj.users_collection),
        "materials": [m.name for m in obj.data.materials] if hasattr(obj.data, "materials") else [],
    }
    if obj.type == "MESH":
        entry["vertices"] = len(obj.data.vertices)
        entry["polygons"] = len(obj.data.polygons)
        entry["bbox"] = world_bbox(obj)
    objects_info[obj.name] = entry

# Glass double-wall check
glass_checks = {}
for name in ("Argon_Tube_Glass", "Neon_Tube_Glass"):
    gobj = bpy.data.objects[name]
    glass_checks[name] = {
        "lower_bulb": radial_shells_at_z(gobj, 0.215, 0.250),
        "capillary": radial_shells_at_z(gobj, 0.290, 0.340),
    }

# Tape irregular torn edge checks
tape_checks = {
    name: tape_edge_stats(bpy.data.objects[name])
    for name in ("Tape_Argon", "Tape_Carbon", "Tape_Carbon_CH4", "Tape_Hydrogen", "Tape_Neon")
}

# Cable separation & anchor checks
cable_checks = {}
for st_id, title in (("argon", "Argon"), ("neon", "Neon")):
    u_obj = bpy.data.objects[f"PSU_{title}_Cable_Upper"]
    l_obj = bpy.data.objects[f"PSU_{title}_Cable_Lower"]
    info = cable_endpoints_and_sep(u_obj, l_obj)
    anc = manifest["anchors"][st_id]
    fn = info["_min_dist_to"]
    cable_checks[st_id] = {
        "min_3d_sep": info["min_3d_sep"],
        "upper_to_maroon_finial": fn(info["pts_u"], anc["psu_maroon_finial_world"]),
        "upper_to_top_clip": fn(info["pts_u"], anc["top_clip_world"]),
        "lower_to_white_finial": fn(info["pts_l"], anc["psu_white_finial_world"]),
        "lower_to_socket_lug": fn(info["pts_l"], anc["socket_lug_world"]),
        "upper_z_max": info["upper_z_max"],
        "lower_z_max": info["lower_z_max"],
    }

# Packed image audit
images_info = {}
for img in bpy.data.images:
    images_info[img.name] = {
        "size": [img.size[0], img.size[1]],
        "packed": img.packed_file is not None,
        "packed_bytes": len(img.packed_file.data) if img.packed_file is not None else 0,
        "filepath": img.filepath,
        "filepath_raw": img.filepath_raw,
        "colorspace": img.colorspace_settings.name,
    }

# Export GLB & save .blend inside tmp_path
glb_path = out_dir / "m2_lab.glb"
blend_path = out_dir / "m2_lab.blend"
bpy.ops.export_scene.gltf(filepath=str(glb_path), export_format="GLB", export_apply=True)
bpy.ops.wm.save_as_mainfile(filepath=str(blend_path), compress=False)

# Lightweight Cycles CPU proof render (240x135, 8 samples, OIDN, AgX - Punchy)
scene = bpy.context.scene
scene.render.resolution_x = 240
scene.render.resolution_y = 135
scene.render.resolution_percentage = 100
scene.cycles.samples = 8
scene.cycles.use_adaptive_sampling = True
scene.cycles.adaptive_threshold = 0.05
scene.cycles.max_bounces = 4
scene.cycles.transmission_bounces = 6
scene.cycles.transparent_max_bounces = 6
scene.cycles.use_denoising = True
scene.cycles.denoiser = "OPENIMAGEDENOISE"
scene.render.image_settings.file_format = "PNG"
proof_path = out_dir / "m2_proof.png"
scene.render.filepath = str(proof_path)
bpy.ops.render.render(write_still=True)

# ---------------------------------------------------------------------------
# Iteration-2 Geometric, Kinematic & Topology Regression Probes
# ---------------------------------------------------------------------------

def world_bvh(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.transform(bm, matrix=obj.matrix_world, verts=bm.verts)
    tree = BVHTree.FromBMesh(bm)
    bm.free()
    return tree

def boundary_edge_count(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    cnt = sum(1 for e in bm.edges if e.is_boundary)
    bm.free()
    return cnt

# 1. Rear valve barb downward pitch, medallion clearance, 0..90 deg sweep collision & hose/clamp sleeving
valve_checks = {}
bvh_backsplash = world_bvh(bpy.data.objects["Bench_Backsplash"])
bvh_bench = world_bvh(bpy.data.objects["Bench_Top"])

v_dy = (sb_config.VALVE_BARB_TIP_Y - sb_config.VALVE_Y) - (-0.014)
v_dz = sb_config.VALVE_BARB_TIP_Z - 0.056
v_len = math.hypot(v_dy, v_dz)
v_dir = Vector((0.0, v_dy / v_len, v_dz / v_len))

b_ang = math.radians(sb_config.TIRRILL_SPEC.hose_barb_angle_deg)
b_out = Vector((math.cos(b_ang), math.sin(b_ang), 0.0))

for st in sb_config.STATIONS:
    body = bpy.data.objects[f"{st.title}_Valve_Body"]
    handle = bpy.data.objects[f"{st.title}_Valve_Handle"]
    mw_b = body.matrix_world
    mw_h = handle.matrix_world
    body_pts = [mw_b @ v.co for v in body.data.vertices]
    handle_pts = [mw_h @ v.co for v in handle.data.vertices]

    # Forward barb tip vertices (within 2 mm of forward-most Y)
    y_min_b = min(p.y for p in body_pts)
    tip_pts = [p for p in body_pts if p.y <= y_min_b + 0.002]
    tip_z_avg = sum(p.z for p in tip_pts) / max(len(tip_pts), 1)

    # Check zero handle vertices at or above GAS medallion plane or inside medallion column above Z=0.0735
    verts_above_medallion = sum(
        1 for p in handle_pts if p.z >= sb_config.VALVE_MEDALLION_Z - 0.001
    )
    handle_z_max = max(p.z for p in handle_pts)

    entry = {
        "barb_tip_y_min": y_min_b,
        "barb_tip_z_avg": tip_z_avg,
        "handle_z_max": handle_z_max,
        "verts_above_medallion": verts_above_medallion,
    }

    if st.valve_connected:
        hose = bpy.data.objects[f"{st.title}_Gas_Hose"]
        clamp_v = bpy.data.objects[f"{st.title}_Clamp_Valve"]
        clamp_b = bpy.data.objects[f"{st.title}_Clamp_Burner"]
        manifold = bpy.data.objects[f"{st.title}_Tirrill_Manifold"]
        base_obj = bpy.data.objects[f"{st.title}_Burner_Base"]

        bvh_body = world_bvh(body)
        bvh_hose = world_bvh(hose)
        bvh_clamp_v = world_bvh(clamp_v)
        bvh_manifold = world_bvh(manifold)
        bvh_base = world_bvh(base_obj)

        # Hose centerline alignment at valve barb tip & burner barb tip
        mw_hose = hose.matrix_world
        hose_pts = [mw_hose @ v.co for v in hose.data.vertices]
        v_tip_vec = Vector((st.x, sb_config.VALVE_BARB_TIP_Y, sb_config.VALVE_BARB_TIP_Z))
        b_tip_vec = Vector(manifest["anchors"][st.station_id]["hose_barb_tip"])

        # Centroid of hose ring slice at valve barb tip plane (dot(p - v_tip, v_dir) near 0)
        v_slice = [p for p in hose_pts if abs((p - v_tip_vec).dot(v_dir)) <= 0.0025]
        v_ring_center = sum(v_slice, Vector((0.0, 0.0, 0.0))) / max(len(v_slice), 1)
        v_center_err = (v_ring_center - v_tip_vec).length

        b_slice = [p for p in hose_pts if abs((p - b_tip_vec).dot(b_out)) <= 0.0025]
        b_ring_center = sum(b_slice, Vector((0.0, 0.0, 0.0))) / max(len(b_slice), 1)
        b_center_err = (b_ring_center - b_tip_vec).length

        expected_cv = v_tip_vec - v_dir * 0.007
        expected_cb = b_tip_vec - b_out * 0.006

        # Full 0..90 deg valve handle sweep BVHTree collision test
        sweep_overlaps = {}
        orig_rz = handle.rotation_euler.z
        for deg in (0, 15, 30, 45, 60, 75, 90):
            handle.rotation_euler.z = math.radians(deg)
            bpy.context.view_layer.update()
            bvh_h = world_bvh(handle)
            sweep_overlaps[str(deg)] = {
                "valve_body": len(bvh_h.overlap(bvh_body)),
                "hose": len(bvh_h.overlap(bvh_hose)),
                "clamp_valve": len(bvh_h.overlap(bvh_clamp_v)),
                "backsplash": len(bvh_h.overlap(bvh_backsplash)),
            }
        handle.rotation_euler.z = orig_rz
        bpy.context.view_layer.update()

        entry.update(
            {
                "hose_vs_valve_overlap": len(bvh_hose.overlap(bvh_body)),
                "hose_vs_manifold_overlap": len(bvh_hose.overlap(bvh_manifold)),
                "hose_vs_bench_overlap": len(bvh_hose.overlap(bvh_bench)),
                "hose_vs_base_overlap": len(bvh_hose.overlap(bvh_base)),
                "valve_tip_center_err": v_center_err,
                "burner_tip_center_err": b_center_err,
                "clamp_valve_err": (clamp_v.matrix_world.translation - expected_cv).length,
                "clamp_burner_err": (clamp_b.matrix_world.translation - expected_cb).length,
                "sweep_overlaps": sweep_overlaps,
            }
        )
    valve_checks[st.station_id] = entry

# 2. Needle knob seating into Tirrill manifold hex packing nut (all 4 stations) + rotation check
needle_checks = {}
for st in sb_config.STATIONS:
    knob = bpy.data.objects[f"{st.title}_Needle_Knob"]
    manifold = bpy.data.objects[f"{st.title}_Tirrill_Manifold"]
    bb_k = world_bbox(knob)
    bb_m = world_bbox(manifold)
    bvh_m = world_bvh(manifold)
    orig_rx = knob.rotation_euler.x
    ov_0 = len(world_bvh(knob).overlap(bvh_m))
    knob.rotation_euler.x = sb_config.TIRRILL_SPEC.needle_open_rad
    bpy.context.view_layer.update()
    ov_35 = len(world_bvh(knob).overlap(bvh_m))
    knob.rotation_euler.x = orig_rx
    bpy.context.view_layer.update()
    needle_checks[st.station_id] = {
        "knob_x_min": bb_k["min"][0],
        "manifold_x_max": bb_m["max"][0],
        "seating_depth": bb_m["max"][0] - bb_k["min"][0],
        "overlap_0deg": ov_0,
        "overlap_35deg": ov_35,
    }

# 3. Plaque 3D brass corner rivets strictly inside outer 24 px brushed silver bezel
plaque_rivet_checks = {}
hw_p = sb_config.PSU_PLAQUE_W * 0.5
z0_p = sb_config.PSU_PLAQUE_Z_MIN
for key, title in (("argon", "Argon"), ("neon", "Neon")):
    pobj = bpy.data.objects[f"PSU_{title}_Plaque"]
    rivet_v_ids = set()
    for poly in pobj.data.polygons:
        if poly.material_index == 1:
            rivet_v_ids.update(poly.vertices)
    corners = set()
    max_edge_inset_x_px = 0.0
    max_edge_inset_y_px = 0.0
    for vid in rivet_v_ids:
        co = pobj.data.vertices[vid].co
        u = (co.x + hw_p) / sb_config.PSU_PLAQUE_W
        v = (co.z - z0_p) / sb_config.PSU_PLAQUE_H
        px_x = u * 1024.0
        px_y = (1.0 - v) * 742.0
        corners.add(("L" if px_x < 512.0 else "R") + ("T" if px_y < 371.0 else "B"))
        max_edge_inset_x_px = max(max_edge_inset_x_px, min(px_x, 1024.0 - px_x))
        max_edge_inset_y_px = max(max_edge_inset_y_px, min(px_y, 742.0 - px_y))
    plaque_rivet_checks[key] = {
        "rivet_vert_count": len(rivet_v_ids),
        "corners": sorted(corners),
        "max_edge_inset_x_px": max_edge_inset_x_px,
        "max_edge_inset_y_px": max_edge_inset_y_px,
    }

# 4. Watertightness & HV socket vs tube glass clearance polish checks
topology_checks = {
    "Bokeh_Erlenmeyer_R_boundary_edges": boundary_edge_count(bpy.data.objects["Bokeh_Erlenmeyer_R"]),
    "Carbon_Stabilizer_Crown_boundary_edges": boundary_edge_count(bpy.data.objects["Carbon_Stabilizer_Crown"]),
    "Hydrogen_Stabilizer_Crown_boundary_edges": boundary_edge_count(bpy.data.objects["Hydrogen_Stabilizer_Crown"]),
    "Argon_HV_Socket_vs_Glass_overlap": len(
        world_bvh(bpy.data.objects["Argon_HV_Socket"]).overlap(world_bvh(bpy.data.objects["Argon_Tube_Glass"]))
    ),
    "Neon_HV_Socket_vs_Glass_overlap": len(
        world_bvh(bpy.data.objects["Neon_HV_Socket"]).overlap(world_bvh(bpy.data.objects["Neon_Tube_Glass"]))
    ),
}

# 5. array_to_blender_image rejects zero-dimension RGBA arrays without creating orphan images
img_count_before = len(bpy.data.images)
zero_dim_rejected = False
try:
    sb_textures.array_to_blender_image("Bad_Zero_Dim.png", np.zeros((0, 16, 4), dtype=np.uint8))
except ValueError:
    zero_dim_rejected = True
topology_checks["zero_dim_rejected"] = zero_dim_rejected
topology_checks["zero_dim_orphan_created"] = (len(bpy.data.images) != img_count_before)

report = {
    "manifest": manifest,
    "collections": sorted(c.name for c in bpy.data.collections),
    "curve_objects": [o.name for o in bpy.data.objects if o.type == "CURVE"],
    "loaded_fonts": [f.name for f in bpy.data.fonts],
    "external_unpacked": external_unpacked,
    "procedural_bad_links": procedural_bad_links,
    "dual_outputs": dual_outputs,
    "removed_rgb_nodes": removed_rgb_nodes,
    "material_props": material_props,
    "objects": objects_info,
    "glass_checks": glass_checks,
    "tape_checks": tape_checks,
    "cable_checks": cable_checks,
    "valve_checks": valve_checks,
    "needle_checks": needle_checks,
    "plaque_rivet_checks": plaque_rivet_checks,
    "topology_checks": topology_checks,
    "images": images_info,
    "glb_path": str(glb_path),
    "blend_path": str(blend_path),
    "proof_path": str(proof_path),
}
(out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
'''


def _xy_gap(bb_a: dict[str, list[float]], bb_b: dict[str, list[float]]) -> float:
    """Signed 2D XY gap between two AABBs (> 0 means strictly disjoint, < 0 means overlap)."""
    dx = max(bb_a["min"][0] - bb_b["max"][0], bb_b["min"][0] - bb_a["max"][0])
    dy = max(bb_a["min"][1] - bb_b["max"][1], bb_b["min"][1] - bb_a["max"][1])
    return max(dx, dy)


def _merge_bboxes(bboxes: list[dict[str, list[float]]]) -> dict[str, list[float]]:
    return {
        "min": [min(b["min"][i] for b in bboxes) for i in range(3)],
        "max": [max(b["max"][i] for b in bboxes) for i in range(3)],
    }


@pytest.fixture(scope="module")
def built_m2_scene(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    work_dir = tmp_path_factory.mktemp("m2_geom")
    artifacts_dir = REPO_ROOT / "artifacts"
    before_artifacts = (
        sorted(p.name for p in artifacts_dir.iterdir()) if artifacts_dir.exists() else []
    )

    driver = work_dir / "run_m2_probe.py"
    driver.write_text(_DRIVER_SCRIPT, encoding="utf-8")

    cmd = [
        _blender_bin(),
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--python",
        str(driver),
        "--",
        str(REPO_ROOT),
        str(work_dir),
    ]
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Headless Blender M2 build failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout[-2500:]}\nSTDERR:\n{proc.stderr[-2500:]}"
    )

    report_path = work_dir / "report.json"
    assert report_path.is_file(), "Driver did not write report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    after_artifacts = (
        sorted(p.name for p in artifacts_dir.iterdir()) if artifacts_dir.exists() else []
    )
    report["_artifacts_before"] = before_artifacts
    report["_artifacts_after"] = after_artifacts
    return report


def test_zero_warnings_clean_datablocks_and_no_curves(built_m2_scene: dict[str, Any]) -> None:
    assert built_m2_scene["curve_objects"] == []
    assert built_m2_scene["external_unpacked"] == []
    # Only Blender's built-in "Bfont Regular" (if any) may exist; zero loaded system TTF fonts!
    non_builtin_fonts = [f for f in built_m2_scene["loaded_fonts"] if "Bfont" not in f]
    assert non_builtin_fonts == [], f"External fonts lingered: {non_builtin_fonts}"
    # ZERO M3 VFX placeholder objects in M2!
    for vfx_name in M3_RESERVED_VFX_OBJECTS:
        assert vfx_name not in built_m2_scene["objects"]


def test_canonical_collections_and_objects(built_m2_scene: dict[str, Any]) -> None:
    cols = set(built_m2_scene["collections"])
    for cname in CANONICAL_COLLECTIONS:
        assert cname in cols, f"Missing canonical collection: {cname}"

    objs = built_m2_scene["objects"]
    for oname in CANONICAL_M2_OBJECTS:
        assert oname in objs, f"Missing canonical M2 object: {oname}"
        assert objs[oname]["type"] == "MESH"
        assert objs[oname]["vertices"] > 0
        assert objs[oname]["polygons"] > 0


def test_metric_coordinates_and_station_pitch(built_m2_scene: dict[str, Any]) -> None:
    objs = built_m2_scene["objects"]
    bb_bench = objs["Bench_Top"]["bbox"]
    assert bb_bench["min"][0] == pytest.approx(BENCH_SPEC.x_min, abs=1e-3)
    assert bb_bench["max"][0] == pytest.approx(BENCH_SPEC.x_max, abs=1e-3)
    assert bb_bench["min"][1] == pytest.approx(BENCH_SPEC.y_min, abs=1e-3)
    assert bb_bench["max"][1] == pytest.approx(BENCH_SPEC.y_max, abs=1e-3)
    assert bb_bench["min"][2] == pytest.approx(BENCH_SPEC.z_min, abs=1e-3)
    assert bb_bench["max"][2] == pytest.approx(BENCH_SPEC.top_z, abs=1e-3)

    bb_bs = objs["Bench_Backsplash"]["bbox"]
    assert bb_bs["min"][1] == pytest.approx(0.46, abs=1e-3)
    assert bb_bs["max"][1] == pytest.approx(0.50, abs=1e-3)
    assert bb_bs["min"][2] == pytest.approx(0.0, abs=1e-3)
    assert bb_bs["max"][2] == pytest.approx(0.12, abs=1e-3)

    bb_wall = objs["Wall_Panels"]["bbox"]
    assert bb_wall["min"][1] == pytest.approx(BENCH_SPEC.wall_y_front, abs=1e-3)

    # 4 stations evenly spaced at 0.36 m pitch on Y=0
    base_xs = [
        objs[f"{st.title}_Burner_Base"]["world_location"][0] for st in config.STATIONS
    ]
    assert base_xs == pytest.approx([-0.54, -0.18, 0.18, 0.54], abs=1e-4)

    # 4 rear GAS valves at Y=0.34; hoses ONLY on Carbon & Hydrogen
    for st in config.STATIONS:
        vloc = objs[f"{st.title}_Valve_Body"]["world_location"]
        assert vloc[0] == pytest.approx(st.x, abs=1e-4)
        assert vloc[1] == pytest.approx(0.34, abs=1e-4)
    assert "Carbon_Gas_Hose" in objs and "Hydrogen_Gas_Hose" in objs
    assert "Argon_Gas_Hose" not in objs and "Neon_Gas_Hose" not in objs
    for cname in (
        "Carbon_Clamp_Valve",
        "Carbon_Clamp_Burner",
        "Hydrogen_Clamp_Valve",
        "Hydrogen_Clamp_Burner",
    ):
        assert cname in objs


def test_zero_horizontal_bounding_box_overlap(built_m2_scene: dict[str, Any]) -> None:
    objs = built_m2_scene["objects"]
    # Merged XY footprint of each of the 4 stations
    station_bbs = {}
    for st in config.STATIONS:
        st_objs = [o for o in objs.values() if st.collection in o["collections"] and "bbox" in o]
        station_bbs[st.station_id] = _merge_bboxes([o["bbox"] for o in st_objs])

    # Adjacent stations strictly separated (>= 0.15 m)
    ids = ["argon", "carbon", "hydrogen", "neon"]
    for i in range(len(ids) - 1):
        gap = _xy_gap(station_bbs[ids[i]], station_bbs[ids[i + 1]])
        assert gap >= 0.15, f"Station {ids[i]} overlaps {ids[i + 1]}: gap={gap:.4f}"

    # PSUs strictly inside bench edges and strictly clear of adjacent stations
    bb_psu_ar = objs["PSU_Argon_G5000"]["bbox"]
    bb_psu_ne = objs["PSU_Neon_G5000"]["bbox"]
    assert bb_psu_ar["min"][0] >= BENCH_SPEC.x_min + 0.10
    assert bb_psu_ne["max"][0] <= BENCH_SPEC.x_max - 0.10
    assert _xy_gap(bb_psu_ar, station_bbs["argon"]) >= 0.08
    assert _xy_gap(bb_psu_ne, station_bbs["neon"]) >= 0.08

    # Rear valves strictly clear of backsplash and stations
    bb_bs = objs["Bench_Backsplash"]["bbox"]
    for st in config.STATIONS:
        bb_vb = objs[f"{st.title}_Valve_Body"]["bbox"]
        assert bb_bs["min"][1] - bb_vb["max"][1] >= 0.08
        assert _xy_gap(bb_vb, station_bbs[st.station_id]) >= 0.20

    # Tape labels: Carbon vs (CH4) gap >= 10 mm; all tapes clear of hex bases & front chamfer
    bb_tc = objs["Tape_Carbon"]["bbox"]
    bb_tch4 = objs["Tape_Carbon_CH4"]["bbox"]
    assert (bb_tc["min"][1] - bb_tch4["max"][1]) >= 0.010

    for t in config.TAPE_SPECS:
        bb_t = objs[t.name]["bbox"]
        assert bb_t["min"][1] >= -0.292 + 0.070, f"{t.name} too close to front chamfer"
        assert (station_bbs[t.station_id]["min"][1] - bb_t["max"][1]) >= 0.070

    # Background bokeh glassware strictly behind backsplash (Y >= 0.53)
    for prop in config.BOKEH_PROPS:
        bb_p = objs[prop.name]["bbox"]
        assert bb_p["min"][1] >= 0.50 + 0.030


def test_z_grounding_and_no_clipping(built_m2_scene: dict[str, Any]) -> None:
    objs = built_m2_scene["objects"]
    grounded = [
        "Argon_Burner_Base",
        "Carbon_Burner_Base",
        "Hydrogen_Burner_Base",
        "Neon_Burner_Base",
        "PSU_Argon_G5000",
        "PSU_Neon_G5000",
        "Argon_Valve_Body",
        "Carbon_Valve_Body",
        "Hydrogen_Valve_Body",
        "Neon_Valve_Body",
        "Bokeh_Amber_Bottle_L",
        "Bokeh_RedStopper_Bottle_L",
        "Bokeh_Amber_Bottle_R",
        "Bokeh_Erlenmeyer_R",
    ]
    for name in grounded:
        z_min = objs[name]["bbox"]["min"][2]
        assert -0.0005 <= z_min <= 0.001, f"{name} bad Z grounding: {z_min}"

    # All 5 tapes strictly above Z=0.0 (no Z-fighting)
    for t in config.TAPE_SPECS:
        z_min = objs[t.name]["bbox"]["min"][2]
        assert z_min >= 0.00025, f"{t.name} Z_min={z_min} risks Z-fighting"

    # Both rubber gas hoses strictly above benchtop (Z_min >= 0.010 m)
    for hose_name in ("Carbon_Gas_Hose", "Hydrogen_Gas_Hose"):
        z_min = objs[hose_name]["bbox"]["min"][2]
        assert z_min >= 0.010, f"{hose_name} clips benchtop: Z_min={z_min}"


def test_double_walled_borosilicate_glass(built_m2_scene: dict[str, Any]) -> None:
    mat_glass = built_m2_scene["material_props"]["Mat_Borosilicate_Glass"]
    assert mat_glass["ior"] == pytest.approx(1.47, abs=1e-3)
    assert mat_glass["transmission"] >= 0.95
    assert mat_glass["roughness"] <= 0.04
    assert mat_glass["thin_wall"] is False
    assert mat_glass["direct_bsdf_to_output"] is True

    for name in ("Argon_Tube_Glass", "Neon_Tube_Glass"):
        gc = built_m2_scene["glass_checks"][name]
        bulb = gc["lower_bulb"]
        cap = gc["capillary"]
        # Both outer & inner concentric shells present with genuine 1.4-2.2 mm wall thickness
        assert bulb["inner_count"] >= 64 and bulb["outer_count"] >= 64
        assert 0.0012 <= bulb["thickness"] <= 0.0024
        assert cap["inner_count"] >= 64 and cap["outer_count"] >= 64
        assert 0.0012 <= cap["thickness"] <= 0.0022
        # Central capillary constricted relative to bulbs
        assert cap["max_r"] < 0.55 * bulb["max_r"]


def test_mirrored_psu_insulators_and_non_crossing_leads(built_m2_scene: dict[str, Any]) -> None:
    objs = built_m2_scene["objects"]
    ar_w = objs["PSU_Argon_Insulator_White"]
    ar_m = objs["PSU_Argon_Insulator_Maroon"]
    ne_w = objs["PSU_Neon_Insulator_White"]
    ne_m = objs["PSU_Neon_Insulator_Maroon"]

    # Local horizontal mirroring
    assert ar_w["location"][0] < 0.0 < ar_m["location"][0]
    assert ne_m["location"][0] < 0.0 < ne_w["location"][0]
    # World horizontal mirroring (white outward, maroon inward!)
    assert ar_w["world_location"][0] < ar_m["world_location"][0]
    assert ne_m["world_location"][0] < ne_w["world_location"][0]
    # Maroon insulator taller than white by >= 25 mm
    assert (ar_m["bbox"]["max"][2] - ar_w["bbox"]["max"][2]) >= 0.025
    assert (ne_m["bbox"]["max"][2] - ne_w["bbox"]["max"][2]) >= 0.025

    # Exact cable anchor termination & non-crossing 3D separation
    for st_id in ("argon", "neon"):
        cc = built_m2_scene["cable_checks"][st_id]
        assert cc["upper_to_maroon_finial"] <= 0.004
        assert cc["upper_to_top_clip"] <= 0.004
        assert cc["lower_to_white_finial"] <= 0.004
        assert cc["lower_to_socket_lug"] <= 0.004
        assert cc["min_3d_sep"] >= 0.030
        assert cc["upper_z_max"] > cc["lower_z_max"] + 0.10


def test_irregular_hand_torn_tape_meshes(built_m2_scene: dict[str, Any]) -> None:
    for t in config.TAPE_SPECS:
        tc = built_m2_scene["tape_checks"][t.name]
        assert tc["vertex_count"] >= 200
        assert "UVMap" in tc["uv_layers"]
        assert tc["left_edge_std"] > 0.0005, f"{t.name} left edge too straight"
        assert tc["right_edge_std"] > 0.0005, f"{t.name} right edge too straight"


def test_packed_textures_and_dual_python_sha256_parity(built_m2_scene: dict[str, Any]) -> None:
    imgs = built_m2_scene["images"]
    assert len(imgs) == len(config.TEXTURE_SPECS)
    for spec in config.TEXTURE_SPECS.values():
        assert spec.image_name in imgs, f"Missing packed image {spec.image_name}"
        meta = imgs[spec.image_name]
        assert meta["packed"] is True
        assert meta["packed_bytes"] > 400
        assert meta["filepath"] == ""
        assert meta["filepath_raw"] == ""
        assert meta["size"] == [spec.width, spec.height]
        assert meta["colorspace"] == spec.colorspace

    # Bit-exact SHA-256 parity between host .venv Python 3.12 and Blender Python 3.13!
    host_raw = textures.generate_all_textures()
    manifest_tex = built_m2_scene["manifest"]["textures"]
    for key, arr in host_raw.items():
        assert manifest_tex[key]["array_sha256"] == textures.array_sha256(arr), (
            f"Dual-Python SHA-256 mismatch on {key}"
        )


def test_tirrill_embossing_spud_jet_collar_and_jewel_hooks(built_m2_scene: dict[str, Any]) -> None:
    objs = built_m2_scene["objects"]
    # 3D raised embossing on all 4 hex bases
    for st in config.STATIONS:
        emb = objs[f"{st.title}_Base_Emboss"]
        assert emb["vertices"] >= 100
        assert emb["bbox"]["min"][1] < -0.025

    # Internal conical spud jets & 16-slot crowns on Carbon & Hydrogen ONLY
    for title in ("Carbon", "Hydrogen"):
        assert f"{title}_Spud_Jet" in objs
        assert f"{title}_Stabilizer_Crown" in objs
    for title in ("Argon", "Neon"):
        assert f"{title}_Spud_Jet" not in objs
        assert f"{title}_Stabilizer_Crown" not in objs

    # Air collar opening states
    assert math.degrees(objs["Hydrogen_Air_Collar"]["rotation_euler"][2]) == pytest.approx(0.0, abs=1e-2)
    assert math.degrees(objs["Carbon_Air_Collar"]["rotation_euler"][2]) == pytest.approx(27.0, abs=1e-2)
    assert math.degrees(objs["Argon_Air_Collar"]["rotation_euler"][2]) == pytest.approx(45.0, abs=1e-2)
    assert math.degrees(objs["Neon_Air_Collar"]["rotation_euler"][2]) == pytest.approx(45.0, abs=1e-2)

    # Jewels OFF at rest, toggles DOWN (+25 deg around +X) at rest
    assert built_m2_scene["material_props"]["Mat_Jewel_Amethyst"]["emission_strength"] == pytest.approx(0.0)
    assert built_m2_scene["material_props"]["Mat_Jewel_Ruby"]["emission_strength"] == pytest.approx(0.0)
    assert math.degrees(objs["PSU_Argon_Toggle"]["rotation_euler"][0]) == pytest.approx(25.0, abs=1e-2)
    assert math.degrees(objs["PSU_Neon_Toggle"]["rotation_euler"][0]) == pytest.approx(25.0, abs=1e-2)


def test_gltf_shader_parity_invariants(built_m2_scene: dict[str, Any]) -> None:
    assert built_m2_scene["procedural_bad_links"] == []
    assert built_m2_scene["dual_outputs"] == []
    assert built_m2_scene["removed_rgb_nodes"] == []


def test_glb_and_blend_exports_valid(built_m2_scene: dict[str, Any]) -> None:
    glb_path = Path(built_m2_scene["glb_path"])
    blend_path = Path(built_m2_scene["blend_path"])

    glb_bytes = glb_path.read_bytes()
    assert glb_bytes[:4] == b"glTF"
    assert len(glb_bytes) > 100_000
    # Parse GLB JSON chunk
    chunk_len, chunk_type = struct.unpack("<II", glb_bytes[12:20])
    assert chunk_type == 0x4E4F534A  # "JSON"
    gltf_json = json.loads(glb_bytes[20 : 20 + chunk_len].decode("utf-8"))
    assert len(gltf_json.get("images", [])) >= 12
    exts = set(gltf_json.get("extensionsUsed", []))
    assert "KHR_materials_transmission" in exts
    assert "KHR_materials_ior" in exts

    # Verify Bench_Top exported real baseColorTexture + metallicRoughnessTexture (zero white fallback!)
    mats_by_name = {m["name"]: m for m in gltf_json.get("materials", [])}
    bench_mat = mats_by_name["Mat_Bench_Epoxy"]["pbrMetallicRoughness"]
    assert "baseColorTexture" in bench_mat
    assert "metallicRoughnessTexture" in bench_mat

    blend_bytes = blend_path.read_bytes()
    assert blend_bytes[:7] == b"BLENDER"
    assert len(blend_bytes) > 200_000


def test_cycles_cpu_visual_proof_render_and_m3_manifest(built_m2_scene: dict[str, Any]) -> None:
    # Zero files created in repo artifacts/
    assert built_m2_scene["_artifacts_before"] == built_m2_scene["_artifacts_after"]

    proof = Image.open(built_m2_scene["proof_path"]).convert("RGB")
    assert proof.size == (240, 135)
    arr = np.asarray(proof, dtype=np.float64)
    assert float(arr.mean()) > 3.0
    assert float(arr.std()) > 5.0
    assert float(arr.max()) > 80.0

    # Strict M3 Handoff Manifest schema verification
    manifest = built_m2_scene["manifest"]
    assert manifest["schema_version"] == "1.0"
    for key in (
        "collections",
        "stations",
        "anchors",
        "actuators",
        "materials",
        "textures",
        "cameras",
        "lights",
        "bounds",
    ):
        assert key in manifest
    assert set(manifest["stations"].keys()) == {"argon", "carbon", "hydrogen", "neon"}
    assert set(manifest["actuators"].keys()) == {
        "PSU_Argon_Toggle",
        "PSU_Neon_Toggle",
        "PSU_Argon_Jewel",
        "PSU_Neon_Jewel",
        "Carbon_Valve_Handle",
        "Hydrogen_Valve_Handle",
        "Carbon_Needle_Knob",
    }
    assert json.dumps(manifest)


def test_valve_barbs_hose_sleeving_medallion_and_sweep_clearance(
    built_m2_scene: dict[str, Any],
) -> None:
    vc = built_m2_scene["valve_checks"]
    for st in config.STATIONS:
        info = vc[st.station_id]
        # Downward-pitched brass barb reaches VALVE_BARB_TIP_Z (0.0520 m, NOT inverted 0.060 m!)
        assert info["barb_tip_y_min"] == pytest.approx(config.VALVE_BARB_TIP_Y, abs=0.002)
        assert info["barb_tip_z_avg"] == pytest.approx(config.VALVE_BARB_TIP_Z, abs=0.0015)

        # 100% unobstructed GAS medallion: zero Valve_Handle vertices at or above medallion plane
        assert info["verts_above_medallion"] == 0, f"{st.title}_Valve_Handle occludes GAS medallion"
        assert info["handle_z_max"] < config.VALVE_MEDALLION_Z - 0.004

        if st.valve_connected:
            # Rubber hose genuinely sleeves onto BOTH valve barb & burner barb (BVHTree overlap > 0)
            assert info["hose_vs_valve_overlap"] > 0, f"{st.title} hose detached from valve barb"
            assert info["hose_vs_manifold_overlap"] > 0, f"{st.title} hose detached from burner barb"
            assert info["hose_vs_bench_overlap"] == 0
            assert info["hose_vs_base_overlap"] == 0
            assert info["valve_tip_center_err"] <= 0.0025
            assert info["burner_tip_center_err"] <= 0.0025
            assert info["clamp_valve_err"] <= 0.002
            assert info["clamp_burner_err"] <= 0.002

            # Zero BVHTree collision across full 0..90 deg valve handle sweep
            for deg_s, ov in info["sweep_overlaps"].items():
                assert ov["valve_body"] == 0, f"{st.title} handle hits valve body at {deg_s} deg"
                assert ov["hose"] == 0, f"{st.title} handle hits hose at {deg_s} deg"
                assert ov["clamp_valve"] == 0, f"{st.title} handle hits clamp at {deg_s} deg"
                assert ov["backsplash"] == 0, f"{st.title} handle hits backsplash at {deg_s} deg"


def test_needle_knob_seating_plaque_rivets_and_watertight_polish(
    built_m2_scene: dict[str, Any],
) -> None:
    # All 4 stations: needle knob stem seats cleanly inside hex packing nut bore (zero air gap!)
    nc = built_m2_scene["needle_checks"]
    for st in config.STATIONS:
        info = nc[st.station_id]
        assert info["knob_x_min"] < info["manifold_x_max"] - 0.002, (
            f"{st.title}_Needle_Knob has air gap: {info}"
        )
        assert info["seating_depth"] >= 0.003
        assert info["overlap_0deg"] == 0
        assert info["overlap_35deg"] == 0

    # Both G-5000 plaques: 4 3D corner rivets strictly inside outer 24 px brushed silver bezel
    prc = built_m2_scene["plaque_rivet_checks"]
    for key in ("argon", "neon"):
        info = prc[key]
        assert info["corners"] == ["LB", "LT", "RB", "RT"]
        assert info["rivet_vert_count"] > 100
        assert info["max_edge_inset_x_px"] <= 24.5, f"{key} rivet intrudes past 24px bezel in X"
        assert info["max_edge_inset_y_px"] <= 24.5, f"{key} rivet intrudes past 24px bezel in Y"

    # Watertight topology & HV socket clearance polish
    tc = built_m2_scene["topology_checks"]
    assert tc["Bokeh_Erlenmeyer_R_boundary_edges"] == 0
    assert tc["Carbon_Stabilizer_Crown_boundary_edges"] == 0
    assert tc["Hydrogen_Stabilizer_Crown_boundary_edges"] == 0
    assert tc["Argon_HV_Socket_vs_Glass_overlap"] == 0
    assert tc["Neon_HV_Socket_vs_Glass_overlap"] == 0
    assert tc["zero_dim_rejected"] is True
    assert tc["zero_dim_orphan_created"] is False


def test_glb_embedded_normal_textures_are_valid_tangent_space_rgb(
    built_m2_scene: dict[str, Any],
) -> None:
    glb_bytes = Path(built_m2_scene["glb_path"]).read_bytes()
    json_len, json_type = struct.unpack("<II", glb_bytes[12:20])
    assert json_type == 0x4E4F534A
    gltf_json = json.loads(glb_bytes[20 : 20 + json_len].decode("utf-8"))

    bin_offset = 20 + json_len
    bin_len, bin_type = struct.unpack("<II", glb_bytes[bin_offset : bin_offset + 8])
    assert bin_type == 0x004E4942  # "BIN\0"
    bin_blob = glb_bytes[bin_offset + 8 : bin_offset + 8 + bin_len]

    mats = gltf_json.get("materials", [])
    textures_list = gltf_json.get("textures", [])
    images_list = gltf_json.get("images", [])
    bviews = gltf_json.get("bufferViews", [])

    tape_mats_checked = 0
    normal_tex_checked = 0
    for mat in mats:
        nt = mat.get("normalTexture")
        if mat["name"].startswith("Mat_Tape_"):
            assert nt is not None, f"{mat['name']} missing normalTexture in GLB"
            assert nt.get("scale", 1.0) == pytest.approx(0.35, abs=0.02)
            tape_mats_checked += 1
        if nt is None:
            continue
        tex_idx = nt["index"]
        img_idx = textures_list[tex_idx]["source"]
        bv_idx = images_list[img_idx]["bufferView"]
        bv = bviews[bv_idx]
        start = bv.get("byteOffset", 0)
        end = start + bv["byteLength"]
        png_bytes = bin_blob[start:end]
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
        arr = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB"))
        r_ch, g_ch, b_ch = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        assert int(b_ch.min()) >= 180, (
            f"GLB normalTexture on {mat['name']} has invalid B.min={int(b_ch.min())}"
        )
        assert float(b_ch.mean()) >= 240.0, (
            f"GLB normalTexture on {mat['name']} has low mean B={float(b_ch.mean()):.2f}"
        )
        assert not (np.array_equal(r_ch, g_ch) and np.array_equal(g_ch, b_ch)), (
            f"GLB normalTexture on {mat['name']} is grayscale (corrupt heightmap)!"
        )
        normal_tex_checked += 1

    assert tape_mats_checked == 5
    assert normal_tex_checked >= 5

