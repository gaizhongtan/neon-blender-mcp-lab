"""Laboratory benchtop, room architecture, bokeh glassware, rear gas plumbing & torn tape labels.

Implements Features F07, F08 (rear brass GAS turret valves + clamped hoses), and F12
(5 irregular hand-torn crinkled crepe masking tape labels).
All Blender imports are strictly lazy inside builder functions.
"""

from __future__ import annotations

import math
from typing import Any

from .config import (
    BENCH_SPEC,
    BOKEH_PROPS,
    GAS_HOSE_RADIUS,
    STATIONS,
    TAPE_CRINKLE_AMP,
    TAPE_SPECS,
    TAPE_TEAR_AMP,
    TAPE_THICKNESS,
    TAPE_Z_TOP_NOMINAL,
    TIRRILL_SPEC,
    VALVE_AXIS,
    VALVE_BARB_TIP_Y,
    VALVE_BARB_TIP_Z,
    VALVE_BASE_H,
    VALVE_BASE_R,
    VALVE_BODY_R,
    VALVE_BODY_TOP_Z,
    VALVE_CLOSED_RAD,
    VALVE_HANDLE_PIVOT_Z,
    VALVE_LEVER_LEN,
    VALVE_MEDALLION_R,
    VALVE_MEDALLION_Z,
    VALVE_OPEN_RAD,
    VALVE_Y,
)


def _apply_auto_smooth_bmesh(bm: Any, angle_deg: float = 35.0) -> None:
    """Context-free Blender 5.2 hard-surface auto-smooth via edge sharpness."""
    thresh = math.radians(angle_deg)
    for edge in bm.edges:
        edge.smooth = not (
            len(edge.link_faces) == 2 and edge.calc_face_angle(0.0) > thresh
        )
    for face in bm.faces:
        face.smooth = True


def _finish_mesh_object(
    bm: Any,
    name: str,
    collection: Any,
    materials: list[Any],
    *,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    auto_smooth_deg: float = 35.0,
) -> Any:
    import bpy
    import bmesh

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if auto_smooth_deg > 0.0:
        _apply_auto_smooth_bmesh(bm, auto_smooth_deg)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    for mat in materials:
        mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = rotation
    collection.objects.link(obj)
    return obj


def _add_lathe_profile(
    bm: Any,
    profile_rz: list[tuple[float, float]],
    segments: int = 36,
    *,
    mat_idx: int = 0,
    cap_bottom: bool = True,
    cap_top: bool = True,
) -> list[Any]:
    """Revolve an ``(r, z)`` profile around the Z axis cleanly with outward normals."""
    is_closed = (
        not cap_bottom
        and not cap_top
        and len(profile_rz) >= 4
        and abs(profile_rz[0][0] - profile_rz[-1][0]) < 1e-7
        and abs(profile_rz[0][1] - profile_rz[-1][1]) < 1e-7
    )
    ring_pts = profile_rz[:-1] if is_closed else profile_rz
    rings: list[list[Any]] = []
    for r, z in ring_pts:
        ring = []
        for s in range(segments):
            ang = 2.0 * math.pi * s / float(segments)
            ring.append(bm.verts.new((r * math.cos(ang), r * math.sin(ang), z)))
        rings.append(ring)
    faces: list[Any] = []
    n_segs_profile = len(profile_rz) - 1
    for ri in range(n_segs_profile):
        r0 = rings[ri]
        r1 = rings[0] if (is_closed and ri == n_segs_profile - 1) else rings[ri + 1]
        for s in range(segments):
            sn = (s + 1) % segments
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = mat_idx
            faces.append(f)
    if cap_bottom and profile_rz[0][0] > 1e-6:
        f = bm.faces.new(list(reversed(rings[0])))
        f.material_index = mat_idx
        faces.append(f)
    if cap_top and profile_rz[-1][0] > 1e-6:
        f = bm.faces.new(rings[-1])
        f.material_index = mat_idx
        faces.append(f)
    return faces


def _add_box_bmesh(
    bm: Any,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    *,
    mat_idx: int = 0,
) -> list[Any]:
    v000 = bm.verts.new((x0, y0, z0))
    v100 = bm.verts.new((x1, y0, z0))
    v110 = bm.verts.new((x1, y1, z0))
    v010 = bm.verts.new((x0, y1, z0))
    v001 = bm.verts.new((x0, y0, z1))
    v101 = bm.verts.new((x1, y0, z1))
    v111 = bm.verts.new((x1, y1, z1))
    v011 = bm.verts.new((x0, y1, z1))
    quads = (
        (v000, v010, v110, v100),  # bottom
        (v001, v101, v111, v011),  # top
        (v000, v100, v101, v001),  # front -Y
        (v110, v010, v011, v111),  # back +Y
        (v010, v000, v001, v011),  # left -X
        (v100, v110, v111, v101),  # right +X
    )
    out = []
    for q in quads:
        f = bm.faces.new(q)
        f.material_index = mat_idx
        out.append(f)
    return out


def _cubic_bezier_eval(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
    t: float,
) -> tuple[float, float, float]:
    mt = 1.0 - t
    b0 = mt * mt * mt
    b1 = 3.0 * mt * mt * t
    b2 = 3.0 * mt * t * t
    b3 = t * t * t
    return (
        b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0],
        b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1],
        b0 * p0[2] + b1 * p1[2] + b2 * p2[2] + b3 * p3[2],
    )


def _cubic_bezier_tangent(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
    t: float,
) -> tuple[float, float, float]:
    mt = 1.0 - t
    tx = 3.0 * mt * mt * (p1[0] - p0[0]) + 6.0 * mt * t * (p2[0] - p1[0]) + 3.0 * t * t * (p3[0] - p2[0])
    ty = 3.0 * mt * mt * (p1[1] - p0[1]) + 6.0 * mt * t * (p2[1] - p1[1]) + 3.0 * t * t * (p3[1] - p2[1])
    tz = 3.0 * mt * mt * (p1[2] - p0[2]) + 6.0 * mt * t * (p2[2] - p1[2]) + 3.0 * t * t * (p3[2] - p2[2])
    mag = math.sqrt(tx * tx + ty * ty + tz * tz)
    if mag < 1e-9:
        return (0.0, -1.0, 0.0)
    return (tx / mag, ty / mag, tz / mag)


def _bezier_to_mesh_object(
    name: str,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
    radius: float,
    collection: Any,
    material: Any,
    *,
    resolution_u: int = 28,
    bevel_resolution: int = 8,
) -> Any:
    """Create a 3D Bezier tube via Blender Curve and convert cleanly to MESH."""
    import bpy

    curve_data = bpy.data.curves.new(f"Tmp_{name}_Curve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.resolution_u = resolution_u
    curve_data.bevel_depth = radius
    curve_data.bevel_resolution = bevel_resolution
    curve_data.use_fill_caps = True

    spline = curve_data.splines.new("BEZIER")
    spline.bezier_points.add(1)
    bp0, bp1 = spline.bezier_points[0], spline.bezier_points[1]
    bp0.co = p0
    bp0.handle_left_type = "FREE"
    bp0.handle_right_type = "FREE"
    bp0.handle_left = p0
    bp0.handle_right = p1

    bp1.co = p3
    bp1.handle_left_type = "FREE"
    bp1.handle_right_type = "FREE"
    bp1.handle_left = p2
    bp1.handle_right = p3

    tmp_obj = bpy.data.objects.new(f"Tmp_{name}_Obj", curve_data)
    collection.objects.link(tmp_obj)
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(tmp_obj.evaluated_get(deps))
    mesh.name = name

    bpy.data.objects.remove(tmp_obj, do_unlink=True)
    bpy.data.curves.remove(curve_data)

    mesh.materials.append(material)
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


def _bezier_chain_to_mesh_object(
    name: str,
    control_points: list[
        tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
    ],
    radius: float,
    collection: Any,
    material: Any,
    *,
    resolution_u: int = 16,
    bevel_resolution: int = 8,
) -> Any:
    """Create a multi-segment C1-smooth 3D Bezier tube and convert cleanly to MESH."""
    import bpy

    curve_data = bpy.data.curves.new(f"Tmp_{name}_Curve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.resolution_u = resolution_u
    curve_data.bevel_depth = radius
    curve_data.bevel_resolution = bevel_resolution
    curve_data.use_fill_caps = True

    spline = curve_data.splines.new("BEZIER")
    if len(control_points) > 1:
        spline.bezier_points.add(len(control_points) - 1)
    for bp, (co, h_left, h_right) in zip(spline.bezier_points, control_points):
        bp.co = co
        bp.handle_left_type = "FREE"
        bp.handle_right_type = "FREE"
        bp.handle_left = h_left
        bp.handle_right = h_right

    tmp_obj = bpy.data.objects.new(f"Tmp_{name}_Obj", curve_data)
    collection.objects.link(tmp_obj)
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    mesh = bpy.data.meshes.new_from_object(tmp_obj.evaluated_get(deps))
    mesh.name = name

    bpy.data.objects.remove(tmp_obj, do_unlink=True)
    bpy.data.curves.remove(curve_data)

    mesh.materials.append(material)
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    return obj


def _aim_object_at(obj: Any, target: tuple[float, float, float]) -> None:
    from mathutils import Vector

    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


# ---------------------------------------------------------------------------
# F07 — Dark Laboratory Benchtop, Architecture, Bokeh Glassware & Studio Lights
# ---------------------------------------------------------------------------


def _build_bench_top(collection: Any, mat_bench: Any) -> Any:
    import bmesh

    b = BENCH_SPEC
    bm = bmesh.new()
    _add_box_bmesh(bm, b.x_min, b.x_max, b.y_min, b.y_max, b.z_min, b.top_z, mat_idx=0)

    # Exact 0.008 m front top chamfer along Y = -0.30, Z = 0.00
    front_top_edges = [
        e
        for e in bm.edges
        if all(abs(v.co.y - b.y_min) < 1e-5 and abs(v.co.z - b.top_z) < 1e-5 for v in e.verts)
    ]
    if front_top_edges:
        bmesh.ops.bevel(
            bm,
            geom=front_top_edges,
            offset=b.front_chamfer,
            offset_type="OFFSET",
            segments=2,
            profile=0.5,
            affect="EDGES",
            clamp_overlap=True,
        )

    # Subtle 0.002 m bevel on left/right top edges
    side_edges = [
        e
        for e in bm.edges
        if all(
            (abs(v.co.x - b.x_min) < 1e-5 or abs(v.co.x - b.x_max) < 1e-5)
            and abs(v.co.z - b.top_z) < 1e-5
            for v in e.verts
        )
    ]
    if side_edges:
        bmesh.ops.bevel(
            bm,
            geom=side_edges,
            offset=0.002,
            offset_type="OFFSET",
            segments=1,
            profile=0.5,
            affect="EDGES",
            clamp_overlap=True,
        )

    # Explicit "UVMap" tiled box projection for packed benchtop albedo + ORM maps
    uv_layer = bm.loops.layers.uv.get("UVMap") or bm.loops.layers.uv.new("UVMap")
    uv_scale = 1.5
    for face in bm.faces:
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in face.loops:
            co = loop.vert.co
            if az >= ax and az >= ay:
                loop[uv_layer].uv = ((co.x - b.x_min) * uv_scale, (co.y - b.y_min) * uv_scale)
            elif ay >= ax:
                loop[uv_layer].uv = ((co.x - b.x_min) * uv_scale, (co.z - b.z_min) * uv_scale)
            else:
                loop[uv_layer].uv = ((co.y - b.y_min) * uv_scale, (co.z - b.z_min) * uv_scale)

    return _finish_mesh_object(bm, "Bench_Top", collection, [mat_bench], auto_smooth_deg=35.0)


def _build_backsplash_and_shelf(collection: Any, mat_bs: Any) -> tuple[Any, Any]:
    import bmesh

    b = BENCH_SPEC
    # Bench_Backsplash
    bm = bmesh.new()
    _add_box_bmesh(
        bm,
        b.x_min,
        b.x_max,
        b.backsplash_y_front,
        b.backsplash_y_back,
        0.0,
        b.backsplash_height,
        mat_idx=0,
    )
    top_front = [
        e
        for e in bm.edges
        if all(
            abs(v.co.y - b.backsplash_y_front) < 1e-5 and abs(v.co.z - b.backsplash_height) < 1e-5
            for v in e.verts
        )
    ]
    if top_front:
        bmesh.ops.bevel(
            bm,
            geom=top_front,
            offset=0.002,
            offset_type="OFFSET",
            segments=2,
            profile=0.5,
            affect="EDGES",
            clamp_overlap=True,
        )
    bs_obj = _finish_mesh_object(bm, "Bench_Backsplash", collection, [mat_bs], auto_smooth_deg=35.0)

    # Bench_Rear_Shelf (grounds bokeh glassware cleanly at Z=0.0)
    bm_sh = bmesh.new()
    _add_box_bmesh(
        bm_sh,
        -b.rear_shelf_x_half,
        b.rear_shelf_x_half,
        b.rear_shelf_y_front,
        b.rear_shelf_y_back,
        b.z_min,
        0.0,
        mat_idx=0,
    )
    sh_obj = _finish_mesh_object(
        bm_sh, "Bench_Rear_Shelf", collection, [mat_bs], auto_smooth_deg=35.0
    )
    return bs_obj, sh_obj


def _build_wall_panels(collection: Any, mat_wall: Any) -> Any:
    import bmesh

    b = BENCH_SPEC
    bm = bmesh.new()
    # Solid dark backing behind deep architectural vertical reveals (0.026 m reveal depth)
    _add_box_bmesh(
        bm,
        -b.wall_x_half,
        b.wall_x_half,
        b.wall_y_front + 0.026,
        b.wall_y_back,
        b.wall_z_min,
        b.wall_z_max,
        mat_idx=0,
    )
    # 24 vertical architectural slats with 0.010 m recessed shadow reveals
    half_w = b.wall_slat_width * 0.5
    start_x = -0.5 * (b.wall_panel_count - 1) * b.wall_slat_pitch
    for i in range(b.wall_panel_count):
        cx = start_x + i * b.wall_slat_pitch
        _add_box_bmesh(
            bm,
            cx - half_w,
            cx + half_w,
            b.wall_y_front,
            b.wall_y_front + 0.027,
            b.wall_z_min,
            b.wall_z_max,
            mat_idx=0,
        )
    # Crisp bevel along front vertical slat edges
    front_vert_edges = [
        e
        for e in bm.edges
        if all(abs(v.co.y - b.wall_y_front) < 1e-5 for v in e.verts)
        and abs(e.verts[0].co.x - e.verts[1].co.x) < 1e-5
    ]
    if front_vert_edges:
        bmesh.ops.bevel(
            bm,
            geom=front_vert_edges,
            offset=0.002,
            offset_type="OFFSET",
            segments=1,
            profile=0.5,
            affect="EDGES",
            clamp_overlap=True,
        )
    return _finish_mesh_object(bm, "Wall_Panels", collection, [mat_wall], auto_smooth_deg=35.0)


def _build_bokeh_glassware(collection: Any, materials: dict[str, Any]) -> list[str]:
    import bmesh

    created: list[str] = []
    for prop in BOKEH_PROPS:
        bm = bmesh.new()
        if prop.kind == "amber_bottle":
            r = prop.radius
            h_body = prop.height - 0.068
            body_prof = [
                (r * 0.88, 0.000),
                (r, 0.005),
                (r, h_body),
                (r * 0.90, h_body + 0.014),
                (r * 0.55, h_body + 0.028),
                (0.0155, h_body + 0.036),
                (0.0155, prop.height - 0.014),
                (0.0170, prop.height - 0.012),
                (0.0145, prop.height - 0.010),
            ]
            _add_lathe_profile(bm, body_prof, segments=32, mat_idx=0)
            # Ribbed black Bakelite screw cap
            cap_prof = [
                (0.0175, prop.height - 0.017),
                (0.0185, prop.height - 0.016),
                (0.0185, prop.height - 0.002),
                (0.0165, prop.height),
            ]
            _add_lathe_profile(bm, cap_prof, segments=28, mat_idx=1)
            mats = [materials["Mat_Glass_Amber"], materials["Mat_Bakelite_Black"]]
        elif prop.kind == "red_stopper_bottle":
            r = prop.radius
            h_body = prop.height - 0.075
            body_prof = [
                (r * 0.88, 0.000),
                (r, 0.006),
                (r, h_body),
                (r * 0.84, h_body + 0.016),
                (0.0150, h_body + 0.032),
                (0.0150, h_body + 0.048),
                (0.0168, h_body + 0.050),
                (0.0140, h_body + 0.050),
            ]
            _add_lathe_profile(bm, body_prof, segments=32, mat_idx=0)
            # Prominent crimson-red laboratory stopper
            stop_prof = [
                (0.0125, h_body + 0.040),
                (0.0148, h_body + 0.050),
                (0.0188, h_body + 0.060),
                (0.0190, h_body + 0.070),
                (0.0155, prop.height),
            ]
            _add_lathe_profile(bm, stop_prof, segments=28, mat_idx=1)
            mats = [materials["Mat_Borosilicate_Glass"], materials["Mat_Bokeh_Red_Stopper"]]
        else:  # erlenmeyer (genuine watertight double-walled borosilicate flask)
            r = prop.radius
            h_neck_bot = prop.height * 0.72
            h_neck_top = prop.height - 0.009
            flask_prof = [
                (r * 0.82, 0.000),
                (r * 0.96, 0.005),
                (r, 0.014),
                (r * 0.96, 0.026),
                (0.0180, h_neck_bot),
                (0.0175, h_neck_top),
                (0.0215, prop.height - 0.004),
                (0.0205, prop.height),
                (0.0160, prop.height),
                (0.0155, h_neck_bot + 0.002),
                (r * 0.88, 0.026),
                (r * 0.92, 0.014),
                (r * 0.88, 0.008),
                (r * 0.76, 0.005),
            ]
            _add_lathe_profile(bm, flask_prof, segments=36, mat_idx=0, cap_bottom=True, cap_top=True)
            mats = [materials["Mat_Borosilicate_Glass"]]

        _finish_mesh_object(
            bm,
            prop.name,
            collection,
            mats,
            location=(prop.x, prop.y, 0.0),
            auto_smooth_deg=42.0,
        )
        created.append(prop.name)
    return created


def build_bench_environment(
    collections: dict[str, Any],
    materials: dict[str, Any],
    *,
    scene: Any | None = None,
    include_lights: bool = True,
) -> dict[str, Any]:
    """Build benchtop, backsplash, rear shelf, wall panels, bokeh glassware, world & lights."""
    import bpy

    if scene is None:
        scene = bpy.context.scene
    env_col = collections["Bench_Environment"]

    _build_bench_top(env_col, materials["Mat_Bench_Epoxy"])
    _build_backsplash_and_shelf(env_col, materials["Mat_Bench_Backsplash"])
    _build_wall_panels(env_col, materials["Mat_Wall_Panels"])
    bokeh_names = _build_bokeh_glassware(env_col, materials)

    # Dark laboratory studio World (NEVER touch world.use_nodes in Blender 5.2!)
    old_world = bpy.data.worlds.get("LabWorld")
    if old_world is not None:
        bpy.data.worlds.remove(old_world)
    world = bpy.data.worlds.new("LabWorld")
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.002, 0.0025, 0.004, 1.0)
        bg.inputs["Strength"].default_value = 0.08

    light_names: list[str] = []
    if include_lights:
        lights_col = collections["Lights"]
        light_specs = (
            ("Light_Key_TopSoft", (0.0, -0.35, 1.35), (0.0, 0.0, 0.18), 1.8, 42.0, (0.92, 0.95, 1.0)),
            ("Light_Rim_Left", (-1.45, 0.40, 0.68), (0.0, 0.0, 0.20), 0.9, 32.0, (0.88, 0.93, 1.0)),
            ("Light_Rim_Right", (1.45, 0.40, 0.68), (0.0, 0.0, 0.20), 0.9, 32.0, (1.0, 0.95, 0.90)),
            ("Light_Fill_FrontLow", (0.0, -1.35, 0.34), (0.0, 0.0, 0.14), 1.6, 16.0, (0.95, 0.96, 1.0)),
        )
        for lname, loc, tgt, sz, energy, col_rgb in light_specs:
            ldata = bpy.data.lights.new(name=lname, type="AREA")
            ldata.shape = "RECTANGLE"
            ldata.size = sz
            ldata.size_y = sz * 0.6
            ldata.energy = energy
            ldata.color = col_rgb
            lobj = bpy.data.objects.new(lname, ldata)
            lobj.location = loc
            _aim_object_at(lobj, tgt)
            lights_col.objects.link(lobj)
            light_names.append(lname)

    return {
        "environment_objects": [
            "Bench_Top",
            "Bench_Backsplash",
            "Bench_Rear_Shelf",
            "Wall_Panels",
            *bokeh_names,
        ],
        "lights": light_names,
    }


# ---------------------------------------------------------------------------
# F08 — 4 Rear Brass GAS Turret Valves & Clamped Matte-Black Rubber Gas Hoses
# ---------------------------------------------------------------------------


def _build_single_gas_valve(
    station_title: str,
    x_st: float,
    collection: Any,
    materials: dict[str, Any],
) -> tuple[Any, Any]:
    import bmesh
    from mathutils import Matrix

    # 1. Valve Body: flanged base + 3 screws + lower turret + recessed lever journal
    # + stationary upper bezel holding 100% unobstructed GAS medallion + downward-pitched barb
    bm = bmesh.new()
    turret_prof = [
        (VALVE_BASE_R, 0.000),
        (VALVE_BASE_R, VALVE_BASE_H - 0.0015),
        (VALVE_BASE_R - 0.0015, VALVE_BASE_H),
        (VALVE_BODY_R + 0.003, VALVE_BASE_H),
        (VALVE_BODY_R, VALVE_BASE_H + 0.004),
        (VALVE_BODY_R, 0.0620),
        (0.0120, 0.0628),  # recessed journal waist where rotating lever collar rides
        (0.0120, 0.0740),
        (0.0185, 0.0748),  # stationary upper medallion bezel cleanly ABOVE rotating lever!
        (0.0185, VALVE_BODY_TOP_Z + 0.0016),
        (VALVE_MEDALLION_R + 0.0005, VALVE_BODY_TOP_Z + 0.0016),
        (VALVE_MEDALLION_R + 0.0005, VALVE_BODY_TOP_Z),
    ]
    _add_lathe_profile(bm, turret_prof, segments=36, mat_idx=0, cap_bottom=True, cap_top=True)

    # 3 stainless counterbored mounting screws on R = 0.021 m at 120 deg
    for k in range(3):
        ang = math.radians(30.0 + k * 120.0)
        sx = 0.021 * math.cos(ang)
        sy = 0.021 * math.sin(ang)
        m_s = Matrix.Translation((sx, sy, VALVE_BASE_H + 0.0010))
        res = bmesh.ops.create_cone(
            bm,
            cap_ends=True,
            cap_tris=False,
            segments=12,
            radius1=0.0028,
            radius2=0.0024,
            depth=0.0020,
            matrix=m_s,
        )
        for v in res["verts"]:
            for f in v.link_faces:
                f.material_index = 1

    # Forward downward-pitched (-7.6 deg) serrated brass hose barb from (0, -0.014, 0.056)
    # to (0, VALVE_BARB_TIP_Y - VALVE_Y = -0.044, VALVE_BARB_TIP_Z = 0.052)
    barb_start = (0.0, -0.014, 0.056)
    barb_end = (0.0, VALVE_BARB_TIP_Y - VALVE_Y, VALVE_BARB_TIP_Z)
    bdx = barb_end[0] - barb_start[0]
    bdy = barb_end[1] - barb_start[1]
    bdz = barb_end[2] - barb_start[2]
    barb_len = math.sqrt(bdx * bdx + bdy * bdy + bdz * bdz)
    # Smooth shoulder (0..0.010) + 3 serrations (r_peak <= 0.0058 < GAS_HOSE_RADIUS=0.0065)
    barb_prof = [
        (0.0064, 0.000),
        (0.0064, 0.009),
        (0.0045, 0.010),
        (0.0058, 0.015),
        (0.0044, 0.016),
        (0.0056, 0.021),
        (0.0043, 0.022),
        (0.0054, 0.027),
        (0.0041, barb_len),
    ]
    bm_barb = bmesh.new()
    _add_lathe_profile(bm_barb, barb_prof, segments=20, mat_idx=0)
    # RHR around +X: Rx(theta) * (0, 0, L) = (0, -L*sin(theta), +L*cos(theta))
    # With theta = pi/2 - pitch (pitch < 0), z = +L*sin(pitch) = bdz < 0 (downward!)
    pitch = math.atan2(bdz, -bdy)  # negative (~ -7.6 deg)
    rot_m = Matrix.Translation(barb_start) @ Matrix.Rotation(math.pi * 0.5 - pitch, 4, "X")
    bmesh.ops.transform(bm_barb, matrix=rot_m, verts=bm_barb.verts)
    # Merge barb into valve body bmesh
    vert_map = [bm.verts.new(v.co) for v in bm_barb.verts]
    for f in bm_barb.faces:
        nf = bm.faces.new([vert_map[v.index] for v in f.verts])
        nf.material_index = 0
    bm_barb.free()

    # Recessed circular navy-blue enamel GAS medallion at Z = VALVE_MEDALLION_Z (100% unobstructed!)
    uv_layer = bm.loops.layers.uv.get("UVMap") or bm.loops.layers.uv.new("UVMap")
    med_segs = 36
    center_v = bm.verts.new((0.0, 0.0, VALVE_MEDALLION_Z))
    med_ring = []
    for s in range(med_segs):
        ang = 2.0 * math.pi * s / float(med_segs)
        med_ring.append(
            bm.verts.new(
                (VALVE_MEDALLION_R * math.cos(ang), VALVE_MEDALLION_R * math.sin(ang), VALVE_MEDALLION_Z)
            )
        )
    for s in range(med_segs):
        sn = (s + 1) % med_segs
        f = bm.faces.new((center_v, med_ring[s], med_ring[sn]))
        f.material_index = 2
        for loop in f.loops:
            co = loop.vert.co
            u = 0.5 + co.x / (2.0 * VALVE_MEDALLION_R)
            v = 0.5 + co.y / (2.0 * VALVE_MEDALLION_R)
            loop[uv_layer].uv = (u, v)

    body_obj = _finish_mesh_object(
        bm,
        f"{station_title}_Valve_Body",
        collection,
        [
            materials["Mat_Machined_Brass"],
            materials["Mat_Stainless_Steel"],
            materials["Mat_Gas_Medallion"],
        ],
        location=(x_st, VALVE_Y, 0.0),
        auto_smooth_deg=38.0,
    )

    # 2. Separate Rotatable Brass Lever Collar & Paddle Handle
    # Pivot at (x_st, VALVE_Y, VALVE_HANDLE_PIVOT_Z=0.0685) strictly BELOW the stationary top GAS cap!
    # Points along -X (9 o'clock CLOSED at rotation_euler.z = 0.0; +pi/2 CCW => 6 o'clock -Y OPEN)
    bm_h = bmesh.new()
    # Hollow rotating brass collar riding cleanly around R=0.0120 journal (Z_world = 0.0642..0.0728)
    collar_r_in = 0.0128
    collar_r_out = 0.0185
    collar_prof = [
        (collar_r_in, -0.0043),
        (collar_r_out - 0.0006, -0.0043),
        (collar_r_out, -0.0036),
        (collar_r_out, 0.0036),
        (collar_r_out - 0.0006, 0.0043),
        (collar_r_in, 0.0043),
        (collar_r_in, -0.0043),
    ]
    _add_lathe_profile(bm_h, collar_prof, segments=32, mat_idx=0, cap_bottom=False, cap_top=False)

    # Subtle polished chrome locking pin screw on the lever boss (strictly outside turret bezel!)
    bm_pin = bmesh.new()
    pin_prof = [
        (0.0028, 0.0028),
        (0.0028, 0.0038),
        (0.0020, 0.0042),
    ]
    _add_lathe_profile(bm_pin, pin_prof, segments=16, mat_idx=1)
    bmesh.ops.transform(bm_pin, matrix=Matrix.Translation((-0.0235, 0.0, 0.0)), verts=bm_pin.verts)
    vmap_p = [bm_h.verts.new(v.co) for v in bm_pin.verts]
    for f in bm_pin.faces:
        nf = bm_h.faces.new([vmap_p[v.index] for v in f.verts])
        nf.material_index = 1
    bm_pin.free()

    # Tapered flat-paddle brass lever along local -X (-0.0175 -> -VALVE_LEVER_LEN = -0.062 m)
    # Z_world = 0.0655..0.0715 m => clears downward barb, rubber hose & clamp across full 0..90 deg sweep!
    n_len = 8
    z_bot = -0.0030
    z_top = 0.0030
    sec_rings: list[list[Any]] = []
    for i in range(n_len + 1):
        t = i / float(n_len)
        lx = -0.0175 - t * (VALVE_LEVER_LEN - 0.0175)
        if t < 0.85:
            hw = 0.0054 + 0.0024 * (t / 0.85)
        else:
            u = (t - 0.85) / 0.15
            hw = 0.0078 * math.sqrt(max(0.04, 1.0 - u * u))
        r_pts = [
            bm_h.verts.new((lx, -hw, z_bot)),
            bm_h.verts.new((lx, hw, z_bot)),
            bm_h.verts.new((lx, hw, z_top)),
            bm_h.verts.new((lx, -hw, z_top)),
        ]
        sec_rings.append(r_pts)
    for i in range(n_len):
        a = sec_rings[i]
        b_ring = sec_rings[i + 1]
        for k in range(4):
            kn = (k + 1) % 4
            f = bm_h.faces.new((a[k], a[kn], b_ring[kn], b_ring[k]))
            f.material_index = 0
    f_start = bm_h.faces.new(list(reversed(sec_rings[0])))
    f_start.material_index = 0
    f_end = bm_h.faces.new(sec_rings[-1])
    f_end.material_index = 0

    handle_obj = _finish_mesh_object(
        bm_h,
        f"{station_title}_Valve_Handle",
        collection,
        [materials["Mat_Machined_Brass"], materials["Mat_Stainless_Steel"]],
        location=(x_st, VALVE_Y, VALVE_HANDLE_PIVOT_Z),
        rotation=(0.0, 0.0, VALVE_CLOSED_RAD),
        auto_smooth_deg=35.0,
    )
    return body_obj, handle_obj


def _build_worm_gear_clamp(
    name: str,
    center: tuple[float, float, float],
    tangent: tuple[float, float, float],
    collection: Any,
    materials: dict[str, Any],
) -> Any:
    """Build a slotted stainless worm-gear hose clamp aligned to local hose tangent."""
    import bmesh
    from mathutils import Matrix, Vector

    bm = bmesh.new()
    r_in = GAS_HOSE_RADIUS + 0.0001
    r_out = GAS_HOSE_RADIUS + 0.0011
    half_w = 0.0045
    # 20 segments alternating solid & subtly recessed gear-rack slots (10 slots around strap)
    n_seg = 20
    rings_lo_in, rings_lo_out, rings_hi_in, rings_hi_out = [], [], [], []
    for i in range(n_seg):
        ang = 2.0 * math.pi * i / float(n_seg)
        ca, sa = math.cos(ang), math.sin(ang)
        r_eff = r_out if (i % 2 == 0) else (r_out - 0.00045)
        rings_lo_in.append(bm.verts.new((r_in * ca, r_in * sa, -half_w)))
        rings_lo_out.append(bm.verts.new((r_eff * ca, r_eff * sa, -half_w)))
        rings_hi_in.append(bm.verts.new((r_in * ca, r_in * sa, half_w)))
        rings_hi_out.append(bm.verts.new((r_eff * ca, r_eff * sa, half_w)))
    for i in range(n_seg):
        in_ = (i + 1) % n_seg
        for quad in (
            (rings_lo_out[i], rings_lo_out[in_], rings_hi_out[in_], rings_hi_out[i]),
            (rings_lo_in[in_], rings_lo_in[i], rings_hi_in[i], rings_hi_in[in_]),
            (rings_hi_in[i], rings_hi_out[i], rings_hi_out[in_], rings_hi_in[in_]),
            (rings_lo_out[i], rings_lo_in[i], rings_lo_in[in_], rings_lo_out[in_]),
        ):
            f = bm.faces.new(quad)
            f.material_index = 0

    # Tangential worm-gear housing saddle on +X side of strap, keeping max +Y <= r_out
    # so the valve lever clears cleanly above the clamp across its full 0..90 deg sweep!
    _add_box_bmesh(bm, r_out - 0.0005, r_out + 0.0062, -0.0055, 0.0045, -0.0038, 0.0038, mat_idx=0)
    # Polished chrome hex-slotted drive screw extending downward along -Y from housing
    m_scr = Matrix.Translation((r_out + 0.0030, -0.0080, 0.0)) @ Matrix.Rotation(math.pi * 0.5, 4, "X")
    res = bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=6,
        radius1=0.0032,
        radius2=0.0032,
        depth=0.0055,
        matrix=m_scr,
    )
    for v in res["verts"]:
        for f in v.link_faces:
            f.material_index = 1

    rot_quat = Vector(tangent).normalized().to_track_quat("Z", "Y")
    return _finish_mesh_object(
        bm,
        name,
        collection,
        [materials["Mat_Stainless_Steel"], materials["Mat_Chrome_Polished"]],
        location=center,
        rotation=tuple(rot_quat.to_euler()),
        auto_smooth_deg=35.0,
    )


def build_gas_plumbing(
    collections: dict[str, Any],
    materials: dict[str, Any],
    burner_hose_barbs: dict[str, tuple[float, float, float]],
) -> dict[str, Any]:
    """Build 4 rear brass GAS turret valves + clamped rubber hoses (Carbon & Hydrogen ONLY)."""
    gas_col = collections["Gas_Plumbing"]
    valves_meta: dict[str, dict[str, Any]] = {}
    hoses_meta: dict[str, str] = {}

    # Exact unit vector along downward-pitched valve hose barb (turret -> tip)
    v_dy = (VALVE_BARB_TIP_Y - VALVE_Y) - (-0.014)  # -0.030 m
    v_dz = VALVE_BARB_TIP_Z - 0.056  # -0.004 m
    v_len = math.hypot(v_dy, v_dz)
    v_dir = (0.0, v_dy / v_len, v_dz / v_len)

    # Exact unit vector along burner rear-left hose barb (manifold -> tip, 130 deg in XY)
    b_ang = math.radians(TIRRILL_SPEC.hose_barb_angle_deg)
    b_out = (math.cos(b_ang), math.sin(b_ang), 0.0)

    def _add_scaled(
        pt: tuple[float, float, float], vec: tuple[float, float, float], s: float
    ) -> tuple[float, float, float]:
        return (pt[0] + vec[0] * s, pt[1] + vec[1] * s, pt[2] + vec[2] * s)

    for st in STATIONS:
        body_obj, handle_obj = _build_single_gas_valve(st.title, st.x, gas_col, materials)
        hose_name: str | None = None
        if st.valve_connected:
            v_tip = (st.x, VALVE_BARB_TIP_Y, VALVE_BARB_TIP_Z)
            b_tip = burner_hose_barbs[st.station_id]

            # Sleeve 14 mm coaxially onto the serrated brass valve barb & 12 mm onto the burner barb!
            p_v_sleeve = _add_scaled(v_tip, v_dir, -0.014)
            p_v_exit = _add_scaled(v_tip, v_dir, 0.004)
            p_mid = (st.x - 0.048, 0.165, 0.024)
            p_b_exit = _add_scaled(b_tip, b_out, 0.004)
            p_b_sleeve = _add_scaled(b_tip, b_out, -0.012)

            control_points = [
                (p_v_sleeve, p_v_sleeve, _add_scaled(p_v_sleeve, v_dir, 0.006)),
                (p_v_exit, _add_scaled(p_v_exit, v_dir, -0.006), _add_scaled(p_v_exit, v_dir, 0.045)),
                (p_mid, (st.x - 0.030, 0.215, 0.024), (st.x - 0.066, 0.115, 0.024)),
                (p_b_exit, _add_scaled(p_b_exit, b_out, 0.045), _add_scaled(p_b_exit, b_out, -0.005)),
                (p_b_sleeve, _add_scaled(p_b_sleeve, b_out, 0.005), p_b_sleeve),
            ]
            hose_name = f"{st.title}_Gas_Hose"
            _bezier_chain_to_mesh_object(
                hose_name,
                control_points,
                GAS_HOSE_RADIUS,
                gas_col,
                materials["Mat_Black_Rubber"],
                resolution_u=16,
                bevel_resolution=8,
            )
            hoses_meta[st.station_id] = hose_name

            # Slotted stainless worm-gear clamps squarely centered over BOTH rubber-on-barb sleeves!
            c_v_pos = _add_scaled(v_tip, v_dir, -0.007)
            _build_worm_gear_clamp(
                f"{st.title}_Clamp_Valve", c_v_pos, v_dir, gas_col, materials
            )
            c_b_pos = _add_scaled(b_tip, b_out, -0.006)
            b_in = (-b_out[0], -b_out[1], 0.0)
            _build_worm_gear_clamp(
                f"{st.title}_Clamp_Burner", c_b_pos, b_in, gas_col, materials
            )

        valves_meta[st.station_id] = {
            "body_name": body_obj.name,
            "handle_name": handle_obj.name,
            "axis": VALVE_AXIS,
            "closed_rad": VALVE_CLOSED_RAD,
            "open_rad": VALVE_OPEN_RAD,
            "connected": st.valve_connected,
            "hose_name": hose_name,
        }

    return {"valves": valves_meta, "hoses": hoses_meta}


# ---------------------------------------------------------------------------
# F12 — 5 Irregular Hand-Torn Crinkled Crepe Masking Tape Strips
# ---------------------------------------------------------------------------


def _det_rand(seed: int, idx: int) -> float:
    """Deterministic float in [-1.0, +1.0] for asymmetric jagged paper tears."""
    x = ((seed * 1664525 + idx * 1013904223 + 314159) & 0xFFFFFFFF)
    x = (((x ^ (x >> 13)) * 1274126177) & 0xFFFFFFFF)
    x = (x ^ (x >> 16)) & 0xFFFFFFFF
    return (float(x) / 2147483648.0) - 1.0


def build_tape_labels(collections: dict[str, Any], materials: dict[str, Any]) -> list[str]:
    """Build all 5 irregular multi-vertex hand-torn crinkled crepe masking tape strips."""
    import bmesh

    tape_col = collections["Tape_Labels"]
    created: list[str] = []

    nx = 24
    ny = 28

    def _fbm_1d_tear(seed: int, t: float, side_offset: int) -> float:
        """Organic paper-fiber tear offset in [-1, +1] combining diagonal rip slant, lobes & micro-fibers."""
        # Macro diagonal hand-rip slant
        slant = _det_rand(seed, side_offset + 1) * 0.45 * (t - 0.5) * 2.0
        # Medium irregular paper tear lobes (interpolated value noise along edge)
        acc = 0.0
        amp_sum = 0.0
        for oct_i, (freq, amp) in enumerate(((4.0, 0.48), (11.0, 0.32), (25.0, 0.20))):
            u = t * freq
            k0 = int(math.floor(u))
            f = u - k0
            s = f * f * (3.0 - 2.0 * f)
            v0 = _det_rand(seed, side_offset + oct_i * 97 + k0 * 13)
            v1 = _det_rand(seed, side_offset + oct_i * 97 + (k0 + 1) * 13)
            acc += amp * (v0 + (v1 - v0) * s)
            amp_sum += amp
        return max(-1.15, min(1.15, slant + acc / max(amp_sum, 1e-6)))

    for spec in TAPE_SPECS:
        bm = bmesh.new()
        uv_layer = bm.loops.layers.uv.get("UVMap") or bm.loops.layers.uv.new("UVMap")
        half_l = spec.length * 0.5
        half_w = spec.width * 0.5

        # Organic multi-octave fBM paper-fiber tears on left (i=0) and right (i=nx) edges
        left_tear = []
        right_tear = []
        for j in range(ny + 1):
            v_frac = j / float(ny)
            ol = _fbm_1d_tear(spec.seed, v_frac, 1000) * TAPE_TEAR_AMP
            or_ = _fbm_1d_tear(spec.seed, v_frac, 2000) * TAPE_TEAR_AMP
            left_tear.append(ol)
            right_tear.append(or_)

        top_grid: list[list[Any]] = []
        bot_grid: list[list[Any]] = []
        for j in range(ny + 1):
            v_frac = j / float(ny)
            row_t: list[Any] = []
            row_b: list[Any] = []
            for i in range(nx + 1):
                u_frac = i / float(nx)
                lx = -half_l + u_frac * spec.length
                ly = -half_w + v_frac * spec.width
                # Smooth interior decay of torn edge profile so quads remain clean
                if i == 0:
                    lx += left_tear[j]
                elif i == 1:
                    lx += left_tear[j] * 0.45
                elif i == 2:
                    lx += left_tear[j] * 0.14
                elif i == nx:
                    lx += right_tear[j]
                elif i == nx - 1:
                    lx += right_tear[j] * 0.45
                elif i == nx - 2:
                    lx += right_tear[j] * 0.14

                # Subtle paper-edge micro-waviness on long top/bottom borders
                if j == 0 or j == ny:
                    ly += 0.00028 * _det_rand(spec.seed, 100 + i * 7 + j)

                # Organic crepe surface crinkle + gentle micro-lift at torn ends (Z in [0.00025, 0.0018])
                end_dist = min(u_frac, 1.0 - u_frac)
                tip_curl = 0.00016 * max(0.0, 1.0 - end_dist / 0.14) ** 2
                crinkle = (
                    0.48 * math.sin(u_frac * math.pi * 6.5 + v_frac * 1.4 + spec.seed * 0.13)
                    + 0.30 * math.cos(u_frac * math.pi * 13.0 - v_frac * 2.2 + spec.seed * 0.37)
                    + 0.22 * _det_rand(spec.seed, 300 + j * 31 + i)
                ) * TAPE_CRINKLE_AMP
                zt = min(0.00180, max(0.00043, TAPE_Z_TOP_NOMINAL + crinkle + tip_curl))
                zb = max(0.00025, zt - TAPE_THICKNESS)
                row_t.append(bm.verts.new((lx, ly, zt)))
                row_b.append(bm.verts.new((lx, ly, zb)))
            top_grid.append(row_t)
            bot_grid.append(row_b)

        # Top & bottom faces with exact upright UV mapping (U: -X->+X, V: -Y->+Y)
        for j in range(ny):
            for i in range(nx):
                ft = bm.faces.new(
                    (top_grid[j][i], top_grid[j][i + 1], top_grid[j + 1][i + 1], top_grid[j + 1][i])
                )
                ft.material_index = 0
                uvs = (
                    (i / float(nx), j / float(ny)),
                    ((i + 1) / float(nx), j / float(ny)),
                    ((i + 1) / float(nx), (j + 1) / float(ny)),
                    (i / float(nx), (j + 1) / float(ny)),
                )
                for loop, uv in zip(ft.loops, uvs):
                    loop[uv_layer].uv = uv

                fb = bm.faces.new(
                    (bot_grid[j][i], bot_grid[j + 1][i], bot_grid[j + 1][i + 1], bot_grid[j][i + 1])
                )
                fb.material_index = 0
                for loop in fb.loops:
                    loop[uv_layer].uv = (0.02, 0.02)

        # Perimeter paper-thickness side walls (watertight closed shell)
        def _stitch(v_top_a: Any, v_top_b: Any, v_bot_b: Any, v_bot_a: Any) -> None:
            f = bm.faces.new((v_top_a, v_top_b, v_bot_b, v_bot_a))
            f.material_index = 0
            for loop in f.loops:
                loop[uv_layer].uv = (0.02, 0.02)

        for i in range(nx):
            _stitch(top_grid[0][i + 1], top_grid[0][i], bot_grid[0][i], bot_grid[0][i + 1])
            _stitch(top_grid[ny][i], top_grid[ny][i + 1], bot_grid[ny][i + 1], bot_grid[ny][i])
        for j in range(ny):
            _stitch(top_grid[j][0], top_grid[j + 1][0], bot_grid[j + 1][0], bot_grid[j][0])
            _stitch(top_grid[j + 1][nx], top_grid[j][nx], bot_grid[j][nx], bot_grid[j + 1][nx])

        _finish_mesh_object(
            bm,
            spec.name,
            tape_col,
            [materials[spec.material_name]],
            location=(spec.x, spec.y, 0.0),
            rotation=(0.0, 0.0, math.radians(spec.yaw_deg)),
            auto_smooth_deg=45.0,
        )
        created.append(spec.name)

    return created
