"""Hero Tirrill Bunsen burners (H-4000 / TIRRILL USA) & shared lower apparatus stand.

Implements Feature F09 and provides :func:`build_tirrill_lower_stand` reused by
:mod:`scene_builder.discharge_tube` on Stations 1 (Argon) and 4 (Neon).

Key Blender 5.2.5 LTS invariants:
- ZERO Boolean modifiers (slotted air collar & 16-slot stabilizer crown built
  directly as watertight ``bmesh`` segmented ring arches).
- Real 3D raised cast lettering (``H-4000`` / bar / ``TIRRILL USA``) via headless
  ``FONT`` curve conversion, immediately followed by ``bpy.data.fonts.remove(...)``
  so zero external font paths remain in the ``.blend`` datablock graph.
- Exact pivot origin on ``*_Needle_Knob`` at ``(X_st + 0.056, 0.0, 0.048)`` rotating
  around local ``+X`` (``0.0`` rest -> ``+35 deg CCW`` open).
"""

from __future__ import annotations

import math
from typing import Any

from .config import (
    BASE_EMBOSS_LINE1,
    BASE_EMBOSS_LINE2,
    SYSTEM_EMBOSS_FONT_PATH,
    TIRRILL_SPEC,
    burner_hose_barb_world,
)


def _apply_auto_smooth_bmesh(bm: Any, angle_deg: float = 35.0) -> None:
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
    uv_layer: Any | None = None,
    uv_z_range: tuple[float, float] | None = None,
) -> None:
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

    z0, z1 = uv_z_range if uv_z_range is not None else (profile_rz[0][1], profile_rz[-1][1])
    z_span = max(z1 - z0, 1e-6)

    n_segs_profile = len(profile_rz) - 1
    for ri in range(n_segs_profile):
        r0 = rings[ri]
        r1 = rings[0] if (is_closed and ri == n_segs_profile - 1) else rings[ri + 1]
        v0 = max(0.0, min(1.0, (profile_rz[ri][1] - z0) / z_span))
        v1 = max(0.0, min(1.0, (profile_rz[ri + 1][1] - z0) / z_span))
        for s in range(segments):
            sn = (s + 1) % segments
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = mat_idx
            if uv_layer is not None:
                u0 = s / float(segments)
                u1 = (s + 1) / float(segments)
                for loop, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                    loop[uv_layer].uv = uv

    if cap_bottom and profile_rz[0][0] > 1e-6:
        f = bm.faces.new(list(reversed(rings[0])))
        f.material_index = mat_idx
        if uv_layer is not None:
            for loop in f.loops:
                loop[uv_layer].uv = (0.5, 0.0)
    if cap_top and profile_rz[-1][0] > 1e-6:
        f = bm.faces.new(rings[-1])
        f.material_index = mat_idx
        if uv_layer is not None:
            for loop in f.loops:
                loop[uv_layer].uv = (0.5, 1.0)


def _add_diamond_knurl_band_z(
    bm: Any,
    r_base: float,
    r_peak: float,
    z_min: float,
    z_max: float,
    *,
    n_cols: int = 32,
    n_rows: int = 3,
    mat_idx: int = 0,
) -> None:
    """Build crisp 3D faceted diamond-knurled pyramid band around the Z axis."""
    grid: list[list[Any]] = []
    for r in range(n_rows + 1):
        z = z_min + (z_max - z_min) * (r / float(n_rows))
        row = []
        for c in range(n_cols):
            ang = 2.0 * math.pi * c / float(n_cols)
            row.append(bm.verts.new((r_base * math.cos(ang), r_base * math.sin(ang), z)))
        grid.append(row)

    for r in range(n_rows):
        z_mid = z_min + (z_max - z_min) * ((r + 0.5) / float(n_rows))
        for c in range(n_cols):
            cn = (c + 1) % n_cols
            ang_mid = 2.0 * math.pi * (c + 0.5) / float(n_cols)
            peak = bm.verts.new((r_peak * math.cos(ang_mid), r_peak * math.sin(ang_mid), z_mid))
            v_bl = grid[r][c]
            v_br = grid[r][cn]
            v_tr = grid[r + 1][cn]
            v_tl = grid[r + 1][c]
            for tri in (
                (v_bl, v_br, peak),
                (v_br, v_tr, peak),
                (v_tr, v_tl, peak),
                (v_tl, v_bl, peak),
            ):
                f = bm.faces.new(tri)
                f.material_index = mat_idx


def _add_hollow_ring_z(
    bm: Any,
    r_in: float,
    r_out: float,
    z0: float,
    z1: float,
    *,
    segments: int = 36,
    mat_idx: int = 0,
) -> None:
    """Watertight hollow cylindrical sleeve ring around Z."""
    lo_in, lo_out, hi_in, hi_out = [], [], [], []
    for s in range(segments):
        ang = 2.0 * math.pi * s / float(segments)
        ca, sa = math.cos(ang), math.sin(ang)
        lo_in.append(bm.verts.new((r_in * ca, r_in * sa, z0)))
        lo_out.append(bm.verts.new((r_out * ca, r_out * sa, z0)))
        hi_in.append(bm.verts.new((r_in * ca, r_in * sa, z1)))
        hi_out.append(bm.verts.new((r_out * ca, r_out * sa, z1)))
    for s in range(segments):
        sn = (s + 1) % segments
        for quad in (
            (lo_out[s], lo_out[sn], hi_out[sn], hi_out[s]),
            (lo_in[sn], lo_in[s], hi_in[s], hi_in[sn]),
            (hi_in[s], hi_out[s], hi_out[sn], hi_in[sn]),
            (lo_out[s], lo_in[s], lo_in[sn], lo_out[sn]),
        ):
            f = bm.faces.new(quad)
            f.material_index = mat_idx


def _add_arc_pillar_z(
    bm: Any,
    r_in: float,
    r_out: float,
    z0: float,
    z1: float,
    ang0_deg: float,
    ang1_deg: float,
    *,
    subdivs: int = 4,
    mat_idx: int = 0,
) -> None:
    """Watertight curved cylindrical arc sector from ``ang0_deg`` to ``ang1_deg``."""
    lo_in, lo_out, hi_in, hi_out = [], [], [], []
    for i in range(subdivs + 1):
        ang = math.radians(ang0_deg + (ang1_deg - ang0_deg) * (i / float(subdivs)))
        ca, sa = math.cos(ang), math.sin(ang)
        lo_in.append(bm.verts.new((r_in * ca, r_in * sa, z0)))
        lo_out.append(bm.verts.new((r_out * ca, r_out * sa, z0)))
        hi_in.append(bm.verts.new((r_in * ca, r_in * sa, z1)))
        hi_out.append(bm.verts.new((r_out * ca, r_out * sa, z1)))

    for i in range(subdivs):
        for quad in (
            (lo_out[i], lo_out[i + 1], hi_out[i + 1], hi_out[i]),
            (lo_in[i + 1], lo_in[i], hi_in[i], hi_in[i + 1]),
            (hi_in[i], hi_out[i], hi_out[i + 1], hi_in[i + 1]),
            (lo_out[i], lo_in[i], lo_in[i + 1], lo_out[i + 1]),
        ):
            f = bm.faces.new(quad)
            f.material_index = mat_idx

    # End caps sealing both angular faces of the open slot
    f_start = bm.faces.new((lo_in[0], lo_out[0], hi_out[0], hi_in[0]))
    f_start.material_index = mat_idx
    f_end = bm.faces.new((lo_out[-1], lo_in[-1], hi_in[-1], hi_out[-1]))
    f_end.material_index = mat_idx


# ---------------------------------------------------------------------------
# Sub-Assembly Builders
# ---------------------------------------------------------------------------


def _build_hex_burner_base(
    title: str,
    x: float,
    y: float,
    collection: Any,
    mat_iron: Any,
) -> Any:
    """Build pebbled cast-iron hexagonal flanged base + rear-left cast mounting lug."""
    import bmesh
    from mathutils import Matrix

    t = TIRRILL_SPEC
    bm = bmesh.new()

    # Hexagon vertices at k * 60 deg => flat faces directly at -Y (240..300) and +Y (60..120)!
    hex_profile = [
        (t.base_flange_r, t.base_z_min),
        (t.base_flange_r, t.base_flange_z - 0.0012),
        (t.base_flange_r - 0.0015, t.base_flange_z),
        (t.base_slope_bot_r, t.base_flange_z),
        (t.base_slope_top_r, t.base_slope_top_z),
        (t.base_neck_bot_r, t.base_slope_top_z + 0.001),
    ]
    _add_lathe_profile(bm, hex_profile, segments=6, mat_idx=0, cap_bottom=True, cap_top=True)

    # Upper circular cast neck collar (Z = 0.025..0.032)
    neck_profile = [
        (t.base_neck_bot_r, t.base_slope_top_z),
        (t.base_neck_bot_r, t.base_slope_top_z + 0.003),
        (t.base_neck_top_r, t.base_top_z - 0.001),
        (t.base_neck_top_r - 0.001, t.base_top_z),
    ]
    _add_lathe_profile(bm, neck_profile, segments=24, mat_idx=0, cap_bottom=True, cap_top=True)

    # Rear-left cast mounting lug at 150 deg (X ~ -0.052..-0.064, Y ~ +0.026..+0.036, Z = 0..0.013)
    lug_ang = math.radians(150.0)
    lug_r = 0.058
    lx = lug_r * math.cos(lug_ang)
    ly = lug_r * math.sin(lug_ang)
    # Build solid lug boss with recessed circular mounting bore on top (Z = 0.000..0.013)
    bm_lug = bmesh.new()
    _add_hollow_ring_z(bm_lug, 0.0035, 0.0095, 0.007, 0.013, segments=18, mat_idx=0)
    _add_lathe_profile(
        bm_lug,
        [(0.0095, 0.000), (0.0095, 0.007)],
        segments=18,
        mat_idx=0,
        cap_bottom=True,
        cap_top=True,
    )
    bmesh.ops.transform(bm_lug, matrix=Matrix.Translation((lx, ly, 0.0)), verts=bm_lug.verts)
    vmap = [bm.verts.new(v.co) for v in bm_lug.verts]
    for f in bm_lug.faces:
        nf = bm.faces.new([vmap[v.index] for v in f.verts])
        nf.material_index = 0
    bm_lug.free()

    return _finish_mesh_object(
        bm,
        f"{title}_Burner_Base",
        collection,
        [mat_iron],
        location=(x, y, 0.0),
        auto_smooth_deg=32.0,
    )


def _build_base_emboss_mesh(
    title: str,
    x: float,
    y: float,
    collection: Any,
    mat_iron: Any,
) -> Any:
    """Build genuine 3D raised cast relief ``H-4000`` / bar / ``TIRRILL USA`` on front bevel.

    Loads ``DejaVuSans-Bold.ttf``, evaluates FONT curves to mesh via
    ``evaluated_depsgraph_get()``, and IMMEDIATELY removes the loaded font datablock
    so zero external file paths remain in the Blender file.
    """
    import bpy
    import bmesh
    from mathutils import Matrix

    t = TIRRILL_SPEC
    # Exact sloped front (-Y) facet geometry of the hex base:
    # apothem = R_vertex * sqrt(3) / 2
    s3_2 = math.sqrt(3.0) * 0.5
    y0 = -t.base_slope_bot_r * s3_2  # -0.05326 at z=0.007
    y1 = -t.base_slope_top_r * s3_2  # -0.03074 at z=0.025
    dy = y1 - y0
    dz = t.base_slope_top_z - t.base_flange_z
    slope_angle = math.atan2(dz, dy)  # ~ 38.64 deg (Rx(+slope_angle) aligns XY plane onto front slope)
    mid_y = 0.5 * (y0 + y1)
    mid_z = 0.5 * (t.base_flange_z + t.base_slope_top_z)
    # Outward normal = (0, -sin(slope), +cos(slope))
    ny_out = -math.sin(slope_angle)
    nz_out = math.cos(slope_angle)

    bm = bmesh.new()
    loaded_font = bpy.data.fonts.load(SYSTEM_EMBOSS_FONT_PATH)
    try:
        line_specs = (
            (BASE_EMBOSS_LINE1, 0.0078, 0.0058, 1.06),   # H-4000 upper
            (BASE_EMBOSS_LINE2, 0.0052, -0.0054, 1.14),  # TIRRILL USA lower
        )
        for idx, (body, fsize, y_off, char_space) in enumerate(line_specs):
            fc = bpy.data.curves.new(f"TmpEmboss_{title}_{idx}", type="FONT")
            fc.body = body
            fc.font = loaded_font
            fc.size = fsize
            fc.space_character = char_space
            fc.extrude = 0.00110
            fc.bevel_depth = 0.00024
            fc.bevel_resolution = 2
            fc.resolution_u = 4
            fc.align_x = "CENTER"
            fc.align_y = "CENTER"
            tmp_obj = bpy.data.objects.new(f"TmpEmbossObj_{title}_{idx}", fc)
            collection.objects.link(tmp_obj)
            bpy.context.view_layer.update()
            deps = bpy.context.evaluated_depsgraph_get()
            eval_mesh = bpy.data.meshes.new_from_object(tmp_obj.evaluated_get(deps))
            bpy.data.objects.remove(tmp_obj, do_unlink=True)
            bpy.data.curves.remove(fc)

            bm_tmp = bmesh.new()
            bm_tmp.from_mesh(eval_mesh)
            bpy.data.meshes.remove(eval_mesh)
            bmesh.ops.transform(
                bm_tmp,
                matrix=Matrix.Translation((0.0, y_off, 0.00045)),
                verts=bm_tmp.verts,
            )
            vmap = [bm.verts.new(v.co) for v in bm_tmp.verts]
            for f in bm_tmp.faces:
                try:
                    nf = bm.faces.new([vmap[v.index] for v in f.verts])
                    nf.material_index = 0
                except ValueError:
                    pass
            bm_tmp.free()
    finally:
        bpy.data.fonts.remove(loaded_font)

    # Raised beveled horizontal cast divider bar between H-4000 and TIRRILL USA
    bar_x = 0.0180
    bar_y0, bar_y1 = -0.0006, 0.0006
    bar_z0, bar_z1 = -0.0002, 0.00130
    bm_bar = bmesh.new()
    v000 = bm_bar.verts.new((-bar_x, bar_y0, bar_z0))
    v100 = bm_bar.verts.new((bar_x, bar_y0, bar_z0))
    v110 = bm_bar.verts.new((bar_x, bar_y1, bar_z0))
    v010 = bm_bar.verts.new((-bar_x, bar_y1, bar_z0))
    v001 = bm_bar.verts.new((-bar_x, bar_y0, bar_z1))
    v101 = bm_bar.verts.new((bar_x, bar_y0, bar_z1))
    v111 = bm_bar.verts.new((bar_x, bar_y1, bar_z1))
    v011 = bm_bar.verts.new((-bar_x, bar_y1, bar_z1))
    for q in (
        (v000, v010, v110, v100),
        (v001, v101, v111, v011),
        (v000, v100, v101, v001),
        (v110, v010, v011, v111),
        (v010, v000, v001, v011),
        (v100, v110, v111, v101),
    ):
        bm_bar.faces.new(q)
    top_edges = [e for e in bm_bar.edges if all(abs(v.co.z - bar_z1) < 1e-5 for v in e.verts)]
    if top_edges:
        bmesh.ops.bevel(
            bm_bar,
            geom=top_edges,
            offset=0.00022,
            offset_type="OFFSET",
            segments=2,
            profile=0.5,
            affect="EDGES",
            clamp_overlap=True,
        )
    vmap_b = [bm.verts.new(v.co) for v in bm_bar.verts]
    for f in bm_bar.faces:
        nf = bm.faces.new([vmap_b[v.index] for v in f.verts])
        nf.material_index = 0
    bm_bar.free()

    # Seat slightly embedded (-0.0001 m) into front sloped bevel so zero floating
    emboss_loc = (x, y + mid_y + ny_out * 0.0001, mid_z + nz_out * 0.0001)
    return _finish_mesh_object(
        bm,
        f"{title}_Base_Emboss",
        collection,
        [mat_iron],
        location=emboss_loc,
        rotation=(slope_angle, 0.0, 0.0),
        auto_smooth_deg=35.0,
    )


def _build_tirrill_manifold_and_throat(
    title: str,
    x: float,
    y: float,
    collection: Any,
    materials: dict[str, Any],
) -> Any:
    """Build brass T-manifold, -X screw plug, rear-left serrated barb, +X arm/hex nut & inner slotted throat."""
    import bmesh
    from mathutils import Matrix

    t = TIRRILL_SPEC
    bm = bmesh.new()

    # Central vertical brass manifold body (Z = 0.032..0.066)
    body_prof = [
        (0.0160, t.manifold_z_min),
        (0.0160, t.manifold_z_min + 0.004),
        (t.manifold_r, t.manifold_z_min + 0.005),
        (t.manifold_r, t.manifold_z_max - 0.004),
        (0.0158, t.manifold_z_max - 0.003),
        (0.0158, t.manifold_z_max),
    ]
    _add_lathe_profile(bm, body_prof, segments=32, mat_idx=0)

    # Left (-X) brass side screw plug (X = -0.012..-0.024, Z = 0.048, R = 0.0085)
    bm_plug = bmesh.new()
    plug_prof = [
        (0.0085, 0.012),
        (0.0085, 0.022),
        (0.0076, 0.024),
    ]
    _add_lathe_profile(bm_plug, plug_prof, segments=20, mat_idx=0)
    bmesh.ops.transform(
        bm_plug,
        matrix=Matrix.Translation((0.0, 0.0, t.manifold_axis_z))
        @ Matrix.Rotation(-math.pi * 0.5, 4, "Y"),
        verts=bm_plug.verts,
    )
    vmap = [bm.verts.new(v.co) for v in bm_plug.verts]
    for f in bm_plug.faces:
        nf = bm.faces.new([vmap[v.index] for v in f.verts])
        nf.material_index = 0
    bm_plug.free()

    # Rear-left serrated brass hose barb exiting at 130 deg in XY plane to r = 0.058 m
    bm_barb = bmesh.new()
    barb_prof = [
        (0.0078, 0.012),
        (0.0078, 0.020),
        (0.0052, 0.021),
        (0.0068, 0.029),
        (0.0050, 0.030),
        (0.0066, 0.039),
        (0.0048, 0.040),
        (0.0058, 0.049),
        (0.0044, t.hose_barb_dist),
    ]
    _add_lathe_profile(bm_barb, barb_prof, segments=20, mat_idx=0)
    # Rotate +Z onto radial direction at 130 deg in XY plane
    ang_rad = math.radians(t.hose_barb_angle_deg)
    # First rotate +Z -> +X via Ry(+pi/2), then Rz(ang_rad)
    m_barb = (
        Matrix.Translation((0.0, 0.0, t.manifold_axis_z))
        @ Matrix.Rotation(ang_rad, 4, "Z")
        @ Matrix.Rotation(math.pi * 0.5, 4, "Y")
    )
    bmesh.ops.transform(bm_barb, matrix=m_barb, verts=bm_barb.verts)
    vmap = [bm.verts.new(v.co) for v in bm_barb.verts]
    for f in bm_barb.faces:
        nf = bm.faces.new([vmap[v.index] for v in f.verts])
        nf.material_index = 0
    bm_barb.free()

    # Right (+X) needle-valve arm (X = +0.012..+0.043, R = 0.0098) + hex packing nut (X = +0.042..+0.054)
    bm_arm = bmesh.new()
    arm_prof = [
        (0.0098, 0.012),
        (0.0098, 0.043),
        (0.0085, 0.043),
    ]
    _add_lathe_profile(bm_arm, arm_prof, segments=24, mat_idx=0)
    _add_lathe_profile(
        bm_arm,
        [
            (0.0128, 0.042),
            (0.0135, 0.043),
            (0.0135, 0.053),
            (0.0124, 0.054),
            (0.0070, 0.054),
            (0.0070, 0.048),
        ],
        segments=6,
        mat_idx=0,
    )
    m_arm = (
        Matrix.Translation((0.0, 0.0, t.manifold_axis_z))
        @ Matrix.Rotation(math.pi * 0.5, 4, "Y")
    )
    bmesh.ops.transform(bm_arm, matrix=m_arm, verts=bm_arm.verts)
    vmap = [bm.verts.new(v.co) for v in bm_arm.verts]
    for f in bm_arm.faces:
        nf = bm.faces.new([vmap[v.index] for v in f.verts])
        nf.material_index = 0
    bm_arm.free()

    # Inner Perforated Brass Air Throat (Z = 0.066..0.098, 4 genuine open windows at 0, 90, 180, 270 deg)
    # 270 deg = -Y faces the front camera directly!
    _add_hollow_ring_z(bm, t.throat_r_in, t.throat_r_out, t.collar_z_min, t.collar_slot_z_min, segments=36, mat_idx=0)
    _add_hollow_ring_z(bm, t.throat_r_in, t.throat_r_out, t.collar_slot_z_max, t.collar_z_max, segments=36, mat_idx=0)
    half_slot = t.collar_slot_span_deg * 0.5  # 18 deg => pillar spans [18..72], [108..162], [198..252], [288..342]
    for k in range(4):
        p_start = k * 90.0 + half_slot
        p_end = (k + 1) * 90.0 - half_slot
        _add_arc_pillar_z(
            bm,
            t.throat_r_in,
            t.throat_r_out,
            t.collar_slot_z_min,
            t.collar_slot_z_max,
            p_start,
            p_end,
            subdivs=4,
            mat_idx=0,
        )

    return _finish_mesh_object(
        bm,
        f"{title}_Tirrill_Manifold",
        collection,
        [materials["Mat_Machined_Brass"]],
        location=(x, y, 0.0),
        auto_smooth_deg=35.0,
    )


def _build_needle_knob(
    title: str,
    x: float,
    y: float,
    collection: Any,
    materials: dict[str, Any],
) -> Any:
    """Build diamond-knurled brass needle-valve wheel with recessed stainless slotted screw.

    Pivot origin is ``(x + 0.056, y, 0.048)``, extending along local ``+X`` to ``+0.036 m``
    (world ``X_max = x + 0.092``), rotating cleanly around local ``+X``!
    """
    import bmesh
    from mathutils import Matrix

    t = TIRRILL_SPEC
    # Build along +Z first, then rotate Ry(+90 deg) so axis lies along local +X!
    bm = bmesh.new()
    # Brass stem shaft (enters 4 mm into hex packing nut bore) + stepped beveled wheel core
    wheel_prof = [
        (0.0055, -0.006),
        (0.0055, 0.014),
        (0.0185, 0.014),
        (0.0210, 0.016),
        (0.0210, 0.032),
        (0.0188, 0.034),
        (0.0076, 0.034),
        (0.0076, 0.0315),
    ]
    _add_lathe_profile(bm, wheel_prof, segments=32, mat_idx=0)

    # 32 x 3 rows of genuine 3D diamond knurling around wheel perimeter
    _add_diamond_knurl_band_z(
        bm,
        r_base=0.0209,
        r_peak=t.needle_wheel_r,
        z_min=0.0165,
        z_max=0.0315,
        n_cols=32,
        n_rows=3,
        mat_idx=1,
    )

    # Recessed stainless-steel slotted screw head (two D-halves leaving a real 1.4 mm vertical slot!)
    r_scr = 0.0052
    half_slot = 0.0007
    z_s0 = 0.0318
    z_s1 = 0.0355
    for side in (-1.0, 1.0):
        # Build half-disc along +/-Y so slot runs vertically along Z after Ry(+90 deg)
        # Note: after Ry(+90 deg), local +Z -> +X, local +X -> -Z, local +Y -> +Y.
        # So a slot across local Y (between y=-half_slot and y=+half_slot) becomes a
        # vertical slot (along Z) on the +X face!
        n_arc = 10
        ang_min = math.asin(half_slot / r_scr)
        ang_max = math.pi - ang_min
        pts_xy = []
        for i in range(n_arc + 1):
            a = ang_min + (ang_max - ang_min) * (i / float(n_arc))
            pts_xy.append((r_scr * math.cos(a), side * r_scr * math.sin(a)))
        bot_vs = [bm.verts.new((px, py, z_s0)) for px, py in pts_xy]
        top_vs = [bm.verts.new((px, py, z_s1)) for px, py in pts_xy]
        if side > 0:
            ft = bm.faces.new(top_vs)
            fb = bm.faces.new(list(reversed(bot_vs)))
        else:
            ft = bm.faces.new(list(reversed(top_vs)))
            fb = bm.faces.new(bot_vs)
        ft.material_index = 2
        fb.material_index = 2
        nv = len(pts_xy)
        for i in range(nv):
            in_ = (i + 1) % nv
            quad = (
                (bot_vs[i], bot_vs[in_], top_vs[in_], top_vs[i])
                if side > 0
                else (bot_vs[in_], bot_vs[i], top_vs[i], top_vs[in_])
            )
            f = bm.faces.new(quad)
            f.material_index = 2

    # Rotate whole knob +90 deg around Y so +Z becomes local +X
    bmesh.ops.transform(bm, matrix=Matrix.Rotation(math.pi * 0.5, 4, "Y"), verts=bm.verts)

    return _finish_mesh_object(
        bm,
        f"{title}_Needle_Knob",
        collection,
        [
            materials["Mat_Machined_Brass"],
            materials["Mat_Knurled_Brass"],
            materials["Mat_Stainless_Steel"],
        ],
        location=(x + t.needle_pivot_dx, y, t.manifold_axis_z),
        rotation=(t.needle_rest_rad, 0.0, 0.0),
        auto_smooth_deg=35.0,
    )


def _build_air_collar(
    title: str,
    x: float,
    y: float,
    air_collar_deg: float,
    collection: Any,
    materials: dict[str, Any],
) -> Any:
    """Build outer rotary slotted brass air collar with top/bottom 3D knurled grip rings."""
    import bmesh

    t = TIRRILL_SPEC
    bm = bmesh.new()

    # Top and bottom solid sleeve bands
    _add_hollow_ring_z(bm, t.collar_r_in, t.collar_r_out, 0.068, t.collar_slot_z_min, segments=36, mat_idx=0)
    _add_hollow_ring_z(bm, t.collar_r_in, t.collar_r_out, t.collar_slot_z_max, 0.096, segments=36, mat_idx=0)

    # Top and bottom 3D diamond-knurled grip rings
    _add_diamond_knurl_band_z(
        bm, t.collar_r_out - 0.0001, t.collar_grip_r, 0.0684, 0.0726, n_cols=32, n_rows=2, mat_idx=1
    )
    _add_diamond_knurl_band_z(
        bm, t.collar_r_out - 0.0001, t.collar_grip_r, 0.0914, 0.0956, n_cols=32, n_rows=2, mat_idx=1
    )

    # 4 vertical brass shutter pillars leaving 4 genuine 36 deg stadium windows at 0, 90, 180, 270 deg
    half_slot = t.collar_slot_span_deg * 0.5
    for k in range(4):
        p_start = k * 90.0 + half_slot
        p_end = (k + 1) * 90.0 - half_slot
        _add_arc_pillar_z(
            bm,
            t.collar_r_in,
            t.collar_r_out,
            t.collar_slot_z_min,
            t.collar_slot_z_max,
            p_start,
            p_end,
            subdivs=4,
            mat_idx=0,
        )

    return _finish_mesh_object(
        bm,
        f"{title}_Air_Collar",
        collection,
        [materials["Mat_Machined_Brass"], materials["Mat_Knurled_Brass"]],
        location=(x, y, 0.0),
        rotation=(0.0, 0.0, math.radians(air_collar_deg)),
        auto_smooth_deg=35.0,
    )


def _build_spud_jet(title: str, x: float, y: float, collection: Any, mat_brass: Any) -> Any:
    """Build internal conical machined brass gas spud jet visible through open air collar."""
    import bmesh

    t = TIRRILL_SPEC
    bm = bmesh.new()
    spud_prof = [
        (t.spud_r_bot, t.spud_z_min),
        (t.spud_r_bot, t.spud_z_min + 0.004),
        (0.0054, t.spud_z_min + 0.006),
        (t.spud_r_top, t.spud_z_max),
        (0.0008, t.spud_z_max),
        (0.0008, t.spud_z_max - 0.004),
    ]
    _add_lathe_profile(bm, spud_prof, segments=24, mat_idx=0, cap_bottom=True, cap_top=True)
    return _finish_mesh_object(
        bm,
        f"{title}_Spud_Jet",
        collection,
        [mat_brass],
        location=(x, y, 0.0),
        auto_smooth_deg=35.0,
    )


def _build_barrel(
    title: str,
    x: float,
    y: float,
    z_max: float,
    r_out: float,
    r_in: float,
    collection: Any,
    mat_steel: Any,
) -> Any:
    """Build twin-grooved heat-tempered steel chimney barrel with linear height UV."""
    import bmesh

    t = TIRRILL_SPEC
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.get("UVMap") or bm.loops.layers.uv.new("UVMap")

    g1 = t.groove_z1
    g2 = t.groove_z2
    gw = 0.0007
    r_g = r_out - 0.0008

    # Watertight double-sided cylinder seated 4 mm into brass air throat (Z_min=0.094) with twin grooves
    z_bot = t.barrel_z_min - 0.004  # 0.094 m
    r_slip = min(r_out, t.throat_r_in - 0.0002)
    profile = [
        (r_in, z_bot),
        (r_slip, z_bot),
        (r_slip, t.barrel_z_min),
        (r_out, t.barrel_z_min),
        (r_out, g1 - gw),
        (r_g, g1 - gw * 0.5),
        (r_g, g1 + gw * 0.5),
        (r_out, g1 + gw),
        (r_out, g2 - gw),
        (r_g, g2 - gw * 0.5),
        (r_g, g2 + gw * 0.5),
        (r_out, g2 + gw),
        (r_out, z_max),
        (r_in, z_max),
        (r_in, z_bot),
    ]
    _add_lathe_profile(
        bm,
        profile,
        segments=36,
        mat_idx=0,
        cap_bottom=False,
        cap_top=False,
        uv_layer=uv_layer,
        uv_z_range=(t.barrel_z_min, z_max),
    )

    return _finish_mesh_object(
        bm,
        f"{title}_Barrel",
        collection,
        [mat_steel],
        location=(x, y, 0.0),
        auto_smooth_deg=35.0,
    )


def _build_stabilizer_crown(
    title: str,
    x: float,
    y: float,
    collection: Any,
    mat_stainless: Any,
) -> Any:
    """Build 16-slot stainless-steel flame-stabilizer crown cap (Carbon & Hydrogen)."""
    import bmesh

    t = TIRRILL_SPEC
    bm = bmesh.new()

    # Lower chamfered mounting ferrule (Z = 0.214..0.220, closed watertight loop)
    ferrule_prof = [
        (t.burner_barrel_r_in, t.crown_z_min),
        (t.crown_ferrule_r, t.crown_z_min),
        (t.crown_ferrule_r, t.crown_ferrule_z_max - 0.001),
        (t.crown_r_out, t.crown_ferrule_z_max),
        (t.crown_r_out, t.crown_slot_z_min),
        (t.crown_r_in, t.crown_slot_z_min),
        (t.crown_r_in, t.crown_z_min),
        (t.burner_barrel_r_in, t.crown_z_min),
    ]
    _add_lathe_profile(bm, ferrule_prof, segments=48, mat_idx=0, cap_bottom=False, cap_top=False)

    # 16 radial solid stainless fins evenly spaced around 360 deg (12.5 deg metal + 10.0 deg open pilot slot)
    pitch = 360.0 / float(t.crown_slot_count)  # 22.5 deg
    fin_span = 12.5
    for k in range(t.crown_slot_count):
        a0 = k * pitch
        a1 = a0 + fin_span
        _add_arc_pillar_z(
            bm,
            t.crown_r_in,
            t.crown_r_out,
            t.crown_slot_z_min,
            t.crown_z_max,
            a0,
            a1,
            subdivs=2,
            mat_idx=0,
        )

    return _finish_mesh_object(
        bm,
        f"{title}_Stabilizer_Crown",
        collection,
        [mat_stainless],
        location=(x, y, 0.0),
        auto_smooth_deg=32.0,
    )


# ---------------------------------------------------------------------------
# Public Entrypoints
# ---------------------------------------------------------------------------


def build_tirrill_lower_stand(
    station_id: str,
    title: str,
    x: float,
    y: float,
    collection: Any,
    materials: dict[str, Any],
    *,
    barrel_z_max: float,
    barrel_r_out: float,
    air_collar_deg: float,
    include_spud_jet: bool,
    subtle_temper: bool = False,
) -> dict[str, Any]:
    """Build shared Tirrill lower stand used by all 4 elemental stations."""
    t = TIRRILL_SPEC
    base_obj = _build_hex_burner_base(title, x, y, collection, materials["Mat_Cast_Iron"])
    emboss_mat = materials.get("Mat_Cast_Iron_Relief", materials["Mat_Cast_Iron"])
    emboss_obj = _build_base_emboss_mesh(title, x, y, collection, emboss_mat)
    manifold_obj = _build_tirrill_manifold_and_throat(title, x, y, collection, materials)
    knob_obj = _build_needle_knob(title, x, y, collection, materials)
    collar_obj = _build_air_collar(title, x, y, air_collar_deg, collection, materials)

    spud_name: str | None = None
    if include_spud_jet:
        spud_obj = _build_spud_jet(title, x, y, collection, materials["Mat_Machined_Brass"])
        spud_name = spud_obj.name

    steel_mat = (
        materials["Mat_Tempered_Steel_Subtle"] if subtle_temper else materials["Mat_Tempered_Steel"]
    )
    barrel_obj = _build_barrel(
        title,
        x,
        y,
        z_max=barrel_z_max,
        r_out=barrel_r_out,
        r_in=t.burner_barrel_r_in,
        collection=collection,
        mat_steel=steel_mat,
    )

    barb_tip = burner_hose_barb_world(x, y)
    return {
        "station_id": station_id,
        "base_object": base_obj.name,
        "emboss_object": emboss_obj.name,
        "manifold_object": manifold_obj.name,
        "needle_knob_object": knob_obj.name,
        "air_collar_object": collar_obj.name,
        "spud_jet_object": spud_name,
        "barrel_object": barrel_obj.name,
        "hose_barb_tip": list(barb_tip),
        "spud_jet_world": [x, y, 0.084],
        "needle_actuator": {
            "object": knob_obj.name,
            "axis": t.needle_axis,
            "closed_rad": t.needle_rest_rad,
            "open_rad": t.needle_open_rad,
        },
    }


def build_bunsen_burner(
    station_id: str,
    title: str,
    x: float,
    y: float,
    collection: Any,
    materials: dict[str, Any],
    *,
    air_collar_deg: float,
) -> dict[str, Any]:
    """Build complete Hero Tirrill Bunsen burner (Stations 2 Carbon & 3 Hydrogen)."""
    t = TIRRILL_SPEC
    stand_info = build_tirrill_lower_stand(
        station_id=station_id,
        title=title,
        x=x,
        y=y,
        collection=collection,
        materials=materials,
        barrel_z_max=t.burner_barrel_z_max,
        barrel_r_out=t.burner_barrel_r_out,
        air_collar_deg=air_collar_deg,
        include_spud_jet=True,
        subtle_temper=False,
    )
    crown_obj = _build_stabilizer_crown(title, x, y, collection, materials["Mat_Stainless_Steel"])
    stand_info["crown_object"] = crown_obj.name
    stand_info["nozzle_tip"] = [x, y, t.crown_z_max]
    stand_info["nozzle_inner_radius"] = t.crown_r_in
    stand_info["nozzle_outer_radius"] = t.crown_r_out
    stand_info["barrel_height"] = round(t.crown_z_max - t.barrel_z_min, 6)
    stand_info["flame_target_height"] = 0.210 if station_id == "carbon" else 0.155
    return stand_info
