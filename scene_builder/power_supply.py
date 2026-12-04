"""Dual horizontally mirrored CENTRAL SCIENTIFIC CO. MODEL G-5000 HV Power Supplies.

Implements Feature F11:
- ``PSU_Argon_G5000`` at ``(-0.840, +0.060, 0.000)``, ``yaw = +12 deg`` CCW
- ``PSU_Neon_G5000`` at ``(+0.840, +0.060, 0.000)``, ``yaw = -12 deg`` CW
- Wrinkle charcoal chassis, stepped flange, flat top lid w/ 4 stainless screws,
  2x7 stamped side cooling louvers on both +/-X sides.
- 4-rivet verbatim front plaques, parented chrome bat-handle toggles (OFF=+25 deg
  DOWN, ON=-25 deg UP around local +X), flat-shaded 12-facet crystal pilot jewels
  (Emission Strength=0.0 at rest), scalloped 8-flute Bakelite dials + tick scales.
- Horizontally mirrored top porcelain insulators (shorter 4-shed white OUTWARD,
  taller 6-shed maroon INWARD) + C1-smooth non-crossing arched HV leads converted
  cleanly to ``MESH``.
"""

from __future__ import annotations

import math
from typing import Any

from .config import (
    HV_CABLE_RADIUS,
    POWER_SUPPLIES,
    PSU_CHASSIS_BODY_D,
    PSU_CHASSIS_BODY_W,
    PSU_CHASSIS_BODY_Z_MAX,
    PSU_CHASSIS_FLANGE_D,
    PSU_CHASSIS_FLANGE_H,
    PSU_CHASSIS_FLANGE_W,
    PSU_CHASSIS_LID_D,
    PSU_CHASSIS_LID_W,
    PSU_CHASSIS_LID_Z_MAX,
    PSU_CTRL_Z,
    PSU_DIAL_LOCAL_POS,
    PSU_JEWEL_LOCAL_POS,
    PSU_PLAQUE_H,
    PSU_PLAQUE_LOCAL_Y,
    PSU_PLAQUE_W,
    PSU_PLAQUE_Z_MAX,
    PSU_PLAQUE_Z_MIN,
    PSU_TOGGLE_AXIS,
    PSU_TOGGLE_LOCAL_POS,
    PSU_TOGGLE_OFF_RAD,
    PSU_TOGGLE_ON_RAD,
    PowerSupplySpec,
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
    parent: Any | None = None,
    auto_smooth_deg: float = 35.0,
) -> Any:
    import bpy
    import bmesh

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if auto_smooth_deg > 0.0:
        _apply_auto_smooth_bmesh(bm, auto_smooth_deg)
    else:
        for f in bm.faces:
            f.smooth = False
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    for mat in materials:
        mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = rotation
    if parent is not None:
        obj.parent = parent
    collection.objects.link(obj)
    return obj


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
    out = []
    for q in (
        (v000, v010, v110, v100),
        (v001, v101, v111, v011),
        (v000, v100, v101, v001),
        (v110, v010, v011, v111),
        (v010, v000, v001, v011),
        (v100, v110, v111, v101),
    ):
        f = bm.faces.new(q)
        f.material_index = mat_idx
        out.append(f)
    return out


def _add_lathe_profile(
    bm: Any,
    profile_rz: list[tuple[float, float]],
    segments: int = 32,
    *,
    mat_idx: int = 0,
    cap_bottom: bool = True,
    cap_top: bool = True,
) -> None:
    rings: list[list[Any]] = []
    for r, z in profile_rz:
        ring = []
        for s in range(segments):
            ang = 2.0 * math.pi * s / float(segments)
            ring.append(bm.verts.new((r * math.cos(ang), r * math.sin(ang), z)))
        rings.append(ring)
    for ri in range(len(rings) - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        for s in range(segments):
            sn = (s + 1) % segments
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = mat_idx
    if cap_bottom and profile_rz[0][0] > 1e-6:
        f = bm.faces.new(list(reversed(rings[0])))
        f.material_index = mat_idx
    if cap_top and profile_rz[-1][0] > 1e-6:
        f = bm.faces.new(rings[-1])
        f.material_index = mat_idx


# ---------------------------------------------------------------------------
# PSU Chassis & Sub-Components
# ---------------------------------------------------------------------------


def _build_psu_chassis(spec: PowerSupplySpec, collection: Any, materials: dict[str, Any]) -> Any:
    """Build wrinkle charcoal chassis, flange, top lid w/ 4 screws, 2x7 side louvers & bezels."""
    import bmesh
    from mathutils import Matrix

    bm = bmesh.new()

    # 1. Stepped base flange (Z = 0.000..0.010, 0.196 x 0.166 m)
    fw = PSU_CHASSIS_FLANGE_W * 0.5
    fd = PSU_CHASSIS_FLANGE_D * 0.5
    _add_box_bmesh(bm, -fw, fw, -fd, fd, 0.0, PSU_CHASSIS_FLANGE_H, mat_idx=0)

    # 2. Main enclosure (Z = 0.010..0.214, 0.180 x 0.150 m) with beveled vertical/upper edges
    bw = PSU_CHASSIS_BODY_W * 0.5
    bd = PSU_CHASSIS_BODY_D * 0.5
    bm_body = bmesh.new()
    _add_box_bmesh(bm_body, -bw, bw, -bd, bd, PSU_CHASSIS_FLANGE_H, PSU_CHASSIS_BODY_Z_MAX, mat_idx=0)
    bmesh.ops.bevel(
        bm_body,
        geom=list(bm_body.edges),
        offset=0.004,
        offset_type="OFFSET",
        segments=2,
        profile=0.5,
        affect="EDGES",
        clamp_overlap=True,
    )
    vmap = [bm.verts.new(v.co) for v in bm_body.verts]
    for f in bm_body.faces:
        nf = bm.faces.new([vmap[v.index] for v in f.verts])
        nf.material_index = 0
    bm_body.free()

    # 3. Flat top lid plate (Z = 0.214..0.220, 0.184 x 0.154 m)
    lw = PSU_CHASSIS_LID_W * 0.5
    ld = PSU_CHASSIS_LID_D * 0.5
    bm_lid = bmesh.new()
    _add_box_bmesh(bm_lid, -lw, lw, -ld, ld, PSU_CHASSIS_BODY_Z_MAX, PSU_CHASSIS_LID_Z_MAX, mat_idx=0)
    bmesh.ops.bevel(
        bm_lid,
        geom=list(bm_lid.edges),
        offset=0.0016,
        offset_type="OFFSET",
        segments=1,
        profile=0.5,
        affect="EDGES",
        clamp_overlap=True,
    )
    vmap = [bm.verts.new(v.co) for v in bm_lid.verts]
    for f in bm_lid.faces:
        nf = bm.faces.new([vmap[v.index] for v in f.verts])
        nf.material_index = 0
    bm_lid.free()

    # 4. 4 Stainless slotted corner machine screws on top lid at (+/-0.080, +/-0.065, 0.2205)
    for sx in (-0.080, 0.080):
        for sy in (-0.065, 0.065):
            res = bmesh.ops.create_cone(
                bm,
                cap_ends=True,
                cap_tris=False,
                segments=14,
                radius1=0.0035,
                radius2=0.0030,
                depth=0.0020,
                matrix=Matrix.Translation((sx, sy, PSU_CHASSIS_LID_Z_MAX + 0.0008)),
            )
            for v in res["verts"]:
                for f in v.link_faces:
                    f.material_index = 1

    # 5. Side Horizontal Cooling Louvers: 2 columns x 7 stamped fins on BOTH +/-X side walls
    louver_y_cols = (-0.030, 0.030)
    louver_half_len = 0.021  # 0.042 m long each
    for side in (-1.0, 1.0):
        x_wall = side * bw
        for yc in louver_y_cols:
            for row in range(7):
                zc = 0.058 + row * 0.0175
                # Slanted stamped metal hood protruding outward by 0.0036 m, angled down 30 deg
                y0, y1 = yc - louver_half_len, yc + louver_half_len
                z_top = zc + 0.0032
                z_bot = zc - 0.0028
                x_in = x_wall - side * 0.0005
                x_out = x_wall + side * 0.0036
                # Build crisp prism louver fin
                pts = [
                    bm.verts.new((x_in, y0, z_top)),
                    bm.verts.new((x_in, y1, z_top)),
                    bm.verts.new((x_out, y1, z_bot)),
                    bm.verts.new((x_out, y0, z_bot)),
                    bm.verts.new((x_in, y0, z_bot - 0.0012)),
                    bm.verts.new((x_in, y1, z_bot - 0.0012)),
                ]
                for quad in (
                    (pts[0], pts[1], pts[2], pts[3]),  # upper sloped fin face
                    (pts[3], pts[2], pts[5], pts[4]),  # underside
                    (pts[0], pts[4], pts[5], pts[1]),  # back
                ):
                    f = bm.faces.new(quad if side > 0 else list(reversed(quad)))
                    f.material_index = 0
                for tri in ((pts[0], pts[3], pts[4]), (pts[1], pts[5], pts[2])):
                    f = bm.faces.new(tri if side > 0 else list(reversed(tri)))
                    f.material_index = 0

    # 6. Toggle chrome hex mounting nut + threaded bushing collar on front panel (mat_idx=2)
    tx, _, tz = PSU_TOGGLE_LOCAL_POS
    bm_tb = bmesh.new()
    _add_lathe_profile(
        bm_tb,
        [(0.0085, 0.000), (0.0085, 0.0030), (0.0075, 0.0035)],
        segments=6,
        mat_idx=2,
    )
    _add_lathe_profile(
        bm_tb,
        [(0.0046, 0.0025), (0.0046, 0.0060), (0.0038, 0.0064)],
        segments=18,
        mat_idx=2,
    )
    m_front = Matrix.Translation((tx, -bd, tz)) @ Matrix.Rotation(math.pi * 0.5, 4, "X")
    bmesh.ops.transform(bm_tb, matrix=m_front, verts=bm_tb.verts)
    vmap = [bm.verts.new(v.co) for v in bm_tb.verts]
    for f in bm_tb.faces:
        nf = bm.faces.new([vmap[v.index] for v in f.verts])
        nf.material_index = 2
    bm_tb.free()

    # 7. Pilot Jewel stepped polished chrome bezel ring + recessed parabolic reflector cup (mat_idx=2)
    jx, _, jz = PSU_JEWEL_LOCAL_POS
    bm_jb = bmesh.new()
    bezel_prof = [
        (0.0088, 0.000),
        (0.0125, 0.000),
        (0.0125, 0.0045),
        (0.0112, 0.0070),
        (0.0088, 0.0070),
        (0.0088, 0.000),
    ]
    _add_lathe_profile(bm_jb, bezel_prof, segments=28, mat_idx=2, cap_bottom=False, cap_top=False)
    # Parabolic polished chrome reflector dish sitting immediately behind jewel dome (z=0.0008..0.0040)
    reflector_prof = [
        (0.0005, 0.0008),
        (0.0038, 0.0014),
        (0.0068, 0.0026),
        (0.0086, 0.0040),
        (0.0086, 0.0032),
        (0.0066, 0.0019),
        (0.0035, 0.0008),
        (0.0005, 0.0003),
    ]
    _add_lathe_profile(bm_jb, reflector_prof, segments=24, mat_idx=2, cap_bottom=True, cap_top=True)
    m_jb = Matrix.Translation((jx, -bd, jz)) @ Matrix.Rotation(math.pi * 0.5, 4, "X")
    bmesh.ops.transform(bm_jb, matrix=m_jb, verts=bm_jb.verts)
    vmap = [bm.verts.new(v.co) for v in bm_jb.verts]
    for f in bm_jb.faces:
        nf = bm.faces.new([vmap[v.index] for v in f.verts])
        nf.material_index = 2
    bm_jb.free()

    return _finish_mesh_object(
        bm,
        spec.name,
        collection,
        [
            materials["Mat_PSU_Wrinkle"],
            materials["Mat_Stainless_Steel"],
            materials["Mat_Chrome_Polished"],
        ],
        location=spec.center,
        rotation=(0.0, 0.0, math.radians(spec.yaw_deg)),
        auto_smooth_deg=35.0,
    )


def _build_psu_plaque(
    spec: PowerSupplySpec,
    psu_obj: Any,
    collection: Any,
    materials: dict[str, Any],
) -> Any:
    """Build 4-rivet anodized front plaque parented to PSU chassis with upright [0,1] UVs."""
    import bmesh
    from mathutils import Matrix

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.get("UVMap") or bm.loops.layers.uv.new("UVMap")

    hw = PSU_PLAQUE_W * 0.5
    y_back = PSU_PLAQUE_LOCAL_Y + 0.0007
    y_front = PSU_PLAQUE_LOCAL_Y - 0.0007
    z0, z1 = PSU_PLAQUE_Z_MIN, PSU_PLAQUE_Z_MAX

    faces = _add_box_bmesh(bm, -hw, hw, y_front, y_back, z0, z1, mat_idx=0)
    # Assign exact upright UV mapping on front (-Y) face: -X->U=0, +X->U=1, z0->V=0, z1->V=1
    for f in faces:
        for loop in f.loops:
            co = loop.vert.co
            u = (co.x + hw) / PSU_PLAQUE_W
            v = (co.z - z0) / PSU_PLAQUE_H
            loop[uv_layer].uv = (max(0.0, min(1.0, u)), max(0.0, min(1.0, v)))

    # 4 domed 3D brass corner rivets centered squarely on the outer brushed-aluminum bezel
    # (14 px inset on 1024x742 => rx = +/-0.07392 m, rz = 0.09208 / 0.19792 m, r = 0.00145 m)
    for rx in (-0.07392, 0.07392):
        for rz in (0.09208, 0.19792):
            bm_r = bmesh.new()
            _add_lathe_profile(
                bm_r,
                [(0.00145, 0.000), (0.00145, 0.0005), (0.00110, 0.00095), (0.00045, 0.00120)],
                segments=14,
                mat_idx=1,
            )
            m_r = Matrix.Translation((rx, y_front, rz)) @ Matrix.Rotation(math.pi * 0.5, 4, "X")
            bmesh.ops.transform(bm_r, matrix=m_r, verts=bm_r.verts)
            vmap = [bm.verts.new(v.co) for v in bm_r.verts]
            for f in bm_r.faces:
                nf = bm.faces.new([vmap[v.index] for v in f.verts])
                nf.material_index = 1
                for loop in nf.loops:
                    loop[uv_layer].uv = (0.02, 0.02)
            bm_r.free()

    return _finish_mesh_object(
        bm,
        spec.plaque_name,
        collection,
        [materials[spec.plaque_material], materials["Mat_Machined_Brass"]],
        parent=psu_obj,
        auto_smooth_deg=35.0,
    )


def _build_psu_toggle(
    spec: PowerSupplySpec,
    psu_obj: Any,
    collection: Any,
    mat_chrome: Any,
) -> Any:
    """Build animatable chrome SPST bat-handle toggle parented to PSU.

    Local pivot origin is ``(-0.050, -0.079, 0.044)``.
    Handle extends 0.020 m along local ``-Y``.
    RHR around local ``+X``: ``+25 deg`` => DOWN (OFF, resting); ``-25 deg`` => UP (ON).
    """
    import bmesh
    from mathutils import Matrix

    bm = bmesh.new()
    # Build bat handle along +Z first, then rotate Rx(+90 deg) so +Z maps to local -Y!
    bat_prof = [
        (0.0022, 0.000),
        (0.0018, 0.004),
        (0.0026, 0.011),
        (0.0036, 0.0168),
        (0.0034, 0.0186),
        (0.0024, 0.0196),
        (0.0008, 0.0200),
    ]
    _add_lathe_profile(bm, bat_prof, segments=24, mat_idx=0)
    bmesh.ops.transform(bm, matrix=Matrix.Rotation(math.pi * 0.5, 4, "X"), verts=bm.verts)

    return _finish_mesh_object(
        bm,
        spec.toggle_name,
        collection,
        [mat_chrome],
        location=PSU_TOGGLE_LOCAL_POS,
        rotation=(PSU_TOGGLE_OFF_RAD, 0.0, 0.0),
        parent=psu_obj,
        auto_smooth_deg=42.0,
    )


def _build_psu_jewel(
    spec: PowerSupplySpec,
    psu_obj: Any,
    collection: Any,
    mat_jewel: Any,
) -> Any:
    """Build flat-shaded brilliant-cut 12-facet alternating-tier crystal pilot jewel dome."""
    import bmesh
    from mathutils import Matrix

    bm = bmesh.new()
    segs = 12
    # Multi-tier brilliant-cut crystal dome with 15-deg alternating phase shifts creating true
    # diamond-cut star & bezel triangular facets catching crisp internal refraction glints
    tiers = (
        (0.0086, 0.0000, 0.0),
        (0.0086, 0.0026, 0.0),
        (0.0079, 0.0054, 0.5),   # shifted half-step for diamond kite facets
        (0.0061, 0.0080, 0.0),   # upper bezel tier
        (0.0034, 0.0098, 0.5),   # star crown ring
        (0.0020, 0.0104, 0.5),   # flat octagonal/12-gon table
    )
    rings: list[list[Any]] = []
    for r, z, phase_step in tiers:
        ring: list[Any] = []
        for s in range(segs):
            ang = 2.0 * math.pi * (s + phase_step) / float(segs)
            ring.append(bm.verts.new((r * math.cos(ang), r * math.sin(ang), z)))
        rings.append(ring)

    # Connect tiers: straight quads when phase matches, alternating triangles when phase shifts!
    for ti in range(len(tiers) - 1):
        r0 = rings[ti]
        r1 = rings[ti + 1]
        p0 = tiers[ti][2]
        p1 = tiers[ti + 1][2]
        if abs(p0 - p1) < 1e-6:
            for s in range(segs):
                sn = (s + 1) % segs
                f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
                f.material_index = 0
        elif p1 > p0:
            for s in range(segs):
                sn = (s + 1) % segs
                f1 = bm.faces.new((r0[s], r0[sn], r1[s]))
                f1.material_index = 0
                f2 = bm.faces.new((r0[sn], r1[sn], r1[s]))
                f2.material_index = 0
        else:
            for s in range(segs):
                sn = (s + 1) % segs
                f1 = bm.faces.new((r0[s], r0[sn], r1[sn]))
                f1.material_index = 0
                f2 = bm.faces.new((r0[s], r1[sn], r1[s]))
                f2.material_index = 0

    # Bottom cap & top crystal table
    f_bot = bm.faces.new(list(reversed(rings[0])))
    f_bot.material_index = 0
    f_top = bm.faces.new(rings[-1])
    f_top.material_index = 0

    bmesh.ops.transform(bm, matrix=Matrix.Rotation(math.pi * 0.5, 4, "X"), verts=bm.verts)

    jx, jy, jz = PSU_JEWEL_LOCAL_POS
    return _finish_mesh_object(
        bm,
        spec.jewel_name,
        collection,
        [mat_jewel],
        location=(jx, jy - 0.004, jz),
        parent=psu_obj,
        auto_smooth_deg=0.0,  # razor-sharp flat diamond-cut crystal facets!
    )


def _build_psu_dial(
    spec: PowerSupplySpec,
    psu_obj: Any,
    collection: Any,
    materials: dict[str, Any],
) -> tuple[Any, Any]:
    """Build circular white tick scale ring + glossy 8-flute scalloped Bakelite rotary knob."""
    import bmesh
    from mathutils import Matrix

    dx, dy, dz = PSU_DIAL_LOCAL_POS

    # 1. Circular dial graduation scale plate at Y_local = -0.0756 facing -Y
    bm_s = bmesh.new()
    uv_layer = bm_s.loops.layers.uv.get("UVMap") or bm_s.loops.layers.uv.new("UVMap")
    r_scale = 0.024
    segs = 40
    y_front = dy - 0.0008
    y_back = dy - 0.0001
    c_front = bm_s.verts.new((0.0, y_front, 0.0))
    c_back = bm_s.verts.new((0.0, y_back, 0.0))
    ring_f = []
    ring_b = []
    for i in range(segs):
        ang = 2.0 * math.pi * i / float(segs)
        px = r_scale * math.cos(ang)
        pz = r_scale * math.sin(ang)
        ring_f.append(bm_s.verts.new((px, y_front, pz)))
        ring_b.append(bm_s.verts.new((px, y_back, pz)))
    for i in range(segs):
        in_ = (i + 1) % segs
        # Front face facing -Y
        ff = bm_s.faces.new((c_front, ring_f[in_], ring_f[i]))
        ff.material_index = 0
        for loop in ff.loops:
            co = loop.vert.co
            loop[uv_layer].uv = (0.5 + co.x / (2.0 * r_scale), 0.5 + co.z / (2.0 * r_scale))
        fb = bm_s.faces.new((c_back, ring_b[i], ring_b[in_]))
        fb.material_index = 0
        for loop in fb.loops:
            loop[uv_layer].uv = (0.5, 0.5)
        fs = bm_s.faces.new((ring_f[i], ring_f[in_], ring_b[in_], ring_b[i]))
        fs.material_index = 0
        for loop in fs.loops:
            loop[uv_layer].uv = (0.5, 0.5)

    scale_obj = _finish_mesh_object(
        bm_s,
        spec.dial_scale_name,
        collection,
        [materials["Mat_Dial_Scale"]],
        location=(dx, 0.0, dz),
        parent=psu_obj,
        auto_smooth_deg=35.0,
    )

    # 2. Glossy black 8-flute scalloped Bakelite knob + inlaid white pointer bar
    bm_d = bmesh.new()
    segs_d = 64
    # Build scalloped profile along +Z (0.0 -> 0.019 m), then rotate Rx(+90 deg) -> local -Y
    # Skirt base + 8 concave finger-grip flutes + beveled domed top
    layers = [
        (0.000, 0.0165, 0.0000),  # skirt bottom
        (0.003, 0.0160, 0.0004),
        (0.005, 0.0148, 0.0014),  # start of 8 flutes
        (0.015, 0.0138, 0.0014),  # end of 8 flutes
        (0.0175, 0.0124, 0.0003),  # top bevel
        (0.0190, 0.0102, 0.0000),  # top face rim
    ]
    rings = []
    for z, r_base, flute_amp in layers:
        ring = []
        for s in range(segs_d):
            ang = 2.0 * math.pi * s / float(segs_d)
            r = r_base - flute_amp * (0.5 - 0.5 * math.cos(8.0 * ang))
            ring.append(bm_d.verts.new((r * math.cos(ang), r * math.sin(ang), z)))
        rings.append(ring)
    for ri in range(len(rings) - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        for s in range(segs_d):
            sn = (s + 1) % segs_d
            f = bm_d.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = 0
    fb = bm_d.faces.new(list(reversed(rings[0])))
    fb.material_index = 0
    ft = bm_d.faces.new(rings[-1])
    ft.material_index = 0

    # Crisp white inlaid pointer indicator bar along +Y (which maps to +Z UP after Rx(+90 deg)!)
    _add_box_bmesh(bm_d, -0.0010, 0.0010, 0.0015, 0.0102, 0.0187, 0.0195, mat_idx=1)

    bmesh.ops.transform(bm_d, matrix=Matrix.Rotation(math.pi * 0.5, 4, "X"), verts=bm_d.verts)
    dial_obj = _finish_mesh_object(
        bm_d,
        spec.dial_name,
        collection,
        [materials["Mat_Bakelite_Black"], materials["Mat_White_Pointer"]],
        location=(dx, dy - 0.0007, dz),
        parent=psu_obj,
        auto_smooth_deg=40.0,
    )
    return scale_obj, dial_obj


def _build_porcelain_insulator(
    name: str,
    local_x: float,
    local_y: float,
    shed_count: int,
    finial_z: float,
    is_maroon: bool,
    psu_obj: Any,
    collection: Any,
    materials: dict[str, Any],
) -> Any:
    """Build ribbed glazed porcelain standoff insulator (4-shed white or 6-shed maroon) + brass finial."""
    import bmesh

    bm = bmesh.new()
    z_base = PSU_CHASSIS_LID_Z_MAX  # 0.220
    if is_maroon:
        r_collar = 0.0170
        r_core = 0.0110
        r_shed = 0.0200
        z_collar_top = 0.227
        z_shed_start = 0.230
        z_shed_end = 0.295
        r_finial = 0.0070
        mat_porc = materials["Mat_Porcelain_Maroon"]
    else:
        r_collar = 0.0150
        r_core = 0.0095
        r_shed = 0.0160
        z_collar_top = 0.226
        z_shed_start = 0.229
        z_shed_end = 0.264
        r_finial = 0.0065
        mat_porc = materials["Mat_Porcelain_White"]

    # 1. Machined brass mounting collar (mat_idx=1)
    _add_lathe_profile(
        bm,
        [(r_collar, z_base), (r_collar, z_collar_top - 0.001), (r_collar - 0.0015, z_collar_top)],
        segments=32,
        mat_idx=1,
    )

    # 2. Glazed ceramic column with undercut rain-shed skirts (mat_idx=0)
    porc_prof = [(r_core, z_collar_top)]
    step = (z_shed_end - z_shed_start) / float(shed_count)
    for k in range(shed_count):
        zs0 = z_shed_start + k * step
        porc_prof.extend(
            [
                (r_core, zs0),
                (r_shed * 0.96, zs0 + step * 0.14),
                (r_shed, zs0 + step * 0.30),
                (r_shed * 0.94, zs0 + step * 0.56),
                (r_core * 1.05, zs0 + step * 0.78),
                (r_core, zs0 + step * 0.95),
            ]
        )
    porc_prof.append((r_core * 0.90, z_shed_end + 0.001))
    _add_lathe_profile(bm, porc_prof, segments=36, mat_idx=0)

    # 3. Brass binding-post finial cap (mat_idx=1)
    z_f0 = z_shed_end
    fin_prof = [
        (r_finial * 1.15, z_f0),
        (r_finial * 1.15, z_f0 + 0.003),
        (r_finial * 0.75, z_f0 + 0.004),
        (r_finial * 0.75, finial_z - 0.0055),
        (r_finial, finial_z - 0.0050),
        (r_finial, finial_z - 0.0012),
        (r_finial * 0.72, finial_z),
    ]
    _add_lathe_profile(bm, fin_prof, segments=24, mat_idx=1)

    return _finish_mesh_object(
        bm,
        name,
        collection,
        [mat_porc, materials["Mat_Machined_Brass"]],
        location=(local_x, local_y, 0.0),
        parent=psu_obj,
        auto_smooth_deg=42.0,
    )


# ---------------------------------------------------------------------------
# Public PSU & Non-Crossing HV Cable Builders
# ---------------------------------------------------------------------------


def build_power_supply(
    spec: PowerSupplySpec,
    collection: Any,
    materials: dict[str, Any],
) -> dict[str, Any]:
    """Build one MODEL G-5000 HV power supply and return world finial coords & actuator metadata."""
    import bpy
    from mathutils import Vector

    psu_obj = _build_psu_chassis(spec, collection, materials)
    plaque_obj = _build_psu_plaque(spec, psu_obj, collection, materials)
    toggle_obj = _build_psu_toggle(spec, psu_obj, collection, materials["Mat_Chrome_Polished"])
    jewel_obj = _build_psu_jewel(spec, psu_obj, collection, materials[spec.jewel_material])
    scale_obj, dial_obj = _build_psu_dial(spec, psu_obj, collection, materials)

    white_obj = _build_porcelain_insulator(
        spec.white_insulator_name,
        spec.white_insulator_local_x,
        spec.insulator_local_y,
        spec.white_shed_count,
        spec.white_finial_z,
        False,
        psu_obj,
        collection,
        materials,
    )
    maroon_obj = _build_porcelain_insulator(
        spec.maroon_insulator_name,
        spec.maroon_insulator_local_x,
        spec.insulator_local_y,
        spec.maroon_shed_count,
        spec.maroon_finial_z,
        True,
        psu_obj,
        collection,
        materials,
    )

    bpy.context.view_layer.update()
    mw = psu_obj.matrix_world
    white_finial_world = mw @ Vector(
        (spec.white_insulator_local_x, spec.insulator_local_y, spec.white_finial_z)
    )
    maroon_finial_world = mw @ Vector(
        (spec.maroon_insulator_local_x, spec.insulator_local_y, spec.maroon_finial_z)
    )

    return {
        "key": spec.key,
        "psu_object": psu_obj.name,
        "plaque_object": plaque_obj.name,
        "toggle_object": toggle_obj.name,
        "jewel_object": jewel_obj.name,
        "jewel_material": spec.jewel_material,
        "dial_object": dial_obj.name,
        "dial_scale_object": scale_obj.name,
        "white_insulator_object": white_obj.name,
        "maroon_insulator_object": maroon_obj.name,
        "yaw_deg": spec.yaw_deg,
        "white_finial_world": [round(white_finial_world.x, 6), round(white_finial_world.y, 6), round(white_finial_world.z, 6)],
        "maroon_finial_world": [round(maroon_finial_world.x, 6), round(maroon_finial_world.y, 6), round(maroon_finial_world.z, 6)],
        "toggle_actuator": {
            "object": toggle_obj.name,
            "axis": PSU_TOGGLE_AXIS,
            "off_rad": PSU_TOGGLE_OFF_RAD,
            "on_rad": PSU_TOGGLE_ON_RAD,
        },
        "jewel_actuator": {
            "object": jewel_obj.name,
            "material": spec.jewel_material,
            "socket": "Emission Strength",
            "off_value": 0.0,
            "on_value": 18.0,
        },
    }


def build_all_power_supplies(
    collections: dict[str, Any],
    materials: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Build both horizontally mirrored MODEL G-5000 HV power supplies (Argon & Neon)."""
    hv_col = collections["HV_Power_Supplies"]
    return {
        key: build_power_supply(spec, hv_col, materials)
        for key, spec in POWER_SUPPLIES.items()
    }


def _multi_bezier_to_mesh_object(
    name: str,
    points: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]],
    radius: float,
    collection: Any,
    material: Any,
    *,
    resolution_u: int = 32,
    bevel_resolution: int = 6,
) -> Any:
    """Create a multi-point 3D Bezier curve ``[(co, h_left, h_right), ...]`` and convert to MESH."""
    import bpy

    curve_data = bpy.data.curves.new(f"Tmp_{name}_Curve", type="CURVE")
    curve_data.dimensions = "3D"
    curve_data.resolution_u = resolution_u
    curve_data.bevel_depth = radius
    curve_data.bevel_resolution = bevel_resolution
    curve_data.use_fill_caps = True

    spline = curve_data.splines.new("BEZIER")
    if len(points) > 1:
        spline.bezier_points.add(len(points) - 1)
    for idx, (co, hl, hr) in enumerate(points):
        bp = spline.bezier_points[idx]
        bp.co = co
        bp.handle_left_type = "FREE"
        bp.handle_right_type = "FREE"
        bp.handle_left = hl
        bp.handle_right = hr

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


def build_psu_hv_cables(
    key: str,
    psu_info: dict[str, Any],
    tube_info: dict[str, Any],
    collections: dict[str, Any],
    materials: dict[str, Any],
) -> dict[str, str]:
    """Build exact C1-smooth non-crossing arched upper & lower HV leads converted to MESH."""
    spec = POWER_SUPPLIES[key]
    hv_col = collections["HV_Power_Supplies"]
    mat_cable = materials["Mat_HV_Cable_Rubber"]
    mx = 1.0 if key == "argon" else -1.0  # Exact X-mirror for Neon!

    def _m(pt: tuple[float, float, float]) -> tuple[float, float, float]:
        return (mx * pt[0], pt[1], pt[2])

    maroon_finial = tuple(psu_info["maroon_finial_world"])
    white_finial = tuple(psu_info["white_finial_world"])
    top_clip = tuple(tube_info["top_clip_world"])
    socket_lug = tuple(tube_info["socket_lug_world"])

    # Upper HV Lead (Maroon tall inner insulator finial -> Top rubber-booted HV clip)
    upper_pts = [
        (maroon_finial, maroon_finial, _m((-0.7551, 0.0588, 0.4550))),
        (top_clip, _m((-0.6340, -0.0100, 0.4950)), top_clip),
    ]
    upper_obj = _multi_bezier_to_mesh_object(
        spec.cable_upper_name,
        upper_pts,
        HV_CABLE_RADIUS,
        hv_col,
        mat_cable,
        resolution_u=32,
        bevel_resolution=6,
    )

    # Lower HV Lead (2 C1-continuous segments: White outer finial -> rearward sweep -> Lower socket lug)
    mid_pt = _m((-0.7445, 0.1396, 0.2420))
    lower_pts = [
        (white_finial, white_finial, _m((-0.8696, 0.1273, 0.2950))),
        (mid_pt, _m((-0.7895, 0.1596, 0.2740)), _m((-0.6995, 0.1196, 0.2100))),
        (socket_lug, _m((-0.6400, 0.0100, 0.1250)), socket_lug),
    ]
    lower_obj = _multi_bezier_to_mesh_object(
        spec.cable_lower_name,
        lower_pts,
        HV_CABLE_RADIUS,
        hv_col,
        mat_cable,
        resolution_u=28,
        bevel_resolution=6,
    )

    return {
        "cable_upper": upper_obj.name,
        "cable_lower": lower_obj.name,
    }
