"""Plücker/Geissler double-walled borosilicate glass discharge tubes & machined brass HV sockets.

Implements Feature F10 for Station 1 (Argon, X=-0.54) and Station 4 (Neon, X=+0.54),
mounting atop the shared Tirrill lower stand from :mod:`scene_builder.bunsen_burner`.

Key invariants:
- Genuine watertight double-walled borosilicate glass shell (1.6-1.8 mm wall thickness,
  IOR 1.47, Transmission Weight 0.98, Thin Wall=False) with constricted central capillary
  and rounded hemispherical dome.
- Internal hollow dark metallic cathode & anode cups strictly inside inner bore
  (R_out=0.0095 < R_in_glass=0.0132 => +3.7 mm radial clearance).
- Exact world-space anchors returned for M3 plasma/breakdown VFX and PSU HV cable routing.
"""

from __future__ import annotations

import math
from typing import Any

from .bunsen_burner import (
    _add_diamond_knurl_band_z,
    _add_lathe_profile,
    _finish_mesh_object,
    build_tirrill_lower_stand,
)
from .config import DISCHARGE_TUBE_SPEC, TIRRILL_SPEC


def _add_torus_z(
    bm: Any,
    r_major: float,
    r_minor: float,
    z_center: float,
    *,
    major_segs: int = 36,
    minor_segs: int = 16,
    mat_idx: int = 0,
) -> None:
    rings: list[list[Any]] = []
    for i in range(major_segs):
        theta = 2.0 * math.pi * i / float(major_segs)
        ct, st = math.cos(theta), math.sin(theta)
        ring = []
        for j in range(minor_segs):
            phi = 2.0 * math.pi * j / float(minor_segs)
            r = r_major + r_minor * math.cos(phi)
            z = z_center + r_minor * math.sin(phi)
            ring.append(bm.verts.new((r * ct, r * st, z)))
        rings.append(ring)
    for i in range(major_segs):
        in_ = (i + 1) % major_segs
        for j in range(minor_segs):
            jn = (j + 1) % minor_segs
            f = bm.faces.new((rings[i][j], rings[in_][j], rings[in_][jn], rings[i][jn]))
            f.material_index = mat_idx


def _build_hv_socket(
    title: str,
    x: float,
    y: float,
    psu_sign: float,  # -1.0 for Argon (PSU to -X), +1.0 for Neon (PSU to +X)
    collection: Any,
    materials: dict[str, Any],
) -> Any:
    """Build machined brass HV socket adapter (hex nut, O-ring, 3 ribs, twin screws, lug, 3-row knurl, red rim)."""
    import bmesh
    from mathutils import Matrix

    d = DISCHARGE_TUBE_SPEC
    bm = bmesh.new()

    # 1. Brass hexagonal coupling nut (Z = 0.155..0.165, mat_idx=0 Mat_Machined_Brass)
    hex_prof = [
        (d.socket_hex_r - 0.0012, d.socket_z_min),
        (d.socket_hex_r, d.socket_z_min + 0.0012),
        (d.socket_hex_r, d.socket_hex_z_max - 0.0012),
        (d.socket_hex_r - 0.0012, d.socket_hex_z_max),
    ]
    _add_lathe_profile(bm, hex_prof, segments=6, mat_idx=0)

    # 2. Black rubber O-ring (Z = 0.165..0.1685, mat_idx=1 Mat_Black_Rubber)
    _add_torus_z(bm, d.oring_r_major, d.oring_r_minor, d.oring_z, major_segs=36, minor_segs=14, mat_idx=1)

    # 3. Stepped cylindrical brass housing with 3 crisp horizontal machined ribs (Z = 0.1685..0.1845)
    body_prof = [
        (0.0125, d.socket_hex_z_max),
        (0.0125, d.socket_body_z_min),
        (d.socket_body_r, d.socket_body_z_min + 0.0008),
    ]
    for rz in d.socket_rib_zs:
        body_prof.extend(
            [
                (d.socket_body_r, rz - 0.0013),
                (d.socket_rib_r, rz - 0.0008),
                (d.socket_rib_r, rz + 0.0008),
                (d.socket_body_r, rz + 0.0013),
            ]
        )
    body_prof.extend(
        [
            (d.socket_body_r, d.socket_body_z_max),
            (0.0214, d.knurl_z_min + 0.0005),
            (0.0214, d.knurl_z_max - 0.0005),
            (0.0205, d.knurl_z_max),
            (d.phenolic_r_in, d.knurl_z_max),
            (d.phenolic_r_in, d.glass_z_min - 0.0005),
        ]
    )
    _add_lathe_profile(bm, body_prof, segments=36, mat_idx=0)

    # 4. Twin opposite stainless-steel pan-head retention screws at +/-X, Z = 0.1765 (mat_idx=2)
    for side in (-1.0, 1.0):
        bm_scr = bmesh.new()
        scr_prof = [
            (0.0022, 0.0170),
            (0.0032, 0.0195),
            (0.0032, 0.0222),
            (0.0024, 0.0228),
        ]
        _add_lathe_profile(bm_scr, scr_prof, segments=16, mat_idx=2)
        m_scr = (
            Matrix.Translation((0.0, 0.0, d.socket_screw_z))
            @ Matrix.Rotation(side * math.pi * 0.5, 4, "Y")
        )
        bmesh.ops.transform(bm_scr, matrix=m_scr, verts=bm_scr.verts)
        vmap = [bm.verts.new(v.co) for v in bm_scr.verts]
        for f in bm_scr.faces:
            nf = bm.faces.new([vmap[v.index] for v in f.verts])
            nf.material_index = 2
        bm_scr.free()

    # 5. Lower HV Return Binding Terminal Post on PSU-facing side (mat_idx=0)
    bm_lug = bmesh.new()
    lug_prof = [
        (0.0036, 0.0140),
        (0.0036, 0.0195),
        (0.0046, 0.0200),
        (0.0046, 0.0235),
        (0.0032, 0.0245),
    ]
    _add_lathe_profile(bm_lug, lug_prof, segments=16, mat_idx=0)
    m_lug = (
        Matrix.Translation((0.0, 0.0, d.socket_lug_z))
        @ Matrix.Rotation(psu_sign * math.pi * 0.5, 4, "Y")
    )
    bmesh.ops.transform(bm_lug, matrix=m_lug, verts=bm_lug.verts)
    vmap = [bm.verts.new(v.co) for v in bm_lug.verts]
    for f in bm_lug.faces:
        nf = bm.faces.new([vmap[v.index] for v in f.verts])
        nf.material_index = 0
    bm_lug.free()

    # 6. 3-Row 3D Diamond-Knurled Upper Brass Collar (Z = 0.1845..0.2010, mat_idx=3 Mat_Knurled_Brass)
    # 3 distinct knurled bands separated by 0.0008 m V-grooves, 36 radial diamond facets per row
    band_spans = (
        (0.1850, 0.1896),
        (0.1904, 0.1950),
        (0.1958, 0.2004),
    )
    for bz0, bz1 in band_spans:
        _add_diamond_knurl_band_z(
            bm, r_base=0.0213, r_peak=d.knurl_r, z_min=bz0, z_max=bz1, n_cols=36, n_rows=1, mat_idx=3
        )

    # 7. Copper/Red Phenolic Insulating Gasket Rim (Z = 0.2010..0.2050, mat_idx=4 Mat_Phenolic_Red)
    phen_prof = [
        (d.phenolic_r_in, d.phenolic_z_min),
        (d.phenolic_r_out, d.phenolic_z_min),
        (d.phenolic_r_out, d.phenolic_z_max - 0.0008),
        (d.phenolic_r_out - 0.0010, d.phenolic_z_max),
        (d.phenolic_r_in + 0.0006, d.phenolic_z_max),
        (d.phenolic_r_in, d.phenolic_z_max - 0.0006),
        (d.phenolic_r_in, d.phenolic_z_min),
    ]
    _add_lathe_profile(bm, phen_prof, segments=36, mat_idx=4, cap_bottom=False, cap_top=False)

    return _finish_mesh_object(
        bm,
        f"{title}_HV_Socket",
        collection,
        [
            materials["Mat_Machined_Brass"],
            materials["Mat_Black_Rubber"],
            materials["Mat_Stainless_Steel"],
            materials["Mat_Knurled_Brass"],
            materials["Mat_Phenolic_Red"],
        ],
        location=(x, y, 0.0),
        auto_smooth_deg=35.0,
    )


def _build_double_walled_plucker_glass(
    title: str,
    x: float,
    y: float,
    collection: Any,
    mat_glass: Any,
) -> Any:
    """Build genuine watertight double-walled borosilicate Plücker glass discharge tube.

    Constructs concentric outer wall (R_out=0.0150 bulb / 0.0068 capillary) and inner wall
    (R_in=0.0132 bulb / 0.0052 capillary) joined cleanly at Z=0.200 bottom seat and closed
    into concentric hemispherical borosilicate domes at Z=0.427 (outer) and Z=0.4252 (inner).
    """
    import bmesh

    d = DISCHARGE_TUBE_SPEC
    segs = 64

    def _s_curve(t: float) -> float:
        return 0.5 - 0.5 * math.cos(math.pi * t)

    outer_pts: list[tuple[float, float]] = []
    inner_pts: list[tuple[float, float]] = []

    # Lower electrode bulb (Z = 0.200..0.260)
    for k in range(5):
        z = d.glass_z_min + (d.glass_lower_bulb_z_max - d.glass_z_min) * (k / 4.0)
        outer_pts.append((d.bulb_r_out, z))
        inner_pts.append((d.bulb_r_in, z))

    # Smooth S-curve lower pinch taper (Z = 0.260..0.278, 10 axial rings)
    for k in range(1, 11):
        t = k / 10.0
        s = _s_curve(t)
        z = d.glass_lower_bulb_z_max + (d.capillary_z_min - d.glass_lower_bulb_z_max) * t
        outer_pts.append((d.bulb_r_out + (d.capillary_r_out - d.bulb_r_out) * s, z))
        inner_pts.append((d.bulb_r_in + (d.capillary_r_in - d.bulb_r_in) * s, z))

    # Central constricted capillary waist (Z = 0.278..0.352)
    for k in range(1, 7):
        z = d.capillary_z_min + (d.capillary_z_max - d.capillary_z_min) * (k / 6.0)
        outer_pts.append((d.capillary_r_out, z))
        inner_pts.append((d.capillary_r_in, z))

    # Smooth S-curve upper flare taper (Z = 0.352..0.370, 10 axial rings)
    for k in range(1, 11):
        t = k / 10.0
        s = _s_curve(t)
        z = d.capillary_z_max + (d.glass_upper_bulb_z_min - d.capillary_z_max) * t
        outer_pts.append((d.capillary_r_out + (d.bulb_r_out - d.capillary_r_out) * s, z))
        inner_pts.append((d.capillary_r_in + (d.bulb_r_in - d.capillary_r_in) * s, z))

    # Upper electrode bulb (Z = 0.370..0.412)
    for k in range(1, 5):
        z = d.glass_upper_bulb_z_min + (d.glass_dome_z_min - d.glass_upper_bulb_z_min) * (k / 4.0)
        outer_pts.append((d.bulb_r_out, z))
        inner_pts.append((d.bulb_r_in, z))

    # Rounded hemispherical borosilicate dome (Z = 0.412..0.427 outer / 0.412..0.4252 inner)
    dome_steps = 10
    for k in range(1, dome_steps):
        ang = (math.pi * 0.5) * (k / float(dome_steps))
        ca, sa = math.cos(ang), math.sin(ang)
        outer_pts.append((d.bulb_r_out * ca, d.glass_dome_z_min + d.bulb_r_out * sa))
        inner_pts.append((d.bulb_r_in * ca, d.glass_dome_z_min + d.bulb_r_in * sa))

    bm = bmesh.new()

    # Build outer rings
    out_rings: list[list[Any]] = []
    for r, z in outer_pts:
        ring = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / float(segs)
            ring.append(bm.verts.new((r * math.cos(ang), r * math.sin(ang), z)))
        out_rings.append(ring)
    out_apex = bm.verts.new((0.0, 0.0, d.glass_z_max))

    # Build inner rings
    in_rings: list[list[Any]] = []
    for r, z in inner_pts:
        ring = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / float(segs)
            ring.append(bm.verts.new((r * math.cos(ang), r * math.sin(ang), z)))
        in_rings.append(ring)
    in_apex = bm.verts.new((0.0, 0.0, d.glass_dome_z_min + d.bulb_r_in))

    # Outer wall quads (outward normal +r)
    for ri in range(len(out_rings) - 1):
        r0, r1 = out_rings[ri], out_rings[ri + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
    # Outer dome apex fan
    top_out = out_rings[-1]
    for s in range(segs):
        sn = (s + 1) % segs
        bm.faces.new((top_out[s], top_out[sn], out_apex))

    # Inner wall quads (normal pointing inward into hollow cavity = outward from solid glass!)
    for ri in range(len(in_rings) - 1):
        r0, r1 = in_rings[ri], in_rings[ri + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((r0[sn], r0[s], r1[s], r1[sn]))
    # Inner dome apex fan (normal pointing down into hollow cavity)
    top_in = in_rings[-1]
    for s in range(segs):
        sn = (s + 1) % segs
        bm.faces.new((top_in[sn], top_in[s], in_apex))

    # Seal bottom glass annulus between outer base and inner base at Z = 0.200 (normal -Z)
    bot_out, bot_in = out_rings[0], in_rings[0]
    for s in range(segs):
        sn = (s + 1) % segs
        bm.faces.new((bot_out[sn], bot_out[s], bot_in[s], bot_in[sn]))

    return _finish_mesh_object(
        bm,
        f"{title}_Tube_Glass",
        collection,
        [mat_glass],
        location=(x, y, 0.0),
        auto_smooth_deg=60.0,
    )


def _build_electrode_cups(
    title: str,
    x: float,
    y: float,
    collection: Any,
    mat_electrode: Any,
) -> tuple[Any, Any]:
    """Build internal hollow dark metallic cathode (bottom) & anode (top) electrode cups."""
    import bmesh

    d = DISCHARGE_TUBE_SPEC

    # Bottom hollow Cathode Cup (Z = 0.208..0.246, rolled top lip, stem down to Z = 0.195)
    bm_c = bmesh.new()
    cath_prof = [
        (0.0018, 0.195),
        (0.0018, d.cathode_z_min),
        (d.electrode_r_out - 0.0010, d.cathode_z_min),
        (d.electrode_r_out, d.cathode_z_min + 0.0015),
        (d.electrode_r_out, d.cathode_z_max - 0.0010),
        (d.electrode_r_out - 0.0007, d.cathode_z_max),
        (d.electrode_r_in + 0.0005, d.cathode_z_max),
        (d.electrode_r_in, d.cathode_z_max - 0.0010),
        (d.electrode_r_in, d.cathode_z_min + 0.0020),
        (0.0012, d.cathode_z_min + 0.0020),
    ]
    _add_lathe_profile(bm_c, cath_prof, segments=32, mat_idx=0, cap_bottom=True, cap_top=True)
    cath_obj = _finish_mesh_object(
        bm_c, f"{title}_Cathode_Cup", collection, [mat_electrode], location=(x, y, 0.0), auto_smooth_deg=40.0
    )

    # Top inverted hollow Anode Cup (Z = 0.378..0.410, tungsten lead-through pin up to Z = 0.434)
    bm_a = bmesh.new()
    anode_prof = [
        (0.0012, d.anode_z_max - 0.0020),
        (d.electrode_r_in, d.anode_z_max - 0.0020),
        (d.electrode_r_in, d.anode_z_min + 0.0010),
        (d.electrode_r_in + 0.0005, d.anode_z_min),
        (d.electrode_r_out - 0.0007, d.anode_z_min),
        (d.electrode_r_out, d.anode_z_min + 0.0010),
        (d.electrode_r_out, d.anode_z_max - 0.0015),
        (d.electrode_r_out - 0.0010, d.anode_z_max),
        (0.0016, d.anode_z_max),
        (0.0016, 0.434),
    ]
    _add_lathe_profile(bm_a, anode_prof, segments=32, mat_idx=0, cap_bottom=True, cap_top=True)
    anode_obj = _finish_mesh_object(
        bm_a, f"{title}_Anode_Cup", collection, [mat_electrode], location=(x, y, 0.0), auto_smooth_deg=40.0
    )

    return cath_obj, anode_obj


def _build_top_hv_clip(
    title: str,
    x: float,
    y: float,
    psu_sign: float,
    collection: Any,
    materials: dict[str, Any],
) -> Any:
    """Build stainless top terminal cap collar + molded matte-black rubber insulating boot."""
    import bmesh
    from mathutils import Matrix

    d = DISCHARGE_TUBE_SPEC
    bm = bmesh.new()

    # Stainless terminal collar (Z = 0.424..0.435, mat_idx=0)
    collar_prof = [
        (0.0055, d.clip_z_min),
        (0.0055, 0.4345),
        (0.0046, 0.4355),
    ]
    _add_lathe_profile(bm, collar_prof, segments=24, mat_idx=0)

    # Molded domed matte-black rubber insulating boot (Z = 0.430..0.448, mat_idx=1)
    boot_prof = [
        (0.0068, 0.430),
        (0.0088, 0.432),
        (0.0088, 0.441),
        (0.0076, 0.445),
        (0.0050, 0.4475),
        (0.0018, d.clip_z_max),
    ]
    _add_lathe_profile(bm, boot_prof, segments=28, mat_idx=1)

    # Lateral strain-relief cable nozzle facing PSU (X_local = psu_sign * 0.009, Z = 0.438)
    bm_noz = bmesh.new()
    noz_prof = [
        (0.0045, 0.0050),
        (0.0042, 0.0095),
        (0.0036, 0.0115),
        (0.0032, 0.0130),
    ]
    _add_lathe_profile(bm_noz, noz_prof, segments=16, mat_idx=1)
    m_noz = (
        Matrix.Translation((0.0, 0.0, d.clip_cable_z))
        @ Matrix.Rotation(psu_sign * math.pi * 0.5, 4, "Y")
    )
    bmesh.ops.transform(bm_noz, matrix=m_noz, verts=bm_noz.verts)
    vmap = [bm.verts.new(v.co) for v in bm_noz.verts]
    for f in bm_noz.faces:
        nf = bm.faces.new([vmap[v.index] for v in f.verts])
        nf.material_index = 1
    bm_noz.free()

    return _finish_mesh_object(
        bm,
        f"{title}_Top_HV_Clip",
        collection,
        [materials["Mat_Stainless_Steel"], materials["Mat_Black_Rubber"]],
        location=(x, y, 0.0),
        auto_smooth_deg=38.0,
    )


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------


def build_discharge_tube_station(
    station_id: str,
    title: str,
    x: float,
    y: float,
    collection: Any,
    materials: dict[str, Any],
) -> dict[str, Any]:
    """Build complete Plücker glass discharge tube station (Argon or Neon)."""
    t = TIRRILL_SPEC
    d = DISCHARGE_TUBE_SPEC
    psu_sign = -1.0 if station_id == "argon" else 1.0

    stand_info = build_tirrill_lower_stand(
        station_id=station_id,
        title=title,
        x=x,
        y=y,
        collection=collection,
        materials=materials,
        barrel_z_max=t.tube_barrel_z_max,
        barrel_r_out=t.tube_barrel_r_out,
        air_collar_deg=45.0,
        include_spud_jet=False,
        subtle_temper=True,
    )

    socket_obj = _build_hv_socket(title, x, y, psu_sign, collection, materials)
    glass_obj = _build_double_walled_plucker_glass(
        title, x, y, collection, materials["Mat_Borosilicate_Glass"]
    )
    cath_obj, anode_obj = _build_electrode_cups(
        title, x, y, collection, materials["Mat_Electrode_Metal"]
    )
    clip_obj = _build_top_hv_clip(title, x, y, psu_sign, collection, materials)

    socket_lug_world = [x + psu_sign * d.socket_lug_dx, y, d.socket_lug_z]
    top_clip_world = [x + psu_sign * d.clip_cable_dx, y, d.clip_cable_z]

    stand_info.update(
        {
            "hv_socket_object": socket_obj.name,
            "tube_object": glass_obj.name,
            "cathode_object": cath_obj.name,
            "anode_object": anode_obj.name,
            "top_clip_object": clip_obj.name,
            "center_xy": [x, y],
            "glass_z_range": [d.glass_z_min, d.glass_z_max],
            "cathode_top": [x, y, d.cathode_z_max],
            "anode_bottom": [x, y, d.anode_z_min],
            "plasma_z_range": [d.cathode_z_max, d.anode_z_min],
            "capillary_z_range": [d.capillary_z_min, d.capillary_z_max],
            "capillary_inner_radius": d.capillary_r_in,
            "bulb_inner_radius": d.bulb_r_in,
            "socket_top_z": d.phenolic_z_max,
            "socket_lug_world": socket_lug_world,
            "top_clip_world": top_clip_world,
        }
    )
    return stand_info
