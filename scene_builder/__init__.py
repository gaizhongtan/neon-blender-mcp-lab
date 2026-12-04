"""Procedural photorealistic 3D lab bench scene builder (Milestone M2: F07-F12).

CRITICAL M1 COMPATIBILITY INVARIANT:
This module MUST NOT import ``bpy``, ``bmesh``, or ``mathutils`` at top level!
``blender_addon/command_registry.py`` probes ``scene_builder.assemble`` under host
Python 3.12 unit tests where ``bpy`` is absent; keeping all Blender imports lazy
inside :func:`build_base_lab_scene` prevents breaking M1.
"""

from __future__ import annotations

from typing import Any

from .config import (
    BENCH_SPEC,
    CANONICAL_COLLECTIONS,
    CANONICAL_M2_OBJECTS,
    DEFAULT_HERO_CAMERA,
    M3_RESERVED_VFX_OBJECTS,
    STATIONS,
    TAPE_SPECS,
)

__all__ = [
    "BENCH_SPEC",
    "CANONICAL_COLLECTIONS",
    "CANONICAL_M2_OBJECTS",
    "M3_RESERVED_VFX_OBJECTS",
    "build_base_lab_scene",
    "build_m2_lab_scene",
]


def _reset_scene_datablocks(scene: Any) -> None:
    """Reset active scene cleanly without ``bpy.ops.wm.read_factory_settings()``."""
    import bpy

    # Unlink & remove all objects in scene and globally
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    # Remove all user collections
    for col in list(bpy.data.collections):
        bpy.data.collections.remove(col)

    # Remove remaining mesh/curve/light/camera/material/image/font datablocks
    for store in (
        bpy.data.meshes,
        bpy.data.curves,
        bpy.data.lights,
        bpy.data.cameras,
        bpy.data.materials,
        bpy.data.images,
    ):
        for db in list(store):
            store.remove(db)

    # Purge any remaining orphans cleanly in --background mode
    bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    scene.camera = None


def _ensure_canonical_collections(scene: Any) -> dict[str, Any]:
    """Create and link all 10 canonical collections to ``scene.collection``."""
    import bpy

    cols: dict[str, Any] = {}
    root = scene.collection
    existing_children = {c.name for c in root.children}
    for name in CANONICAL_COLLECTIONS:
        col = bpy.data.collections.get(name)
        if col is None:
            col = bpy.data.collections.new(name)
        if col.name not in existing_children:
            root.children.link(col)
            existing_children.add(col.name)
        cols[name] = col
    return cols


def _configure_cycles_defaults(scene: Any) -> None:
    """Configure Cycles CPU + AgX - Punchy + glass transmission & volumetric bounces."""
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 8
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.volume_bounces = 2
    if hasattr(scene.cycles, "volume_step_rate"):
        scene.cycles.volume_step_rate = 0.50
    if hasattr(scene.cycles, "volume_max_steps"):
        scene.cycles.volume_max_steps = 128
    if hasattr(scene.cycles, "use_animated_seed"):
        scene.cycles.use_animated_seed = False
    scene.cycles.sample_clamp_indirect = 8.0
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except TypeError:
        pass


def _build_default_hero_camera(scene: Any, cameras_col: Any) -> str:
    """Create default hero wide camera matching M1 DEFAULT_CAMERA_PRESETS['hero_wide']."""
    import bpy
    from mathutils import Vector

    cam_name = str(DEFAULT_HERO_CAMERA["name"])
    loc = tuple(DEFAULT_HERO_CAMERA["location"])
    tgt = tuple(DEFAULT_HERO_CAMERA["target"])
    lens_mm = float(DEFAULT_HERO_CAMERA["lens_mm"])
    fstop = float(DEFAULT_HERO_CAMERA["dof_fstop"])

    cam_data = bpy.data.cameras.new(cam_name)
    cam_data.lens = lens_mm
    cam_data.clip_start = 0.02
    cam_data.clip_end = 50.0
    cam_data.dof.use_dof = True
    cam_data.dof.focus_distance = (Vector(tgt) - Vector(loc)).length
    cam_data.dof.aperture_fstop = fstop

    cam_obj = bpy.data.objects.new(cam_name, cam_data)
    cam_obj.location = loc
    direction = Vector(tgt) - Vector(loc)
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cameras_col.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj.name


def build_base_lab_scene(
    scene: Any | None = None,
    *,
    reset: bool = True,
    include_default_camera_and_lights: bool = True,
) -> dict[str, Any]:
    """Build the complete Milestone M2 base laboratory scene and return the M3 Handoff Manifest.

    Parameters
    ----------
    scene : bpy.types.Scene | None
        Target Blender scene (defaults to ``bpy.context.scene``).
    reset : bool
        When ``True``, cleanly clears existing objects/collections/datablocks
        via ``bpy.data.*.remove`` (without ``bpy.ops.wm.read_factory_settings``).
    include_default_camera_and_lights : bool
        When ``True``, populates default studio staging lights in ``Lights`` and
        ``Cam_Hero_Wide`` in ``Cameras``.

    Returns
    -------
    dict[str, Any]
        Strictly JSON-serializable M3 Handoff Manifest describing all collections,
        stations, world-space VFX anchors, mechanical actuators, materials,
        packed textures, cameras, lights, and bench bounds.
    """
    import bpy

    from . import bench, bunsen_burner, discharge_tube, materials as mat_lib, power_supply

    if scene is None:
        scene = bpy.context.scene

    if reset:
        _reset_scene_datablocks(scene)

    collections = _ensure_canonical_collections(scene)
    _configure_cycles_defaults(scene)

    # 1. Build PBR material library & pack all procedural NumPy textures
    materials_map, textures_meta = mat_lib.build_material_library()

    # 2. Build benchtop, backsplash, rear shelf, wall panels, bokeh glassware, world & lights
    env_info = bench.build_bench_environment(
        collections,
        materials_map,
        scene=scene,
        include_lights=include_default_camera_and_lights,
    )

    # 3. Build dual horizontally mirrored MODEL G-5000 HV Power Supplies
    psu_results = power_supply.build_all_power_supplies(collections, materials_map)

    # 4. Build all 4 elemental stations (2 Plücker discharge tubes + 2 Hero Tirrill Bunsen burners)
    station_results: dict[str, dict[str, Any]] = {}
    burner_hose_barbs: dict[str, tuple[float, float, float]] = {}

    for st in STATIONS:
        col = collections[st.collection]
        if st.kind == "bunsen_burner":
            info = bunsen_burner.build_bunsen_burner(
                station_id=st.station_id,
                title=st.title,
                x=st.x,
                y=st.y,
                collection=col,
                materials=materials_map,
                air_collar_deg=st.air_collar_deg,
            )
            burner_hose_barbs[st.station_id] = tuple(info["hose_barb_tip"])
        else:
            info = discharge_tube.build_discharge_tube_station(
                station_id=st.station_id,
                title=st.title,
                x=st.x,
                y=st.y,
                collection=col,
                materials=materials_map,
            )
            # Route C1-smooth non-crossing arched HV cables from mirrored PSU finials to tube terminals
            cables = power_supply.build_psu_hv_cables(
                st.station_id,
                psu_results[st.station_id],
                info,
                collections,
                materials_map,
            )
            info["psu_cables"] = cables
        station_results[st.station_id] = info

    # 5. Build 4 rear brass GAS turret valves + clamped rubber hoses (Carbon & Hydrogen ONLY)
    plumbing_info = bench.build_gas_plumbing(collections, materials_map, burner_hose_barbs)

    # 6. Build 5 irregular hand-torn crinkled crepe masking tape labels
    bench.build_tape_labels(collections, materials_map)

    # 7. Default hero camera when requested
    cameras_list: list[str] = []
    if include_default_camera_and_lights:
        cameras_list.append(_build_default_hero_camera(scene, collections["Cameras"]))

    bpy.context.view_layer.update()

    # Assemble strictly JSON-serializable M3 Handoff Manifest
    tapes_by_station: dict[str, list[str]] = {st.station_id: [] for st in STATIONS}
    for tape in TAPE_SPECS:
        tapes_by_station[tape.station_id].append(tape.name)

    manifest_collections = {
        name: sorted(obj.name for obj in collections[name].objects)
        for name in CANONICAL_COLLECTIONS
    }

    manifest_stations: dict[str, dict[str, Any]] = {}
    manifest_anchors: dict[str, dict[str, Any]] = {}

    for st in STATIONS:
        sid = st.station_id
        sres = station_results[sid]
        vmeta = plumbing_info["valves"][sid]
        entry: dict[str, Any] = {
            "kind": st.kind,
            "x": st.x,
            "y": st.y,
            "collection": st.collection,
            "base_object": sres["base_object"],
            "emboss_object": sres["emboss_object"],
            "needle_knob_object": sres["needle_knob_object"],
            "air_collar_object": sres["air_collar_object"],
            "barrel_object": sres["barrel_object"],
            "tape_objects": tapes_by_station[sid],
            "valve_body_object": vmeta["body_name"],
            "valve_object": vmeta["handle_name"],
            "valve_connected": st.valve_connected,
            "hose_object": vmeta["hose_name"],
        }
        if st.kind == "discharge_tube":
            pinfo = psu_results[sid]
            entry["hv_socket_object"] = sres["hv_socket_object"]
            entry["tube_object"] = sres["tube_object"]
            entry["cathode_object"] = sres["cathode_object"]
            entry["anode_object"] = sres["anode_object"]
            entry["top_clip_object"] = sres["top_clip_object"]
            entry["psu_object"] = pinfo["psu_object"]
            entry["psu_cables"] = sres["psu_cables"]
            manifest_anchors[sid] = {
                "center_xy": sres["center_xy"],
                "glass_z_range": sres["glass_z_range"],
                "cathode_top": sres["cathode_top"],
                "anode_bottom": sres["anode_bottom"],
                "plasma_z_range": sres["plasma_z_range"],
                "capillary_z_range": sres["capillary_z_range"],
                "capillary_inner_radius": sres["capillary_inner_radius"],
                "bulb_inner_radius": sres["bulb_inner_radius"],
                "socket_top_z": sres["socket_top_z"],
                "socket_lug_world": sres["socket_lug_world"],
                "top_clip_world": sres["top_clip_world"],
                "psu_maroon_finial_world": pinfo["maroon_finial_world"],
                "psu_white_finial_world": pinfo["white_finial_world"],
            }
        else:
            entry["spud_jet_object"] = sres["spud_jet_object"]
            entry["crown_object"] = sres["crown_object"]
            manifest_anchors[sid] = {
                "nozzle_tip": sres["nozzle_tip"],
                "nozzle_top": sres["nozzle_tip"],
                "nozzle_inner_radius": sres["nozzle_inner_radius"],
                "nozzle_outer_radius": sres["nozzle_outer_radius"],
                "barrel_height": sres["barrel_height"],
                "flame_target_height": sres["flame_target_height"],
                "spud_jet_world": sres["spud_jet_world"],
                "hose_barb_tip": sres["hose_barb_tip"],
            }
        manifest_stations[sid] = entry

    manifest_actuators: dict[str, dict[str, Any]] = {
        "PSU_Argon_Toggle": psu_results["argon"]["toggle_actuator"],
        "PSU_Neon_Toggle": psu_results["neon"]["toggle_actuator"],
        "PSU_Argon_Jewel": psu_results["argon"]["jewel_actuator"],
        "PSU_Neon_Jewel": psu_results["neon"]["jewel_actuator"],
        "Carbon_Valve_Handle": {
            "object": plumbing_info["valves"]["carbon"]["handle_name"],
            "axis": plumbing_info["valves"]["carbon"]["axis"],
            "closed_rad": plumbing_info["valves"]["carbon"]["closed_rad"],
            "open_rad": plumbing_info["valves"]["carbon"]["open_rad"],
        },
        "Hydrogen_Valve_Handle": {
            "object": plumbing_info["valves"]["hydrogen"]["handle_name"],
            "axis": plumbing_info["valves"]["hydrogen"]["axis"],
            "closed_rad": plumbing_info["valves"]["hydrogen"]["closed_rad"],
            "open_rad": plumbing_info["valves"]["hydrogen"]["open_rad"],
        },
        "Carbon_Needle_Knob": station_results["carbon"]["needle_actuator"],
    }

    return {
        "schema_version": "1.0",
        "collections": manifest_collections,
        "stations": manifest_stations,
        "anchors": manifest_anchors,
        "actuators": manifest_actuators,
        "materials": {k: mat.name for k, mat in sorted(materials_map.items())},
        "textures": textures_meta,
        "cameras": cameras_list,
        "lights": env_info["lights"],
        "bounds": {
            "bench_top_z": BENCH_SPEC.top_z,
            "bench_x": [BENCH_SPEC.x_min, BENCH_SPEC.x_max],
            "bench_y": [BENCH_SPEC.y_min, BENCH_SPEC.y_max],
        },
    }


build_m2_lab_scene = build_base_lab_scene
