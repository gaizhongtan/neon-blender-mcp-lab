"""20-shot (S01-S20) 24 fps 840-frame camera, actuator & VFX animation engine (Feature F17).

Design invariants:
- ZERO top-level ``bpy`` or ``mathutils`` imports (100% lazy inside Blender-runtime functions).
- Preserves exact M1 named-camera focal lengths asserted by M1 bridge tests
  (``hero_wide=42.0``, ``triptych_maxres=50.0``, ``*_closeup=65.0``, ``overhead=35.0``,
  raw default ``50.0``) with M3-verified zero-crop/zero-occlusion distances.
- All 19 animated storyboard shots (``S01..S19``) use continuous gentle camera motion
  (displacement 0.034 m .. 0.284 m; zero static tripod shots) and Blender 5.2
  ``timeline_markers`` camera switching.
- Exact 24 fps 840-frame schedule (``f000..f714`` 3D Blender scene with ``S19`` compositor
  fade-to-black ``f696..f714``; ``f715..f839`` ``S20`` end card motion graphics).
"""

from __future__ import annotations

import math
from typing import Any

from .compositor import iter_action_fcurves, keyframe_fade_to_black, reset_fade_to_black
from .config import (
    PSU_TOGGLE_OFF_RAD,
    PSU_TOGGLE_ON_RAD,
    STATIONS_BY_ID,
    TIRRILL_SPEC,
    VALVE_CLOSED_RAD,
    VALVE_OPEN_RAD,
)
from .vfx import (
    ARGON_ARC_FRAMES,
    JEWEL_EMISSION_ON,
    JEWEL_LIGHT_SPECS,
    NEON_ARC_FRAMES,
    STATION_LIGHT_SPECS,
    VFX_EMISSION_DEFAULTS,
    VOLUMETRIC_VFX_MATERIALS,
    all_breakdown_arc_object_names,
    breakdown_arc_object_name,
    set_vfx_material_alpha_linked,
)

# ---------------------------------------------------------------------------
# Canonical Film Timeline Constants
# ---------------------------------------------------------------------------

FPS: int = 24
FRAME_START: int = 0
FRAME_END: int = 839
TOTAL_FRAMES: int = 840
FILM_3D_END_FRAME: int = 714
END_CARD_START_FRAME: int = 715
FADE_START_FRAME: int = 696
FADE_END_FRAME: int = 714
DURATION_SEC: float = TOTAL_FRAMES / float(FPS)  # 35.000 s

SENSOR_WIDTH_MM: float = 36.0
CAMERA_CLIP_START: float = 0.02
CAMERA_CLIP_END: float = 50.0
DEFAULT_RAW_LENS_MM: float = 50.0

# ---------------------------------------------------------------------------
# 7 M1-Compatible Named Camera Presets (Exact M1 Focal Lengths + 0-Crop Distances)
# ---------------------------------------------------------------------------

NAMED_CAMERA_PRESETS: dict[str, dict[str, Any]] = {
    "hero_wide": {
        "object_name": "Cam_Hero_Wide",
        "location": [0.000, -2.080, 0.355],
        "target": [0.000, 0.020, 0.180],
        "lens_mm": 42.0,
        "dof_fstop": 5.6,
    },
    "triptych_maxres": {
        "object_name": "Cam_Triptych_Maxres",
        "location": [0.180, -1.460, 0.305],
        "target": [0.180, 0.000, 0.215],
        "lens_mm": 50.0,
        "dof_fstop": 4.0,
    },
    "argon_closeup": {
        "object_name": "Cam_Argon_Closeup",
        "location": [-0.720, -0.940, 0.255],
        "target": [-0.500, 0.000, 0.215],
        "lens_mm": 65.0,
        "dof_fstop": 2.8,
    },
    "carbon_closeup": {
        "object_name": "Cam_Carbon_Closeup",
        "location": [-0.180, -1.060, 0.315],
        "target": [-0.180, 0.000, 0.315],
        "lens_mm": 65.0,
        "dof_fstop": 2.8,
    },
    "hydrogen_closeup": {
        "object_name": "Cam_Hydrogen_Closeup",
        "location": [0.180, -0.920, 0.335],
        "target": [0.180, 0.000, 0.335],
        "lens_mm": 65.0,
        "dof_fstop": 2.8,
    },
    "neon_closeup": {
        "object_name": "Cam_Neon_Closeup",
        "location": [0.720, -0.940, 0.255],
        "target": [0.500, 0.000, 0.215],
        "lens_mm": 65.0,
        "dof_fstop": 2.8,
    },
    "overhead": {
        "object_name": "Cam_Overhead",
        "location": [0.000, -0.260, 2.550],
        "target": [0.000, 0.120, 0.050],
        "lens_mm": 35.0,
        "dof_fstop": None,
    },
}

# ---------------------------------------------------------------------------
# All 19 Animated 3D Shot Cameras (S01..S19) — Verified 38/38 Poses, 0 Occlusions
# ---------------------------------------------------------------------------

SHOT_SPECS: tuple[dict[str, Any], ...] = (
    {
        "id": "S01",
        "object_name": "Cam_S01",
        "act": "Act 1: Argon",
        "title": "Argon Tape Label Macro",
        "element": "argon",
        "frame_start": 0,
        "frame_end": 40,
        "loc_start": [-0.575, -0.375, 0.080],
        "loc_end": [-0.525, -0.350, 0.075],
        "tgt_start": [-0.540, -0.155, 0.004],
        "tgt_end": [-0.540, -0.150, 0.005],
        "lens_mm": 62.0,
        "dof_fstop": 2.0,
    },
    {
        "id": "S02",
        "object_name": "Cam_S02",
        "act": "Act 1: Argon",
        "title": "Left G-5000 PSU Toggle & Amethyst Jewel",
        "element": "argon",
        "frame_start": 41,
        "frame_end": 74,
        "loc_start": [-0.555, -0.395, 0.145],
        "loc_end": [-0.585, -0.360, 0.134],
        "tgt_start": [-0.824, -0.012, 0.118],
        "tgt_end": [-0.826, -0.014, 0.112],
        "lens_mm": 48.0,
        "dof_fstop": 2.4,
    },
    {
        "id": "S03",
        "object_name": "Cam_S03",
        "act": "Act 1: Argon",
        "title": "Argon Breakdown Arcs & Striated Plasma",
        "element": "argon",
        "frame_start": 75,
        "frame_end": 113,
        "loc_start": [-0.515, -0.390, 0.245],
        "loc_end": [-0.525, -0.355, 0.255],
        "tgt_start": [-0.540, 0.000, 0.238],
        "tgt_end": [-0.540, 0.000, 0.248],
        "lens_mm": 50.0,
        "dof_fstop": 2.4,
    },
    {
        "id": "S04",
        "object_name": "Cam_S04",
        "act": "Act 1: Argon",
        "title": "Argon Station Reveal",
        "element": "argon",
        "frame_start": 114,
        "frame_end": 148,
        "loc_start": [-0.560, -1.240, 0.275],
        "loc_end": [-0.500, -1.180, 0.265],
        "tgt_start": [-0.560, 0.020, 0.225],
        "tgt_end": [-0.530, 0.020, 0.220],
        "lens_mm": 38.0,
        "dof_fstop": 3.5,
    },
    {
        "id": "S05",
        "object_name": "Cam_S05",
        "act": "Act 2: Carbon (CH4)",
        "title": "Carbon + (CH4) Tape Labels Macro",
        "element": "carbon",
        "frame_start": 149,
        "frame_end": 184,
        "loc_start": [-0.210, -0.395, 0.086],
        "loc_end": [-0.165, -0.365, 0.080],
        "tgt_start": [-0.180, -0.172, 0.004],
        "tgt_end": [-0.180, -0.168, 0.005],
        "lens_mm": 62.0,
        "dof_fstop": 2.2,
    },
    {
        "id": "S06",
        "object_name": "Cam_S06",
        "act": "Act 2: Carbon (CH4)",
        "title": "Carbon Rear Brass GAS Valve 90 deg CCW",
        "element": "carbon",
        "frame_start": 185,
        "frame_end": 212,
        "loc_start": [-0.095, 0.125, 0.205],
        "loc_end": [-0.118, 0.152, 0.192],
        "tgt_start": [-0.190, 0.328, 0.064],
        "tgt_end": [-0.186, 0.326, 0.062],
        "lens_mm": 65.0,
        "dof_fstop": 2.4,
    },
    {
        "id": "S07",
        "object_name": "Cam_S07",
        "act": "Act 2: Carbon (CH4)",
        "title": "Tirrill H-4000 Base & Needle Knob 35 deg CCW",
        "element": "carbon",
        "frame_start": 213,
        "frame_end": 241,
        "loc_start": [-0.015, -0.275, 0.132],
        "loc_end": [0.005, -0.250, 0.122],
        "tgt_start": [-0.148, -0.018, 0.046],
        "tgt_end": [-0.142, -0.015, 0.048],
        "lens_mm": 52.0,
        "dof_fstop": 2.4,
    },
    {
        "id": "S08",
        "object_name": "Cam_S08",
        "act": "Act 2: Carbon (CH4)",
        "title": "Carbon 5-Frame Latency -> Cyan Cone & Soot Flame",
        "element": "carbon",
        "frame_start": 242,
        "frame_end": 266,
        "loc_start": [-0.150, -0.640, 0.305],
        "loc_end": [-0.168, -0.690, 0.320],
        "tgt_start": [-0.180, 0.000, 0.315],
        "tgt_end": [-0.180, 0.000, 0.325],
        "lens_mm": 40.0,
        "dof_fstop": 2.8,
    },
    {
        "id": "S09",
        "object_name": "Cam_S09",
        "act": "Act 2: Carbon (CH4)",
        "title": "Argon + Carbon + Unlit Hydrogen Reveal",
        "element": "carbon",
        "frame_start": 267,
        "frame_end": 308,
        "loc_start": [-0.210, -1.200, 0.285],
        "loc_end": [-0.150, -1.160, 0.278],
        "tgt_start": [-0.195, 0.000, 0.215],
        "tgt_end": [-0.165, 0.000, 0.215],
        "lens_mm": 38.0,
        "dof_fstop": 4.0,
    },
    {
        "id": "S10",
        "object_name": "Cam_S10",
        "act": "Act 3: Hydrogen",
        "title": "Hydrogen Tape Label Macro",
        "element": "hydrogen",
        "frame_start": 309,
        "frame_end": 344,
        "loc_start": [0.145, -0.400, 0.086],
        "loc_end": [0.195, -0.375, 0.080],
        "tgt_start": [0.180, -0.155, 0.004],
        "tgt_end": [0.180, -0.150, 0.005],
        "lens_mm": 56.0,
        "dof_fstop": 2.0,
    },
    {
        "id": "S11",
        "object_name": "Cam_S11",
        "act": "Act 3: Hydrogen",
        "title": "Hydrogen Rear Brass GAS Valve 90 deg CCW",
        "element": "hydrogen",
        "frame_start": 345,
        "frame_end": 369,
        "loc_start": [0.245, 0.125, 0.215],
        "loc_end": [0.220, 0.152, 0.200],
        "tgt_start": [0.170, 0.328, 0.064],
        "tgt_end": [0.174, 0.326, 0.062],
        "lens_mm": 65.0,
        "dof_fstop": 2.4,
    },
    {
        "id": "S12",
        "object_name": "Cam_S12",
        "act": "Act 3: Hydrogen",
        "title": "Hydrogen Tirrill Portrait (Open Collar & Spud Jet)",
        "element": "hydrogen",
        "frame_start": 370,
        "frame_end": 399,
        "loc_start": [0.212, -0.560, 0.145],
        "loc_end": [0.192, -0.520, 0.135],
        "tgt_start": [0.186, 0.000, 0.122],
        "tgt_end": [0.184, 0.000, 0.120],
        "lens_mm": 38.0,
        "dof_fstop": 3.2,
    },
    {
        "id": "S13",
        "object_name": "Cam_S13",
        "act": "Act 3: Hydrogen",
        "title": "Hydrogen Starting Vortex Ring -> Pale Blue Flame",
        "element": "hydrogen",
        "frame_start": 400,
        "frame_end": 423,
        "loc_start": [0.205, -0.540, 0.285],
        "loc_end": [0.190, -0.585, 0.300],
        "tgt_start": [0.180, 0.000, 0.298],
        "tgt_end": [0.180, 0.000, 0.305],
        "lens_mm": 46.0,
        "dof_fstop": 2.8,
    },
    {
        "id": "S14",
        "object_name": "Cam_S14",
        "act": "Act 3: Hydrogen",
        "title": "Carbon + Hydrogen + Unlit Neon Triptych",
        "element": "hydrogen",
        "frame_start": 424,
        "frame_end": 464,
        "loc_start": [0.145, -1.190, 0.288],
        "loc_end": [0.210, -1.150, 0.280],
        "tgt_start": [0.165, 0.000, 0.220],
        "tgt_end": [0.195, 0.000, 0.220],
        "lens_mm": 40.0,
        "dof_fstop": 4.0,
    },
    {
        "id": "S15",
        "object_name": "Cam_S15",
        "act": "Act 4: Neon",
        "title": "Neon Tape Label Macro",
        "element": "neon",
        "frame_start": 465,
        "frame_end": 499,
        "loc_start": [0.510, -0.375, 0.080],
        "loc_end": [0.556, -0.350, 0.075],
        "tgt_start": [0.540, -0.155, 0.004],
        "tgt_end": [0.540, -0.150, 0.005],
        "lens_mm": 62.0,
        "dof_fstop": 2.0,
    },
    {
        "id": "S16",
        "object_name": "Cam_S16",
        "act": "Act 4: Neon",
        "title": "Right G-5000 PSU Toggle & Ruby Jewel",
        "element": "neon",
        "frame_start": 500,
        "frame_end": 530,
        "loc_start": [0.555, -0.395, 0.145],
        "loc_end": [0.585, -0.360, 0.134],
        "tgt_start": [0.824, -0.012, 0.118],
        "tgt_end": [0.826, -0.014, 0.112],
        "lens_mm": 48.0,
        "dof_fstop": 2.4,
    },
    {
        "id": "S17",
        "object_name": "Cam_S17",
        "act": "Act 4: Neon",
        "title": "Neon White-Peach Breakdown Arc -> Crimson Plasma",
        "element": "neon",
        "frame_start": 531,
        "frame_end": 571,
        "loc_start": [0.515, -0.390, 0.245],
        "loc_end": [0.525, -0.355, 0.255],
        "tgt_start": [0.540, 0.000, 0.238],
        "tgt_end": [0.540, 0.000, 0.248],
        "lens_mm": 50.0,
        "dof_fstop": 2.4,
    },
    {
        "id": "S18",
        "object_name": "Cam_S18",
        "act": "Act 4: Neon",
        "title": "Hydrogen + Neon Station Reveal",
        "element": "neon",
        "frame_start": 572,
        "frame_end": 603,
        "loc_start": [0.500, -1.240, 0.275],
        "loc_end": [0.560, -1.180, 0.265],
        "tgt_start": [0.530, 0.020, 0.220],
        "tgt_end": [0.560, 0.020, 0.225],
        "lens_mm": 38.0,
        "dof_fstop": 3.5,
    },
    {
        "id": "S19",
        "object_name": "Cam_S19",
        "act": "Act 5: Finale",
        "title": "Wide 4-Element Slow Dolly-Out + Fade-to-Black",
        "element": "all",
        "frame_start": 604,
        "frame_end": 714,
        "loc_start": [0.000, -1.780, 0.355],
        "loc_end": [0.000, -2.060, 0.405],
        "tgt_start": [0.000, 0.020, 0.210],
        "tgt_end": [0.000, 0.020, 0.215],
        "lens_mm": 30.0,
        "dof_fstop": 5.6,
    },
)

SHOT_SPECS_BY_ID: dict[str, dict[str, Any]] = {s["id"]: s for s in SHOT_SPECS}

STORYBOARD_TIMELINE: tuple[dict[str, Any], ...] = (
    *SHOT_SPECS,
    {
        "id": "S20",
        "object_name": None,
        "act": "Act 5: Finale",
        "title": "Gemini 4 Neon End Card",
        "element": "all",
        "frame_start": END_CARD_START_FRAME,
        "frame_end": FRAME_END,
        "loc_start": None,
        "loc_end": None,
        "tgt_start": None,
        "tgt_end": None,
        "lens_mm": None,
        "dof_fstop": None,
    },
)

# Unified 26-camera preset dictionary (`set_camera_view(preset=...)`)
CAMERA_PRESETS: dict[str, dict[str, Any]] = {
    **NAMED_CAMERA_PRESETS,
    **{
        s["id"]: {
            "object_name": s["object_name"],
            "location": list(s["loc_start"]),
            "target": list(s["tgt_start"]),
            "lens_mm": float(s["lens_mm"]),
            "dof_fstop": s["dof_fstop"],
            "frame_start": int(s["frame_start"]),
            "frame_end": int(s["frame_end"]),
        }
        for s in SHOT_SPECS
    },
}

# Canonical 9 HD 1280x720 Hero Stills (S02, S04, S08, S12, S14, S16, S18, S19, S20)
HERO_STILL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "shot_id": "S02",
        "filename": "hero_S02_argon_psu.png",
        "camera": "Cam_S02",
        "frame": 72,
        "source": "blender",
        "description": "Left G-5000 PSU CH.1 ARGON plaque sharp, toggle UP, amethyst jewel blazing",
    },
    {
        "shot_id": "S04",
        "filename": "hero_S04_argon_reveal.png",
        "camera": "Cam_S04",
        "frame": 132,
        "source": "blender",
        "description": "Argon Plucker tube steady royal blue-violet striated plasma + Left PSU + bokeh",
    },
    {
        "shot_id": "S08",
        "filename": "hero_S08_carbon_flame.png",
        "camera": "Cam_S08",
        "frame": 262,
        "source": "blender",
        "description": "Carbon crown + vivid cyan C2 Swan inner cone + tall billowing golden-orange soot plume",
    },
    {
        "shot_id": "S12",
        "filename": "hero_S12_hydrogen_burner.png",
        "camera": "Cam_S12",
        "frame": 386,
        "source": "blender",
        "description": "Hydrogen Tirrill H-4000 portrait: open collar exposing brass spud jet + rainbow barrel",
    },
    {
        "shot_id": "S14",
        "filename": "hero_S14_triptych_unlit_neon.png",
        "camera": "Cam_S14",
        "frame": 444,
        "source": "blender",
        "description": "Carbon + Hydrogen lit + Neon crystal-clear unlit borosilicate glass triptych",
    },
    {
        "shot_id": "S16",
        "filename": "hero_S16_neon_psu.png",
        "camera": "Cam_S16",
        "frame": 526,
        "source": "blender",
        "description": "Right G-5000 PSU CH.4 NEON plaque sharp, toggle UP, ruby jewel blazing",
    },
    {
        "shot_id": "S18",
        "filename": "hero_S18_neon_reveal.png",
        "camera": "Cam_S18",
        "frame": 590,
        "source": "blender",
        "description": "Hydrogen slender pale-blue flame + Neon fiery crimson striated plasma + Right PSU",
    },
    {
        "id": "S19",
        "shot_id": "S19",
        "filename": "hero_S19_hero_wide.png",
        "camera": "Cam_S19",
        "frame": 640,
        "source": "blender",
        "description": "Wide symmetrical 4-element reveal (all 4 stations, both PSUs, 5 tapes, 4 valves, bokeh)",
    },
    {
        "shot_id": "S20",
        "filename": "hero_S20_end_card.png",
        "camera": "S20",
        "frame": 780,
        "source": "end_card",
        "description": "Radiant royal-blue Gemini 4 Neon end card with 4-color sparkle lock-up",
    },
)


def shot_for_frame(frame: int) -> dict[str, Any]:
    """Return the canonical storyboard shot dict covering ``frame`` (clamped to 0..839)."""
    f = max(FRAME_START, min(FRAME_END, int(frame)))
    for spec in STORYBOARD_TIMELINE:
        if int(spec["frame_start"]) <= f <= int(spec["frame_end"]):
            return spec
    return STORYBOARD_TIMELINE[-1]


# ---------------------------------------------------------------------------
# Keyframe & FCurve Helpers (Strictly Lazy bpy/mathutils)
# ---------------------------------------------------------------------------


def _set_fcurve_interp(
    datablock: Any,
    interp_by_frame: dict[int, str],
    *,
    data_path_filter: str | None = None,
    handle_type: str = "AUTO_CLAMPED",
) -> None:
    anim = getattr(datablock, "animation_data", None)
    if anim is None or anim.action is None:
        return
    for fcurve in iter_action_fcurves(anim.action):
        if data_path_filter is not None and fcurve.data_path != data_path_filter:
            continue
        for kp in fcurve.keyframe_points:
            frame_int = int(round(float(kp.co.x)))
            if frame_int in interp_by_frame:
                kp.interpolation = interp_by_frame[frame_int]
            if kp.interpolation == "BEZIER":
                kp.handle_left_type = handle_type
                kp.handle_right_type = handle_type
        fcurve.update()


def _keyframe_scalar_prop(
    datablock: Any,
    owner: Any,
    data_path: str,
    keyframes: list[tuple[int, float, str]],
    *,
    index: int = -1,
) -> None:
    """Insert keyframes on a scalar or indexed property and set per-frame interpolation."""
    interp_map: dict[int, str] = {}
    for frame, value, interp in keyframes:
        if index >= 0:
            getattr(owner, data_path)[index] = value
            owner.keyframe_insert(data_path=data_path, index=index, frame=frame)
        else:
            setattr(owner, data_path, value)
            owner.keyframe_insert(data_path=data_path, frame=frame)
        interp_map[int(frame)] = interp

    anim = getattr(datablock, "animation_data", None)
    if anim is None or anim.action is None:
        return
    for fcurve in iter_action_fcurves(anim.action):
        if fcurve.data_path.endswith(data_path) and (index < 0 or fcurve.array_index == index):
            for kp in fcurve.keyframe_points:
                fi = int(round(float(kp.co.x)))
                if fi in interp_map:
                    kp.interpolation = interp_map[fi]
                if kp.interpolation == "BEZIER":
                    kp.handle_left_type = "AUTO_CLAMPED"
                    kp.handle_right_type = "AUTO_CLAMPED"
            fcurve.update()


def _keyframe_bool_visibility(obj: Any, keyframes: list[tuple[int, bool]]) -> None:
    """Keyframe ``hide_render`` and ``hide_viewport`` with strictly ``CONSTANT`` steps."""
    interp_map: dict[int, str] = {}
    for frame, hidden in keyframes:
        obj.hide_render = bool(hidden)
        obj.hide_viewport = bool(hidden)
        obj.keyframe_insert(data_path="hide_render", frame=frame)
        obj.keyframe_insert(data_path="hide_viewport", frame=frame)
        interp_map[int(frame)] = "CONSTANT"
    _set_fcurve_interp(obj, interp_map, data_path_filter="hide_render")
    _set_fcurve_interp(obj, interp_map, data_path_filter="hide_viewport")


_VOLUMETRIC_DEFAULT_DENSITY: dict[str, float] = {
    "Mat_VFX_Carbon_Plume_Core": 4.2,
    "Mat_VFX_Carbon_Plume_Outer": 5.8,
    "Mat_VFX_Hydrogen_Vortex": 0.35,
    "Mat_VFX_Hydrogen_Plume": 0.05,
}


def _keyframe_socket_default(
    node_tree: Any,
    node_name: str,
    socket_key: str | int,
    keyframes: list[tuple[int, float, str]],
) -> None:
    node = node_tree.nodes.get(node_name)
    if node is None:
        return
    if isinstance(socket_key, int):
        if socket_key < 0 or socket_key >= len(node.inputs):
            return
        sock = node.inputs[socket_key]
        sock_idx = socket_key
    else:
        sock = node.inputs.get(socket_key)
        if sock is None:
            return
        sock_idx = next((i for i, s in enumerate(node.inputs) if s == sock), -1)

    interp_map: dict[int, str] = {}
    for frame, value, interp in keyframes:
        sock.default_value = float(value)
        sock.keyframe_insert(data_path="default_value", frame=frame)
        interp_map[int(frame)] = interp

    anim = getattr(node_tree, "animation_data", None)
    if anim is None or anim.action is None:
        return
    exact_needle = (
        f'nodes["{node_name}"].inputs[{sock_idx}].default_value'
        if sock_idx >= 0
        else f'nodes["{node_name}"].inputs'
    )
    fallback_needle = f'nodes["{node_name}"].inputs'
    for fcurve in iter_action_fcurves(anim.action):
        if exact_needle in fcurve.data_path or (
            sock_idx < 0 and fallback_needle in fcurve.data_path
        ):
            for kp in fcurve.keyframe_points:
                fi = int(round(float(kp.co.x)))
                if fi in interp_map:
                    kp.interpolation = interp_map[fi]
                if kp.interpolation == "BEZIER":
                    kp.handle_left_type = "AUTO_CLAMPED"
                    kp.handle_right_type = "AUTO_CLAMPED"
            fcurve.update()


def _keyframe_bsdf_emission(
    mat_name: str,
    keyframes: list[tuple[int, float, str]],
) -> None:
    """Keyframe emission on either a Cycles volumetric VFX shader or a surface Principled BSDF."""
    import bpy

    mat = bpy.data.materials.get(mat_name)
    if mat is None or mat.node_tree is None:
        return
    nt = mat.node_tree

    # Pure Cycles volumetric path: keyframe VFX_EmissionGain.inputs[1], PrincipledVolume fallback
    # default_value, AND VFX_DensityGain.inputs[1] (so off-state has exact 0 absorption/scatter).
    em_gain = nt.nodes.get("VFX_EmissionGain")
    if em_gain is not None and len(em_gain.inputs) >= 2:
        _keyframe_socket_default(nt, em_gain.name, 1, keyframes)
        vol = nt.nodes.get("PrincipledVolume") or next(
            (n for n in nt.nodes if n.bl_idname == "ShaderNodeVolumePrincipled"),
            None,
        )
        if vol is not None and "Emission Strength" in vol.inputs:
            _keyframe_socket_default(nt, vol.name, "Emission Strength", keyframes)
        den_gain = nt.nodes.get("VFX_DensityGain")
        nom_den = _VOLUMETRIC_DEFAULT_DENSITY.get(mat_name, 0.0)
        if den_gain is not None and len(den_gain.inputs) >= 2 and nom_den > 0.0:
            nom_em = max(VFX_EMISSION_DEFAULTS.get(mat_name, 100.0), 1.0)
            den_kf: list[tuple[int, float, str]] = []
            for f, val, interp in keyframes:
                if val <= 1e-6:
                    den_kf.append((f, 0.0, interp))
                else:
                    scale = min(1.25, max(0.30, float(val) / nom_em))
                    den_kf.append((f, round(nom_den * scale, 4), interp))
            _keyframe_socket_default(nt, den_gain.name, 1, den_kf)
        return

    # Surface Principled BSDF path (pilot jewels & breakdown lightning arcs)
    bsdf = nt.nodes.get("PrincipledBSDF") or next(
        (n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"),
        None,
    )
    if bsdf is None or "Emission Strength" not in bsdf.inputs:
        return
    _keyframe_socket_default(nt, bsdf.name, "Emission Strength", keyframes)


def _keyframe_volume_advection(
    mat_name: str,
    start_frame: int,
    end_frame: int,
    *,
    z_delta: float = 0.0,
    w_delta: float = 0.0,
    fine_w_delta: float | None = None,
) -> None:
    """Linearly advect 3D volumetric flames/smoke upward (``UVMapping.Location[2]``) and evolve 4D noise ``W``."""
    import bpy

    mat = bpy.data.materials.get(mat_name)
    if mat is None or mat.node_tree is None:
        return
    nt = mat.node_tree

    if abs(z_delta) > 1e-6:
        mapping = nt.nodes.get("UVMapping")
        if mapping is not None and "Location" in mapping.inputs:
            loc_sock = mapping.inputs["Location"]
            axis = 2 if mat_name in VOLUMETRIC_VFX_MATERIALS else 1
            loc_sock.default_value = (0.0, 0.0, 0.0)
            loc_sock.keyframe_insert(data_path="default_value", index=axis, frame=FRAME_START)
            loc_sock.default_value = (0.0, 0.0, 0.0)
            loc_sock.keyframe_insert(data_path="default_value", index=axis, frame=start_frame)
            vec = [0.0, 0.0, 0.0]
            vec[axis] = float(z_delta)
            loc_sock.default_value = tuple(vec)
            loc_sock.keyframe_insert(data_path="default_value", index=axis, frame=end_frame)

    if abs(w_delta) > 1e-6:
        noise = nt.nodes.get("Noise4D")
        if noise is not None and "W" in noise.inputs:
            _keyframe_socket_default(
                nt,
                noise.name,
                "W",
                [
                    (FRAME_START, 0.0, "CONSTANT"),
                    (start_frame, 0.0, "LINEAR"),
                    (end_frame, float(w_delta), "LINEAR"),
                ],
            )
    eff_fine_w = (w_delta * 1.65) if fine_w_delta is None else fine_w_delta
    if abs(eff_fine_w) > 1e-6:
        noise_fine = nt.nodes.get("NoiseFine4D")
        if noise_fine is not None and "W" in noise_fine.inputs:
            _keyframe_socket_default(
                nt,
                noise_fine.name,
                "W",
                [
                    (FRAME_START, 0.0, "CONSTANT"),
                    (start_frame, 0.0, "LINEAR"),
                    (end_frame, float(eff_fine_w), "LINEAR"),
                ],
            )

    anim = getattr(nt, "animation_data", None)
    if anim is None or anim.action is None:
        return
    for fcurve in iter_action_fcurves(anim.action):
        if 'nodes["UVMapping"]' in fcurve.data_path:
            for kp in fcurve.keyframe_points:
                kp.interpolation = "LINEAR"
            fcurve.update()


# ---------------------------------------------------------------------------
# Camera Creation & Timeline Marker Binding
# ---------------------------------------------------------------------------


def _ensure_cameras_collection(scene: Any) -> Any:
    import bpy

    col = bpy.data.collections.get("Cameras")
    if col is None:
        col = bpy.data.collections.new("Cameras")
        scene.collection.children.link(col)
    return col


def _create_or_replace_camera(
    name: str,
    cameras_col: Any,
    *,
    location: list[float],
    target: list[float],
    lens_mm: float,
    dof_fstop: float | None,
) -> Any:
    import bpy
    from mathutils import Vector

    old_obj = bpy.data.objects.get(name)
    if old_obj is not None:
        bpy.data.objects.remove(old_obj, do_unlink=True)
    old_data = bpy.data.cameras.get(name)
    if old_data is not None:
        bpy.data.cameras.remove(old_data)

    cam_data = bpy.data.cameras.new(name)
    cam_data.lens = float(lens_mm)
    cam_data.sensor_width = SENSOR_WIDTH_MM
    cam_data.clip_start = CAMERA_CLIP_START
    cam_data.clip_end = CAMERA_CLIP_END

    loc_v = Vector(location)
    tgt_v = Vector(target)
    direction = tgt_v - loc_v
    focus_dist = max(0.05, float(direction.length))
    if dof_fstop is not None:
        cam_data.dof.use_dof = True
        cam_data.dof.aperture_fstop = float(dof_fstop)
        cam_data.dof.focus_distance = focus_dist
    else:
        cam_data.dof.use_dof = False

    cam_obj = bpy.data.objects.new(name, cam_data)
    cam_obj.location = loc_v
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cameras_col.objects.link(cam_obj)
    return cam_obj


def build_all_cameras(scene: Any | None = None, *, animate_shots: bool = True) -> list[str]:
    """Create all 7 named preset cameras and 19 shot cameras (``Cam_S01..Cam_S19``)."""
    import bpy
    from mathutils import Vector

    if scene is None:
        scene = bpy.context.scene

    cameras_col = _ensure_cameras_collection(scene)
    created: list[str] = []

    # 1. Seven named presets (exact M1 focal lengths)
    for _preset_key, spec in NAMED_CAMERA_PRESETS.items():
        cam_obj = _create_or_replace_camera(
            spec["object_name"],
            cameras_col,
            location=spec["location"],
            target=spec["target"],
            lens_mm=float(spec["lens_mm"]),
            dof_fstop=spec["dof_fstop"],
        )
        created.append(cam_obj.name)

    # 2. Nineteen storyboard shot cameras (S01..S19) with continuous linear motion
    for shot in SHOT_SPECS:
        cam_obj = _create_or_replace_camera(
            shot["object_name"],
            cameras_col,
            location=shot["loc_start"],
            target=shot["tgt_start"],
            lens_mm=float(shot["lens_mm"]),
            dof_fstop=shot["dof_fstop"],
        )
        if animate_shots:
            f0 = int(shot["frame_start"])
            f1 = int(shot["frame_end"])
            loc0 = Vector(shot["loc_start"])
            loc1 = Vector(shot["loc_end"])
            tgt0 = Vector(shot["tgt_start"])
            tgt1 = Vector(shot["tgt_end"])

            rot0 = (tgt0 - loc0).to_track_quat("-Z", "Y").to_euler()
            rot1 = (tgt1 - loc1).to_track_quat("-Z", "Y").to_euler()
            rot1.make_compatible(rot0)

            cam_obj.location = loc0
            cam_obj.rotation_euler = rot0
            cam_obj.keyframe_insert(data_path="location", frame=f0)
            cam_obj.keyframe_insert(data_path="rotation_euler", frame=f0)

            cam_obj.location = loc1
            cam_obj.rotation_euler = rot1
            cam_obj.keyframe_insert(data_path="location", frame=f1)
            cam_obj.keyframe_insert(data_path="rotation_euler", frame=f1)

            _set_fcurve_interp(cam_obj, {f0: "LINEAR", f1: "LINEAR"})

            if cam_obj.data.dof.use_dof:
                dist0 = max(0.05, float((tgt0 - loc0).length))
                dist1 = max(0.05, float((tgt1 - loc1).length))
                cam_obj.data.dof.focus_distance = dist0
                cam_obj.data.keyframe_insert(data_path="dof.focus_distance", frame=f0)
                cam_obj.data.dof.focus_distance = dist1
                cam_obj.data.keyframe_insert(data_path="dof.focus_distance", frame=f1)
                _set_fcurve_interp(cam_obj.data, {f0: "LINEAR", f1: "LINEAR"})

        created.append(cam_obj.name)

    return created


def clear_timeline_animation(scene: Any | None = None) -> None:
    """Remove storyboard timeline markers and reset compositor fade for static presets."""
    import bpy

    if scene is None:
        scene = bpy.context.scene

    scene.timeline_markers.clear()
    reset_fade_to_black(scene, factor=0.0)


def bind_shot_timeline_markers(scene: Any | None = None) -> list[dict[str, Any]]:
    """Bind Blender 5.2 ``timeline_markers`` for ``S01..S19`` camera switching."""
    import bpy

    if scene is None:
        scene = bpy.context.scene

    scene.timeline_markers.clear()
    bound: list[dict[str, Any]] = []
    for shot in SHOT_SPECS:
        cam = bpy.data.objects.get(shot["object_name"])
        if cam is None:
            continue
        marker = scene.timeline_markers.new(shot["id"], frame=int(shot["frame_start"]))
        marker.camera = cam
        bound.append(
            {
                "shot": shot["id"],
                "frame": int(shot["frame_start"]),
                "camera": cam.name,
            }
        )
    return bound


# ---------------------------------------------------------------------------
# Full 24 fps 840-Frame 20-Shot Animation Choreography
# ---------------------------------------------------------------------------


def apply_20shot_animation(scene: Any | None = None) -> dict[str, Any]:
    """Keyframe all 7 mechanical actuators, volumetric VFX meshes, per-frame fractal arcs, lights, 19 cameras & fade."""
    import bpy

    if scene is None:
        scene = bpy.context.scene

    scene.render.fps = FPS
    scene.render.fps_base = 1.0
    scene.frame_start = FRAME_START
    scene.frame_end = FRAME_END

    # Ensure all 12 VFX materials have clean node-tree animation & active surface/volume linking
    for mat_name in VFX_EMISSION_DEFAULTS:
        mat = bpy.data.materials.get(mat_name)
        if mat is not None:
            if mat.node_tree is not None and mat.node_tree.animation_data is not None:
                mat.node_tree.animation_data_clear()
            set_vfx_material_alpha_linked(mat, True)

    # Clear prior animation on actuators, volumetric VFX meshes, per-frame arc pools, jewels & lights
    anim_objects: tuple[str, ...] = (
        "PSU_Argon_Toggle",
        "PSU_Neon_Toggle",
        "Carbon_Valve_Handle",
        "Carbon_Needle_Knob",
        "Hydrogen_Valve_Handle",
        "Argon_Plasma_Core",
        *all_breakdown_arc_object_names("argon"),
        "Carbon_Flame_Cone",
        "Carbon_Flame_Plume",
        "Hydrogen_Flame_Vortex",
        "Hydrogen_Flame_Plume",
        "Neon_Plasma_Core",
        *all_breakdown_arc_object_names("neon"),
    )
    for oname in anim_objects:
        obj = bpy.data.objects.get(oname)
        if obj is not None and obj.animation_data is not None:
            obj.animation_data_clear()

    for jmat in ("Mat_Jewel_Amethyst", "Mat_Jewel_Ruby"):
        m = bpy.data.materials.get(jmat)
        if m is not None and m.node_tree is not None and m.node_tree.animation_data is not None:
            m.node_tree.animation_data_clear()

    for specs in STATION_LIGHT_SPECS.values():
        for ls in specs:
            lobj = bpy.data.objects.get(ls["name"])
            if lobj is not None and lobj.data is not None and lobj.data.animation_data is not None:
                lobj.data.animation_data_clear()

    for jspec in JEWEL_LIGHT_SPECS.values():
        jlobj = bpy.data.objects.get(jspec["name"])
        if jlobj is not None and jlobj.data is not None and jlobj.data.animation_data is not None:
            jlobj.data.animation_data_clear()

    # ------------------------------------------------------------------
    # 1. All 7 RHR Mechanical Actuators + Faceted Jewel Micro Lights
    # ------------------------------------------------------------------
    argon_toggle = bpy.data.objects.get("PSU_Argon_Toggle")
    if argon_toggle is not None:
        _keyframe_scalar_prop(
            argon_toggle,
            argon_toggle,
            "rotation_euler",
            [
                (0, PSU_TOGGLE_OFF_RAD, "CONSTANT"),
                (64, PSU_TOGGLE_OFF_RAD, "BEZIER"),
                (68, PSU_TOGGLE_ON_RAD, "CONSTANT"),
                (FRAME_END, PSU_TOGGLE_ON_RAD, "CONSTANT"),
            ],
            index=0,
        )

    _keyframe_bsdf_emission(
        "Mat_Jewel_Amethyst",
        [
            (0, 0.0, "CONSTANT"),
            (66, 0.0, "BEZIER"),
            (70, JEWEL_EMISSION_ON, "CONSTANT"),
            (FRAME_END, JEWEL_EMISSION_ON, "CONSTANT"),
        ],
    )
    l_jw_ar = bpy.data.objects.get(JEWEL_LIGHT_SPECS["argon"]["name"])
    if l_jw_ar is not None and l_jw_ar.data is not None:
        _keyframe_scalar_prop(
            l_jw_ar.data,
            l_jw_ar.data,
            "energy",
            [
                (0, 0.0, "CONSTANT"),
                (66, 0.0, "BEZIER"),
                (70, float(JEWEL_LIGHT_SPECS["argon"]["energy"]), "CONSTANT"),
                (FRAME_END, float(JEWEL_LIGHT_SPECS["argon"]["energy"]), "CONSTANT"),
            ],
        )

    carbon_valve = bpy.data.objects.get("Carbon_Valve_Handle")
    if carbon_valve is not None:
        _keyframe_scalar_prop(
            carbon_valve,
            carbon_valve,
            "rotation_euler",
            [
                (0, VALVE_CLOSED_RAD, "CONSTANT"),
                (190, VALVE_CLOSED_RAD, "BEZIER"),
                (208, VALVE_OPEN_RAD, "CONSTANT"),
                (FRAME_END, VALVE_OPEN_RAD, "CONSTANT"),
            ],
            index=2,
        )

    carbon_needle = bpy.data.objects.get("Carbon_Needle_Knob")
    if carbon_needle is not None:
        _keyframe_scalar_prop(
            carbon_needle,
            carbon_needle,
            "rotation_euler",
            [
                (0, TIRRILL_SPEC.needle_rest_rad, "CONSTANT"),
                (217, TIRRILL_SPEC.needle_rest_rad, "BEZIER"),
                (237, TIRRILL_SPEC.needle_open_rad, "CONSTANT"),
                (FRAME_END, TIRRILL_SPEC.needle_open_rad, "CONSTANT"),
            ],
            index=0,
        )

    hydrogen_valve = bpy.data.objects.get("Hydrogen_Valve_Handle")
    if hydrogen_valve is not None:
        _keyframe_scalar_prop(
            hydrogen_valve,
            hydrogen_valve,
            "rotation_euler",
            [
                (0, VALVE_CLOSED_RAD, "CONSTANT"),
                (348, VALVE_CLOSED_RAD, "BEZIER"),
                (366, VALVE_OPEN_RAD, "CONSTANT"),
                (FRAME_END, VALVE_OPEN_RAD, "CONSTANT"),
            ],
            index=2,
        )

    neon_toggle = bpy.data.objects.get("PSU_Neon_Toggle")
    if neon_toggle is not None:
        _keyframe_scalar_prop(
            neon_toggle,
            neon_toggle,
            "rotation_euler",
            [
                (0, PSU_TOGGLE_OFF_RAD, "CONSTANT"),
                (520, PSU_TOGGLE_OFF_RAD, "BEZIER"),
                (524, PSU_TOGGLE_ON_RAD, "CONSTANT"),
                (FRAME_END, PSU_TOGGLE_ON_RAD, "CONSTANT"),
            ],
            index=0,
        )

    _keyframe_bsdf_emission(
        "Mat_Jewel_Ruby",
        [
            (0, 0.0, "CONSTANT"),
            (522, 0.0, "BEZIER"),
            (526, JEWEL_EMISSION_ON, "CONSTANT"),
            (FRAME_END, JEWEL_EMISSION_ON, "CONSTANT"),
        ],
    )
    l_jw_ne = bpy.data.objects.get(JEWEL_LIGHT_SPECS["neon"]["name"])
    if l_jw_ne is not None and l_jw_ne.data is not None:
        _keyframe_scalar_prop(
            l_jw_ne.data,
            l_jw_ne.data,
            "energy",
            [
                (0, 0.0, "CONSTANT"),
                (522, 0.0, "BEZIER"),
                (526, float(JEWEL_LIGHT_SPECS["neon"]["energy"]), "CONSTANT"),
                (FRAME_END, float(JEWEL_LIGHT_SPECS["neon"]["energy"]), "CONSTANT"),
            ],
        )

    # ------------------------------------------------------------------
    # 2. Act 1 — Argon Per-Frame Forked Lightning Arcs (f078..f085) & Volumetric Plasma (f080+)
    # ------------------------------------------------------------------
    for af in ARGON_ARC_FRAMES:
        arc_obj = bpy.data.objects.get(breakdown_arc_object_name("argon", af))
        if arc_obj is not None:
            arc_obj.rotation_euler = (0.0, 0.0, 0.0)
            _keyframe_bool_visibility(arc_obj, [(0, True), (af, False), (af + 1, True)])

    _keyframe_bsdf_emission(
        "Mat_VFX_Argon_Arc",
        [
            (0, 0.0, "CONSTANT"),
            (77, 0.0, "CONSTANT"),
            (78, 26.0, "LINEAR"),
            (79, 36.0, "LINEAR"),
            (80, 42.0, "LINEAR"),
            (81, 32.0, "LINEAR"),
            (82, 34.0, "LINEAR"),
            (83, 24.0, "LINEAR"),
            (84, 26.0, "LINEAR"),
            (85, 16.0, "LINEAR"),
            (86, 0.0, "CONSTANT"),
            (FRAME_END, 0.0, "CONSTANT"),
        ],
    )

    argon_core = bpy.data.objects.get("Argon_Plasma_Core")
    if argon_core is not None:
        argon_core.scale = (1.0, 1.0, 1.0)
        _keyframe_bool_visibility(argon_core, [(0, True), (80, False)])

    ar_core_nom = VFX_EMISSION_DEFAULTS["Mat_VFX_Argon_Core"]
    ar_halo_nom = VFX_EMISSION_DEFAULTS["Mat_VFX_Argon_Halo"]
    argon_core_kf: list[tuple[int, float, str]] = [
        (0, 0.0, "CONSTANT"),
        (79, 0.0, "CONSTANT"),
        # Subtle pre-ionization haze at f080 so jagged forked lightning bolts dominate inside transparent glass
        (80, round(ar_core_nom * 0.06, 2), "LINEAR"),
        (82, round(ar_core_nom * 0.45, 2), "LINEAR"),
        (86, round(ar_core_nom * 1.16, 2), "BEZIER"),
        (92, ar_core_nom, "LINEAR"),
    ]
    for f in range(96, FRAME_END + 1, 6):
        shimmer = ar_core_nom * (1.0 + 0.045 * math.sin(2.0 * math.pi * (f - 92) / 14.0))
        argon_core_kf.append((f, round(shimmer, 2), "LINEAR"))
    argon_core_kf.append((FRAME_END, ar_core_nom, "CONSTANT"))
    _keyframe_bsdf_emission("Mat_VFX_Argon_Core", argon_core_kf)

    _keyframe_bsdf_emission(
        "Mat_VFX_Argon_Halo",
        [
            (0, 0.0, "CONSTANT"),
            (79, 0.0, "CONSTANT"),
            (80, round(ar_halo_nom * 0.06, 2), "LINEAR"),
            (82, round(ar_halo_nom * 0.45, 2), "LINEAR"),
            (86, round(ar_halo_nom * 1.15, 2), "BEZIER"),
            (92, ar_halo_nom, "CONSTANT"),
            (FRAME_END, ar_halo_nom, "CONSTANT"),
        ],
    )
    _keyframe_volume_advection("Mat_VFX_Argon_Core", 80, FRAME_END, z_delta=-0.42)
    _keyframe_volume_advection("Mat_VFX_Argon_Halo", 80, FRAME_END, z_delta=-0.34)

    l_st_ar = bpy.data.objects.get("Light_Station_Argon")
    if l_st_ar is not None and l_st_ar.data is not None:
        _keyframe_scalar_prop(
            l_st_ar.data,
            l_st_ar.data,
            "energy",
            [
                (0, 0.0, "CONSTANT"),
                (77, 0.0, "CONSTANT"),
                (78, 5.5, "LINEAR"),
                (80, 11.0, "LINEAR"),
                (84, 13.8, "BEZIER"),
                (92, 11.2, "CONSTANT"),
                (FRAME_END, 11.2, "CONSTANT"),
            ],
        )
    l_bn_ar = bpy.data.objects.get("Light_Bench_Argon")
    if l_bn_ar is not None and l_bn_ar.data is not None:
        _keyframe_scalar_prop(
            l_bn_ar.data,
            l_bn_ar.data,
            "energy",
            [
                (0, 0.0, "CONSTANT"),
                (79, 0.0, "CONSTANT"),
                (80, 1.8, "BEZIER"),
                (92, 5.2, "CONSTANT"),
                (FRAME_END, 5.2, "CONSTANT"),
            ],
        )
    l_psu_ar = bpy.data.objects.get("Light_Argon_PSU_Spill")
    if l_psu_ar is not None and l_psu_ar.data is not None:
        _keyframe_scalar_prop(
            l_psu_ar.data,
            l_psu_ar.data,
            "energy",
            [
                (0, 0.0, "CONSTANT"),
                (79, 0.0, "CONSTANT"),
                (80, 1.0, "BEZIER"),
                (92, 2.6, "CONSTANT"),
                (FRAME_END, 2.6, "CONSTANT"),
            ],
        )

    # ------------------------------------------------------------------
    # 3. Act 2 — Carbon Volumetric Flame & Smoke (5-frame latency f242..f246 -> erupt f247!)
    # ------------------------------------------------------------------
    carbon_cone = bpy.data.objects.get("Carbon_Flame_Cone")
    if carbon_cone is not None:
        _keyframe_bool_visibility(carbon_cone, [(0, True), (247, False)])
        _keyframe_scalar_prop(
            carbon_cone,
            carbon_cone,
            "scale",
            [
                (0, 1.0, "CONSTANT"),
                (247, 0.22, "BEZIER"),
                (251, 0.94, "BEZIER"),
                (255, 1.05, "BEZIER"),
                (258, 1.00, "CONSTANT"),
                (FRAME_END, 1.00, "CONSTANT"),
            ],
            index=2,
        )

    carbon_plume = bpy.data.objects.get("Carbon_Flame_Plume")
    if carbon_plume is not None:
        _keyframe_bool_visibility(carbon_plume, [(0, True), (247, False)])
        scale_z_kf: list[tuple[int, float, str]] = [
            (0, 1.0, "CONSTANT"),
            (247, 0.12, "BEZIER"),
            (250, 0.58, "BEZIER"),
            (255, 1.10, "BEZIER"),
            (258, 1.00, "LINEAR"),
        ]
        rot_z_kf: list[tuple[int, float, str]] = [
            (0, 0.0, "CONSTANT"),
            (247, 0.0, "LINEAR"),
        ]
        for f in range(261, FRAME_END + 1, 3):
            phase = (f - 258) / 24.0
            sz = 1.00 + 0.038 * math.sin(2.0 * math.pi * 2.1 * phase) + 0.022 * math.cos(2.0 * math.pi * 3.7 * phase)
            rz = 0.055 * math.sin(2.0 * math.pi * 1.6 * phase) + 0.032 * math.cos(2.0 * math.pi * 2.9 * phase)
            scale_z_kf.append((f, round(max(0.93, min(1.08, sz)), 4), "LINEAR"))
            rot_z_kf.append((f, round(rz, 4), "LINEAR"))
        _keyframe_scalar_prop(carbon_plume, carbon_plume, "scale", scale_z_kf, index=2)
        _keyframe_scalar_prop(carbon_plume, carbon_plume, "rotation_euler", rot_z_kf, index=2)

    c_cone_nom = VFX_EMISSION_DEFAULTS["Mat_VFX_Carbon_Cone"]
    c_core_nom = VFX_EMISSION_DEFAULTS["Mat_VFX_Carbon_Plume_Core"]
    c_outer_nom = VFX_EMISSION_DEFAULTS["Mat_VFX_Carbon_Plume_Outer"]
    _keyframe_bsdf_emission(
        "Mat_VFX_Carbon_Cone",
        [
            (0, 0.0, "CONSTANT"),
            (246, 0.0, "CONSTANT"),
            (247, round(c_cone_nom * 0.32, 2), "LINEAR"),
            (253, round(c_cone_nom * 1.16, 2), "BEZIER"),
            (258, c_cone_nom, "CONSTANT"),
            (FRAME_END, c_cone_nom, "CONSTANT"),
        ],
    )
    _keyframe_bsdf_emission(
        "Mat_VFX_Carbon_Plume_Core",
        [
            (0, 0.0, "CONSTANT"),
            (246, 0.0, "CONSTANT"),
            (247, round(c_core_nom * 0.30, 2), "LINEAR"),
            (255, round(c_core_nom * 1.22, 2), "BEZIER"),
            (258, c_core_nom, "CONSTANT"),
            (FRAME_END, c_core_nom, "CONSTANT"),
        ],
    )
    _keyframe_bsdf_emission(
        "Mat_VFX_Carbon_Plume_Outer",
        [
            (0, 0.0, "CONSTANT"),
            (246, 0.0, "CONSTANT"),
            (247, round(c_outer_nom * 0.35, 2), "LINEAR"),
            (255, round(c_outer_nom * 1.25, 2), "BEZIER"),
            (258, c_outer_nom, "CONSTANT"),
            (FRAME_END, c_outer_nom, "CONSTANT"),
        ],
    )
    # 3D upward volumetric fluid advection + 4D turbulence evolution
    _keyframe_volume_advection("Mat_VFX_Carbon_Cone", 247, FRAME_END, z_delta=-4.5, w_delta=6.0)
    _keyframe_volume_advection("Mat_VFX_Carbon_Plume_Core", 247, FRAME_END, z_delta=-26.0, w_delta=8.5)
    _keyframe_volume_advection("Mat_VFX_Carbon_Plume_Outer", 247, FRAME_END, z_delta=-20.0, w_delta=7.0)

    l_st_c = bpy.data.objects.get("Light_Station_Carbon")
    if l_st_c is not None and l_st_c.data is not None:
        c_light_kf: list[tuple[int, float, str]] = [
            (0, 0.0, "CONSTANT"),
            (246, 0.0, "CONSTANT"),
            (247, 5.2, "LINEAR"),
            (255, 22.0, "BEZIER"),
            (258, 17.2, "LINEAR"),
        ]
        for f in range(261, FRAME_END + 1, 3):
            phase = (f - 258) / 24.0
            e = 17.2 + 1.2 * math.sin(2.0 * math.pi * 2.4 * phase) + 0.70 * math.cos(2.0 * math.pi * 4.1 * phase)
            c_light_kf.append((f, round(max(15.0, min(19.5, e)), 3), "LINEAR"))
        _keyframe_scalar_prop(l_st_c.data, l_st_c.data, "energy", c_light_kf)

    l_bn_c = bpy.data.objects.get("Light_Bench_Carbon")
    if l_bn_c is not None and l_bn_c.data is not None:
        _keyframe_scalar_prop(
            l_bn_c.data,
            l_bn_c.data,
            "energy",
            [
                (0, 0.0, "CONSTANT"),
                (246, 0.0, "CONSTANT"),
                (247, 2.0, "BEZIER"),
                (258, 6.8, "CONSTANT"),
                (FRAME_END, 6.8, "CONSTANT"),
            ],
        )

    # ------------------------------------------------------------------
    # 4. Act 3 — Hydrogen Volumetric Toroidal Vortex (f401..f413) & Slender Blue Flame (f402+)
    # ------------------------------------------------------------------
    h_vortex = bpy.data.objects.get("Hydrogen_Flame_Vortex")
    if h_vortex is not None:
        _keyframe_bool_visibility(h_vortex, [(0, True), (401, False), (414, True)])
        h_x = STATIONS_BY_ID["hydrogen"].x
        h_vortex.location[0] = h_x
        h_vortex.location[1] = 0.0
        # Slight 3D tilt reveals the hollow toroidal vortex ring in perspective instead of edge-on
        h_vortex.rotation_euler = (math.radians(20.0), math.radians(-8.0), 0.0)
        _keyframe_scalar_prop(
            h_vortex,
            h_vortex,
            "location",
            [
                (0, 0.246, "CONSTANT"),
                (401, 0.246, "BEZIER"),
                (405, 0.296, "BEZIER"),
                (413, 0.362, "CONSTANT"),
            ],
            index=2,
        )
        for axis in (0, 1, 2):
            _keyframe_scalar_prop(
                h_vortex,
                h_vortex,
                "scale",
                [
                    (0, 0.45, "CONSTANT"),
                    (401, 0.45, "BEZIER"),
                    (405, 1.12, "BEZIER"),
                    (413, 1.48, "CONSTANT"),
                ],
                index=axis,
            )

    _keyframe_bsdf_emission(
        "Mat_VFX_Hydrogen_Vortex",
        [
            (0, 0.0, "CONSTANT"),
            (400, 0.0, "CONSTANT"),
            (401, 78.0, "BEZIER"),
            (405, 165.0, "BEZIER"),
            (413, 0.0, "CONSTANT"),
            (FRAME_END, 0.0, "CONSTANT"),
        ],
    )
    _keyframe_volume_advection("Mat_VFX_Hydrogen_Vortex", 401, 413, z_delta=-1.8, w_delta=2.4)

    h_plume = bpy.data.objects.get("Hydrogen_Flame_Plume")
    if h_plume is not None:
        _keyframe_bool_visibility(h_plume, [(0, True), (402, False)])
        h_sz_kf: list[tuple[int, float, str]] = [
            (0, 1.0, "CONSTANT"),
            (402, 0.14, "BEZIER"),
            # Keep nascent plume compact at f405 so floating toroidal vortex ring separates cleanly above nozzle!
            (405, 0.36, "BEZIER"),
            (408, 0.78, "BEZIER"),
            (414, 1.00, "LINEAR"),
        ]
        for f in range(418, FRAME_END + 1, 4):
            phase = (f - 414) / 24.0
            sz = 1.00 + 0.024 * math.sin(2.0 * math.pi * 2.8 * phase)
            h_sz_kf.append((f, round(sz, 4), "LINEAR"))
        _keyframe_scalar_prop(h_plume, h_plume, "scale", h_sz_kf, index=2)

    h_in_nom = VFX_EMISSION_DEFAULTS["Mat_VFX_Hydrogen_Inner"]
    h_pl_nom = VFX_EMISSION_DEFAULTS["Mat_VFX_Hydrogen_Plume"]
    _keyframe_bsdf_emission(
        "Mat_VFX_Hydrogen_Inner",
        [
            (0, 0.0, "CONSTANT"),
            (401, 0.0, "CONSTANT"),
            (402, round(h_in_nom * 0.28, 2), "LINEAR"),
            (406, round(h_in_nom * 1.12, 2), "BEZIER"),
            (414, h_in_nom, "CONSTANT"),
            (FRAME_END, h_in_nom, "CONSTANT"),
        ],
    )
    _keyframe_bsdf_emission(
        "Mat_VFX_Hydrogen_Plume",
        [
            (0, 0.0, "CONSTANT"),
            (401, 0.0, "CONSTANT"),
            (402, round(h_pl_nom * 0.28, 2), "LINEAR"),
            (406, round(h_pl_nom * 1.12, 2), "BEZIER"),
            (414, h_pl_nom, "CONSTANT"),
            (FRAME_END, h_pl_nom, "CONSTANT"),
        ],
    )
    _keyframe_volume_advection("Mat_VFX_Hydrogen_Inner", 402, FRAME_END, z_delta=-6.0, w_delta=5.5)
    _keyframe_volume_advection("Mat_VFX_Hydrogen_Plume", 402, FRAME_END, z_delta=-28.0, w_delta=7.5)

    l_st_h = bpy.data.objects.get("Light_Station_Hydrogen")
    if l_st_h is not None and l_st_h.data is not None:
        _keyframe_scalar_prop(
            l_st_h.data,
            l_st_h.data,
            "energy",
            [
                (0, 0.0, "CONSTANT"),
                (400, 0.0, "CONSTANT"),
                (401, 5.2, "BEZIER"),
                (405, 11.5, "BEZIER"),
                (414, 9.2, "CONSTANT"),
                (FRAME_END, 9.2, "CONSTANT"),
            ],
        )
    l_bn_h = bpy.data.objects.get("Light_Bench_Hydrogen")
    if l_bn_h is not None and l_bn_h.data is not None:
        _keyframe_scalar_prop(
            l_bn_h.data,
            l_bn_h.data,
            "energy",
            [
                (0, 0.0, "CONSTANT"),
                (401, 0.0, "CONSTANT"),
                (405, 6.4, "BEZIER"),
                (414, 6.2, "CONSTANT"),
                (FRAME_END, 6.2, "CONSTANT"),
            ],
        )

    # ------------------------------------------------------------------
    # 5. Act 4 — Neon Unlit Glass (f000..f535) -> Per-Frame Forked Arcs (f536..f545) -> Crimson Plasma
    # ------------------------------------------------------------------
    for nf in NEON_ARC_FRAMES:
        n_arc_obj = bpy.data.objects.get(breakdown_arc_object_name("neon", nf))
        if n_arc_obj is not None:
            n_arc_obj.rotation_euler = (0.0, 0.0, 0.0)
            _keyframe_bool_visibility(n_arc_obj, [(0, True), (nf, False), (nf + 1, True)])

    _keyframe_bsdf_emission(
        "Mat_VFX_Neon_Arc",
        [
            (0, 0.0, "CONSTANT"),
            (535, 0.0, "CONSTANT"),
            (536, 28.0, "LINEAR"),
            (538, 38.0, "LINEAR"),
            (540, 45.0, "LINEAR"),
            (542, 34.0, "LINEAR"),
            (544, 24.0, "LINEAR"),
            (545, 16.0, "LINEAR"),
            (546, 0.0, "CONSTANT"),
            (FRAME_END, 0.0, "CONSTANT"),
        ],
    )

    neon_core = bpy.data.objects.get("Neon_Plasma_Core")
    if neon_core is not None:
        neon_core.scale = (1.0, 1.0, 1.0)
        _keyframe_bool_visibility(neon_core, [(0, True), (538, False)])

    ne_core_nom = VFX_EMISSION_DEFAULTS["Mat_VFX_Neon_Core"]
    ne_halo_nom = VFX_EMISSION_DEFAULTS["Mat_VFX_Neon_Halo"]
    neon_core_kf: list[tuple[int, float, str]] = [
        (0, 0.0, "CONSTANT"),
        (537, 0.0, "CONSTANT"),
        (538, round(ne_core_nom * 0.04, 2), "LINEAR"),
        # Keep plasma dim at f540 so white-peach forked lightning bolts stand out dramatically in clear glass!
        (540, round(ne_core_nom * 0.06, 2), "LINEAR"),
        (543, round(ne_core_nom * 0.58, 2), "LINEAR"),
        (547, round(ne_core_nom * 1.16, 2), "BEZIER"),
        (552, ne_core_nom, "LINEAR"),
    ]
    for f in range(558, FRAME_END + 1, 6):
        shimmer = ne_core_nom * (1.0 + 0.044 * math.sin(2.0 * math.pi * (f - 552) / 14.0))
        neon_core_kf.append((f, round(shimmer, 2), "LINEAR"))
    neon_core_kf.append((FRAME_END, ne_core_nom, "CONSTANT"))
    _keyframe_bsdf_emission("Mat_VFX_Neon_Core", neon_core_kf)

    _keyframe_bsdf_emission(
        "Mat_VFX_Neon_Halo",
        [
            (0, 0.0, "CONSTANT"),
            (537, 0.0, "CONSTANT"),
            (538, round(ne_halo_nom * 0.04, 2), "LINEAR"),
            (540, round(ne_halo_nom * 0.06, 2), "LINEAR"),
            (543, round(ne_halo_nom * 0.56, 2), "LINEAR"),
            (547, round(ne_halo_nom * 1.18, 2), "BEZIER"),
            (552, ne_halo_nom, "CONSTANT"),
            (FRAME_END, ne_halo_nom, "CONSTANT"),
        ],
    )
    _keyframe_volume_advection("Mat_VFX_Neon_Core", 538, FRAME_END, z_delta=-0.38)
    _keyframe_volume_advection("Mat_VFX_Neon_Halo", 538, FRAME_END, z_delta=-0.30)

    l_st_ne = bpy.data.objects.get("Light_Station_Neon")
    if l_st_ne is not None and l_st_ne.data is not None:
        _keyframe_scalar_prop(
            l_st_ne.data,
            l_st_ne.data,
            "energy",
            [
                (0, 0.0, "CONSTANT"),
                (535, 0.0, "CONSTANT"),
                (536, 7.5, "LINEAR"),
                (540, 14.0, "LINEAR"),
                (546, 17.0, "BEZIER"),
                (552, 14.0, "CONSTANT"),
                (FRAME_END, 14.0, "CONSTANT"),
            ],
        )
    l_bn_ne = bpy.data.objects.get("Light_Bench_Neon")
    if l_bn_ne is not None and l_bn_ne.data is not None:
        _keyframe_scalar_prop(
            l_bn_ne.data,
            l_bn_ne.data,
            "energy",
            [
                (0, 0.0, "CONSTANT"),
                (537, 0.0, "CONSTANT"),
                (540, 2.5, "BEZIER"),
                (552, 5.8, "CONSTANT"),
                (FRAME_END, 5.8, "CONSTANT"),
            ],
        )
    l_psu_ne = bpy.data.objects.get("Light_Neon_PSU_Spill")
    if l_psu_ne is not None and l_psu_ne.data is not None:
        _keyframe_scalar_prop(
            l_psu_ne.data,
            l_psu_ne.data,
            "energy",
            [
                (0, 0.0, "CONSTANT"),
                (537, 0.0, "CONSTANT"),
                (540, 1.1, "BEZIER"),
                (552, 2.6, "CONSTANT"),
                (FRAME_END, 2.6, "CONSTANT"),
            ],
        )

    # ------------------------------------------------------------------
    # 6. Timeline Markers (S01..S19) & S19 Fade-to-Black (f696..f714)
    # ------------------------------------------------------------------
    markers = bind_shot_timeline_markers(scene)
    fade_info = keyframe_fade_to_black(
        scene,
        fade_start=FADE_START_FRAME,
        fade_end=FADE_END_FRAME,
        frame_start=FRAME_START,
        frame_end=FRAME_END,
    )

    scene.frame_set(FRAME_START)
    cam_s01 = bpy.data.objects.get("Cam_S01")
    if cam_s01 is not None:
        scene.camera = cam_s01

    return {
        "fps": FPS,
        "frame_start": FRAME_START,
        "frame_end": FRAME_END,
        "total_frames": TOTAL_FRAMES,
        "duration_sec": DURATION_SEC,
        "markers": markers,
        "fade": fade_info,
    }
