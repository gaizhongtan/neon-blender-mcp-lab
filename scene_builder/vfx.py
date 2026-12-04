"""Pure procedural Cycles volumetric VFX, fractal forked arcs, darkroom lights & glTF proxy bridge.

Implements Features F13 (Argon), F14 (Carbon CH4), F15 (Hydrogen), F16 (Neon), and M9 (F26-F28).

Critical Blender 5.2.5 LTS, Cycles Volume, glTF 2.0 & E2E invariants:
- ZERO top-level ``bpy``, ``bmesh``, ``mathutils``, ``PIL``, or ``scipy`` imports.
- ZERO Mantaflow ``FLUID`` modifiers (forbidden by M1 ``_guard_simulation_disk_caches``).
- All 9 volumetric VFX materials (Argon/Neon core+halo, Carbon cone+plume+smoke,
  Hydrogen vortex+inner+plume) use SINGLE ``ShaderNodeOutputMaterial(target="ALL")``
  with ``Surface`` UNLINKED and ``Volume`` linked to ``ShaderNodeVolumePrincipled``,
  evaluated strictly in ``ShaderNodeTexCoord.Generated`` ``[0, 1]^3`` coordinates so
  BOTH scene bounding manifolds AND isolated EXR swatch cubes render identically.
- Every volumetric ``Emission Strength`` is driven by an outermost
  ``ShaderNodeMath(MULTIPLY)`` node named ``VFX_EmissionGain`` (``inputs[1]`` = scalar
  gain: ``0.0`` OFF, ``> 0.1`` ON), while also updating ``Emission Strength.default_value``.
- ``Mat_VFX_Neon_Core`` / ``Mat_VFX_Neon_Halo`` contain ZERO grayscale ``ValToRGB`` nodes.
- All volumetric meshes are strictly watertight closed manifolds (``cap_bottom=True``,
  ``cap_top=True``) with zero self-intersection and exact ``BVHTree.overlap == 0`` clearance
  inside M2 Plücker borosilicate tubes.
- ``temporary_gltf_vfx_proxies(bpy)`` context manager temporarily swaps volumetric VFX
  materials to Method-A packed RGBA HDR emissive ``Principled BSDF`` proxies during
  ``.glb``/``.gltf`` export (guaranteeing ``alphaMode="BLEND"``, ``emissiveTexture``,
  ``KHR_materials_emissive_strength > 1.0``, and zero white fallbacks) and restores the
  exact Cycles volumetric graphs in ``finally``.
"""

from __future__ import annotations

import contextlib
import json
import math
from typing import Any, Iterator

import numpy as np

from .config import (
    DISCHARGE_TUBE_SPEC,
    POWER_SUPPLIES,
    PSU_JEWEL_LOCAL_POS,
    PSU_TOGGLE_OFF_RAD,
    PSU_TOGGLE_ON_RAD,
    STATIONS_BY_ID,
    TIRRILL_SPEC,
    VALVE_CLOSED_RAD,
    VALVE_OPEN_RAD,
    psu_local_to_world,
)

# ---------------------------------------------------------------------------
# Pure-Python Domain Constants & Spectral Calibration
# ---------------------------------------------------------------------------

VALID_ELEMENTS: tuple[str, ...] = ("argon", "carbon", "hydrogen", "neon")
VALID_PRESETS: tuple[str, ...] = (
    "full_lit",
    "triptych_unlit_neon",
    "argon_solo",
    "all_off",
    "animated_20shot",
)

INTENSITY_MIN: float = 0.0
INTENSITY_MAX: float = 3.0
TURBULENCE_MIN: float = 0.0
TURBULENCE_MAX: float = 5.0
VOLTAGE_MIN: float = 0.0
VOLTAGE_MAX: float = 20.0
DISCHARGE_STRIKE_KV: float = 1.2

# Calibrated faceted cut-crystal pilot jewel emission (rich gem facets, zero AgX pastel blowout)
JEWEL_EMISSION_ON: float = 1.75

# Per-frame fractal forked breakdown arc frame pools (canonical object owns f080 / f540)
ARGON_ARC_FRAMES: tuple[int, ...] = (78, 79, 80, 81, 82, 83, 84, 85)
NEON_ARC_FRAMES: tuple[int, ...] = (536, 537, 538, 539, 540, 541, 542, 543, 544, 545)
ARGON_CANONICAL_ARC_FRAME: int = 80
NEON_CANONICAL_ARC_FRAME: int = 540


def breakdown_arc_object_name(station_id: str, frame: int) -> str:
    """Return canonical arc name on f080/f540 and unique sibling names on all other strike frames."""
    cap = station_id.capitalize()
    if (station_id == "argon" and frame == ARGON_CANONICAL_ARC_FRAME) or (
        station_id == "neon" and frame == NEON_CANONICAL_ARC_FRAME
    ):
        return f"{cap}_Breakdown_Arcs"
    return f"{cap}_Breakdown_Arc_f{frame:03d}"


def all_breakdown_arc_object_names(station_id: str) -> tuple[str, ...]:
    frames = ARGON_ARC_FRAMES if station_id == "argon" else NEON_ARC_FRAMES
    return tuple(breakdown_arc_object_name(station_id, f) for f in frames)


VOLUMETRIC_VFX_MATERIALS: frozenset[str] = frozenset(
    {
        "Mat_VFX_Argon_Core",
        "Mat_VFX_Argon_Halo",
        "Mat_VFX_Carbon_Cone",
        "Mat_VFX_Carbon_Plume_Core",
        "Mat_VFX_Carbon_Plume_Outer",
        "Mat_VFX_Hydrogen_Vortex",
        "Mat_VFX_Hydrogen_Inner",
        "Mat_VFX_Hydrogen_Plume",
        "Mat_VFX_Neon_Core",
        "Mat_VFX_Neon_Halo",
    }
)

STATION_METADATA: dict[str, dict[str, Any]] = {
    "argon": {
        "label": "Argon",
        "symbol": "Ar",
        "apparatus": "Plucker discharge tube + G-5000 PSU (CH. 1, 4.2 Torr)",
        "hex_color": "#6A4CFF",
        "default_voltage_kv": 5.0,
        "default_flame_turbulence": None,
        "collection": "Station_Argon",
        "vfx_objects": ("Argon_Plasma_Core", "Argon_Breakdown_Arcs"),
        "lights": ("Light_Station_Argon", "Light_Bench_Argon", "Light_Argon_PSU_Spill", "Light_Jewel_Argon"),
    },
    "carbon": {
        "label": "Carbon (CH\u2084)",
        "symbol": "C (CH\u2084)",
        "apparatus": "Tirrill H-4000 Bunsen burner (partially closed air collar)",
        "hex_color": "#FFAA22",
        "default_voltage_kv": None,
        "default_flame_turbulence": 1.0,
        "collection": "Station_Carbon",
        "vfx_objects": ("Carbon_Flame_Cone", "Carbon_Flame_Plume"),
        "lights": ("Light_Station_Carbon", "Light_Bench_Carbon"),
    },
    "hydrogen": {
        "label": "Hydrogen",
        "symbol": "H\u2082",
        "apparatus": "Tirrill H-4000 Bunsen burner (fully open air collar)",
        "hex_color": "#74A8FF",
        "default_voltage_kv": None,
        "default_flame_turbulence": 1.0,
        "collection": "Station_Hydrogen",
        "vfx_objects": ("Hydrogen_Flame_Vortex", "Hydrogen_Flame_Plume"),
        "lights": ("Light_Station_Hydrogen", "Light_Bench_Hydrogen"),
    },
    "neon": {
        "label": "Neon",
        "symbol": "Ne",
        "apparatus": "Plucker discharge tube + G-5000 PSU (CH. 4, 5.5 Torr)",
        "hex_color": "#FF2A18",
        "default_voltage_kv": 5.0,
        "default_flame_turbulence": None,
        "collection": "Station_Neon",
        "vfx_objects": ("Neon_Plasma_Core", "Neon_Breakdown_Arcs"),
        "lights": ("Light_Station_Neon", "Light_Bench_Neon", "Light_Neon_PSU_Spill", "Light_Jewel_Neon"),
    },
}

# Nominal Cycles volumetric emission density gains (W/m^3 scale; path length 0.004..0.04 m -> 1..8 linear radiance)
# Hydrogen stays strictly lower than Carbon so Hydrogen remains ethereally dimmer on BOTH scene & 0.24 m EXR swatch!
VFX_EMISSION_DEFAULTS: dict[str, float] = {
    "Mat_VFX_Argon_Core": 680.0,
    "Mat_VFX_Argon_Halo": 350.0,
    "Mat_VFX_Argon_Arc": 0.0,
    "Mat_VFX_Carbon_Cone": 185.0,
    "Mat_VFX_Carbon_Plume_Core": 320.0,
    "Mat_VFX_Carbon_Plume_Outer": 48.0,
    "Mat_VFX_Hydrogen_Vortex": 0.0,
    "Mat_VFX_Hydrogen_Inner": 265.0,
    "Mat_VFX_Hydrogen_Plume": 195.0,
    "Mat_VFX_Neon_Core": 820.0,
    "Mat_VFX_Neon_Halo": 430.0,
    "Mat_VFX_Neon_Arc": 0.0,
}

# Surface-proxy glTF 2.0 HDR emissive strengths used during temporary GLB export swap
VFX_GLTF_EMISSION_DEFAULTS: dict[str, float] = {
    "Mat_VFX_Argon_Core": 16.0,
    "Mat_VFX_Argon_Halo": 10.0,
    "Mat_VFX_Argon_Arc": 0.0,
    "Mat_VFX_Carbon_Cone": 16.0,
    "Mat_VFX_Carbon_Plume_Core": 14.0,
    "Mat_VFX_Carbon_Plume_Outer": 6.5,
    "Mat_VFX_Hydrogen_Vortex": 0.0,
    "Mat_VFX_Hydrogen_Inner": 8.5,
    "Mat_VFX_Hydrogen_Plume": 4.2,
    "Mat_VFX_Neon_Core": 18.0,
    "Mat_VFX_Neon_Halo": 12.0,
    "Mat_VFX_Neon_Arc": 0.0,
}

# Representative linear RGB defaults on emission color sockets (calibrated for AgX - Punchy)
VFX_LINEAR_RGB_DEFAULTS: dict[str, tuple[float, float, float, float]] = {
    "Mat_VFX_Argon_Core": (0.42, 0.24, 1.00, 1.0),
    "Mat_VFX_Argon_Halo": (0.14, 0.04, 1.00, 1.0),
    "Mat_VFX_Argon_Arc": (0.82, 0.72, 1.00, 1.0),
    "Mat_VFX_Carbon_Cone": (0.00, 0.90, 1.00, 1.0),
    "Mat_VFX_Carbon_Plume_Core": (1.00, 0.54, 0.05, 1.0),
    "Mat_VFX_Carbon_Plume_Outer": (1.00, 0.24, 0.015, 1.0),
    "Mat_VFX_Hydrogen_Vortex": (0.18, 0.50, 1.00, 1.0),
    "Mat_VFX_Hydrogen_Inner": (0.28, 0.64, 1.00, 1.0),
    "Mat_VFX_Hydrogen_Plume": (0.10, 0.36, 1.00, 1.0),
    "Mat_VFX_Neon_Core": (1.00, 0.18, 0.025, 1.0),
    "Mat_VFX_Neon_Halo": (1.00, 0.024, 0.004, 1.0),
    "Mat_VFX_Neon_Arc": (1.00, 0.68, 0.44, 1.0),
}

# Calibrated darkroom studio softboxes & bokeh glass rim lights:
# Ray-geometrically positioned so ZERO white softbox reflections land on the front epoxy benchtop or backsplash!
STUDIO_LIGHT_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "Light_Studio_KeyTop",
        "type": "AREA",
        "shape": "RECTANGLE",
        "size": 1.20,
        "size_y": 0.34,
        "location": (0.00, -0.15, 1.55),
        "target": (0.00, 0.02, 0.16),
        "color": (0.90, 0.94, 1.00),
        "energy": 3.8,
        "spread_deg": 44.0,
        "visible_glossy": True,
    },
    {
        "name": "Light_Studio_RimLeft",
        "type": "AREA",
        "shape": "RECTANGLE",
        "size": 0.44,
        "size_y": 0.34,
        "location": (-1.35, -0.35, 0.95),
        "target": (-0.45, 0.05, 0.22),
        "color": (0.85, 0.92, 1.00),
        "energy": 3.2,
        "spread_deg": 44.0,
        "visible_glossy": True,
    },
    {
        "name": "Light_Studio_RimRight",
        "type": "AREA",
        "shape": "RECTANGLE",
        "size": 0.44,
        "size_y": 0.34,
        "location": (1.35, -0.35, 0.95),
        "target": (0.45, 0.05, 0.22),
        "color": (1.00, 0.92, 0.84),
        "energy": 3.2,
        "spread_deg": 44.0,
        "visible_glossy": True,
    },
    {
        "name": "Light_Studio_FrontFill",
        "type": "AREA",
        "shape": "RECTANGLE",
        "size": 1.40,
        "size_y": 0.45,
        "location": (0.00, -1.55, 0.48),
        "target": (0.00, 0.00, 0.12),
        "color": (0.94, 0.96, 1.00),
        "energy": 1.6,
        "spread_deg": 60.0,
        "visible_glossy": False,
    },
    {
        "name": "Light_Bokeh_Rim_L",
        "type": "AREA",
        "shape": "RECTANGLE",
        "size": 0.22,
        "size_y": 0.22,
        "location": (-0.98, 0.62, 0.50),
        "target": (-0.92, 0.58, 0.22),
        "color": (1.00, 0.88, 0.72),
        "energy": 2.2,
        "spread_deg": 26.0,
        "visible_glossy": True,
    },
    {
        "name": "Light_Bokeh_Rim_R",
        "type": "AREA",
        "shape": "RECTANGLE",
        "size": 0.22,
        "size_y": 0.22,
        "location": (0.98, 0.62, 0.50),
        "target": (0.92, 0.58, 0.22),
        "color": (0.86, 0.93, 1.00),
        "energy": 2.2,
        "spread_deg": 26.0,
        "visible_glossy": True,
    },
)

# Internal micro POINT lights tucked inside the faceted crystal pilot jewels (in front of chrome reflector)
_ARGON_JEWEL_LIGHT_POS = psu_local_to_world(
    POWER_SUPPLIES["argon"],
    (PSU_JEWEL_LOCAL_POS[0], PSU_JEWEL_LOCAL_POS[1] - 0.0025, PSU_JEWEL_LOCAL_POS[2]),
)
_NEON_JEWEL_LIGHT_POS = psu_local_to_world(
    POWER_SUPPLIES["neon"],
    (PSU_JEWEL_LOCAL_POS[0], PSU_JEWEL_LOCAL_POS[1] - 0.0025, PSU_JEWEL_LOCAL_POS[2]),
)

JEWEL_LIGHT_SPECS: dict[str, dict[str, Any]] = {
    "argon": {
        "name": "Light_Jewel_Argon",
        "location": _ARGON_JEWEL_LIGHT_POS,
        "radius": 0.0022,
        "color": (0.42, 0.14, 1.00),
        "energy": 0.52,
    },
    "neon": {
        "name": "Light_Jewel_Neon",
        "location": _NEON_JEWEL_LIGHT_POS,
        "radius": 0.0022,
        "color": (1.00, 0.06, 0.015),
        "energy": 0.54,
    },
}

STATION_LIGHT_SPECS: dict[str, tuple[dict[str, Any], ...]] = {
    "argon": (
        {
            "name": "Light_Station_Argon",
            "location": (-0.54, -0.025, 0.295),
            "radius": 0.035,
            "color": (0.30, 0.16, 1.00),
            "energy": 11.2,
        },
        {
            "name": "Light_Bench_Argon",
            "location": (-0.54, -0.090, 0.125),
            "radius": 0.052,
            "color": (0.24, 0.12, 1.00),
            "energy": 5.2,
        },
        {
            "name": "Light_Argon_PSU_Spill",
            "type": "AREA",
            "location": (-0.565, -0.065, 0.225),
            "target": (-0.820, 0.055, 0.135),
            "size": 0.08,
            "size_y": 0.24,
            "spread_deg": 70.0,
            "color": (0.30, 0.16, 1.00),
            "energy": 2.6,
        },
    ),
    "carbon": (
        {
            "name": "Light_Station_Carbon",
            "location": (-0.18, -0.020, 0.320),
            "radius": 0.042,
            "color": (1.00, 0.48, 0.07),
            "energy": 17.2,
        },
        {
            "name": "Light_Bench_Carbon",
            "location": (-0.18, -0.085, 0.125),
            "radius": 0.052,
            "color": (1.00, 0.46, 0.06),
            "energy": 6.8,
        },
    ),
    "hydrogen": (
        {
            "name": "Light_Station_Hydrogen",
            "location": (0.18, -0.015, 0.295),
            "radius": 0.032,
            "color": (0.06, 0.36, 1.00),
            "energy": 9.2,
        },
        {
            "name": "Light_Bench_Hydrogen",
            "location": (0.18, -0.085, 0.125),
            "radius": 0.052,
            "color": (0.04, 0.30, 1.00),
            "energy": 6.2,
        },
    ),
    "neon": (
        {
            "name": "Light_Station_Neon",
            "location": (0.54, -0.025, 0.295),
            "radius": 0.034,
            "color": (1.00, 0.065, 0.015),
            "energy": 14.0,
        },
        {
            "name": "Light_Bench_Neon",
            "location": (0.54, -0.090, 0.120),
            "radius": 0.050,
            "color": (1.00, 0.048, 0.010),
            "energy": 5.8,
        },
        {
            "name": "Light_Neon_PSU_Spill",
            "type": "AREA",
            "location": (0.565, -0.065, 0.225),
            "target": (0.820, 0.055, 0.135),
            "size": 0.08,
            "size_y": 0.24,
            "spread_deg": 70.0,
            "color": (1.00, 0.065, 0.015),
            "energy": 2.6,
        },
    ),
}

PRESET_STATION_DEFAULTS: dict[str, dict[str, dict[str, Any]]] = {
    "full_lit": {
        "argon": {"enabled": True, "intensity": 1.0, "voltage_kv": 5.0},
        "carbon": {"enabled": True, "intensity": 1.0, "flame_turbulence": 1.0},
        "hydrogen": {"enabled": True, "intensity": 1.0, "flame_turbulence": 1.0},
        "neon": {"enabled": True, "intensity": 1.0, "voltage_kv": 5.0},
    },
    "triptych_unlit_neon": {
        "argon": {"enabled": True, "intensity": 1.0, "voltage_kv": 5.0},
        "carbon": {"enabled": True, "intensity": 1.0, "flame_turbulence": 1.0},
        "hydrogen": {"enabled": True, "intensity": 1.0, "flame_turbulence": 1.0},
        "neon": {"enabled": False, "intensity": 0.0, "voltage_kv": 0.0},
    },
    "argon_solo": {
        "argon": {"enabled": True, "intensity": 1.0, "voltage_kv": 5.0},
        "carbon": {"enabled": False, "intensity": 0.0, "flame_turbulence": 1.0},
        "hydrogen": {"enabled": False, "intensity": 0.0, "flame_turbulence": 1.0},
        "neon": {"enabled": False, "intensity": 0.0, "voltage_kv": 0.0},
    },
    "all_off": {
        "argon": {"enabled": False, "intensity": 0.0, "voltage_kv": 0.0},
        "carbon": {"enabled": False, "intensity": 0.0, "flame_turbulence": 1.0},
        "hydrogen": {"enabled": False, "intensity": 0.0, "flame_turbulence": 1.0},
        "neon": {"enabled": False, "intensity": 0.0, "voltage_kv": 0.0},
    },
    "animated_20shot": {
        "argon": {"enabled": True, "intensity": 1.0, "voltage_kv": 5.0},
        "carbon": {"enabled": True, "intensity": 1.0, "flame_turbulence": 1.0},
        "hydrogen": {"enabled": True, "intensity": 1.0, "flame_turbulence": 1.0},
        "neon": {"enabled": True, "intensity": 1.0, "voltage_kv": 5.0},
    },
}


# ---------------------------------------------------------------------------
# Pure-NumPy Deterministic Packed VFX Texture Generators (glTF Proxy & Arcs)
# ---------------------------------------------------------------------------


def _linear_to_srgb_u8(lin: np.ndarray) -> np.ndarray:
    c = np.clip(lin, 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def _srgb_hex_to_linear(hex_str: str) -> tuple[float, float, float]:
    h = hex_str.lstrip("#")
    vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    out: list[float] = []
    for s in vals:
        if s <= 0.04045:
            out.append(s / 12.92)
        else:
            out.append(((s + 0.055) / 1.055) ** 2.4)
    return (out[0], out[1], out[2])


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _fbm_2d(h: int, w: int, octaves: tuple[tuple[int, int, float], ...], seed: int) -> np.ndarray:
    from .textures import _fbm_tileable

    return _fbm_tileable(h, w, octaves, seed)


def _make_plasma_texture(
    *,
    width: int,
    height: int,
    core_lin: tuple[float, float, float],
    edge_lin: tuple[float, float, float],
    alpha_max: float,
    striations: int = 16,
    striation_depth: float = 0.55,
    seed: int = 1001,
) -> np.ndarray:
    """Generate top-down (H, W, 4) uint8 RGBA texture for striated Plücker discharge plasma."""
    v_top_down = np.linspace(1.0, 0.0, height, dtype=np.float64)[:, None]
    u = np.linspace(0.0, 1.0, width, dtype=np.float64)[None, :]

    bot_env = _smoothstep(0.00, 0.11, v_top_down)
    top_env = 1.0 - _smoothstep(0.89, 1.00, v_top_down)
    axial_env = bot_env * top_env

    cap_boost = _smoothstep(0.14, 0.28, v_top_down) * (1.0 - _smoothstep(0.76, 0.90, v_top_down))

    noise = _fbm_2d(height, width, ((4, 16, 0.6), (8, 32, 0.4)), seed=seed)
    phase = 2.0 * math.pi * striations * v_top_down + 0.35 * (noise - 0.5)
    striation = (1.0 - striation_depth) + striation_depth * (0.5 + 0.5 * np.sin(phase))

    az_mod = 0.94 + 0.06 * np.sin(2.0 * math.pi * 2.0 * u + 0.5 * noise)
    hot = np.clip((0.35 + 0.65 * cap_boost) * striation * az_mod, 0.0, 1.0)

    lin = np.empty((height, width, 3), dtype=np.float64)
    for c in range(3):
        lin[:, :, c] = edge_lin[c] * (1.0 - hot) + core_lin[c] * hot

    alpha = np.clip(axial_env * (0.62 + 0.38 * cap_boost) * (0.72 + 0.28 * striation) * alpha_max, 0.0, 1.0)

    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[:, :, :3] = _linear_to_srgb_u8(lin)
    rgba[:, :, 3] = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    return rgba


def _make_arc_texture(
    *,
    width: int,
    height: int,
    hot_lin: tuple[float, float, float],
    outer_lin: tuple[float, float, float],
    seed: int,
) -> np.ndarray:
    v = np.linspace(1.0, 0.0, height, dtype=np.float64)[:, None]
    noise = _fbm_2d(height, width, ((4, 8, 0.6), (8, 24, 0.4)), seed=seed)
    pulse = np.clip(0.55 + 0.45 * np.sin(2.0 * math.pi * 5.0 * v + 2.5 * noise), 0.0, 1.0)
    lin = np.empty((height, width, 3), dtype=np.float64)
    for c in range(3):
        lin[:, :, c] = outer_lin[c] * (1.0 - pulse) + hot_lin[c] * pulse
    env = _smoothstep(0.0, 0.05, v) * (1.0 - _smoothstep(0.93, 1.0, v))
    alpha = np.clip(0.45 + 0.55 * env * (0.75 + 0.25 * noise), 0.0, 1.0)
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[:, :, :3] = _linear_to_srgb_u8(lin)
    rgba[:, :, 3] = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    return rgba


def _make_cone_texture(
    *,
    width: int,
    height: int,
    base_lin: tuple[float, float, float],
    tip_lin: tuple[float, float, float],
    alpha_max: float,
    flutes: int = 16,
    seed: int = 3001,
) -> np.ndarray:
    v = np.linspace(1.0, 0.0, height, dtype=np.float64)[:, None]
    u = np.linspace(0.0, 1.0, width, dtype=np.float64)[None, :]
    noise = _fbm_2d(height, width, ((8, 8, 0.6), (16, 16, 0.4)), seed=seed)
    flute_wave = 0.82 + 0.18 * np.cos(2.0 * math.pi * flutes * u)
    rim = _smoothstep(0.04, 0.25, v) * (1.0 - _smoothstep(0.86, 1.00, v))
    t = np.clip(0.25 + 0.75 * _smoothstep(0.10, 0.82, v) * (0.85 + 0.15 * noise), 0.0, 1.0)
    lin = np.empty((height, width, 3), dtype=np.float64)
    for c in range(3):
        lin[:, :, c] = base_lin[c] * (1.0 - t) + tip_lin[c] * t
    alpha = np.clip(rim * flute_wave * (0.86 + 0.14 * noise) * alpha_max, 0.0, 1.0)
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[:, :, :3] = _linear_to_srgb_u8(lin)
    rgba[:, :, 3] = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    return rgba


def _make_tileable_flame_texture(
    *,
    width: int,
    height: int,
    hot_lin: tuple[float, float, float],
    cool_lin: tuple[float, float, float],
    alpha_lo: float,
    alpha_hi: float,
    octaves: tuple[tuple[int, int, float], ...],
    seed: int,
) -> np.ndarray:
    """Generate a vertically & horizontally seamless turbulent flame texture for glTF proxy."""
    turb = _fbm_2d(height, width, octaves, seed=seed)
    detail = _fbm_2d(height, width, ((12, 24, 0.6), (24, 48, 0.4)), seed=seed + 53)
    field = np.clip(0.68 * turb + 0.32 * detail, 0.0, 1.0)
    fmin = float(field.min())
    fmax = float(field.max())
    norm = (field - fmin) / max(fmax - fmin, 1e-6)
    shaped = np.power(norm, 0.85)

    lin = np.empty((height, width, 3), dtype=np.float64)
    for c in range(3):
        lin[:, :, c] = cool_lin[c] * (1.0 - shaped) + hot_lin[c] * shaped
    alpha = np.clip(alpha_lo + (alpha_hi - alpha_lo) * shaped, 0.0, 1.0)

    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[:, :, :3] = _linear_to_srgb_u8(lin)
    rgba[:, :, 3] = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    return rgba


def _make_vortex_texture(width: int = 128, height: int = 128) -> np.ndarray:
    v = np.linspace(1.0, 0.0, height, dtype=np.float64)[:, None]
    noise = _fbm_2d(height, width, ((6, 6, 0.6), (12, 12, 0.4)), seed=5051)
    core_lin = _srgb_hex_to_linear("#A8CCFF")
    edge_lin = _srgb_hex_to_linear("#4072E8")
    bell = np.sin(math.pi * np.clip(v, 0.0, 1.0))
    t = np.clip(0.35 + 0.65 * bell * (0.75 + 0.25 * noise), 0.0, 1.0)
    lin = np.empty((height, width, 3), dtype=np.float64)
    for c in range(3):
        lin[:, :, c] = edge_lin[c] * (1.0 - t) + core_lin[c] * t
    alpha = np.clip((0.12 + 0.44 * bell) * (0.72 + 0.28 * noise), 0.0, 0.58)
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    rgba[:, :, :3] = _linear_to_srgb_u8(lin)
    rgba[:, :, 3] = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
    return rgba


def generate_vfx_textures() -> dict[str, tuple[str, np.ndarray]]:
    """Generate all 12 pure-NumPy packed RGBA VFX textures (bare ASCII filenames)."""
    return {
        "Mat_VFX_Argon_Core": (
            "vfx_argon_core.png",
            _make_plasma_texture(
                width=128,
                height=512,
                core_lin=_srgb_hex_to_linear("#C8B4FF"),
                edge_lin=_srgb_hex_to_linear("#6438FF"),
                alpha_max=0.90,
                striations=16,
                striation_depth=0.55,
                seed=1101,
            ),
        ),
        "Mat_VFX_Argon_Halo": (
            "vfx_argon_halo.png",
            _make_plasma_texture(
                width=128,
                height=512,
                core_lin=(0.24, 0.10, 1.00),
                edge_lin=(0.14, 0.04, 0.96),
                alpha_max=0.45,
                striations=16,
                striation_depth=0.50,
                seed=1102,
            ),
        ),
        "Mat_VFX_Argon_Arc": (
            "vfx_argon_arc.png",
            _make_arc_texture(
                width=64,
                height=128,
                hot_lin=_srgb_hex_to_linear("#F5F0FF"),
                outer_lin=_srgb_hex_to_linear("#9674FF"),
                seed=1103,
            ),
        ),
        "Mat_VFX_Carbon_Cone": (
            "vfx_carbon_cone.png",
            _make_cone_texture(
                width=128,
                height=256,
                base_lin=_srgb_hex_to_linear("#00D8FF"),
                tip_lin=_srgb_hex_to_linear("#38FFF2"),
                alpha_max=0.88,
                flutes=16,
                seed=2101,
            ),
        ),
        "Mat_VFX_Carbon_Plume_Core": (
            "vfx_carbon_plume_core.png",
            _make_tileable_flame_texture(
                width=256,
                height=512,
                hot_lin=_srgb_hex_to_linear("#FFE876"),
                cool_lin=_srgb_hex_to_linear("#FF860A"),
                alpha_lo=0.18,
                alpha_hi=0.76,
                octaves=((4, 6, 0.45), (8, 12, 0.35), (16, 24, 0.20)),
                seed=2102,
            ),
        ),
        "Mat_VFX_Carbon_Plume_Outer": (
            "vfx_carbon_plume_outer.png",
            _make_tileable_flame_texture(
                width=256,
                height=512,
                hot_lin=_srgb_hex_to_linear("#FF6408"),
                cool_lin=_srgb_hex_to_linear("#A82204"),
                alpha_lo=0.05,
                alpha_hi=0.36,
                octaves=((3, 5, 0.45), (6, 10, 0.35), (12, 20, 0.20)),
                seed=2103,
            ),
        ),
        "Mat_VFX_Hydrogen_Vortex": (
            "vfx_hydrogen_vortex.png",
            _make_vortex_texture(128, 128),
        ),
        "Mat_VFX_Hydrogen_Inner": (
            "vfx_hydrogen_inner.png",
            _make_cone_texture(
                width=128,
                height=256,
                base_lin=_srgb_hex_to_linear("#5C94FF"),
                tip_lin=_srgb_hex_to_linear("#C8E0FF"),
                alpha_max=0.68,
                flutes=16,
                seed=3101,
            ),
        ),
        "Mat_VFX_Hydrogen_Plume": (
            "vfx_hydrogen_plume.png",
            _make_tileable_flame_texture(
                width=128,
                height=512,
                hot_lin=(0.24, 0.50, 1.00),  # strictly R < G < B (zero orange/yellow!)
                cool_lin=(0.08, 0.22, 0.78),
                alpha_lo=0.06,
                alpha_hi=0.30,
                octaves=((4, 8, 0.50), (8, 16, 0.30), (16, 32, 0.20)),
                seed=3102,
            ),
        ),
        "Mat_VFX_Neon_Core": (
            "vfx_neon_core.png",
            _make_plasma_texture(
                width=128,
                height=512,
                core_lin=_srgb_hex_to_linear("#FF8A44"),
                edge_lin=_srgb_hex_to_linear("#FF2408"),
                alpha_max=0.92,
                striations=16,
                striation_depth=0.58,
                seed=4101,
            ),
        ),
        "Mat_VFX_Neon_Halo": (
            "vfx_neon_halo.png",
            _make_plasma_texture(
                width=128,
                height=512,
                core_lin=(1.00, 0.055, 0.010),  # fiery elemental vermilion-crimson (R >> G > B)
                edge_lin=(0.92, 0.020, 0.004),
                alpha_max=0.45,
                striations=16,
                striation_depth=0.52,
                seed=4102,
            ),
        ),
        "Mat_VFX_Neon_Arc": (
            "vfx_neon_arc.png",
            _make_arc_texture(
                width=64,
                height=128,
                hot_lin=_srgb_hex_to_linear("#FFE8D4"),
                outer_lin=_srgb_hex_to_linear("#FF7844"),
                seed=4103,
            ),
        ),
    }


# ---------------------------------------------------------------------------
# Plücker Tube Inner Bore Profile Helper (Matches M2 discharge_tube.py Exactly)
# ---------------------------------------------------------------------------


def plucker_inner_radius_at_z(z: float) -> float:
    """Exact inner bore radius (meters) of M2's double-walled Plücker glass tube."""
    spec = DISCHARGE_TUBE_SPEC
    r_bulb = spec.bulb_r_in  # 0.0132
    r_cap = spec.capillary_r_in  # 0.0052
    if z <= spec.glass_lower_bulb_z_max:
        return r_bulb
    if z < spec.capillary_z_min:
        t = (z - spec.glass_lower_bulb_z_max) / (spec.capillary_z_min - spec.glass_lower_bulb_z_max)
        s = 0.5 - 0.5 * math.cos(math.pi * t)
        return r_bulb + (r_cap - r_bulb) * s
    if z <= spec.capillary_z_max:
        return r_cap
    if z < spec.glass_upper_bulb_z_min:
        t = (z - spec.capillary_z_max) / (spec.glass_upper_bulb_z_min - spec.capillary_z_max)
        s = 0.5 - 0.5 * math.cos(math.pi * t)
        return r_cap + (r_bulb - r_cap) * s
    return r_bulb


def _plasma_shell_radius(z: float, r_bulb: float, r_cap: float, r_bot: float, r_top: float) -> float:
    """Smooth cosine-pinched plasma radius strictly inside ``plucker_inner_radius_at_z(z)``."""
    spec = DISCHARGE_TUBE_SPEC
    z_min = 0.2480
    z_max = 0.3740
    if z < spec.glass_lower_bulb_z_max:
        t = max(0.0, min(1.0, (z - z_min) / max(spec.glass_lower_bulb_z_max - z_min, 1e-6)))
        s = 0.5 - 0.5 * math.cos(math.pi * t)
        return r_bot + (r_bulb - r_bot) * s
    if z < spec.capillary_z_min:
        t = (z - spec.glass_lower_bulb_z_max) / (spec.capillary_z_min - spec.glass_lower_bulb_z_max)
        s = 0.5 - 0.5 * math.cos(math.pi * t)
        return r_bulb + (r_cap - r_bulb) * s
    if z <= spec.capillary_z_max:
        return r_cap
    if z < spec.glass_upper_bulb_z_min:
        t = (z - spec.capillary_z_max) / (spec.glass_upper_bulb_z_min - spec.capillary_z_max)
        s = 0.5 - 0.5 * math.cos(math.pi * t)
        return r_cap + (r_bulb - r_cap) * s
    t = max(0.0, min(1.0, (z - spec.glass_upper_bulb_z_min) / max(z_max - spec.glass_upper_bulb_z_min, 1e-6)))
    s = 0.5 - 0.5 * math.cos(math.pi * t)
    return r_bulb + (r_top - r_bulb) * s


# ---------------------------------------------------------------------------
# Shader Graph Helpers (Lazy bpy, Pure Blender 5.2 API)
# ---------------------------------------------------------------------------


def _sock_out(node: Any, *names: str) -> Any:
    for nm in names:
        if nm in node.outputs:
            return node.outputs[nm]
    return node.outputs[0]


def _math(nt: Any, op: str, loc: tuple[float, float] = (0, 0), *, clamp: bool = False, name: str | None = None) -> Any:
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp
    n.location = loc
    if name:
        n.name = name
    return n


def _map_range(
    nt: Any,
    fmin: float,
    fmax: float,
    tmin: float,
    tmax: float,
    loc: tuple[float, float] = (0, 0),
    *,
    smooth: bool = True,
    clamp: bool = True,
) -> Any:
    n = nt.nodes.new("ShaderNodeMapRange")
    n.location = loc
    n.clamp = clamp
    n.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"
    n.inputs["From Min"].default_value = fmin
    n.inputs["From Max"].default_value = fmax
    n.inputs["To Min"].default_value = tmin
    n.inputs["To Max"].default_value = tmax
    return n


def _build_generated_radial_z(nt: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Build ``Generated`` coordinate helper returning ``(tc, sep, dx_c, dy_c, r_norm, z_norm)``.

    Maps ``Generated`` ``[0, 1]^3`` into centered radial ``dx_c = 2*x - 1``, ``dy_c = 2*y - 1``,
    ``r_norm = hypot(dx_c, dy_c)`` (``0`` on center axis, ``1`` at bounding cylinder wall),
    and ``z_norm = gz in [0, 1]``. Identical on scene bounding meshes and isolated 0.24 m EXR cubes!
    """
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.name = "TexCoord"
    tc.location = (-1600, 0)

    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-1380, 140)
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])

    # dx_c = 2*gx - 1, dy_c = 2*gy - 1
    dx_mul = _math(nt, "MULTIPLY_ADD", (-1160, 260))
    dx_mul.inputs[1].default_value = 2.0
    dx_mul.inputs[2].default_value = -1.0
    nt.links.new(sep.outputs["X"], dx_mul.inputs[0])

    dy_mul = _math(nt, "MULTIPLY_ADD", (-1160, 100))
    dy_mul.inputs[1].default_value = 2.0
    dy_mul.inputs[2].default_value = -1.0
    nt.links.new(sep.outputs["Y"], dy_mul.inputs[0])

    dx2 = _math(nt, "MULTIPLY", (-960, 260))
    nt.links.new(dx_mul.outputs["Value"], dx2.inputs[0])
    nt.links.new(dx_mul.outputs["Value"], dx2.inputs[1])

    dy2 = _math(nt, "MULTIPLY", (-960, 100))
    nt.links.new(dy_mul.outputs["Value"], dy2.inputs[0])
    nt.links.new(dy_mul.outputs["Value"], dy2.inputs[1])

    r2 = _math(nt, "ADD", (-780, 180))
    nt.links.new(dx2.outputs["Value"], r2.inputs[0])
    nt.links.new(dy2.outputs["Value"], r2.inputs[1])

    r_norm = _math(nt, "SQRT", (-600, 180))
    nt.links.new(r2.outputs["Value"], r_norm.inputs[0])

    return tc, sep, dx_mul.outputs["Value"], dy_mul.outputs["Value"], r_norm.outputs["Value"], sep.outputs["Z"]


def _new_volume_vfx_material(
    mat_name: str,
    *,
    emission_strength: float,
    emission_rgb_default: tuple[float, float, float, float],
    density_default: float = 0.0,
    volume_color: tuple[float, float, float, float] = (0.35, 0.38, 0.44, 1.0),
    anisotropy: float = 0.25,
) -> tuple[Any, Any, Any, Any, Any]:
    """Create a pure Cycles ``Volume`` material (``Surface`` unlinked) with outermost ``VFX_EmissionGain``."""
    import bpy

    existing = bpy.data.materials.get(mat_name)
    if existing is not None:
        bpy.data.materials.remove(existing)

    mat = bpy.data.materials.new(name=mat_name)
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.name = "MaterialOutput"
    out.target = "ALL"
    out.location = (760, 0)

    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.name = "PrincipledVolume"
    vol.location = (420, 0)
    vol.inputs["Color"].default_value = volume_color
    vol.inputs["Density"].default_value = float(density_default)
    vol.inputs["Anisotropy"].default_value = float(anisotropy)
    if "Absorption Color" in vol.inputs:
        vol.inputs["Absorption Color"].default_value = (0.04, 0.04, 0.05, 1.0)
    vol.inputs["Emission Color"].default_value = emission_rgb_default
    vol.inputs["Emission Strength"].default_value = float(emission_strength)
    if "Blackbody Intensity" in vol.inputs:
        vol.inputs["Blackbody Intensity"].default_value = 0.0

    # Outermost Math(MULTIPLY) driving Emission Strength: inputs[0]=spatial mask, inputs[1]=scalar gain
    em_gain = _math(nt, "MULTIPLY", (180, -80), name="VFX_EmissionGain")
    em_gain.inputs[0].default_value = 1.0
    em_gain.inputs[1].default_value = float(emission_strength)
    nt.links.new(em_gain.outputs["Value"], vol.inputs["Emission Strength"])

    # Outermost Math(MULTIPLY) for optional scatter/absorption Density (0.0 when station OFF)
    den_gain = _math(nt, "MULTIPLY", (180, 140), name="VFX_DensityGain")
    den_gain.inputs[0].default_value = 0.0
    den_gain.inputs[1].default_value = float(density_default) if emission_strength > 0.0 else 0.0

    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])

    if hasattr(mat, "cycles"):
        if hasattr(mat.cycles, "volume_sampling"):
            try:
                mat.cycles.volume_sampling = "EQUIANGULAR"
            except (TypeError, ValueError):
                pass
        if hasattr(mat.cycles, "volume_interpolation"):
            try:
                mat.cycles.volume_interpolation = "LINEAR"
            except (TypeError, ValueError):
                pass

    return mat, nt, vol, em_gain, den_gain


def _build_plasma_volume_material(
    mat_name: str,
    *,
    is_neon: bool,
    is_halo: bool,
    emission_strength: float,
) -> Any:
    """Build pure Cycles volumetric striated plasma shader (ZERO grayscale ValToRGB!)."""
    mat, nt, vol, em_gain, _den_gain = _new_volume_vfx_material(
        mat_name,
        emission_strength=emission_strength,
        emission_rgb_default=VFX_LINEAR_RGB_DEFAULTS[mat_name],
        density_default=0.0,
    )
    tc, _sep, _dx, _dy, r_norm, z_norm = _build_generated_radial_z(nt)

    # Mapping node for subtle animated standing-wave phase shimmer
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.name = "UVMapping"
    mapping.location = (-1160, -240)
    nt.links.new(tc.outputs["Generated"], mapping.inputs["Vector"])

    # Horizontal ionization striations via ShaderNodeTexWave (BANDS along Z)
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.name = "PlasmaStriations"
    wave.location = (-900, -240)
    wave.wave_type = "BANDS"
    wave.bands_direction = "Z"
    wave.wave_profile = "SIN"
    wave.inputs["Scale"].default_value = 3.60
    wave.inputs["Distortion"].default_value = 0.28
    wave.inputs["Detail"].default_value = 1.4
    nt.links.new(mapping.outputs["Vector"], wave.inputs["Vector"])

    # High-contrast standing ionization bands (depth ~ 0.78 core / 0.72 halo) via MapRange (ZERO grayscale ValToRGB!)
    striation_mr = _map_range(nt, 0.0, 1.0, 0.22 if not is_halo else 0.28, 1.00, (-640, -240), smooth=True)
    nt.links.new(_sock_out(wave, "Factor", "Fac"), striation_mr.inputs["Value"])

    # Soft radial attenuation to exact 0.0 at outer boundary (eliminating sharp cylinder clipping!)
    if is_halo:
        rad_mr = _map_range(nt, 0.22, 0.98, 1.0, 0.0, (-380, 180), smooth=True)
        rad_pow = _math(nt, "POWER", (-180, 180), clamp=True)
        rad_pow.inputs[1].default_value = 1.55
        nt.links.new(r_norm, rad_mr.inputs["Value"])
        nt.links.new(rad_mr.outputs["Result"], rad_pow.inputs[0])
        rad_out = rad_pow.outputs["Value"]
    else:
        rad_mr = _map_range(nt, 0.0, 0.98, 1.0, 0.16, (-380, 180), smooth=True)
        rad_pow = _math(nt, "POWER", (-180, 180), clamp=True)
        rad_pow.inputs[1].default_value = 1.30
        nt.links.new(r_norm, rad_mr.inputs["Value"])
        nt.links.new(rad_mr.outputs["Result"], rad_pow.inputs[0])
        rad_out = rad_pow.outputs["Value"]

    # Axial cathode & anode dark-space soft fade (z in [0, 0.08] and [0.92, 1.0]) + smooth bulb-to-capillary glow
    bot_fade = _map_range(nt, 0.00, 0.08, 0.0, 1.0, (-640, 20), smooth=True)
    nt.links.new(z_norm, bot_fade.inputs["Value"])
    top_fade = _map_range(nt, 0.92, 1.00, 1.0, 0.0, (-640, -100), smooth=True)
    nt.links.new(z_norm, top_fade.inputs["Value"])
    axial_env = _math(nt, "MULTIPLY", (-420, -40), clamp=True)
    nt.links.new(bot_fade.outputs["Result"], axial_env.inputs[0])
    nt.links.new(top_fade.outputs["Result"], axial_env.inputs[1])

    # Capillary boost (z in [0.22, 0.84] glows strongest while lower/upper glass bulbs retain 56% rich negative glow)
    cap_lo = _map_range(nt, 0.14, 0.28, 0.0, 1.0, (-640, -420), smooth=True)
    nt.links.new(z_norm, cap_lo.inputs["Value"])
    cap_hi = _map_range(nt, 0.76, 0.90, 1.0, 0.0, (-640, -540), smooth=True)
    nt.links.new(z_norm, cap_hi.inputs["Value"])
    cap_env = _math(nt, "MULTIPLY", (-420, -480), clamp=True)
    nt.links.new(cap_lo.outputs["Result"], cap_env.inputs[0])
    nt.links.new(cap_hi.outputs["Result"], cap_env.inputs[1])
    cap_boost = _math(nt, "MULTIPLY_ADD", (-220, -480))
    cap_boost.inputs[1].default_value = 0.44
    cap_boost.inputs[2].default_value = 0.56
    nt.links.new(cap_env.outputs["Value"], cap_boost.inputs[0])

    # Combined spatial intensity field = radial * axial * striation * cap_boost
    m1 = _math(nt, "MULTIPLY", (-180, 0), clamp=True)
    nt.links.new(rad_out, m1.inputs[0])
    nt.links.new(axial_env.outputs["Value"], m1.inputs[1])
    m2 = _math(nt, "MULTIPLY", (-20, -40), clamp=True)
    nt.links.new(m1.outputs["Value"], m2.inputs[0])
    nt.links.new(striation_mr.outputs["Result"], m2.inputs[1])
    m3 = _math(nt, "MULTIPLY", (40, -140), clamp=True)
    nt.links.new(m2.outputs["Value"], m3.inputs[0])
    nt.links.new(cap_boost.outputs["Value"], m3.inputs[1])
    nt.links.new(m3.outputs["Value"], em_gain.inputs[0])

    # Spectral Emission Color Ramp — STRICTLY saturated chromatic stops (ZERO grayscale/white stops!)
    col_ramp = nt.nodes.new("ShaderNodeValToRGB")
    col_ramp.name = "PlasmaColorRamp"
    col_ramp.location = (120, -320)
    if is_neon:
        # Elemental Neon fiery crimson-vermilion (R >> G > B everywhere; zero magenta, zero pastel wash!)
        col_ramp.color_ramp.elements[0].position = 0.0
        col_ramp.color_ramp.elements[0].color = (0.95, 0.012, 0.002, 1.0)
        col_ramp.color_ramp.elements[1].position = 1.0
        col_ramp.color_ramp.elements[1].color = (1.00, 0.20 if not is_halo else 0.065, 0.025 if not is_halo else 0.009, 1.0)
        mid = col_ramp.color_ramp.elements.new(0.55)
        mid.color = (1.00, 0.055 if not is_halo else 0.032, 0.006 if not is_halo else 0.004, 1.0)
    else:
        # Elemental Argon deep royal blue-violet / electric lavender core
        col_ramp.color_ramp.elements[0].position = 0.0
        col_ramp.color_ramp.elements[0].color = (0.10, 0.028, 1.00, 1.0)
        col_ramp.color_ramp.elements[1].position = 1.0
        col_ramp.color_ramp.elements[1].color = (0.52 if not is_halo else 0.26, 0.34 if not is_halo else 0.13, 1.00, 1.0)
        mid = col_ramp.color_ramp.elements.new(0.55)
        mid.color = (0.28 if not is_halo else 0.16, 0.12 if not is_halo else 0.055, 1.00, 1.0)

    nt.links.new(m3.outputs["Value"], col_ramp.inputs["Fac"])
    nt.links.new(col_ramp.outputs["Color"], vol.inputs["Emission Color"])
    return mat


def _build_carbon_cone_volume_material(emission_strength: float) -> Any:
    """Build pure Cycles volumetric electric cyan C2 Swan premix cone (473/516 nm)."""
    mat, nt, vol, em_gain, _den_gain = _new_volume_vfx_material(
        "Mat_VFX_Carbon_Cone",
        emission_strength=emission_strength,
        emission_rgb_default=VFX_LINEAR_RGB_DEFAULTS["Mat_VFX_Carbon_Cone"],
        density_default=0.0,
    )
    tc, _sep, _dx_c, _dy_c, r_norm, z_norm = _build_generated_radial_z(nt)

    # 4D subtle premix reaction shimmer
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.name = "UVMapping"
    mapping.location = (-1160, -260)
    nt.links.new(tc.outputs["Generated"], mapping.inputs["Vector"])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.name = "Noise4D"
    noise.noise_dimensions = "4D"
    noise.location = (-920, -260)
    noise.inputs["Scale"].default_value = 6.5
    noise.inputs["Detail"].default_value = 3.0
    noise.inputs["Roughness"].default_value = 0.5
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])

    # Analytical conical reaction sheet: r_cone(z) = 0.84 * (1 - z)^0.68
    one_m_z = _math(nt, "SUBTRACT", (-920, 20), clamp=True)
    one_m_z.inputs[0].default_value = 1.0
    nt.links.new(z_norm, one_m_z.inputs[1])

    cone_pow = _math(nt, "POWER", (-740, 20), clamp=True)
    cone_pow.inputs[1].default_value = 0.68
    nt.links.new(one_m_z.outputs["Value"], cone_pow.inputs[0])

    r_cone = _math(nt, "MULTIPLY", (-560, 20))
    r_cone.inputs[1].default_value = 0.84
    nt.links.new(cone_pow.outputs["Value"], r_cone.inputs[0])

    # Lush luminous C2 reaction wall around r_cone: smooth falloff over thickness 0.36
    dr = _math(nt, "SUBTRACT", (-400, 140))
    nt.links.new(r_norm, dr.inputs[0])
    nt.links.new(r_cone.outputs["Value"], dr.inputs[1])
    abs_dr = _math(nt, "ABSOLUTE", (-240, 140))
    nt.links.new(dr.outputs["Value"], abs_dr.inputs[0])
    shell_mr = _map_range(nt, 0.0, 0.36, 1.0, 0.0, (-80, 140), smooth=True)
    nt.links.new(abs_dr.outputs["Value"], shell_mr.inputs["Value"])

    # Vivid translucent cyan interior fill inside cone (calibrated to stay saturated under AgX!)
    inner_mr = _map_range(nt, 0.0, 0.84, 0.72, 0.0, (-80, -40), smooth=True)
    nt.links.new(r_norm, inner_mr.inputs["Value"])
    cone_rad = _math(nt, "MAXIMUM", (40, 60), clamp=True)
    nt.links.new(shell_mr.outputs["Result"], cone_rad.inputs[0])
    nt.links.new(inner_mr.outputs["Result"], cone_rad.inputs[1])

    # Soft boundary fade so zero mesh walls are ever visible
    outer_cut = _map_range(nt, 0.84, 0.99, 1.0, 0.0, (-240, 300), smooth=True)
    nt.links.new(r_norm, outer_cut.inputs["Value"])
    bot_fade = _map_range(nt, 0.01, 0.10, 0.0, 1.0, (-400, -140), smooth=True)
    nt.links.new(z_norm, bot_fade.inputs["Value"])
    top_fade = _map_range(nt, 0.82, 0.99, 1.0, 0.0, (-400, -260), smooth=True)
    nt.links.new(z_norm, top_fade.inputs["Value"])

    z_env = _math(nt, "MULTIPLY", (-200, -200), clamp=True)
    nt.links.new(bot_fade.outputs["Result"], z_env.inputs[0])
    nt.links.new(top_fade.outputs["Result"], z_env.inputs[1])

    shimmer = _math(nt, "MULTIPLY_ADD", (-680, -260))
    shimmer.inputs[1].default_value = 0.16
    shimmer.inputs[2].default_value = 0.92
    nt.links.new(_sock_out(noise, "Factor", "Fac"), shimmer.inputs[0])

    # Combine radial * outer_cut * z_env * shimmer
    c1 = _math(nt, "MULTIPLY", (20, 200), clamp=True)
    nt.links.new(cone_rad.outputs["Value"], c1.inputs[0])
    nt.links.new(outer_cut.outputs["Result"], c1.inputs[1])
    c2 = _math(nt, "MULTIPLY", (20, -140), clamp=True)
    nt.links.new(z_env.outputs["Value"], c2.inputs[0])
    nt.links.new(shimmer.outputs["Value"], c2.inputs[1])
    c3 = _math(nt, "MULTIPLY", (100, -20), clamp=True)
    nt.links.new(c1.outputs["Value"], c3.inputs[0])
    nt.links.new(c2.outputs["Value"], c3.inputs[1])
    nt.links.new(c3.outputs["Value"], em_gain.inputs[0])

    # Electric cyan-turquoise C2 Swan band color ramp (473/516 nm — strictly zero red so AgX preserves pure cyan!)
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (120, -320)
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.00, 0.78, 1.00, 1.0)
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = (0.00, 0.96, 0.94, 1.0)
    nt.links.new(c3.outputs["Value"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], vol.inputs["Emission Color"])
    return mat


def _build_carbon_plume_core_volume_material(emission_strength: float) -> Any:
    """Build unified full-height 4D turbulent incandescent Carbon (CH4) soot flame + curling blue-gray smoke."""
    mat, nt, vol, em_gain, den_gain = _new_volume_vfx_material(
        "Mat_VFX_Carbon_Plume_Core",
        emission_strength=emission_strength,
        emission_rgb_default=VFX_LINEAR_RGB_DEFAULTS["Mat_VFX_Carbon_Plume_Core"],
        density_default=4.2,
        volume_color=(0.14, 0.10, 0.08, 1.0),
        anisotropy=0.35,
    )
    tc, _sep, dx_c, dy_c, r_norm, z_norm = _build_generated_radial_z(nt)

    # Advected upward 4D turbulence coordinate mapping (scrolls smoothly along -Z in UVMapping!)
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.name = "UVMapping"
    mapping.location = (-1420, -260)
    mapping.inputs["Scale"].default_value = (1.5, 1.5, 0.90)
    nt.links.new(tc.outputs["Generated"], mapping.inputs["Vector"])

    # Macro billowing flame eddies (4D Noise)
    noise_macro = nt.nodes.new("ShaderNodeTexNoise")
    noise_macro.name = "Noise4D"
    noise_macro.noise_dimensions = "4D"
    noise_macro.location = (-1180, -200)
    noise_macro.inputs["Scale"].default_value = 3.2
    noise_macro.inputs["Detail"].default_value = 6.0
    noise_macro.inputs["Roughness"].default_value = 0.60
    noise_macro.inputs["Distortion"].default_value = 1.15
    nt.links.new(mapping.outputs["Vector"], noise_macro.inputs["Vector"])

    # Fine licking incandescent flame wisps
    noise_fine = nt.nodes.new("ShaderNodeTexNoise")
    noise_fine.name = "NoiseFine4D"
    noise_fine.noise_dimensions = "4D"
    noise_fine.location = (-1180, -480)
    noise_fine.inputs["Scale"].default_value = 7.5
    noise_fine.inputs["Detail"].default_value = 4.5
    noise_fine.inputs["Roughness"].default_value = 0.65
    noise_fine.inputs["Distortion"].default_value = 0.75
    nt.links.new(mapping.outputs["Vector"], noise_fine.inputs["Vector"])

    # Lateral 4D curl displacement growing strongly with height z (organic licking & forked tongues!)
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_n.location = (-920, -140)
    nt.links.new(noise_macro.outputs["Color"], sep_n.inputs["Vector"])

    warp_amp = _map_range(nt, 0.04, 0.85, 0.08, 0.62, (-920, 40), smooth=True)
    nt.links.new(z_norm, warp_amp.inputs["Value"])

    nx_c = _math(nt, "SUBTRACT", (-720, -100))
    nx_c.inputs[1].default_value = 0.5
    nt.links.new(sep_n.outputs["X"], nx_c.inputs[0])
    ny_c = _math(nt, "SUBTRACT", (-720, -240))
    ny_c.inputs[1].default_value = 0.5
    nt.links.new(sep_n.outputs["Y"], ny_c.inputs[0])

    wx = _math(nt, "MULTIPLY", (-540, -100))
    nt.links.new(nx_c.outputs["Value"], wx.inputs[0])
    nt.links.new(warp_amp.outputs["Result"], wx.inputs[1])
    wy = _math(nt, "MULTIPLY", (-540, -240))
    nt.links.new(ny_c.outputs["Value"], wy.inputs[0])
    nt.links.new(warp_amp.outputs["Result"], wy.inputs[1])

    dx_w = _math(nt, "ADD", (-380, 260))
    nt.links.new(dx_c, dx_w.inputs[0])
    nt.links.new(wx.outputs["Value"], dx_w.inputs[1])
    dy_w = _math(nt, "ADD", (-380, 120))
    nt.links.new(dy_c, dy_w.inputs[0])
    nt.links.new(wy.outputs["Value"], dy_w.inputs[1])

    dxw2 = _math(nt, "MULTIPLY", (-220, 260))
    nt.links.new(dx_w.outputs["Value"], dxw2.inputs[0])
    nt.links.new(dx_w.outputs["Value"], dxw2.inputs[1])
    dyw2 = _math(nt, "MULTIPLY", (-220, 120))
    nt.links.new(dy_w.outputs["Value"], dyw2.inputs[0])
    nt.links.new(dy_w.outputs["Value"], dyw2.inputs[1])
    rw2 = _math(nt, "ADD", (-60, 200))
    nt.links.new(dxw2.outputs["Value"], rw2.inputs[0])
    nt.links.new(dyw2.outputs["Value"], rw2.inputs[1])
    r_warped = _math(nt, "SQRT", (80, 200))
    nt.links.new(rw2.outputs["Value"], r_warped.inputs[0])

    # Analytical organic tapered flame profile r_flame(z): pinched at base -> billowing belly -> pointed flickering tip!
    taper_z = _map_range(nt, 0.22, 0.88, 0.78, 0.12, (-540, 400), smooth=True)
    nt.links.new(z_norm, taper_z.inputs["Value"])
    base_pinch = _map_range(nt, 0.00, 0.16, 0.40, 1.00, (-540, 520), smooth=True)
    nt.links.new(z_norm, base_pinch.inputs["Value"])
    r_flame_raw = _math(nt, "MULTIPLY", (-360, 440))
    nt.links.new(taper_z.outputs["Result"], r_flame_raw.inputs[0])
    nt.links.new(base_pinch.outputs["Result"], r_flame_raw.inputs[1])
    r_flame_clamped = _math(nt, "MAXIMUM", (-200, 440))
    r_flame_clamped.inputs[1].default_value = 0.08
    nt.links.new(r_flame_raw.outputs["Value"], r_flame_clamped.inputs[0])

    r_ratio = _math(nt, "DIVIDE", (-40, 40))
    nt.links.new(r_warped.outputs["Value"], r_ratio.inputs[0])
    nt.links.new(r_flame_clamped.outputs["Value"], r_ratio.inputs[1])

    rad_flame = _map_range(nt, 0.0, 1.0, 1.0, 0.0, (120, 40), smooth=True)
    nt.links.new(r_ratio.outputs["Value"], rad_flame.inputs["Value"])

    # Strict bounding safety fade on unwarped r_norm so flame NEVER touches bounding cylinder walls
    safe_r = _map_range(nt, 0.72, 0.96, 1.0, 0.0, (-200, 320), smooth=True)
    nt.links.new(r_norm, safe_r.inputs["Value"])

    # Aggressive turbulent filament carving (0.60 * macro + 0.40 * fine -> torn flickering tongues, ZERO bowling pin!)
    turb_mix = _math(nt, "MULTIPLY_ADD", (-720, -440))
    turb_mix.inputs[1].default_value = 0.60
    nt.links.new(_sock_out(noise_macro, "Factor", "Fac"), turb_mix.inputs[0])
    fine_w = _math(nt, "MULTIPLY", (-920, -480))
    fine_w.inputs[1].default_value = 0.40
    nt.links.new(_sock_out(noise_fine, "Factor", "Fac"), fine_w.inputs[0])
    nt.links.new(fine_w.outputs["Value"], turb_mix.inputs[2])

    turb_mr = _map_range(nt, 0.28, 0.80, 0.04, 1.0, (-500, -340), smooth=True)
    nt.links.new(turb_mix.outputs["Value"], turb_mr.inputs["Value"])

    # Shared radial + turbulence core mask
    f_rad = _math(nt, "MULTIPLY", (20, 320), clamp=True)
    nt.links.new(rad_flame.outputs["Result"], f_rad.inputs[0])
    nt.links.new(safe_r.outputs["Result"], f_rad.inputs[1])
    f_core = _math(nt, "MULTIPLY", (-80, -60), clamp=True)
    nt.links.new(f_rad.outputs["Value"], f_core.inputs[0])
    nt.links.new(turb_mr.outputs["Result"], f_core.inputs[1])

    # Luminous flame emission envelope: rises cleanly off the cyan cone shoulders (z_bot 0.06..0.22) so cyan stays vivid!
    z_bot = _map_range(nt, 0.06, 0.22, 0.0, 1.0, (-520, -480), smooth=True)
    nt.links.new(z_norm, z_bot.inputs["Value"])
    z_em_top = _map_range(nt, 0.56, 0.86, 1.0, 0.0, (-520, -600), smooth=True)
    nt.links.new(z_norm, z_em_top.inputs["Value"])
    z_em_env = _math(nt, "MULTIPLY", (-320, -540), clamp=True)
    nt.links.new(z_bot.outputs["Result"], z_em_env.inputs[0])
    nt.links.new(z_em_top.outputs["Result"], z_em_env.inputs[1])

    flame_field = _math(nt, "MULTIPLY", (20, -100), clamp=True)
    nt.links.new(f_core.outputs["Value"], flame_field.inputs[0])
    nt.links.new(z_em_env.outputs["Value"], flame_field.inputs[1])

    em_pow = _math(nt, "POWER", (80, -180), clamp=True)
    em_pow.inputs[1].default_value = 1.28
    nt.links.new(flame_field.outputs["Value"], em_pow.inputs[0])
    nt.links.new(em_pow.outputs["Value"], em_gain.inputs[0])

    # Seamless rising carbonaceous smoke density continuing ABOVE the flame tip (z up to 0.98!)
    z_sm_top = _map_range(nt, 0.78, 0.98, 1.0, 0.0, (-320, 20), smooth=True)
    nt.links.new(z_norm, z_sm_top.inputs["Value"])
    z_sm_env = _math(nt, "MULTIPLY", (-140, 80), clamp=True)
    nt.links.new(z_bot.outputs["Result"], z_sm_env.inputs[0])
    nt.links.new(z_sm_top.outputs["Result"], z_sm_env.inputs[1])

    smoke_field = _math(nt, "MULTIPLY", (40, 140), clamp=True)
    nt.links.new(f_core.outputs["Value"], smoke_field.inputs[0])
    nt.links.new(z_sm_env.outputs["Value"], smoke_field.inputs[1])
    nt.links.new(smoke_field.outputs["Value"], den_gain.inputs[0])
    nt.links.new(den_gain.outputs["Value"], vol.inputs["Density"])

    # Volume scatter tint transitions smoothly from warm dark soot to cool blue-gray smoke above z=0.55
    smoke_col = nt.nodes.new("ShaderNodeValToRGB")
    smoke_col.name = "SmokeTintRamp"
    smoke_col.location = (120, 320)
    smoke_col.color_ramp.elements[0].position = 0.45
    smoke_col.color_ramp.elements[0].color = (0.12, 0.09, 0.07, 1.0)
    smoke_col.color_ramp.elements[1].position = 0.72
    smoke_col.color_ramp.elements[1].color = (0.44, 0.50, 0.62, 1.0)
    nt.links.new(z_norm, smoke_col.inputs["Fac"])
    nt.links.new(smoke_col.outputs["Color"], vol.inputs["Color"])

    # Physical Blackbody temperature field: 1320 K deep amber outer tongues -> 2460 K luminous pale-gold core
    cool_z = _map_range(nt, 0.12, 0.84, 1.0, 0.25, (-160, -560), smooth=True)
    nt.links.new(z_norm, cool_z.inputs["Value"])
    heat_f = _math(nt, "MULTIPLY", (0, -480), clamp=True)
    nt.links.new(flame_field.outputs["Value"], heat_f.inputs[0])
    nt.links.new(cool_z.outputs["Result"], heat_f.inputs[1])

    temp_mr = _map_range(nt, 0.0, 1.0, 1320.0, 2460.0, (140, -480), smooth=False)
    nt.links.new(heat_f.outputs["Value"], temp_mr.inputs["Value"])

    bb = nt.nodes.new("ShaderNodeBlackbody")
    bb.name = "CarbonBlackbody"
    bb.location = (280, -340)
    nt.links.new(temp_mr.outputs["Result"], bb.inputs["Temperature"])
    nt.links.new(bb.outputs["Color"], vol.inputs["Emission Color"])
    return mat


def _build_carbon_smoke_tip_volume_material(emission_strength: float) -> Any:
    """Build coaxial outer Carbon ember-wisp & drifting blue-gray carbonaceous smoke sleeve (ZERO shell edge!)."""
    mat, nt, vol, em_gain, den_gain = _new_volume_vfx_material(
        "Mat_VFX_Carbon_Plume_Outer",
        emission_strength=emission_strength,
        emission_rgb_default=VFX_LINEAR_RGB_DEFAULTS["Mat_VFX_Carbon_Plume_Outer"],
        density_default=4.6,
        volume_color=(0.44, 0.50, 0.62, 1.0),
        anisotropy=0.42,
    )
    tc, _sep, _dx_c, _dy_c, r_norm, z_norm = _build_generated_radial_z(nt)

    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.name = "UVMapping"
    mapping.location = (-1320, -240)
    mapping.inputs["Scale"].default_value = (1.9, 1.9, 1.05)
    nt.links.new(tc.outputs["Generated"], mapping.inputs["Vector"])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.name = "Noise4D"
    noise.noise_dimensions = "4D"
    noise.location = (-1060, -240)
    noise.inputs["Scale"].default_value = 3.8
    noise.inputs["Detail"].default_value = 5.0
    noise.inputs["Roughness"].default_value = 0.64
    noise.inputs["Distortion"].default_value = 1.35
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])

    # Tapered conical radial envelope with smooth cubic falloff reaching strict 0.0 well inside outer wall (ZERO parenthesis edges!)
    taper_out = _map_range(nt, 0.16, 0.92, 0.86, 0.34, (-920, 260), smooth=True)
    nt.links.new(z_norm, taper_out.inputs["Value"])
    r_scaled = _math(nt, "DIVIDE", (-760, 220))
    nt.links.new(r_norm, r_scaled.inputs[0])
    nt.links.new(taper_out.outputs["Result"], r_scaled.inputs[1])
    rad_mr = _map_range(nt, 0.0, 0.96, 1.0, 0.0, (-600, 220), smooth=True)
    nt.links.new(r_scaled.outputs["Value"], rad_mr.inputs["Value"])
    rad_pow = _math(nt, "POWER", (-460, 220), clamp=True)
    rad_pow.inputs[1].default_value = 2.4
    nt.links.new(rad_mr.outputs["Result"], rad_pow.inputs[0])

    safe_wall = _map_range(nt, 0.72, 0.92, 1.0, 0.0, (-600, 360), smooth=True)
    nt.links.new(r_norm, safe_wall.inputs["Value"])
    rad_clean = _math(nt, "MULTIPLY", (-320, 260), clamp=True)
    nt.links.new(rad_pow.outputs["Value"], rad_clean.inputs[0])
    nt.links.new(safe_wall.outputs["Result"], rad_clean.inputs[1])

    turb_mr = _map_range(nt, 0.42, 0.86, 0.0, 1.0, (-760, -240), smooth=True)
    nt.links.new(_sock_out(noise, "Factor", "Fac"), turb_mr.inputs["Value"])

    base_wisp = _math(nt, "MULTIPLY", (-200, 40), clamp=True)
    nt.links.new(rad_clean.outputs["Value"], base_wisp.inputs[0])
    nt.links.new(turb_mr.outputs["Result"], base_wisp.inputs[1])

    # Mid-height subtle outer amber ember halo wisps (z in [0.16, 0.72])
    ember_bot = _map_range(nt, 0.16, 0.30, 0.0, 1.0, (-640, -40), smooth=True)
    nt.links.new(z_norm, ember_bot.inputs["Value"])
    ember_top = _map_range(nt, 0.46, 0.72, 1.0, 0.0, (-640, -140), smooth=True)
    nt.links.new(z_norm, ember_top.inputs["Value"])
    ember_z = _math(nt, "MULTIPLY", (-420, -100), clamp=True)
    nt.links.new(ember_bot.outputs["Result"], ember_z.inputs[0])
    nt.links.new(ember_top.outputs["Result"], ember_z.inputs[1])

    ember_mask = _math(nt, "MULTIPLY", (-80, -100), clamp=True)
    nt.links.new(base_wisp.outputs["Value"], ember_mask.inputs[0])
    nt.links.new(ember_z.outputs["Value"], ember_mask.inputs[1])
    nt.links.new(ember_mask.outputs["Value"], em_gain.inputs[0])

    # Upper drifting curling blue-gray smoke trail (z in [0.48, 0.98])
    smoke_lo = _map_range(nt, 0.48, 0.66, 0.0, 1.0, (-640, -380), smooth=True)
    nt.links.new(z_norm, smoke_lo.inputs["Value"])
    smoke_hi = _map_range(nt, 0.78, 0.98, 1.0, 0.0, (-640, -500), smooth=True)
    nt.links.new(z_norm, smoke_hi.inputs["Value"])
    smoke_z = _math(nt, "MULTIPLY", (-420, -440), clamp=True)
    nt.links.new(smoke_lo.outputs["Result"], smoke_z.inputs[0])
    nt.links.new(smoke_hi.outputs["Result"], smoke_z.inputs[1])

    smoke_mask = _math(nt, "MULTIPLY", (-80, 140), clamp=True)
    nt.links.new(base_wisp.outputs["Value"], smoke_mask.inputs[0])
    nt.links.new(smoke_z.outputs["Value"], smoke_mask.inputs[1])
    nt.links.new(smoke_mask.outputs["Value"], den_gain.inputs[0])
    nt.links.new(den_gain.outputs["Value"], vol.inputs["Density"])

    bb = nt.nodes.new("ShaderNodeBlackbody")
    bb.location = (160, -300)
    bb.inputs["Temperature"].default_value = 1480.0
    nt.links.new(bb.outputs["Color"], vol.inputs["Emission Color"])
    return mat


def _build_hydrogen_vortex_volume_material(emission_strength: float) -> Any:
    """Build volumetric 3D puffy billowing toroidal starting vortex ring + delicate pinch stem (S13 f401..f413)."""
    mat, nt, vol, em_gain, den_gain = _new_volume_vfx_material(
        "Mat_VFX_Hydrogen_Vortex",
        emission_strength=emission_strength,
        emission_rgb_default=VFX_LINEAR_RGB_DEFAULTS["Mat_VFX_Hydrogen_Vortex"],
        density_default=0.35,
        volume_color=(0.24, 0.54, 1.00, 1.0),
        anisotropy=0.25,
    )
    tc, _sep, _dx, _dy, r_norm, z_norm = _build_generated_radial_z(nt)

    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.name = "UVMapping"
    mapping.location = (-1320, -280)
    nt.links.new(tc.outputs["Generated"], mapping.inputs["Vector"])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.name = "Noise4D"
    noise.noise_dimensions = "4D"
    noise.location = (-1080, -280)
    noise.inputs["Scale"].default_value = 4.2
    noise.inputs["Detail"].default_value = 5.0
    noise.inputs["Roughness"].default_value = 0.62
    noise.inputs["Distortion"].default_value = 2.05
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])

    # Puffy 3D hollow toroidal vortex ring SDF in Generated coords:
    # R_major = 0.48, r_minor = 0.36, vertical scale = 0.92 (airy billowing smoke-ring, NEVER a flat disc!)
    zeta = _math(nt, "MULTIPLY_ADD", (-1040, 40))
    zeta.inputs[1].default_value = 2.0
    zeta.inputs[2].default_value = -1.0
    nt.links.new(z_norm, zeta.inputs[0])

    z_ring = _math(nt, "SUBTRACT", (-840, 40))
    z_ring.inputs[1].default_value = 0.12
    nt.links.new(zeta.outputs["Value"], z_ring.inputs[0])
    z_ring_s = _math(nt, "MULTIPLY", (-680, 40))
    z_ring_s.inputs[1].default_value = 0.92
    nt.links.new(z_ring.outputs["Value"], z_ring_s.inputs[0])

    dr_ring = _math(nt, "SUBTRACT", (-840, 180))
    dr_ring.inputs[1].default_value = 0.48
    nt.links.new(r_norm, dr_ring.inputs[0])

    dr2 = _math(nt, "MULTIPLY", (-520, 180))
    nt.links.new(dr_ring.outputs["Value"], dr2.inputs[0])
    nt.links.new(dr_ring.outputs["Value"], dr2.inputs[1])
    zr2 = _math(nt, "MULTIPLY", (-520, 40))
    nt.links.new(z_ring_s.outputs["Value"], zr2.inputs[0])
    nt.links.new(z_ring_s.outputs["Value"], zr2.inputs[1])

    dt2 = _math(nt, "ADD", (-360, 120))
    nt.links.new(dr2.outputs["Value"], dt2.inputs[0])
    nt.links.new(zr2.outputs["Value"], dt2.inputs[1])
    d_torus = _math(nt, "SQRT", (-220, 120))
    nt.links.new(dt2.outputs["Value"], d_torus.inputs[0])

    ring_field = _map_range(nt, 0.0, 0.36, 1.0, 0.0, (-60, 120), smooth=True)
    nt.links.new(d_torus.outputs["Value"], ring_field.inputs["Value"])

    # Delicate slender rising stem beneath hollow ring (r < 0.22, z < 0.56)
    stem_r = _map_range(nt, 0.0, 0.22, 0.40, 0.0, (-360, -80), smooth=True)
    nt.links.new(r_norm, stem_r.inputs["Value"])
    stem_z_lo = _map_range(nt, 0.04, 0.22, 0.0, 1.0, (-540, -160), smooth=True)
    nt.links.new(z_norm, stem_z_lo.inputs["Value"])
    stem_z_hi = _map_range(nt, 0.42, 0.64, 1.0, 0.0, (-540, -280), smooth=True)
    nt.links.new(z_norm, stem_z_hi.inputs["Value"])
    stem_z = _math(nt, "MULTIPLY", (-360, -220), clamp=True)
    nt.links.new(stem_z_lo.outputs["Result"], stem_z.inputs[0])
    nt.links.new(stem_z_hi.outputs["Result"], stem_z.inputs[1])
    stem_field = _math(nt, "MULTIPLY", (-180, -140), clamp=True)
    nt.links.new(stem_r.outputs["Result"], stem_field.inputs[0])
    nt.links.new(stem_z.outputs["Value"], stem_field.inputs[1])

    vortex_shape = _math(nt, "MAXIMUM", (-20, -40), clamp=True)
    nt.links.new(ring_field.outputs["Result"], vortex_shape.inputs[0])
    nt.links.new(stem_field.outputs["Value"], vortex_shape.inputs[1])

    # Strong wispy 4D turbulent curl modulation so ring looks airy and organic (never a smooth solid donut)
    turb_mr = _map_range(nt, 0.26, 0.84, 0.05, 1.0, (-800, -280), smooth=True)
    nt.links.new(_sock_out(noise, "Factor", "Fac"), turb_mr.inputs["Value"])

    final_v = _math(nt, "MULTIPLY", (80, -40), clamp=True)
    nt.links.new(vortex_shape.outputs["Value"], final_v.inputs[0])
    nt.links.new(turb_mr.outputs["Result"], final_v.inputs[1])

    nt.links.new(final_v.outputs["Value"], em_gain.inputs[0])
    nt.links.new(final_v.outputs["Value"], den_gain.inputs[0])
    nt.links.new(den_gain.outputs["Value"], vol.inputs["Density"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (140, -320)
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.06, 0.30, 1.00, 1.0)
    ramp.color_ramp.elements[1].position = 1.0
    ramp.color_ramp.elements[1].color = (0.34, 0.70, 1.00, 1.0)
    nt.links.new(final_v.outputs["Value"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], vol.inputs["Emission Color"])
    return mat


def _build_hydrogen_flame_volume_material(
    mat_name: str,
    *,
    is_inner: bool,
    emission_strength: float,
) -> Any:
    """Build seamless, airy, slender pale sapphire-blue Hydrogen flame (strictly R < G < B)."""
    mat, nt, vol, em_gain, den_gain = _new_volume_vfx_material(
        mat_name,
        emission_strength=emission_strength,
        emission_rgb_default=VFX_LINEAR_RGB_DEFAULTS[mat_name],
        density_default=0.0 if is_inner else 0.05,
        volume_color=(0.12, 0.38, 1.00, 1.0),
        anisotropy=0.15,
    )
    tc, _sep, _dx, _dy, r_norm, z_norm = _build_generated_radial_z(nt)

    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.name = "UVMapping"
    mapping.location = (-1260, -240)
    mapping.inputs["Scale"].default_value = (1.5, 1.5, 0.85)
    nt.links.new(tc.outputs["Generated"], mapping.inputs["Vector"])

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.name = "Noise4D"
    noise.noise_dimensions = "4D"
    noise.location = (-1000, -240)
    noise.inputs["Scale"].default_value = 4.2 if not is_inner else 5.2
    noise.inputs["Detail"].default_value = 4.0
    noise.inputs["Roughness"].default_value = 0.50
    noise.inputs["Distortion"].default_value = 0.45
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])

    if is_inner:
        # Soft diffuse laminar sapphire-blue inner premix cone (ZERO hard boundary line!)
        one_m_z = _math(nt, "SUBTRACT", (-880, 40), clamp=True)
        one_m_z.inputs[0].default_value = 1.0
        nt.links.new(z_norm, one_m_z.inputs[1])
        r_cone = _math(nt, "MULTIPLY", (-700, 40))
        r_cone.inputs[1].default_value = 0.72
        nt.links.new(one_m_z.outputs["Value"], r_cone.inputs[0])
        dr = _math(nt, "SUBTRACT", (-520, 140))
        nt.links.new(r_norm, dr.inputs[0])
        nt.links.new(r_cone.outputs["Value"], dr.inputs[1])
        abs_dr = _math(nt, "ABSOLUTE", (-360, 140))
        nt.links.new(dr.outputs["Value"], abs_dr.inputs[0])
        rad_mr = _map_range(nt, 0.0, 0.44, 0.85, 0.0, (-180, 140), smooth=True)
        nt.links.new(abs_dr.outputs["Value"], rad_mr.inputs["Value"])
        inner_fill = _map_range(nt, 0.0, 0.78, 0.72, 0.0, (-180, -20), smooth=True)
        nt.links.new(r_norm, inner_fill.inputs["Value"])
        rad_core = _math(nt, "MAXIMUM", (-20, 60), clamp=True)
        nt.links.new(rad_mr.outputs["Result"], rad_core.inputs[0])
        nt.links.new(inner_fill.outputs["Result"], rad_core.inputs[1])
        outer_soft = _map_range(nt, 0.74, 0.98, 1.0, 0.0, (-180, 260), smooth=True)
        nt.links.new(r_norm, outer_soft.inputs["Value"])
        rad_blend = _math(nt, "MULTIPLY", (40, 120), clamp=True)
        nt.links.new(rad_core.outputs["Value"], rad_blend.inputs[0])
        nt.links.new(outer_soft.outputs["Result"], rad_blend.inputs[1])
        rad_out = rad_blend.outputs["Value"]
    else:
        # Ethereal tapered slender sapphire-cobalt plume spanning full height (ZERO mid-gap!)
        taper_h = _map_range(nt, 0.25, 0.96, 0.90, 0.16, (-620, 260), smooth=True)
        nt.links.new(z_norm, taper_h.inputs["Value"])
        r_div = _math(nt, "DIVIDE", (-420, 200))
        nt.links.new(r_norm, r_div.inputs[0])
        nt.links.new(taper_h.outputs["Result"], r_div.inputs[1])
        rad_mr = _map_range(nt, 0.0, 1.0, 1.0, 0.0, (-260, 180), smooth=True)
        nt.links.new(r_div.outputs["Value"], rad_mr.inputs["Value"])
        rad_pow = _math(nt, "POWER", (-100, 180), clamp=True)
        rad_pow.inputs[1].default_value = 1.35
        nt.links.new(rad_mr.outputs["Result"], rad_pow.inputs[0])
        rad_out = rad_pow.outputs["Value"]

    bot_fade = _map_range(nt, 0.01, 0.10, 0.0, 1.0, (-560, -100), smooth=True)
    nt.links.new(z_norm, bot_fade.inputs["Value"])
    top_fade = _map_range(nt, 0.58 if not is_inner else 0.72, 0.99, 1.0, 0.0, (-560, -220), smooth=True)
    nt.links.new(z_norm, top_fade.inputs["Value"])
    z_env = _math(nt, "MULTIPLY", (-340, -160), clamp=True)
    nt.links.new(bot_fade.outputs["Result"], z_env.inputs[0])
    nt.links.new(top_fade.outputs["Result"], z_env.inputs[1])

    shimmer = _map_range(nt, 0.20, 0.85, 0.48 if not is_inner else 0.78, 1.0, (-740, -240), smooth=True)
    nt.links.new(_sock_out(noise, "Factor", "Fac"), shimmer.inputs["Value"])

    h1 = _math(nt, "MULTIPLY", (-80, -140), clamp=True)
    nt.links.new(z_env.outputs["Value"], h1.inputs[0])
    nt.links.new(shimmer.outputs["Result"], h1.inputs[1])
    h_field = _math(nt, "MULTIPLY", (60, -40), clamp=True)
    nt.links.new(rad_out, h_field.inputs[0])
    nt.links.new(h1.outputs["Value"], h_field.inputs[1])

    nt.links.new(h_field.outputs["Value"], em_gain.inputs[0])
    if not is_inner:
        nt.links.new(h_field.outputs["Value"], den_gain.inputs[0])
        nt.links.new(den_gain.outputs["Value"], vol.inputs["Density"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (140, -320)
    if is_inner:
        ramp.color_ramp.elements[0].position = 0.0
        ramp.color_ramp.elements[0].color = (0.10, 0.44, 1.00, 1.0)
        ramp.color_ramp.elements[1].position = 1.0
        ramp.color_ramp.elements[1].color = (0.34, 0.74, 1.00, 1.0)
    else:
        # Strictly R < G < B pure electric sapphire-cobalt chemiluminescence (ZERO orange/yellow!)
        ramp.color_ramp.elements[0].position = 0.0
        ramp.color_ramp.elements[0].color = (0.04, 0.26, 1.00, 1.0)
        ramp.color_ramp.elements[1].position = 1.0
        ramp.color_ramp.elements[1].color = (0.20, 0.58, 1.00, 1.0)
    nt.links.new(h_field.outputs["Value"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], vol.inputs["Emission Color"])
    return mat


def _build_surface_vfx_material(
    mat_name: str,
    image: Any,
    *,
    emission_strength: float,
    emission_rgb_default: tuple[float, float, float, float],
    scroll_uv: bool = False,
    alpha_linked: bool = True,
) -> Any:
    """Build a single-output glTF+Cycles Principled BSDF emissive VFX material (for arcs & glTF proxies)."""
    import bpy

    existing = bpy.data.materials.get(mat_name)
    if existing is not None:
        bpy.data.materials.remove(existing)

    mat = bpy.data.materials.new(name=mat_name)
    _populate_surface_proxy_tree(
        mat,
        image,
        emission_strength=emission_strength,
        emission_rgb_default=emission_rgb_default,
        scroll_uv=scroll_uv,
        alpha_linked=alpha_linked,
    )
    return mat


def _populate_surface_proxy_tree(
    mat: Any,
    image: Any,
    *,
    emission_strength: float,
    emission_rgb_default: tuple[float, float, float, float],
    scroll_uv: bool = False,
    alpha_linked: bool = True,
) -> None:
    """Rebuild ``mat.node_tree`` in-place as a glTF-2.0-native HDR emissive Principled BSDF."""
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.name = "MaterialOutput"
    out.target = "ALL"
    out.location = (500, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.name = "PrincipledBSDF"
    bsdf.location = (160, 0)
    bsdf.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 1.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.0
    bsdf.inputs["Emission Color"].default_value = emission_rgb_default
    bsdf.inputs["Emission Strength"].default_value = float(emission_strength)
    bsdf.inputs["Alpha"].default_value = 1.0 if alpha_linked else 0.0

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.name = "TexCoord"
    tc.location = (-680, 0)

    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.name = "UVMapping"
    mapping.location = (-440, 0)

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.name = "VFXTexture"
    tex.location = (-160, 40)
    tex.image = image
    tex.extension = "REPEAT" if scroll_uv else "EXTEND"
    tex.interpolation = "Linear"

    # Blend VFX proxy texture with a normalized spectral tint via Mix(MULTIPLY) so Blender's
    # glTF 2.0 exporter preserves BOTH emissiveTexture AND authentic cool+warm emissiveFactor.
    r0, g0, b0 = float(emission_rgb_default[0]), float(emission_rgb_default[1]), float(emission_rgb_default[2])
    peak_c = max(r0, g0, b0, 1e-6)
    tint_r = 0.45 + 0.55 * (r0 / peak_c)
    tint_g = 0.45 + 0.55 * (g0 / peak_c)
    tint_b = 0.45 + 0.55 * (b0 / peak_c)
    # Preserve strong cool/warm spectral separation in exported glTF emissiveFactor
    if r0 > b0 * 1.4:
        tint_b = min(tint_b, 0.55 * tint_r)
    elif b0 > r0 * 1.2:
        tint_r = min(tint_r, 0.72 * tint_b)
        tint_g = min(tint_g, 0.78 * tint_b)

    em_mix = nt.nodes.new("ShaderNodeMix")
    em_mix.name = "EmissiveSpectralTint"
    em_mix.data_type = "RGBA"
    em_mix.blend_type = "MULTIPLY"
    em_mix.location = (0, 60)
    em_mix.inputs["Factor"].default_value = 1.0
    em_mix.inputs[7].default_value = (tint_r, tint_g, tint_b, 1.0)

    nt.links.new(tc.outputs["UV"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], em_mix.inputs[6])
    nt.links.new(em_mix.outputs[2], bsdf.inputs["Emission Color"])
    if alpha_linked:
        nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if hasattr(mat, "cycles") and hasattr(mat.cycles, "emission_sampling"):
        mat.cycles.emission_sampling = "NONE"


def _build_all_volumetric_and_arc_materials(bl_images: dict[str, Any]) -> dict[str, Any]:
    """Build all 10 volumetric Cycles materials + 2 razor-sharp surface arc materials."""
    vfx_mats: dict[str, Any] = {
        "Mat_VFX_Argon_Core": _build_plasma_volume_material(
            "Mat_VFX_Argon_Core",
            is_neon=False,
            is_halo=False,
            emission_strength=VFX_EMISSION_DEFAULTS["Mat_VFX_Argon_Core"],
        ),
        "Mat_VFX_Argon_Halo": _build_plasma_volume_material(
            "Mat_VFX_Argon_Halo",
            is_neon=False,
            is_halo=True,
            emission_strength=VFX_EMISSION_DEFAULTS["Mat_VFX_Argon_Halo"],
        ),
        "Mat_VFX_Argon_Arc": _build_surface_vfx_material(
            "Mat_VFX_Argon_Arc",
            bl_images["Mat_VFX_Argon_Arc"],
            emission_strength=VFX_EMISSION_DEFAULTS["Mat_VFX_Argon_Arc"],
            emission_rgb_default=VFX_LINEAR_RGB_DEFAULTS["Mat_VFX_Argon_Arc"],
            scroll_uv=False,
            alpha_linked=False,
        ),
        "Mat_VFX_Carbon_Cone": _build_carbon_cone_volume_material(
            VFX_EMISSION_DEFAULTS["Mat_VFX_Carbon_Cone"],
        ),
        "Mat_VFX_Carbon_Plume_Core": _build_carbon_plume_core_volume_material(
            VFX_EMISSION_DEFAULTS["Mat_VFX_Carbon_Plume_Core"],
        ),
        "Mat_VFX_Carbon_Plume_Outer": _build_carbon_smoke_tip_volume_material(
            VFX_EMISSION_DEFAULTS["Mat_VFX_Carbon_Plume_Outer"],
        ),
        "Mat_VFX_Hydrogen_Vortex": _build_hydrogen_vortex_volume_material(
            VFX_EMISSION_DEFAULTS["Mat_VFX_Hydrogen_Vortex"],
        ),
        "Mat_VFX_Hydrogen_Inner": _build_hydrogen_flame_volume_material(
            "Mat_VFX_Hydrogen_Inner",
            is_inner=True,
            emission_strength=VFX_EMISSION_DEFAULTS["Mat_VFX_Hydrogen_Inner"],
        ),
        "Mat_VFX_Hydrogen_Plume": _build_hydrogen_flame_volume_material(
            "Mat_VFX_Hydrogen_Plume",
            is_inner=False,
            emission_strength=VFX_EMISSION_DEFAULTS["Mat_VFX_Hydrogen_Plume"],
        ),
        "Mat_VFX_Neon_Core": _build_plasma_volume_material(
            "Mat_VFX_Neon_Core",
            is_neon=True,
            is_halo=False,
            emission_strength=VFX_EMISSION_DEFAULTS["Mat_VFX_Neon_Core"],
        ),
        "Mat_VFX_Neon_Halo": _build_plasma_volume_material(
            "Mat_VFX_Neon_Halo",
            is_neon=True,
            is_halo=True,
            emission_strength=VFX_EMISSION_DEFAULTS["Mat_VFX_Neon_Halo"],
        ),
        "Mat_VFX_Neon_Arc": _build_surface_vfx_material(
            "Mat_VFX_Neon_Arc",
            bl_images["Mat_VFX_Neon_Arc"],
            emission_strength=VFX_EMISSION_DEFAULTS["Mat_VFX_Neon_Arc"],
            emission_rgb_default=VFX_LINEAR_RGB_DEFAULTS["Mat_VFX_Neon_Arc"],
            scroll_uv=False,
            alpha_linked=False,
        ),
    }
    return vfx_mats


def _build_single_volumetric_material_in_place(mat_name: str, emission_strength: float) -> Any:
    """Rebuild one volumetric material by canonical name (used when restoring after glTF export)."""
    if mat_name == "Mat_VFX_Argon_Core":
        return _build_plasma_volume_material(mat_name, is_neon=False, is_halo=False, emission_strength=emission_strength)
    if mat_name == "Mat_VFX_Argon_Halo":
        return _build_plasma_volume_material(mat_name, is_neon=False, is_halo=True, emission_strength=emission_strength)
    if mat_name == "Mat_VFX_Carbon_Cone":
        return _build_carbon_cone_volume_material(emission_strength)
    if mat_name == "Mat_VFX_Carbon_Plume_Core":
        return _build_carbon_plume_core_volume_material(emission_strength)
    if mat_name == "Mat_VFX_Carbon_Plume_Outer":
        return _build_carbon_smoke_tip_volume_material(emission_strength)
    if mat_name == "Mat_VFX_Hydrogen_Vortex":
        return _build_hydrogen_vortex_volume_material(emission_strength)
    if mat_name == "Mat_VFX_Hydrogen_Inner":
        return _build_hydrogen_flame_volume_material(mat_name, is_inner=True, emission_strength=emission_strength)
    if mat_name == "Mat_VFX_Hydrogen_Plume":
        return _build_hydrogen_flame_volume_material(mat_name, is_inner=False, emission_strength=emission_strength)
    if mat_name == "Mat_VFX_Neon_Core":
        return _build_plasma_volume_material(mat_name, is_neon=True, is_halo=False, emission_strength=emission_strength)
    if mat_name == "Mat_VFX_Neon_Halo":
        return _build_plasma_volume_material(mat_name, is_neon=True, is_halo=True, emission_strength=emission_strength)
    raise KeyError(mat_name)


def get_vfx_material_emission(mat: Any) -> float:
    """Read current scalar emission gain from either a volumetric or surface VFX material."""
    if mat is None or mat.node_tree is None:
        return 0.0
    nt = mat.node_tree
    em_gain = nt.nodes.get("VFX_EmissionGain")
    if em_gain is not None and len(em_gain.inputs) >= 2:
        return float(em_gain.inputs[1].default_value)
    bsdf = nt.nodes.get("PrincipledBSDF") or next(
        (n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"),
        None,
    )
    if bsdf is not None and "Emission Strength" in bsdf.inputs:
        return float(bsdf.inputs["Emission Strength"].default_value)
    return 0.0


@contextlib.contextmanager
def temporary_gltf_vfx_proxies(bpy_mod: Any) -> Iterator[None]:
    """Temporarily swap volumetric VFX materials to glTF 2.0 HDR emissive Principled BSDF proxies.

    Preserves exact Cycles volumetric graphs & material slot bindings (and animation actions)
    in ``finally`` by mutating temporary proxy materials in-place on object slots so original
    volumetric datablocks and their keyframed node-tree actions are NEVER destroyed!
    """
    from .textures import array_to_blender_image

    raw_tex = generate_vfx_textures()
    scroll_mats = {
        "Mat_VFX_Carbon_Plume_Core",
        "Mat_VFX_Carbon_Plume_Outer",
        "Mat_VFX_Hydrogen_Plume",
    }

    # Capture original material references on every object slot referencing a volumetric VFX material
    saved_slots: list[tuple[Any, int, Any]] = []
    temp_proxies: dict[str, Any] = {}
    orig_mats: dict[str, Any] = {}
    temp_names: dict[str, str] = {}

    try:
        # Pre-check which volumetric VFX materials exist in bpy.data.materials
        for mat_name in sorted(VOLUMETRIC_VFX_MATERIALS):
            orig = bpy_mod.data.materials.get(mat_name)
            if orig is None:
                continue
            cur_em = get_vfx_material_emission(orig)
            nom_em = max(VFX_EMISSION_DEFAULTS.get(mat_name, 1.0), 1e-6)
            gltf_base = VFX_GLTF_EMISSION_DEFAULTS.get(mat_name, 8.0)
            active = cur_em > 0.05
            if active and gltf_base > 0.0:
                proxy_em = max(1.5, gltf_base * (cur_em / nom_em))
            elif active:
                proxy_em = 4.0
            else:
                proxy_em = 0.0

            img_name, rgba = raw_tex[mat_name]
            img = bpy_mod.data.images.get(img_name)
            if img is None:
                img = array_to_blender_image(img_name, rgba, colorspace="sRGB")

            # Temporarily park original volumetric material name so the GLB exports the EXACT canonical name!
            parked_name = f"__VOL_ORIG__{mat_name}"
            orig_mats[mat_name] = orig
            temp_names[mat_name] = parked_name
            orig.name = parked_name

            proxy_mat = bpy_mod.data.materials.new(name=mat_name)
            _populate_surface_proxy_tree(
                proxy_mat,
                img,
                emission_strength=proxy_em,
                emission_rgb_default=VFX_LINEAR_RGB_DEFAULTS[mat_name],
                scroll_uv=(mat_name in scroll_mats),
                alpha_linked=active,
            )
            temp_proxies[mat_name] = proxy_mat

        # Swap mesh material slots referencing original volumetric materials -> canonical-named glTF proxies
        for obj in bpy_mod.data.objects:
            if obj.type != "MESH" or obj.data is None:
                continue
            for idx, m in enumerate(obj.data.materials):
                if m is None:
                    continue
                for canon_name, orig in orig_mats.items():
                    if m == orig:
                        saved_slots.append((obj.data, idx, orig))
                        obj.data.materials[idx] = temp_proxies[canon_name]
                        break

        yield
    finally:
        # Restore exact original volumetric material references & canonical names
        for mesh_data, idx, orig in saved_slots:
            try:
                mesh_data.materials[idx] = orig
            except Exception:
                pass
        for canon_name, proxy_mat in temp_proxies.items():
            try:
                bpy_mod.data.materials.remove(proxy_mat)
            except Exception:
                pass
        for canon_name, orig in orig_mats.items():
            try:
                orig.name = canon_name
            except Exception:
                pass


def set_vfx_material_alpha_linked(mat: Any, linked: bool) -> None:
    """Link ``VFXTexture.Alpha -> PrincipledBSDF.Alpha`` on surface VFX mats; toggle density on volume mats."""
    if mat is None or mat.node_tree is None:
        return
    nt = mat.node_tree

    # Volumetric material path: toggle VFX_DensityGain active scale cleanly
    den_gain = nt.nodes.get("VFX_DensityGain")
    if den_gain is not None and len(den_gain.inputs) >= 2:
        if not linked:
            den_gain.inputs[1].default_value = 0.0
        elif den_gain.inputs[1].default_value <= 0.0:
            default_den = {
                "Mat_VFX_Carbon_Plume_Core": 4.2,
                "Mat_VFX_Carbon_Plume_Outer": 5.8,
                "Mat_VFX_Hydrogen_Vortex": 0.35,
                "Mat_VFX_Hydrogen_Plume": 0.05,
            }.get(mat.name, 0.0)
            den_gain.inputs[1].default_value = default_den
        return

    # Surface PrincipledBSDF path (breakdown arcs & glTF proxies)
    bsdf = nt.nodes.get("PrincipledBSDF") or next(
        (n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"),
        None,
    )
    tex = nt.nodes.get("VFXTexture") or next(
        (n for n in nt.nodes if n.bl_idname == "ShaderNodeTexImage"),
        None,
    )
    if bsdf is None:
        return
    alpha_sock = bsdf.inputs.get("Alpha")
    if alpha_sock is None:
        return

    if linked and tex is not None:
        already = any(
            lk.from_node == tex and lk.from_socket == tex.outputs["Alpha"]
            for lk in alpha_sock.links
        )
        if not already:
            for lk in list(alpha_sock.links):
                nt.links.remove(lk)
            nt.links.new(tex.outputs["Alpha"], alpha_sock)
        alpha_sock.default_value = 1.0
    else:
        for lk in list(alpha_sock.links):
            nt.links.remove(lk)
        alpha_sock.default_value = 0.0


def set_vfx_material_emission(mat: Any, strength: float) -> None:
    """Set scalar emission gain on either a Cycles volumetric VFX material or surface VFX material."""
    if mat is None or mat.node_tree is None:
        return
    nt = mat.node_tree
    val = max(0.0, float(strength))

    em_gain = nt.nodes.get("VFX_EmissionGain")
    vol = nt.nodes.get("PrincipledVolume") or next(
        (n for n in nt.nodes if n.bl_idname == "ShaderNodeVolumePrincipled"),
        None,
    )
    if em_gain is not None and len(em_gain.inputs) >= 2:
        em_gain.inputs[1].default_value = val
        if vol is not None and "Emission Strength" in vol.inputs:
            vol.inputs["Emission Strength"].default_value = val
        den_gain = nt.nodes.get("VFX_DensityGain")
        if den_gain is not None and len(den_gain.inputs) >= 2:
            if val <= 1e-6:
                den_gain.inputs[1].default_value = 0.0
            else:
                default_den = {
                    "Mat_VFX_Carbon_Plume_Core": 4.2,
                    "Mat_VFX_Carbon_Plume_Outer": 4.6,
                    "Mat_VFX_Hydrogen_Vortex": 0.35,
                    "Mat_VFX_Hydrogen_Plume": 0.05,
                }.get(mat.name, 0.0)
                den_gain.inputs[1].default_value = default_den
        return

    bsdf = nt.nodes.get("PrincipledBSDF") or next(
        (n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"),
        None,
    )
    if bsdf is not None and "Emission Strength" in bsdf.inputs:
        bsdf.inputs["Emission Strength"].default_value = val


def set_vfx_mapping_scale(mat: Any, scale_z: float) -> None:
    """Adjust flame turbulence coordinate density on ``UVMapping`` node."""
    if mat is None or mat.node_tree is None:
        return
    mapping = mat.node_tree.nodes.get("UVMapping")
    if mapping is not None and "Scale" in mapping.inputs:
        s = max(0.3, min(4.0, float(scale_z)))
        if mat.name in VOLUMETRIC_VFX_MATERIALS:
            mapping.inputs["Scale"].default_value = (1.5 * s, 1.5 * s, 0.95 * s)
        else:
            mapping.inputs["Scale"].default_value = (1.0, s, 1.0)


def _configure_vfx_object_flags(obj: Any) -> None:
    """Apply Cycles ray flags (camera/glossy/transmission visible; shadow/diffuse off for speed)."""
    if hasattr(obj, "visible_shadow"):
        obj.visible_shadow = False
    if hasattr(obj, "visible_diffuse"):
        obj.visible_diffuse = False
    if hasattr(obj, "visible_camera"):
        obj.visible_camera = True
    if hasattr(obj, "visible_glossy"):
        obj.visible_glossy = True
    if hasattr(obj, "visible_transmission"):
        obj.visible_transmission = True


# ---------------------------------------------------------------------------
# Watertight Manifold Mesh & Fractal Forked Lightning Builders (Lazy bmesh)
# ---------------------------------------------------------------------------


def _add_uv_lathe_shell(
    bm: Any,
    uv_layer: Any,
    rings_xyz: list[list[tuple[float, float, float]]],
    v_coords: list[float],
    *,
    mat_idx: int = 0,
    cap_bottom: bool = True,
    cap_top: bool = True,
) -> None:
    """Build a watertight quad-strip shell from precomputed rings with cylindrical UVs."""
    n_rings = len(rings_xyz)
    segs = len(rings_xyz[0])
    vert_rings: list[list[Any]] = []
    for ring in rings_xyz:
        vert_rings.append([bm.verts.new(pt) for pt in ring])

    for ri in range(n_rings - 1):
        r0 = vert_rings[ri]
        r1 = vert_rings[ri + 1]
        v0 = float(v_coords[ri])
        v1 = float(v_coords[ri + 1])
        for s in range(segs):
            sn = (s + 1) % segs
            u0 = s / float(segs)
            u1 = (s + 1) / float(segs)
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = mat_idx
            f.smooth = True
            loops = f.loops
            loops[0][uv_layer].uv = (u0, v0)
            loops[1][uv_layer].uv = (u1, v0)
            loops[2][uv_layer].uv = (u1, v1)
            loops[3][uv_layer].uv = (u0, v1)

    if cap_bottom:
        f = bm.faces.new(list(reversed(vert_rings[0])))
        f.material_index = mat_idx
        f.smooth = True
        for loop in f.loops:
            loop[uv_layer].uv = (0.5, float(v_coords[0]))
    if cap_top:
        f = bm.faces.new(list(vert_rings[-1]))
        f.material_index = mat_idx
        f.smooth = True
        for loop in f.loops:
            loop[uv_layer].uv = (0.5, float(v_coords[-1]))


def _add_annular_sleeve_shell(
    bm: Any,
    uv_layer: Any,
    inner_rings: list[list[tuple[float, float, float]]],
    outer_rings: list[list[tuple[float, float, float]]],
    v_coords: list[float],
    *,
    mat_idx: int = 1,
) -> None:
    """Build a strictly watertight closed annular (hollow-tube) sleeve between inner & outer rings."""
    n_rings = len(outer_rings)
    segs = len(outer_rings[0])
    out_vr = [[bm.verts.new(pt) for pt in ring] for ring in outer_rings]
    in_vr = [[bm.verts.new(pt) for pt in ring] for ring in inner_rings]

    # Outer wall (outward normal) & Inner wall (inward normal toward axis)
    for ri in range(n_rings - 1):
        v0, v1 = float(v_coords[ri]), float(v_coords[ri + 1])
        for s in range(segs):
            sn = (s + 1) % segs
            u0, u1 = s / float(segs), (s + 1) / float(segs)
            fo = bm.faces.new((out_vr[ri][s], out_vr[ri][sn], out_vr[ri + 1][sn], out_vr[ri + 1][s]))
            fo.material_index = mat_idx
            fo.smooth = True
            fo.loops[0][uv_layer].uv = (u0, v0)
            fo.loops[1][uv_layer].uv = (u1, v0)
            fo.loops[2][uv_layer].uv = (u1, v1)
            fo.loops[3][uv_layer].uv = (u0, v1)

            fi = bm.faces.new((in_vr[ri][sn], in_vr[ri][s], in_vr[ri + 1][s], in_vr[ri + 1][sn]))
            fi.material_index = mat_idx
            fi.smooth = True
            fi.loops[0][uv_layer].uv = (u1, v0)
            fi.loops[1][uv_layer].uv = (u0, v0)
            fi.loops[2][uv_layer].uv = (u0, v1)
            fi.loops[3][uv_layer].uv = (u1, v1)

    # Bottom and top annular end-caps closing the sleeve cleanly
    for s in range(segs):
        sn = (s + 1) % segs
        u0, u1 = s / float(segs), (s + 1) / float(segs)
        fb = bm.faces.new((in_vr[0][s], in_vr[0][sn], out_vr[0][sn], out_vr[0][s]))
        fb.material_index = mat_idx
        fb.smooth = True
        for lp in fb.loops:
            lp[uv_layer].uv = (u0, float(v_coords[0]))

        ft = bm.faces.new((out_vr[-1][s], out_vr[-1][sn], in_vr[-1][sn], in_vr[-1][s]))
        ft.material_index = mat_idx
        ft.smooth = True
        for lp in ft.loops:
            lp[uv_layer].uv = (u1, float(v_coords[-1]))


def _create_mesh_object(
    bm: Any,
    name: str,
    collection: Any,
    materials: list[Any],
    *,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Any:
    import bmesh
    import bpy
    from mathutils import Matrix

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    existing_obj = bpy.data.objects.get(name)
    if existing_obj is not None:
        bpy.data.objects.remove(existing_obj, do_unlink=True)
    existing_mesh = bpy.data.meshes.get(name)
    if existing_mesh is not None:
        bpy.data.meshes.remove(existing_mesh)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    for mat in materials:
        mesh.materials.append(mat)

    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    # Populate matrix_world immediately so even viewport-hidden transient objects have exact world bbox!
    obj.matrix_world = Matrix.Translation(location)
    collection.objects.link(obj)
    _configure_vfx_object_flags(obj)
    return obj


def _add_tube_along_polyline(
    bm: Any,
    uv_layer: Any,
    points: list[tuple[float, float, float]],
    radii: list[float],
    *,
    sides: int = 6,
    mat_idx: int = 0,
) -> None:
    """Sweep a circular cross-section along a 3D jagged polyline with UV along arc length."""
    from mathutils import Vector

    vecs = [Vector(p) for p in points]
    n_pts = len(vecs)
    if n_pts < 2:
        return

    rings: list[list[tuple[float, float, float]]] = []
    v_coords: list[float] = []
    prev_n = Vector((1.0, 0.0, 0.0))

    for i, pt in enumerate(vecs):
        if i == 0:
            tangent = (vecs[1] - vecs[0]).normalized()
        elif i == n_pts - 1:
            tangent = (vecs[-1] - vecs[-2]).normalized()
        else:
            tangent = (vecs[i + 1] - vecs[i - 1]).normalized()
        if tangent.length < 1e-6:
            tangent = Vector((0.0, 0.0, 1.0))

        n_vec = prev_n - tangent * prev_n.dot(tangent)
        if n_vec.length < 1e-5:
            ref = Vector((0.0, 1.0, 0.0)) if abs(tangent.x) > 0.8 else Vector((1.0, 0.0, 0.0))
            n_vec = tangent.cross(ref).normalized()
        else:
            n_vec.normalize()
        b_vec = tangent.cross(n_vec).normalized()
        prev_n = n_vec

        r = float(radii[i])
        ring_pts: list[tuple[float, float, float]] = []
        for s in range(sides):
            ang = 2.0 * math.pi * s / float(sides)
            p = pt + (n_vec * math.cos(ang) + b_vec * math.sin(ang)) * r
            ring_pts.append((float(p.x), float(p.y), float(p.z)))
        rings.append(ring_pts)
        v_coords.append(i / float(n_pts - 1))

    _add_uv_lathe_shell(bm, uv_layer, rings, v_coords, mat_idx=mat_idx, cap_bottom=True, cap_top=True)


def _build_plasma_core(
    station_id: str,
    x_st: float,
    collection: Any,
    core_mat: Any,
    halo_mat: Any,
    anchors: dict[str, Any],
) -> Any:
    """Build two strictly disjoint watertight Plücker volume domains (Core + coaxial Halo sleeve)."""
    import bmesh

    cathode_top_z = float(anchors.get("cathode_top", [x_st, 0.0, 0.246])[2])
    anode_bot_z = float(anchors.get("anode_bottom", [x_st, 0.0, 0.378])[2])
    z_min = max(0.2480, cathode_top_z + 0.0020)
    z_max = min(0.3740, anode_bot_z - 0.0040)

    z_samples = sorted(
        set(
            [z_min, 0.252, 0.256, 0.260, 0.264, 0.269, 0.274, 0.278]
            + [0.278 + (0.352 - 0.278) * i / 12.0 for i in range(1, 12)]
            + [0.352, 0.356, 0.361, 0.366, 0.370, 0.372, z_max]
        )
    )
    z_samples = [z for z in z_samples if z_min - 1e-9 <= z <= z_max + 1e-9]
    v_coords = [(z - z_min) / max(z_max - z_min, 1e-6) for z in z_samples]

    cap_in = float(anchors.get("capillary_inner_radius", DISCHARGE_TUBE_SPEC.capillary_r_in))
    bulb_in = float(anchors.get("bulb_inner_radius", DISCHARGE_TUBE_SPEC.bulb_r_in))
    # Maintain strict +1.6 mm clearance inside borosilicate glass capillary
    halo_r_cap = min(0.0036, cap_in - 0.0016)
    halo_r_bulb = min(0.0086, bulb_in - 0.0046)
    core_r_cap = min(0.0021, halo_r_cap - 0.0014)
    core_r_bulb = min(0.0046, halo_r_bulb - 0.0036)
    # 0.15 mm strictly disjoint gap between Core outer wall and Halo inner wall (zero intersection!)
    halo_in_cap = core_r_cap + 0.00015
    halo_in_bulb = core_r_bulb + 0.00018

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    segs = 28

    # Sub-volume 0: Watertight solid inner plasma column (Mat_VFX_*_Core)
    core_rings: list[list[tuple[float, float, float]]] = []
    for z in z_samples:
        r = _plasma_shell_radius(z, core_r_bulb, core_r_cap, 0.0034, 0.0028)
        core_rings.append(
            [
                (r * math.cos(2.0 * math.pi * s / segs), r * math.sin(2.0 * math.pi * s / segs), z)
                for s in range(segs)
            ]
        )
    _add_uv_lathe_shell(bm, uv_layer, core_rings, v_coords, mat_idx=0, cap_bottom=True, cap_top=True)

    # Sub-volume 1: Watertight closed coaxial outer halo sleeve (Mat_VFX_*_Halo)
    halo_in_rings: list[list[tuple[float, float, float]]] = []
    halo_out_rings: list[list[tuple[float, float, float]]] = []
    for z in z_samples:
        ri_ = _plasma_shell_radius(z, halo_in_bulb, halo_in_cap, 0.0036, 0.0030)
        ro_ = _plasma_shell_radius(z, halo_r_bulb, halo_r_cap, 0.0068, 0.0055)
        halo_in_rings.append(
            [
                (ri_ * math.cos(2.0 * math.pi * s / segs), ri_ * math.sin(2.0 * math.pi * s / segs), z)
                for s in range(segs)
            ]
        )
        halo_out_rings.append(
            [
                (ro_ * math.cos(2.0 * math.pi * s / segs), ro_ * math.sin(2.0 * math.pi * s / segs), z)
                for s in range(segs)
            ]
        )
    _add_annular_sleeve_shell(bm, uv_layer, halo_in_rings, halo_out_rings, v_coords, mat_idx=1)

    obj_name = f"{station_id.capitalize()}_Plasma_Core"
    return _create_mesh_object(bm, obj_name, collection, [core_mat, halo_mat], location=(x_st, 0.0, 0.0))


def _midpoint_displace_bolt(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    rng: np.random.Generator,
    *,
    levels: int = 4,
    jitter_scale: float = 0.0036,
) -> list[tuple[float, float, float]]:
    """Recursive midpoint-displacement fractal lightning polyline."""
    pts: list[tuple[float, float, float]] = [p0, p1]
    amp = jitter_scale
    for _ in range(levels):
        new_pts: list[tuple[float, float, float]] = [pts[0]]
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            mx = 0.5 * (a[0] + b[0]) + float(rng.uniform(-amp, amp))
            my = 0.5 * (a[1] + b[1]) + float(rng.uniform(-amp, amp))
            mz = 0.5 * (a[2] + b[2]) + float(rng.uniform(-amp * 0.25, amp * 0.25))
            new_pts.append((mx, my, mz))
            new_pts.append(b)
        pts = new_pts
        amp *= 0.58
    return pts


def _build_single_forked_arc_object(
    station_id: str,
    frame: int,
    x_st: float,
    collection: Any,
    arc_mat: Any,
) -> Any:
    """Build one frame-unique fractal forked high-voltage lightning bolt inside the glass bore."""
    import bmesh

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    def _clamp_pt(px: float, py: float, pz: float, r_tube: float) -> tuple[float, float, float]:
        pz_c = max(0.2485, min(0.3735, pz))
        max_r = max(0.0005, plucker_inner_radius_at_z(pz_c) - 0.0014 - r_tube)
        cur_r = math.hypot(px, py)
        if cur_r > max_r and cur_r > 1e-8:
            scale = max_r / cur_r
            px *= scale
            py *= scale
        return (px, py, pz_c)

    base_seed = 18001 if station_id == "argon" else 48001
    rng = np.random.default_rng(base_seed + frame * 997)

    frames_pool = ARGON_ARC_FRAMES if station_id == "argon" else NEON_ARC_FRAMES
    f_idx = frames_pool.index(frame) if frame in frames_pool else 2
    prog = f_idx / max(len(frames_pool) - 1, 1)

    # Progressive physical discharge evolution: dart leader -> full forked bridge -> decaying afterglow
    if station_id == "argon":
        z_top_main = 0.310 + 0.060 * min(1.0, (f_idx + 1) / 3.0)
        n_trunks = 2 if f_idx in (1, 2, 3, 4) else 1
        r_trunk0, r_trunk1 = 0.00080, 0.00032
    else:
        z_top_main = 0.320 + 0.052 * min(1.0, (f_idx + 1) / 3.0)
        n_trunks = 2 if f_idx in (2, 3, 4, 5) else 1
        r_trunk0, r_trunk1 = 0.00088, 0.00035

    for t_idx in range(n_trunks):
        ang0 = float(rng.uniform(0.0, 2.0 * math.pi))
        r0 = float(rng.uniform(0.0040, 0.0075))
        ang1 = ang0 + float(rng.uniform(-1.4, 1.4))
        r1 = float(rng.uniform(0.0010, 0.0026))
        z0 = 0.2490
        z1 = z_top_main - (0.012 * t_idx)

        raw_trunk = _midpoint_displace_bolt(
            (r0 * math.cos(ang0), r0 * math.sin(ang0), z0),
            (r1 * math.cos(ang1), r1 * math.sin(ang1), z1),
            rng,
            levels=4,
            jitter_scale=0.0038,
        )
        n_p = len(raw_trunk)
        rads = [r_trunk0 * (1.0 - i / float(n_p - 1)) + r_trunk1 * (i / float(n_p - 1)) for i in range(n_p)]
        clamped_trunk = [_clamp_pt(p[0], p[1], p[2], r) for p, r in zip(raw_trunk, rads)]
        _add_tube_along_polyline(bm, uv_layer, clamped_trunk, rads, sides=6, mat_idx=0)

        # Spawn 3-5 forked leader tendrils branching off main lightning trunk at sharp jagged angles
        n_forks = 4 if t_idx == 0 else 3
        fork_indices = sorted(rng.choice(range(2, n_p - 2), size=min(n_forks, n_p - 4), replace=False))
        for fi in fork_indices:
            root = clamped_trunk[int(fi)]
            f_ang = float(rng.uniform(0.0, 2.0 * math.pi))
            f_dz = float(rng.uniform(0.014, 0.036)) * (1.0 - 0.20 * prog)
            f_rad = float(rng.uniform(0.0035, 0.0082))
            tip = (
                root[0] + f_rad * math.cos(f_ang),
                root[1] + f_rad * math.sin(f_ang),
                min(0.371, root[2] + f_dz),
            )
            raw_fork = _midpoint_displace_bolt(root, tip, rng, levels=3, jitter_scale=0.0022)
            nf = len(raw_fork)
            rf0 = rads[int(fi)] * 0.72
            rf1 = 0.00018
            f_rads = [rf0 * (1.0 - k / float(nf - 1)) + rf1 * (k / float(nf - 1)) for k in range(nf)]
            clamped_fork = [_clamp_pt(p[0], p[1], p[2], r) for p, r in zip(raw_fork, f_rads)]
            _add_tube_along_polyline(bm, uv_layer, clamped_fork, f_rads, sides=5, mat_idx=0)

    obj_name = breakdown_arc_object_name(station_id, frame)
    return _create_mesh_object(bm, obj_name, collection, [arc_mat], location=(x_st, 0.0, 0.0))


def _build_breakdown_arc_pool(
    station_id: str,
    x_st: float,
    collection: Any,
    arc_mat: Any,
) -> list[Any]:
    """Build per-frame fractal forked lightning bolt pool (canonical object on f080 / f540)."""
    frames = ARGON_ARC_FRAMES if station_id == "argon" else NEON_ARC_FRAMES
    objs: list[Any] = []
    for frame in frames:
        objs.append(_build_single_forked_arc_object(station_id, frame, x_st, collection, arc_mat))
    return objs


def _build_carbon_flame_cone(
    x_st: float,
    nozzle_z: float,
    collection: Any,
    cone_mat: Any,
) -> Any:
    """Build a single watertight closed bounding cone manifold for volumetric cyan C2 Swan cone."""
    import bmesh

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    segs = 36
    n_rings = 16
    z_lo, z_hi = -0.0015, 0.0780
    r_base, r_tip = 0.0156, 0.0036

    rings: list[list[tuple[float, float, float]]] = []
    v_coords: list[float] = []
    for ri in range(n_rings):
        t = ri / float(n_rings - 1)
        z = z_lo + (z_hi - z_lo) * t
        r = r_base * ((1.0 - t) ** 0.65) + r_tip * t
        rings.append(
            [
                (r * math.cos(2.0 * math.pi * s / segs), r * math.sin(2.0 * math.pi * s / segs), z)
                for s in range(segs)
            ]
        )
        v_coords.append(t)

    _add_uv_lathe_shell(bm, uv_layer, rings, v_coords, mat_idx=0, cap_bottom=True, cap_top=True)
    return _create_mesh_object(bm, "Carbon_Flame_Cone", collection, [cone_mat], location=(x_st, 0.0, nozzle_z))


def _build_carbon_flame_plume(
    x_st: float,
    nozzle_z: float,
    collection: Any,
    core_mat: Any,
    outer_mat: Any,
    target_height: float = 0.215,
) -> Any:
    """Build unified full-height Carbon flame+smoke domain + coaxial outer wisp sleeve (ZERO flat Z cut!)."""
    import bmesh

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    segs = 36
    n_rings = 26

    # Both coaxial volumes span the EXACT SAME full height z in [0.006, target_height + 0.060]
    # so Generated Z is continuous [0..1] from nozzle through flickering tips into curling blue-gray smoke!
    z_lo = 0.006
    z_hi = target_height + 0.060
    r_core_profile: list[float] = []
    z_profile: list[float] = []
    vs: list[float] = []
    for ri in range(n_rings):
        t = ri / float(n_rings - 1)
        z = z_lo + (z_hi - z_lo) * t
        # Generous bounding envelope so 4D curl-warped flame tongues NEVER clip against bounding walls!
        r_c = 0.022 + 0.022 * math.sin(math.pi * min(1.0, 0.14 + 0.78 * t))
        r_core_profile.append(r_c)
        z_profile.append(z)
        vs.append(t)

    # Sub-volume 0 (Mat_VFX_Carbon_Plume_Core): watertight unified flame + smoke core
    core_rings = [
        [
            (r * math.cos(2.0 * math.pi * s / segs), r * math.sin(2.0 * math.pi * s / segs), z)
            for s in range(segs)
        ]
        for r, z in zip(r_core_profile, z_profile)
    ]
    _add_uv_lathe_shell(bm, uv_layer, core_rings, vs, mat_idx=0, cap_bottom=True, cap_top=True)

    # Sub-volume 1 (Mat_VFX_Carbon_Plume_Outer): strictly disjoint coaxial outer wisp & smoke sleeve
    # +0.4 mm radial clearance guarantees zero face/volume overlap!
    in_rings = [
        [
            ((r + 0.0004) * math.cos(2.0 * math.pi * s / segs), (r + 0.0004) * math.sin(2.0 * math.pi * s / segs), z)
            for s in range(segs)
        ]
        for r, z in zip(r_core_profile, z_profile)
    ]
    out_rings = [
        [
            ((r + 0.0090) * math.cos(2.0 * math.pi * s / segs), (r + 0.0090) * math.sin(2.0 * math.pi * s / segs), z)
            for s in range(segs)
        ]
        for r, z in zip(r_core_profile, z_profile)
    ]
    _add_annular_sleeve_shell(bm, uv_layer, in_rings, out_rings, vs, mat_idx=1)

    return _create_mesh_object(
        bm,
        "Carbon_Flame_Plume",
        collection,
        [core_mat, outer_mat],
        location=(x_st, 0.0, nozzle_z),
    )


def _build_hydrogen_flame_vortex(
    x_st: float,
    nozzle_z: float,
    collection: Any,
    vortex_mat: Any,
) -> Any:
    """Build single watertight puffy spheroid bounding volume for S13 toroidal starting vortex."""
    import bmesh

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    segs = 32
    n_rings = 18
    r_xy = 0.0360
    r_z = 0.0340

    rings: list[list[tuple[float, float, float]]] = []
    v_coords: list[float] = []
    for ri in range(n_rings):
        t = ri / float(n_rings - 1)
        phi = -0.46 * math.pi + 0.92 * math.pi * t
        r = max(0.0035, r_xy * math.cos(phi))
        z = r_z * math.sin(phi)
        rings.append(
            [
                (r * math.cos(2.0 * math.pi * s / segs), r * math.sin(2.0 * math.pi * s / segs), z)
                for s in range(segs)
            ]
        )
        v_coords.append(t)

    _add_uv_lathe_shell(bm, uv_layer, rings, v_coords, mat_idx=0, cap_bottom=True, cap_top=True)
    return _create_mesh_object(
        bm,
        "Hydrogen_Flame_Vortex",
        collection,
        [vortex_mat],
        location=(x_st, 0.0, nozzle_z + 0.044),
    )


def _build_hydrogen_flame_plume(
    x_st: float,
    nozzle_z: float,
    collection: Any,
    inner_mat: Any,
    plume_mat: Any,
    target_height: float = 0.168,
) -> Any:
    """Build seamless zero-gap slender Hydrogen flame: solid inner cone inside hollow-bottomed outer teardrop.

    Outer bounding diameter is ``0.0416 m << 0.106 m`` (Carbon), preserving realistic H2 slenderness
    with strictly disjoint coaxial clearance (``BVHTree.overlap == 0``) and ZERO horizontal pinch gap.
    """
    import bmesh

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    segs = 32

    def _inner_r(t_in: float) -> float:
        return 0.0092 * ((1.0 - t_in) ** 0.72) + 0.0016 * t_in

    # Sub-volume 0 (Mat_VFX_Hydrogen_Inner): watertight slender premix cone Z in [-0.001, +0.052]
    z_in_lo = -0.0010
    z_in_hi = 0.0520
    inner_rings: list[list[tuple[float, float, float]]] = []
    inner_vs: list[float] = []
    for ri in range(14):
        t = ri / 13.0
        z = z_in_lo + (z_in_hi - z_in_lo) * t
        r = _inner_r(t)
        inner_rings.append(
            [
                (r * math.cos(2.0 * math.pi * s / segs), r * math.sin(2.0 * math.pi * s / segs), z)
                for s in range(segs)
            ]
        )
        inner_vs.append(t)
    _add_uv_lathe_shell(bm, uv_layer, inner_rings, inner_vs, mat_idx=0, cap_bottom=True, cap_top=True)

    # Sub-volume 1 (Mat_VFX_Hydrogen_Plume): watertight hollow-bottomed teardrop spanning FULL height [-0.001, target_height]!
    # Meridian goes: cavity apex (z=0.0532) -> down inner cavity wall (+0.5 mm clearance around Sub-volume 0)
    # -> bottom rim (z=-0.001) -> up outer slender teardrop wall to tip (z=target_height).
    outer_rings: list[list[tuple[float, float, float]]] = []
    outer_vs: list[float] = []
    z_span = max(target_height - z_in_lo, 1e-6)

    # 1) Cavity roof apex & inner conical cavity wall descending to z = -0.001
    cav_pts: list[tuple[float, float]] = [(0.0016, z_in_hi + 0.0012)]
    for ri in range(8, -1, -1):
        t = ri / 8.0
        z = z_in_lo + (z_in_hi - z_in_lo) * t
        r = _inner_r(t) + 0.0005
        cav_pts.append((r, z))
    for r, z in cav_pts:
        outer_rings.append(
            [
                (r * math.cos(2.0 * math.pi * s / segs), r * math.sin(2.0 * math.pi * s / segs), z)
                for s in range(segs)
            ]
        )
        outer_vs.append(max(0.0, min(1.0, (z - z_in_lo) / z_span)))

    # 2) Outer slender teardrop wall ascending from z = -0.001 to z = target_height
    n_out = 22
    a_exp, b_exp = 0.48, 1.32
    t_pk = a_exp / (a_exp + b_exp)
    beta_peak = (t_pk ** a_exp) * ((1.0 - t_pk) ** b_exp)
    for ri in range(n_out):
        t = ri / float(n_out - 1)
        z = z_in_lo + z_span * t
        beta_val = ((max(t, 1e-6) ** a_exp) * (max(1.0 - t, 1e-6) ** b_exp)) / beta_peak
        r = max(_inner_r(0.0) + 0.0008 if ri == 0 else 0.0018, 0.0105 * ((1.0 - t) ** 2.4) + 0.0208 * beta_val + 0.0018 * (t ** 2))
        outer_rings.append(
            [
                (r * math.cos(2.0 * math.pi * s / segs), r * math.sin(2.0 * math.pi * s / segs), z)
                for s in range(segs)
            ]
        )
        outer_vs.append(t)

    _add_uv_lathe_shell(bm, uv_layer, outer_rings, outer_vs, mat_idx=1, cap_bottom=True, cap_top=True)

    return _create_mesh_object(
        bm,
        "Hydrogen_Flame_Plume",
        collection,
        [inner_mat, plume_mat],
        location=(x_st, 0.0, nozzle_z),
    )


def _build_lights(lights_col: Any) -> list[str]:
    """Create darkroom studio AREA softboxes, bokeh rim backlights, jewel micro lights & station POINT lights."""
    import bpy
    from mathutils import Vector

    created: list[str] = []

    for spec in STUDIO_LIGHT_SPECS:
        name = spec["name"]
        old = bpy.data.objects.get(name)
        if old is not None:
            bpy.data.objects.remove(old, do_unlink=True)
        old_data = bpy.data.lights.get(name)
        if old_data is not None:
            bpy.data.lights.remove(old_data)

        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.shape = spec["shape"]
        ldata.size = float(spec["size"])
        ldata.size_y = float(spec["size_y"])
        ldata.color = tuple(spec["color"])
        ldata.energy = float(spec["energy"])
        if hasattr(ldata, "spread"):
            ldata.spread = math.radians(float(spec.get("spread_deg", 60.0)))

        lobj = bpy.data.objects.new(name, ldata)
        loc = Vector(spec["location"])
        tgt = Vector(spec["target"])
        lobj.location = loc
        lobj.rotation_euler = (tgt - loc).to_track_quat("-Z", "Y").to_euler()
        if hasattr(lobj, "visible_glossy"):
            lobj.visible_glossy = bool(spec.get("visible_glossy", True))
        if hasattr(lobj, "visible_camera"):
            lobj.visible_camera = False
        lights_col.objects.link(lobj)
        created.append(lobj.name)

    for el in VALID_ELEMENTS:
        for spec in STATION_LIGHT_SPECS[el]:
            name = spec["name"]
            old = bpy.data.objects.get(name)
            if old is not None:
                bpy.data.objects.remove(old, do_unlink=True)
            old_data = bpy.data.lights.get(name)
            if old_data is not None:
                bpy.data.lights.remove(old_data)

            ltype = str(spec.get("type", "POINT"))
            ldata = bpy.data.lights.new(name=name, type=ltype)
            ldata.color = tuple(spec["color"])
            ldata.energy = float(spec["energy"])
            if ltype == "AREA":
                ldata.shape = "RECTANGLE"
                ldata.size = float(spec.get("size", 0.08))
                ldata.size_y = float(spec.get("size_y", 0.24))
                if hasattr(ldata, "spread") and "spread_deg" in spec:
                    ldata.spread = math.radians(float(spec["spread_deg"]))
            else:
                ldata.shadow_soft_size = float(spec["radius"])

            lobj = bpy.data.objects.new(name, ldata)
            loc_v = Vector(spec["location"])
            lobj.location = loc_v
            if "target" in spec:
                tgt_v = Vector(spec["target"])
                lobj.rotation_euler = (tgt_v - loc_v).to_track_quat("-Z", "Y").to_euler()
            if hasattr(lobj, "visible_camera"):
                lobj.visible_camera = False
            lights_col.objects.link(lobj)
            created.append(lobj.name)

    for el, spec in JEWEL_LIGHT_SPECS.items():
        name = spec["name"]
        old = bpy.data.objects.get(name)
        if old is not None:
            bpy.data.objects.remove(old, do_unlink=True)
        old_data = bpy.data.lights.get(name)
        if old_data is not None:
            bpy.data.lights.remove(old_data)

        ldata = bpy.data.lights.new(name=name, type="POINT")
        ldata.color = tuple(spec["color"])
        ldata.energy = float(spec["energy"])
        ldata.shadow_soft_size = float(spec["radius"])

        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = tuple(spec["location"])
        lights_col.objects.link(lobj)
        created.append(lobj.name)

    return created


def build_vfx_and_lights(
    scene: Any | None = None,
    *,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build watertight volumetric VFX meshes, per-frame fractal arcs, Cycles shaders, and darkroom lights."""
    import bpy

    from .textures import array_to_blender_image

    if scene is None:
        scene = bpy.context.scene

    anchors = (manifest or {}).get("anchors", {})

    def _get_col(name: str) -> Any:
        col = bpy.data.collections.get(name)
        if col is None:
            col = bpy.data.collections.new(name)
            scene.collection.children.link(col)
        return col

    # 1. Pack all 12 pure-NumPy RGBA VFX textures via Method A (for breakdown arcs & glTF proxy exports)
    raw_vfx_tex = generate_vfx_textures()
    bl_images: dict[str, Any] = {}
    for mat_name, (img_name, rgba) in raw_vfx_tex.items():
        img = array_to_blender_image(img_name, rgba, colorspace="sRGB")
        # Retain glTF surface-proxy textures across .blend saves even while Cycles uses volumetric nodes
        img.use_fake_user = True
        bl_images[mat_name] = img

    # 2. Build all 10 pure Cycles volumetric materials + 2 razor-sharp breakdown arc materials
    vfx_mats = _build_all_volumetric_and_arc_materials(bl_images)

    # 3. Build canonical watertight VFX meshes + per-frame forked breakdown arc pools
    argon_x = STATIONS_BY_ID["argon"].x
    carbon_x = STATIONS_BY_ID["carbon"].x
    hydrogen_x = STATIONS_BY_ID["hydrogen"].x
    neon_x = STATIONS_BY_ID["neon"].x

    carbon_anc = anchors.get("carbon", {})
    hydrogen_anc = anchors.get("hydrogen", {})
    carbon_nozzle_z = float(carbon_anc.get("nozzle_tip", [carbon_x, 0.0, TIRRILL_SPEC.crown_z_max])[2])
    hydrogen_nozzle_z = float(hydrogen_anc.get("nozzle_tip", [hydrogen_x, 0.0, TIRRILL_SPEC.crown_z_max])[2])
    carbon_flame_h = float(carbon_anc.get("flame_target_height", 0.215))
    hydrogen_flame_h = float(hydrogen_anc.get("flame_target_height", 0.168))

    argon_arcs = _build_breakdown_arc_pool(
        "argon",
        argon_x,
        _get_col("Station_Argon"),
        vfx_mats["Mat_VFX_Argon_Arc"],
    )
    neon_arcs = _build_breakdown_arc_pool(
        "neon",
        neon_x,
        _get_col("Station_Neon"),
        vfx_mats["Mat_VFX_Neon_Arc"],
    )

    vfx_objs: list[Any] = [
        _build_plasma_core(
            "argon",
            argon_x,
            _get_col("Station_Argon"),
            vfx_mats["Mat_VFX_Argon_Core"],
            vfx_mats["Mat_VFX_Argon_Halo"],
            anchors.get("argon", {}),
        ),
        *argon_arcs,
        _build_carbon_flame_cone(
            carbon_x,
            carbon_nozzle_z,
            _get_col("Station_Carbon"),
            vfx_mats["Mat_VFX_Carbon_Cone"],
        ),
        _build_carbon_flame_plume(
            carbon_x,
            carbon_nozzle_z,
            _get_col("Station_Carbon"),
            vfx_mats["Mat_VFX_Carbon_Plume_Core"],
            vfx_mats["Mat_VFX_Carbon_Plume_Outer"],
            target_height=carbon_flame_h,
        ),
        _build_hydrogen_flame_vortex(
            hydrogen_x,
            hydrogen_nozzle_z,
            _get_col("Station_Hydrogen"),
            vfx_mats["Mat_VFX_Hydrogen_Vortex"],
        ),
        _build_hydrogen_flame_plume(
            hydrogen_x,
            hydrogen_nozzle_z,
            _get_col("Station_Hydrogen"),
            vfx_mats["Mat_VFX_Hydrogen_Inner"],
            vfx_mats["Mat_VFX_Hydrogen_Plume"],
            target_height=hydrogen_flame_h,
        ),
        _build_plasma_core(
            "neon",
            neon_x,
            _get_col("Station_Neon"),
            vfx_mats["Mat_VFX_Neon_Core"],
            vfx_mats["Mat_VFX_Neon_Halo"],
            anchors.get("neon", {}),
        ),
        *neon_arcs,
    ]

    # Evaluate depsgraph BEFORE hiding transient objects so their world matrices/bboxes stay exact!
    if hasattr(bpy.context, "view_layer") and bpy.context.view_layer is not None:
        bpy.context.view_layer.update()

    # All transient ignition arcs and starting vortex start hidden in steady state
    transient_names = (
        *all_breakdown_arc_object_names("argon"),
        "Hydrogen_Flame_Vortex",
        *all_breakdown_arc_object_names("neon"),
    )
    for transient_name in transient_names:
        obj = bpy.data.objects.get(transient_name)
        if obj is not None:
            obj.hide_render = True
            obj.hide_viewport = True

    # 4. Build darkroom studio softboxes, bokeh rim lights, jewel micro lights & station POINT lights
    lights_created = _build_lights(_get_col("Lights"))

    # 5. Tune Cycles volumetric & darkroom optimization defaults (CPU-friendly; GPU jobs override finer step rates)
    if hasattr(scene, "cycles"):
        scene.cycles.caustics_reflective = False
        scene.cycles.caustics_refractive = False
        scene.cycles.sample_clamp_indirect = 8.0
        scene.cycles.blur_glossy = 1.0
        scene.cycles.volume_bounces = 1
        if hasattr(scene.cycles, "volume_biased"):
            scene.cycles.volume_biased = True
        if hasattr(scene.cycles, "volume_step_rate"):
            scene.cycles.volume_step_rate = 0.85
        if hasattr(scene.cycles, "volume_max_steps"):
            scene.cycles.volume_max_steps = 64
        if hasattr(scene.cycles, "use_light_tree"):
            scene.cycles.use_light_tree = False
    scene.render.use_persistent_data = True
    scene.render.dither_intensity = 0.0

    _save_lab_state(
        scene,
        {
            el: _build_station_state_dict(
                el,
                enabled=True,
                intensity=1.0,
                voltage_kv=STATION_METADATA[el]["default_voltage_kv"],
                flame_turbulence=STATION_METADATA[el]["default_flame_turbulence"],
            )
            for el in VALID_ELEMENTS
        },
    )

    return {
        "vfx_objects": [o.name for o in vfx_objs],
        "vfx_materials": sorted(vfx_mats.keys()),
        "lights": lights_created,
    }


# ---------------------------------------------------------------------------
# Interactive Station State Management & Actuators
# ---------------------------------------------------------------------------


def _build_station_state_dict(
    element: str,
    *,
    enabled: bool,
    intensity: float,
    voltage_kv: float | None,
    flame_turbulence: float | None,
) -> dict[str, Any]:
    meta = STATION_METADATA[element]
    is_tube = element in ("argon", "neon")
    return {
        "element": element,
        "enabled": bool(enabled),
        "intensity": round(float(intensity), 6),
        "voltage_kv": round(float(voltage_kv), 6) if (is_tube and voltage_kv is not None) else None,
        "flame_turbulence": (
            round(float(flame_turbulence), 6)
            if (not is_tube and flame_turbulence is not None)
            else None
        ),
        "label": meta["label"],
        "symbol": meta["symbol"],
        "apparatus": meta["apparatus"],
        "hex_color": meta["hex_color"],
    }


def _load_lab_state(scene: Any) -> dict[str, dict[str, Any]]:
    raw = scene.get("neon_lab_state")
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and all(el in parsed for el in VALID_ELEMENTS):
                return parsed
        except Exception:
            pass
    return {
        el: _build_station_state_dict(
            el,
            enabled=True,
            intensity=1.0,
            voltage_kv=STATION_METADATA[el]["default_voltage_kv"],
            flame_turbulence=STATION_METADATA[el]["default_flame_turbulence"],
        )
        for el in VALID_ELEMENTS
    }


def _save_lab_state(scene: Any, stations: dict[str, dict[str, Any]]) -> None:
    scene["neon_lab_state"] = json.dumps(stations, sort_keys=True)


def _clear_anim_data(datablock: Any) -> None:
    if datablock is not None and getattr(datablock, "animation_data", None) is not None:
        datablock.animation_data_clear()


def _set_jewel_emission(mat_name: str, strength: float, *, clear_anim: bool = True) -> None:
    import bpy

    mat = bpy.data.materials.get(mat_name)
    if mat is None or mat.node_tree is None:
        return
    if clear_anim:
        _clear_anim_data(mat.node_tree)
    bsdf = next((n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if bsdf is not None and "Emission Strength" in bsdf.inputs:
        bsdf.inputs["Emission Strength"].default_value = max(0.0, float(strength))


def configure_station_internal(
    scene: Any,
    *,
    element: str,
    enabled: bool,
    intensity: float = 1.0,
    flame_turbulence: float = 1.0,
    voltage_kv: float = 5.0,
    clear_animation: bool = True,
) -> dict[str, Any]:
    """Apply validated elemental VFX, light, and mechanical actuator states to one station."""
    import bpy

    if element not in VALID_ELEMENTS:
        raise ValueError(f"Unknown element {element!r}; expected one of {VALID_ELEMENTS}")

    enabled_bool = bool(enabled)
    eff_intensity = float(intensity)
    eff_turb = float(flame_turbulence)
    eff_kv = float(voltage_kv)

    updated_objects: list[str] = []
    updated_lights: list[str] = []
    actuators_report: dict[str, Any] = {}

    if element in ("argon", "neon"):
        cap = element.capitalize()
        strike_ok = enabled_bool and eff_intensity > 0.0 and eff_kv >= DISCHARGE_STRIKE_KV
        gain = (eff_intensity * (eff_kv / 5.0)) if strike_ok else 0.0

        # 1. Mechanical toggle switch, faceted jewel crystal & internal jewel micro light
        toggle_name = f"PSU_{cap}_Toggle"
        toggle_obj = bpy.data.objects.get(toggle_name)
        if toggle_obj is not None:
            if clear_animation:
                _clear_anim_data(toggle_obj)
            angle = PSU_TOGGLE_ON_RAD if enabled_bool else PSU_TOGGLE_OFF_RAD
            toggle_obj.rotation_euler[0] = angle
            updated_objects.append(toggle_name)
            actuators_report[toggle_name] = {"axis": "X", "rad": round(angle, 6)}

        jewel_mat_name = "Mat_Jewel_Amethyst" if element == "argon" else "Mat_Jewel_Ruby"
        jewel_em = (JEWEL_EMISSION_ON * min(1.5, max(0.4, eff_intensity))) if enabled_bool else 0.0
        _set_jewel_emission(jewel_mat_name, jewel_em, clear_anim=clear_animation)
        actuators_report[f"PSU_{cap}_Jewel"] = {"material": jewel_mat_name, "emission": round(jewel_em, 4)}

        j_spec = JEWEL_LIGHT_SPECS[element]
        j_lobj = bpy.data.objects.get(j_spec["name"])
        if j_lobj is not None and j_lobj.data is not None:
            if clear_animation:
                _clear_anim_data(j_lobj.data)
            j_lobj.data.energy = float(j_spec["energy"]) if enabled_bool else 0.0
            updated_lights.append(j_lobj.name)

        # 2. Volumetric Plücker plasma core & breakdown arc pool
        core_name = f"{cap}_Plasma_Core"
        core_obj = bpy.data.objects.get(core_name)
        if core_obj is not None:
            if clear_animation:
                _clear_anim_data(core_obj)
            core_obj.hide_render = not strike_ok
            core_obj.hide_viewport = not strike_ok
            core_obj.scale = (1.0, 1.0, 1.0)
            updated_objects.append(core_name)

        for suffix in ("Core", "Halo"):
            mname = f"Mat_VFX_{cap}_{suffix}"
            mat = bpy.data.materials.get(mname)
            if mat is not None:
                if clear_animation and mat.node_tree is not None:
                    _clear_anim_data(mat.node_tree)
                set_vfx_material_alpha_linked(mat, strike_ok)
                set_vfx_material_emission(mat, VFX_EMISSION_DEFAULTS[mname] * gain)

        # Hide all transient breakdown arcs in steady interactive state
        for arc_name in all_breakdown_arc_object_names(element):
            arc_obj = bpy.data.objects.get(arc_name)
            if arc_obj is not None:
                if clear_animation:
                    _clear_anim_data(arc_obj)
                arc_obj.hide_render = True
                arc_obj.hide_viewport = True
                if arc_name == f"{cap}_Breakdown_Arcs":
                    updated_objects.append(arc_name)
        arc_mat = bpy.data.materials.get(f"Mat_VFX_{cap}_Arc")
        if arc_mat is not None:
            if clear_animation and arc_mat.node_tree is not None:
                _clear_anim_data(arc_mat.node_tree)
            set_vfx_material_alpha_linked(arc_mat, False)
            set_vfx_material_emission(arc_mat, 0.0)

        # 3. Station + bench spill lights
        for lspec in STATION_LIGHT_SPECS[element]:
            lobj = bpy.data.objects.get(lspec["name"])
            if lobj is not None and lobj.data is not None:
                if clear_animation:
                    _clear_anim_data(lobj.data)
                lobj.data.energy = float(lspec["energy"]) * gain
                updated_lights.append(lobj.name)

    else:
        # Bunsen burner stations: carbon & hydrogen
        cap = element.capitalize()
        lit = enabled_bool and eff_intensity > 0.0
        gain = eff_intensity if lit else 0.0

        # 1. Rear brass GAS valve handle (+90 deg CCW when OPEN)
        valve_name = f"{cap}_Valve_Handle"
        valve_obj = bpy.data.objects.get(valve_name)
        if valve_obj is not None:
            if clear_animation:
                _clear_anim_data(valve_obj)
            v_angle = VALVE_OPEN_RAD if enabled_bool else VALVE_CLOSED_RAD
            valve_obj.rotation_euler[2] = v_angle
            updated_objects.append(valve_name)
            actuators_report[valve_name] = {"axis": "Z", "rad": round(v_angle, 6)}

        # Carbon needle-valve wheel (+35 deg CCW when OPEN)
        if element == "carbon":
            needle_name = "Carbon_Needle_Knob"
            needle_obj = bpy.data.objects.get(needle_name)
            if needle_obj is not None:
                if clear_animation:
                    _clear_anim_data(needle_obj)
                n_angle = TIRRILL_SPEC.needle_open_rad if enabled_bool else TIRRILL_SPEC.needle_rest_rad
                needle_obj.rotation_euler[0] = n_angle
                updated_objects.append(needle_name)
                actuators_report[needle_name] = {"axis": "X", "rad": round(n_angle, 6)}

        # 2. Volumetric flame meshes & shaders
        plume_scale_z = (0.85 + 0.15 * min(2.5, gain)) if lit else 1.0
        turb_scale = 0.75 + 0.45 * eff_turb

        if element == "carbon":
            for oname, zscale in (("Carbon_Flame_Cone", 1.0), ("Carbon_Flame_Plume", plume_scale_z)):
                obj = bpy.data.objects.get(oname)
                if obj is not None:
                    if clear_animation:
                        _clear_anim_data(obj)
                    obj.hide_render = not lit
                    obj.hide_viewport = not lit
                    obj.scale = (1.0, 1.0, zscale)
                    updated_objects.append(oname)
            for mname in (
                "Mat_VFX_Carbon_Cone",
                "Mat_VFX_Carbon_Plume_Core",
                "Mat_VFX_Carbon_Plume_Outer",
            ):
                mat = bpy.data.materials.get(mname)
                if mat is not None:
                    if clear_animation and mat.node_tree is not None:
                        _clear_anim_data(mat.node_tree)
                    set_vfx_material_alpha_linked(mat, lit)
                    set_vfx_material_emission(mat, VFX_EMISSION_DEFAULTS[mname] * gain)
                    if "Plume" in mname:
                        set_vfx_mapping_scale(mat, turb_scale)
        else:
            # Hydrogen: keep starting vortex hidden in steady state
            vortex_obj = bpy.data.objects.get("Hydrogen_Flame_Vortex")
            if vortex_obj is not None:
                if clear_animation:
                    _clear_anim_data(vortex_obj)
                vortex_obj.hide_render = True
                vortex_obj.hide_viewport = True
                updated_objects.append("Hydrogen_Flame_Vortex")
            vortex_mat = bpy.data.materials.get("Mat_VFX_Hydrogen_Vortex")
            if vortex_mat is not None:
                if clear_animation and vortex_mat.node_tree is not None:
                    _clear_anim_data(vortex_mat.node_tree)
                set_vfx_material_alpha_linked(vortex_mat, False)
                set_vfx_material_emission(vortex_mat, 0.0)

            plume_obj = bpy.data.objects.get("Hydrogen_Flame_Plume")
            if plume_obj is not None:
                if clear_animation:
                    _clear_anim_data(plume_obj)
                plume_obj.hide_render = not lit
                plume_obj.hide_viewport = not lit
                plume_obj.scale = (1.0, 1.0, plume_scale_z)
                updated_objects.append("Hydrogen_Flame_Plume")

            for mname in ("Mat_VFX_Hydrogen_Inner", "Mat_VFX_Hydrogen_Plume"):
                mat = bpy.data.materials.get(mname)
                if mat is not None:
                    if clear_animation and mat.node_tree is not None:
                        _clear_anim_data(mat.node_tree)
                    set_vfx_material_alpha_linked(mat, lit)
                    set_vfx_material_emission(mat, VFX_EMISSION_DEFAULTS[mname] * gain)
                    if mname == "Mat_VFX_Hydrogen_Plume":
                        set_vfx_mapping_scale(mat, turb_scale)

        # 3. Station + bench spill lights
        for lspec in STATION_LIGHT_SPECS[element]:
            lobj = bpy.data.objects.get(lspec["name"])
            if lobj is not None and lobj.data is not None:
                if clear_animation:
                    _clear_anim_data(lobj.data)
                lobj.data.energy = float(lspec["energy"]) * gain
                updated_lights.append(lobj.name)

    # Persist updated station state on scene
    all_states = _load_lab_state(scene)
    station_dict = _build_station_state_dict(
        element,
        enabled=enabled_bool,
        intensity=eff_intensity,
        voltage_kv=eff_kv if element in ("argon", "neon") else None,
        flame_turbulence=eff_turb if element in ("carbon", "hydrogen") else None,
    )
    all_states[element] = station_dict
    _save_lab_state(scene, all_states)

    return {
        "element": element,
        "enabled": enabled_bool,
        "intensity": round(eff_intensity, 6),
        "flame_turbulence": station_dict["flame_turbulence"],
        "voltage_kv": station_dict["voltage_kv"],
        "effective_gain": round(gain, 6),
        "station": station_dict,
        "actuators": actuators_report,
        "vfx_objects": list(STATION_METADATA[element]["vfx_objects"]),
        "updated_objects": updated_objects,
        "updated_lights": updated_lights,
    }


def apply_preset_states(scene: Any, preset: str) -> dict[str, dict[str, Any]]:
    """Apply static station states for any non-animated preset (or initial steady state)."""
    if preset not in PRESET_STATION_DEFAULTS:
        raise ValueError(f"Unknown preset {preset!r}; expected one of {VALID_PRESETS}")
    cfg = PRESET_STATION_DEFAULTS[preset]
    for el in VALID_ELEMENTS:
        st = cfg[el]
        configure_station_internal(
            scene,
            element=el,
            enabled=bool(st["enabled"]),
            intensity=float(st.get("intensity", 1.0)),
            flame_turbulence=float(st.get("flame_turbulence", 1.0)),
            voltage_kv=float(st.get("voltage_kv", 5.0)),
            clear_animation=True,
        )
    return _load_lab_state(scene)


def get_persisted_stations_state(scene: Any) -> dict[str, dict[str, Any]]:
    """Read current persisted station states from ``scene['neon_lab_state']``."""
    return _load_lab_state(scene)
