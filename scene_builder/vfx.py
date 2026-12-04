"""Elemental VFX geometry, packed glTF+Cycles PBR shaders, studio/station lights & controls.

Implements Features F13 (Argon), F14 (Carbon CH4), F15 (Hydrogen), and F16 (Neon).

Critical Blender 5.2.5 LTS & glTF 2.0 invariants:
- ZERO top-level ``bpy``, ``bmesh``, ``mathutils``, ``PIL``, or ``scipy`` imports.
- Every VFX material uses a SINGLE ``ShaderNodeOutputMaterial(target="ALL")``
  connected directly to ``ShaderNodeBsdfPrincipled`` + Method-A packed pure-NumPy
  RGBA textures (bare ASCII names via ``scene_builder.textures.array_to_blender_image``),
  guaranteeing 0 glTF white fallbacks and full ``KHR_materials_emissive_strength``.
- Cycles CPU optimizations: ``mat.cycles.emission_sampling = "NONE"``,
  ``obj.visible_shadow = False``, ``obj.visible_diffuse = False`` (preserving
  ``visible_camera``, ``visible_glossy``, and ``visible_transmission``).
- Exact ``BVHTree.overlap == 0`` clearance inside M2 Plücker borosilicate tubes
  (``Z in [0.248, 0.374]``, outer capillary ``r = 0.0036 m < 0.0052 m``).
- Disabled stations set ``hide_render=True``, ``hide_viewport=True``,
  ``Emission Strength=0.0``, unlinked ``Alpha=0.0``, station lights ``0.0 W``,
  and resting mechanical actuators so unlit glass stays 100% crystal-clear.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from .config import (
    DISCHARGE_TUBE_SPEC,
    PSU_TOGGLE_OFF_RAD,
    PSU_TOGGLE_ON_RAD,
    STATIONS_BY_ID,
    TIRRILL_SPEC,
    VALVE_CLOSED_RAD,
    VALVE_OPEN_RAD,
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
        "lights": ("Light_Station_Argon", "Light_Bench_Argon"),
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
        "lights": ("Light_Station_Neon", "Light_Bench_Neon"),
    },
}

# Nominal steady-state emission strengths (Cycles AgX - Punchy + glTF KHR_materials_emissive_strength)
VFX_EMISSION_DEFAULTS: dict[str, float] = {
    "Mat_VFX_Argon_Core": 22.0,
    "Mat_VFX_Argon_Halo": 15.0,
    "Mat_VFX_Argon_Arc": 0.0,
    "Mat_VFX_Carbon_Cone": 22.0,
    "Mat_VFX_Carbon_Plume_Core": 16.0,
    "Mat_VFX_Carbon_Plume_Outer": 7.5,
    "Mat_VFX_Hydrogen_Vortex": 0.0,
    "Mat_VFX_Hydrogen_Inner": 9.5,
    "Mat_VFX_Hydrogen_Plume": 4.8,
    "Mat_VFX_Neon_Core": 24.0,
    "Mat_VFX_Neon_Halo": 18.0,
    "Mat_VFX_Neon_Arc": 0.0,
}

# Representative linear RGB defaults on Principled BSDF Emission Color sockets
# (calibrated for AgX - Punchy highlight saturation across all 4 elements)
VFX_LINEAR_RGB_DEFAULTS: dict[str, tuple[float, float, float, float]] = {
    "Mat_VFX_Argon_Core": (0.60, 0.44, 1.00, 1.0),
    "Mat_VFX_Argon_Halo": (0.18, 0.06, 1.00, 1.0),
    "Mat_VFX_Argon_Arc": (0.84, 0.74, 1.00, 1.0),
    "Mat_VFX_Carbon_Cone": (0.00, 0.86, 1.00, 1.0),
    "Mat_VFX_Carbon_Plume_Core": (1.00, 0.62, 0.08, 1.0),
    "Mat_VFX_Carbon_Plume_Outer": (1.00, 0.24, 0.01, 1.0),
    "Mat_VFX_Hydrogen_Vortex": (0.28, 0.52, 1.00, 1.0),
    "Mat_VFX_Hydrogen_Inner": (0.36, 0.62, 1.00, 1.0),
    "Mat_VFX_Hydrogen_Plume": (0.14, 0.34, 0.88, 1.0),
    "Mat_VFX_Neon_Core": (1.00, 0.30, 0.09, 1.0),
    "Mat_VFX_Neon_Halo": (1.00, 0.035, 0.008, 1.0),
    "Mat_VFX_Neon_Arc": (1.00, 0.68, 0.48, 1.0),
}

# Calibrated dark-studio + elemental spill light energies (Watts)
STUDIO_LIGHT_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "Light_Studio_KeyTop",
        "type": "AREA",
        "shape": "RECTANGLE",
        "size": 1.80,
        "size_y": 0.80,
        "location": (0.00, -0.25, 1.35),
        "target": (0.00, 0.00, 0.16),
        "color": (0.90, 0.94, 1.00),
        "energy": 12.0,
    },
    {
        "name": "Light_Studio_RimLeft",
        "type": "AREA",
        "shape": "RECTANGLE",
        "size": 0.80,
        "size_y": 0.50,
        "location": (-1.45, 0.38, 0.65),
        "target": (-0.20, 0.00, 0.22),
        "color": (0.85, 0.92, 1.00),
        "energy": 10.0,
    },
    {
        "name": "Light_Studio_RimRight",
        "type": "AREA",
        "shape": "RECTANGLE",
        "size": 0.80,
        "size_y": 0.50,
        "location": (1.45, 0.38, 0.65),
        "target": (0.20, 0.00, 0.22),
        "color": (1.00, 0.92, 0.84),
        "energy": 10.0,
    },
    {
        "name": "Light_Studio_FrontFill",
        "type": "AREA",
        "shape": "RECTANGLE",
        "size": 1.60,
        "size_y": 0.60,
        "location": (0.00, -1.25, 0.36),
        "target": (0.00, 0.00, 0.12),
        "color": (0.94, 0.96, 1.00),
        "energy": 5.5,
    },
)

STATION_LIGHT_SPECS: dict[str, tuple[dict[str, Any], ...]] = {
    "argon": (
        {
            "name": "Light_Station_Argon",
            "location": (-0.54, -0.025, 0.295),
            "radius": 0.035,
            "color": (0.36, 0.22, 1.00),
            "energy": 14.0,
        },
        {
            "name": "Light_Bench_Argon",
            "location": (-0.54, -0.095, 0.145),
            "radius": 0.065,
            "color": (0.32, 0.18, 1.00),
            "energy": 4.2,
        },
    ),
    "carbon": (
        {
            "name": "Light_Station_Carbon",
            "location": (-0.18, -0.020, 0.330),
            "radius": 0.045,
            "color": (1.00, 0.50, 0.08),
            "energy": 20.0,
        },
        {
            "name": "Light_Bench_Carbon",
            "location": (-0.18, -0.085, 0.145),
            "radius": 0.065,
            "color": (1.00, 0.54, 0.12),
            "energy": 5.5,
        },
    ),
    "hydrogen": (
        {
            "name": "Light_Station_Hydrogen",
            "location": (0.18, -0.015, 0.300),
            "radius": 0.030,
            "color": (0.26, 0.48, 1.00),
            "energy": 4.0,
        },
        {
            "name": "Light_Bench_Hydrogen",
            "location": (0.18, -0.080, 0.130),
            "radius": 0.055,
            "color": (0.28, 0.50, 1.00),
            "energy": 1.4,
        },
    ),
    "neon": (
        {
            "name": "Light_Station_Neon",
            "location": (0.54, -0.025, 0.295),
            "radius": 0.035,
            "color": (1.00, 0.09, 0.025),
            "energy": 18.0,
        },
        {
            "name": "Light_Bench_Neon",
            "location": (0.54, -0.095, 0.145),
            "radius": 0.065,
            "color": (1.00, 0.10, 0.025),
            "energy": 5.5,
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
# Pure-NumPy Deterministic Packed VFX Texture Generators (Dual-Runtime Safe)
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
    striations: int = 18,
    striation_depth: float = 0.28,
    seed: int = 1001,
) -> np.ndarray:
    """Generate top-down (H, W, 4) uint8 RGBA texture for striated Plücker discharge plasma.

    In Blender UV space, ``array_to_blender_image`` flips vertically, so row ``y=0``
    corresponds to UV ``v=1.0`` (anode top) and row ``y=H-1`` to UV ``v=0.0`` (cathode bottom).
    """
    v_top_down = np.linspace(1.0, 0.0, height, dtype=np.float64)[:, None]  # v=1 top, v=0 bottom
    u = np.linspace(0.0, 1.0, width, dtype=np.float64)[None, :]

    # Cathode dark space near bottom (v in [0, 0.10]) and anode dark space near top (v in [0.90, 1.0])
    bot_env = _smoothstep(0.00, 0.11, v_top_down)
    top_env = 1.0 - _smoothstep(0.89, 1.00, v_top_down)
    axial_env = bot_env * top_env

    # Brightest plasma column concentrated in constricted capillary (v in [0.24, 0.82])
    cap_boost = _smoothstep(0.14, 0.28, v_top_down) * (1.0 - _smoothstep(0.76, 0.90, v_top_down))

    # Crisp standing-wave horizontal ionization striations with subtle azimuthal shimmer
    noise = _fbm_2d(height, width, ((4, 16, 0.6), (8, 32, 0.4)), seed=seed)
    phase = 2.0 * math.pi * striations * v_top_down + 0.35 * (noise - 0.5)
    striation = (1.0 - striation_depth) + striation_depth * (0.5 + 0.5 * np.sin(phase))

    # Subtle circumferential modulation so tube looks organic, never flat plastic
    az_mod = 0.94 + 0.06 * np.sin(2.0 * math.pi * 2.0 * u + 0.5 * noise)
    hot = np.clip((0.35 + 0.65 * cap_boost) * striation * az_mod, 0.0, 1.0)

    lin = np.empty((height, width, 3), dtype=np.float64)
    for c in range(3):
        lin[:, :, c] = edge_lin[c] * (1.0 - hot) + core_lin[c] * hot

    alpha = np.clip(axial_env * (0.62 + 0.38 * cap_boost) * (0.78 + 0.22 * striation) * alpha_max, 0.0, 1.0)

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
    env = _smoothstep(0.0, 0.06, v) * (1.0 - _smoothstep(0.92, 1.0, v))
    alpha = np.clip(0.35 + 0.65 * env * (0.7 + 0.3 * noise), 0.0, 1.0)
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
    # Bright luminous reaction zone concentrated toward the upper conical sheet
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
    """Generate a vertically & horizontally seamless turbulent flame texture for UV scrolling."""
    turb = _fbm_2d(height, width, octaves, seed=seed)
    detail = _fbm_2d(height, width, ((12, 24, 0.6), (24, 48, 0.4)), seed=seed + 53)
    # Emphasize vertical billowing flame tongues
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
                core_lin=_srgb_hex_to_linear("#E2D8FF"),
                edge_lin=_srgb_hex_to_linear("#8D6BFF"),
                alpha_max=0.92,
                striations=18,
                striation_depth=0.28,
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
                alpha_max=0.48,
                striations=18,
                striation_depth=0.26,
                seed=1102,
            ),
        ),
        "Mat_VFX_Argon_Arc": (
            "vfx_argon_arc.png",
            _make_arc_texture(
                width=64,
                height=128,
                hot_lin=_srgb_hex_to_linear("#F5F0FF"),
                outer_lin=_srgb_hex_to_linear("#A68BFF"),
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
                alpha_max=0.92,
                flutes=16,
                seed=2101,
            ),
        ),
        "Mat_VFX_Carbon_Plume_Core": (
            "vfx_carbon_plume_core.png",
            _make_tileable_flame_texture(
                width=256,
                height=512,
                hot_lin=_srgb_hex_to_linear("#FFEA80"),
                cool_lin=_srgb_hex_to_linear("#FF8E0C"),
                alpha_lo=0.22,
                alpha_hi=0.78,
                octaves=((4, 6, 0.45), (8, 12, 0.35), (16, 24, 0.20)),
                seed=2102,
            ),
        ),
        "Mat_VFX_Carbon_Plume_Outer": (
            "vfx_carbon_plume_outer.png",
            _make_tileable_flame_texture(
                width=256,
                height=512,
                hot_lin=_srgb_hex_to_linear("#FF6A08"),
                cool_lin=_srgb_hex_to_linear("#B02202"),
                alpha_lo=0.05,
                alpha_hi=0.38,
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
                alpha_max=0.72,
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
                alpha_lo=0.08,
                alpha_hi=0.34,
                octaves=((4, 8, 0.50), (8, 16, 0.30), (16, 32, 0.20)),
                seed=3102,
            ),
        ),
        "Mat_VFX_Neon_Core": (
            "vfx_neon_core.png",
            _make_plasma_texture(
                width=128,
                height=512,
                core_lin=_srgb_hex_to_linear("#FFC09A"),
                edge_lin=_srgb_hex_to_linear("#FF5424"),
                alpha_max=0.94,
                striations=18,
                striation_depth=0.28,
                seed=4101,
            ),
        ),
        "Mat_VFX_Neon_Halo": (
            "vfx_neon_halo.png",
            _make_plasma_texture(
                width=128,
                height=512,
                core_lin=(1.00, 0.06, 0.015),  # fiery elemental vermilion-crimson (R >> G > B)
                edge_lin=(0.92, 0.025, 0.006),
                alpha_max=0.48,
                striations=18,
                striation_depth=0.25,
                seed=4102,
            ),
        ),
        "Mat_VFX_Neon_Arc": (
            "vfx_neon_arc.png",
            _make_arc_texture(
                width=64,
                height=128,
                hot_lin=_srgb_hex_to_linear("#FFE8D4"),
                outer_lin=_srgb_hex_to_linear("#FF885C"),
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
        # Taper from r_bot at cathode dark space (0.248) to r_bulb at lower bulb shoulder (0.260)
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
    # Taper gently toward anode dark space (0.374)
    t = max(0.0, min(1.0, (z - spec.glass_upper_bulb_z_min) / max(z_max - spec.glass_upper_bulb_z_min, 1e-6)))
    s = 0.5 - 0.5 * math.cos(math.pi * t)
    return r_bulb + (r_top - r_bulb) * s


# ---------------------------------------------------------------------------
# Blender Material & Geometry Builders (Strictly Lazy bpy/bmesh/mathutils)
# ---------------------------------------------------------------------------


def _build_vfx_material(
    mat_name: str,
    image: Any,
    *,
    emission_strength: float,
    emission_rgb_default: tuple[float, float, float, float],
    scroll_uv: bool = False,
    alpha_linked: bool = True,
) -> Any:
    """Build a single-output glTF+Cycles Principled BSDF emissive VFX material."""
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

    nt.links.new(tc.outputs["UV"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
    if alpha_linked:
        nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Cycles CPU speed optimization: analytical station POINT lights handle scene lighting
    if hasattr(mat, "cycles") and hasattr(mat.cycles, "emission_sampling"):
        mat.cycles.emission_sampling = "NONE"

    return mat


def set_vfx_material_alpha_linked(mat: Any, linked: bool) -> None:
    """Link ``VFXTexture.Alpha -> PrincipledBSDF.Alpha`` when enabled, or unlink & zero."""
    if mat is None or mat.node_tree is None:
        return
    nt = mat.node_tree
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
    """Set scalar ``Emission Strength`` on a VFX Principled BSDF material."""
    if mat is None or mat.node_tree is None:
        return
    bsdf = mat.node_tree.nodes.get("PrincipledBSDF") or next(
        (n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"),
        None,
    )
    if bsdf is not None and "Emission Strength" in bsdf.inputs:
        bsdf.inputs["Emission Strength"].default_value = max(0.0, float(strength))


def set_vfx_mapping_scale(mat: Any, scale_z: float) -> None:
    """Adjust flame turbulence UV density on ``UVMapping`` node."""
    if mat is None or mat.node_tree is None:
        return
    mapping = mat.node_tree.nodes.get("UVMapping")
    if mapping is not None and "Scale" in mapping.inputs:
        s = max(0.3, min(4.0, float(scale_z)))
        mapping.inputs["Scale"].default_value = (1.0, s, 1.0)


def _configure_vfx_object_flags(obj: Any) -> None:
    """Apply Cycles CPU optimization ray flags to a VFX emissive shell mesh."""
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


def _add_uv_lathe_shell(
    bm: Any,
    uv_layer: Any,
    rings_xyz: list[list[tuple[float, float, float]]],
    v_coords: list[float],
    *,
    mat_idx: int = 0,
    cap_bottom: bool = False,
    cap_top: bool = False,
) -> None:
    """Build a quad-strip shell from precomputed rings with smooth cylindrical UVs."""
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
    collection.objects.link(obj)
    _configure_vfx_object_flags(obj)
    return obj


def _add_tube_along_polyline(
    bm: Any,
    uv_layer: Any,
    points: list[tuple[float, float, float]],
    radii: list[float],
    *,
    sides: int = 8,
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

        # Parallel transport frame to prevent twisting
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
    """Build 2-shell contoured Plücker plasma core strictly clear of glass & electrode cups."""
    import bmesh

    # Consume M2 anchors while guaranteeing strict +2.0 mm cathode / +4.0 mm anode dark spaces
    cathode_top_z = float(anchors.get("cathode_top", [x_st, 0.0, 0.246])[2])
    anode_bot_z = float(anchors.get("anode_bottom", [x_st, 0.0, 0.378])[2])
    z_min = max(0.2480, cathode_top_z + 0.0020)
    z_max = min(0.3740, anode_bot_z - 0.0040)

    # Dense Z sampling around cosine pinch transitions for exact clearance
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
    # Cap strictly at +1.6 mm radial clearance in capillary (0.0036 <= 0.0052 - 0.0016)
    halo_r_cap = min(0.0036, cap_in - 0.0016)
    halo_r_bulb = min(0.0086, bulb_in - 0.0046)
    core_r_cap = min(0.0022, halo_r_cap - 0.0012)
    core_r_bulb = min(0.0048, halo_r_bulb - 0.0032)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    segs = 28

    # Shell 0: bright inner capillary core
    inner_rings: list[list[tuple[float, float, float]]] = []
    for z in z_samples:
        r = _plasma_shell_radius(z, core_r_bulb, core_r_cap, 0.0036, 0.0030)
        inner_rings.append(
            [
                (r * math.cos(2.0 * math.pi * s / segs), r * math.sin(2.0 * math.pi * s / segs), z)
                for s in range(segs)
            ]
        )
    _add_uv_lathe_shell(bm, uv_layer, inner_rings, v_coords, mat_idx=0, cap_bottom=True, cap_top=True)

    # Shell 1: outer soft striated halo
    outer_rings: list[list[tuple[float, float, float]]] = []
    for z in z_samples:
        r = _plasma_shell_radius(z, halo_r_bulb, halo_r_cap, 0.0068, 0.0055)
        outer_rings.append(
            [
                (r * math.cos(2.0 * math.pi * s / segs), r * math.sin(2.0 * math.pi * s / segs), z)
                for s in range(segs)
            ]
        )
    _add_uv_lathe_shell(bm, uv_layer, outer_rings, v_coords, mat_idx=1, cap_bottom=True, cap_top=True)

    obj_name = f"{station_id.capitalize()}_Plasma_Core"
    return _create_mesh_object(bm, obj_name, collection, [core_mat, halo_mat], location=(x_st, 0.0, 0.0))


def _build_breakdown_arcs(
    station_id: str,
    x_st: float,
    collection: Any,
    arc_mat: Any,
) -> Any:
    """Build jagged high-voltage breakdown arc filaments strictly inside the glass bore."""
    import bmesh

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    def _clamp_pt(px: float, py: float, pz: float, r_tube: float) -> tuple[float, float, float]:
        max_r = max(0.0005, plucker_inner_radius_at_z(pz) - 0.0020 - r_tube)
        cur_r = math.hypot(px, py)
        if cur_r > max_r and cur_r > 1e-8:
            scale = max_r / cur_r
            px *= scale
            py *= scale
        return (px, py, pz)

    rng = np.random.default_rng(18001 if station_id == "argon" else 48001)

    if station_id == "argon":
        # 4 branching jagged violet sparks leaping from cathode rim (Z=0.249) up into capillary (Z=0.312)
        branch_specs = (
            (0.0, 0.0052, 0.2490, 0.3120, 0.00085, 0.00045, 16),
            (1.65, 0.0055, 0.2490, 0.2960, 0.00070, 0.00038, 13),
            (3.25, 0.0050, 0.2490, 0.3040, 0.00075, 0.00040, 14),
            (4.80, 0.0054, 0.2490, 0.2860, 0.00065, 0.00035, 12),
        )
    else:
        # 1 bold vertical white-peach breakdown filament shooting cathode -> capillary -> upper flare + 2 forks
        branch_specs = (
            (0.35, 0.0042, 0.2490, 0.3650, 0.00095, 0.00055, 22),
            (2.20, 0.0046, 0.2520, 0.3180, 0.00062, 0.00032, 14),
            (4.50, 0.0044, 0.2560, 0.3360, 0.00058, 0.00030, 14),
        )

    for base_ang, r_start, z0, z1, rad0, rad1, n_seg in branch_specs:
        pts: list[tuple[float, float, float]] = []
        rads: list[float] = []
        for i in range(n_seg + 1):
            t = i / float(n_seg)
            z = z0 + (z1 - z0) * t
            r_tube = rad0 * (1.0 - t) + rad1 * t
            # Converge smoothly toward axis through capillary with sharp jagged kinks
            base_r = r_start * (1.0 - t) ** 1.4
            ang = base_ang + 0.65 * t + float(rng.uniform(-0.35, 0.35)) * (1.0 - 0.5 * t)
            jitter = float(rng.uniform(-0.0014, 0.0014)) * math.sin(math.pi * t)
            px = base_r * math.cos(ang) + jitter * math.cos(ang + 1.1)
            py = base_r * math.sin(ang) + jitter * math.sin(ang + 1.1)
            pts.append(_clamp_pt(px, py, z, r_tube))
            rads.append(r_tube)
        _add_tube_along_polyline(bm, uv_layer, pts, rads, sides=7, mat_idx=0)

    obj_name = f"{station_id.capitalize()}_Breakdown_Arcs"
    return _create_mesh_object(bm, obj_name, collection, [arc_mat], location=(x_st, 0.0, 0.0))


def _build_carbon_flame_cone(
    x_st: float,
    nozzle_z: float,
    collection: Any,
    cone_mat: Any,
) -> Any:
    """Build 2 concentric 16-flute cyan C2 Swan premix inner cone shells anchored at nozzle tip."""
    import bmesh

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    segs = 40
    flutes = TIRRILL_SPEC.crown_slot_count  # 16

    shell_specs = (
        (-0.0015, 0.0480, 0.0082, 0.0009, 0.045),  # inner core cone
        (-0.0015, 0.0550, 0.0102, 0.0014, 0.075),  # outer fluted reaction sheet
    )
    for z_lo, z_hi, r_base, r_tip, flute_amp in shell_specs:
        n_rings = 18
        rings: list[list[tuple[float, float, float]]] = []
        v_coords: list[float] = []
        for ri in range(n_rings):
            t = ri / float(n_rings - 1)
            z = z_lo + (z_hi - z_lo) * t
            # Crisp parabolic bunsen cone taper
            r_nom = r_base * ((1.0 - t) ** 0.72) + r_tip * t
            flute_scale = flute_amp * (1.0 - t) ** 1.3
            ring: list[tuple[float, float, float]] = []
            for s in range(segs):
                ang = 2.0 * math.pi * s / float(segs)
                r = r_nom * (1.0 + flute_scale * math.cos(flutes * ang))
                ring.append((r * math.cos(ang), r * math.sin(ang), z))
            rings.append(ring)
            v_coords.append(t)
        _add_uv_lathe_shell(bm, uv_layer, rings, v_coords, mat_idx=0, cap_bottom=False, cap_top=True)

    return _create_mesh_object(bm, "Carbon_Flame_Cone", collection, [cone_mat], location=(x_st, 0.0, nozzle_z))


def _build_carbon_flame_plume(
    x_st: float,
    nozzle_z: float,
    collection: Any,
    core_mat: Any,
    outer_mat: Any,
    target_height: float = 0.210,
) -> Any:
    """Build 3 nested C-infinity smooth billowing flame shells rising cleanly above the cyan C2 cone."""
    import bmesh

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    segs = 48
    n_rings = 36

    # Beta-envelope peak normalization: t^a * (1 - t)^b peaks at t = a / (a + b)
    a_exp, b_exp = 0.62, 1.48
    t_pk = a_exp / (a_exp + b_exp)
    beta_peak = (t_pk ** a_exp) * ((1.0 - t_pk) ** b_exp)

    # 3 concentric shells starting cleanly above/around the cyan C2 Swan cone tip (0.055 m):
    # - Shell 0 (core): luminous golden-yellow core emerging from cyan reaction tip (z_lo=0.036 m)
    # - Shell 1 (mid): billowing orange incandescent mantle (z_lo=0.026 m)
    # - Shell 2 (outer): soft wispy amber soot envelope (z_lo=0.018 m)
    shell_specs = (
        (0.036, target_height * 0.80, 0.0028, 0.0138, 0.0005, 0.0022, 0.0, 0),
        (0.026, target_height * 0.94, 0.0052, 0.0218, 0.0006, 0.0038, 1.4, 1),
        (0.018, target_height * 1.03, 0.0074, 0.0278, 0.0005, 0.0054, 2.7, 1),
    )

    for z_lo, z_hi, r_base, r_max, r_tip, sway_amp, phase_off, mat_idx in shell_specs:
        rings: list[list[tuple[float, float, float]]] = []
        v_coords: list[float] = []
        for ri in range(n_rings):
            t = ri / float(n_rings - 1)
            z = z_lo + (z_hi - z_lo) * t
            # Smooth C-infinity Beta teardrop profile (zero geometric shoulder kinks)
            beta_val = ((max(t, 1e-6) ** a_exp) * (max(1.0 - t, 1e-6) ** b_exp)) / beta_peak
            base_blend = r_base * ((1.0 - t) ** 3.2)
            r_nom = base_blend + (r_max - 0.35 * base_blend) * beta_val + r_tip * (t ** 2)

            # Organic upward flickering flame-tongue sway
            sway_env = (t ** 1.15) * (1.0 - 0.15 * t)
            cx = sway_amp * math.sin(2.0 * math.pi * 1.45 * t + phase_off) * sway_env
            cy = sway_amp * 0.72 * math.cos(2.0 * math.pi * 1.20 * t + phase_off * 1.3) * sway_env

            ring: list[tuple[float, float, float]] = []
            for s in range(segs):
                ang = 2.0 * math.pi * s / float(segs)
                lobe = 1.0 + 0.11 * math.sin(3.0 * ang + 5.2 * t + phase_off) * math.sin(math.pi * t)
                lobe += 0.06 * math.cos(5.0 * ang - 7.0 * t + phase_off) * math.sin(math.pi * t)
                r = max(0.0004, r_nom * lobe)
                ring.append((cx + r * math.cos(ang), cy + r * math.sin(ang), z))
            rings.append(ring)
            v_coords.append(t)
        _add_uv_lathe_shell(bm, uv_layer, rings, v_coords, mat_idx=mat_idx, cap_bottom=False, cap_top=True)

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
    """Build buoyant translucent pale-blue starting vortex ring (mushroom puff) for S13 f405."""
    import bmesh

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    segs = 28

    # Toroidal mushroom cap (R_major=0.015 m, r_minor=0.008 m) revolved in local space around origin
    n_torus = 18
    r_major = 0.0150
    r_minor = 0.0080
    torus_rings: list[list[tuple[float, float, float]]] = []
    torus_vs: list[float] = []
    for ri in range(n_torus + 1):
        t = ri / float(n_torus)
        phi = 2.0 * math.pi * t
        r_ring = max(0.0012, r_major + r_minor * math.cos(phi))
        z_ring = r_minor * math.sin(phi) * 0.88
        ring: list[tuple[float, float, float]] = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / float(segs)
            wobble = 1.0 + 0.05 * math.sin(4.0 * ang + phi)
            ring.append((r_ring * wobble * math.cos(ang), r_ring * wobble * math.sin(ang), z_ring))
        torus_rings.append(ring)
        torus_vs.append(t)
    _add_uv_lathe_shell(bm, uv_layer, torus_rings, torus_vs, mat_idx=0, cap_bottom=False, cap_top=False)

    # Narrow rising pinch stem beneath mushroom cap
    stem_rings: list[list[tuple[float, float, float]]] = []
    stem_vs: list[float] = []
    for ri in range(8):
        t = ri / 7.0
        z_s = -0.026 + 0.030 * t
        r_s = 0.0072 * (1.0 - 0.55 * math.sin(math.pi * t)) + 0.0015 * t
        stem_rings.append(
            [
                (r_s * math.cos(2.0 * math.pi * s / segs), r_s * math.sin(2.0 * math.pi * s / segs), z_s)
                for s in range(segs)
            ]
        )
        stem_vs.append(t)
    _add_uv_lathe_shell(bm, uv_layer, stem_rings, stem_vs, mat_idx=0, cap_bottom=True, cap_top=True)

    return _create_mesh_object(
        bm,
        "Hydrogen_Flame_Vortex",
        collection,
        [vortex_mat],
        location=(x_st, 0.0, nozzle_z + 0.043),
    )


def _build_hydrogen_flame_plume(
    x_st: float,
    nozzle_z: float,
    collection: Any,
    inner_mat: Any,
    plume_mat: Any,
    target_height: float = 0.155,
) -> Any:
    """Build slender low-luminosity laminar sapphire-blue Hydrogen flame (<40% width of Carbon)."""
    import bmesh

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    segs = 36

    # Shell 0: crisp laminar pale ice-blue inner premix cone (Z_local in [-0.001, +0.039])
    inner_rings: list[list[tuple[float, float, float]]] = []
    inner_vs: list[float] = []
    for ri in range(14):
        t = ri / 13.0
        z = -0.0010 + 0.0400 * t
        r = 0.0078 * ((1.0 - t) ** 0.82) + 0.0010 * t
        inner_rings.append(
            [
                (r * math.cos(2.0 * math.pi * s / segs), r * math.sin(2.0 * math.pi * s / segs), z)
                for s in range(segs)
            ]
        )
        inner_vs.append(t)
    _add_uv_lathe_shell(bm, uv_layer, inner_rings, inner_vs, mat_idx=0, cap_bottom=False, cap_top=True)

    # Shell 1: slender translucent sapphire outer plume (C-infinity Beta profile, r_max = 0.0112 m)
    outer_rings: list[list[tuple[float, float, float]]] = []
    outer_vs: list[float] = []
    n_rings = 28
    a_exp, b_exp = 0.45, 1.55
    t_pk = a_exp / (a_exp + b_exp)
    beta_peak = (t_pk ** a_exp) * ((1.0 - t_pk) ** b_exp)
    for ri in range(n_rings):
        t = ri / float(n_rings - 1)
        z = 0.0015 + (target_height - 0.0015) * t
        beta_val = ((max(t, 1e-6) ** a_exp) * (max(1.0 - t, 1e-6) ** b_exp)) / beta_peak
        base_blend = 0.0080 * ((1.0 - t) ** 3.5)
        r_nom = base_blend + (0.0112 - 0.30 * base_blend) * beta_val + 0.0004 * (t ** 2)
        cx = 0.0008 * math.sin(2.0 * math.pi * 1.1 * t) * (t ** 1.4)
        cy = 0.0006 * math.cos(2.0 * math.pi * 1.0 * t) * (t ** 1.4)
        outer_rings.append(
            [
                (
                    cx + r_nom * math.cos(2.0 * math.pi * s / segs),
                    cy + r_nom * math.sin(2.0 * math.pi * s / segs),
                    z,
                )
                for s in range(segs)
            ]
        )
        outer_vs.append(t)
    _add_uv_lathe_shell(bm, uv_layer, outer_rings, outer_vs, mat_idx=1, cap_bottom=False, cap_top=True)

    return _create_mesh_object(
        bm,
        "Hydrogen_Flame_Plume",
        collection,
        [inner_mat, plume_mat],
        location=(x_st, 0.0, nozzle_z),
    )


def _build_lights(lights_col: Any) -> list[str]:
    """Create calibrated dark-studio AREA lights and 8 station/bench POINT spill lights."""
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
            ldata.spread = math.radians(105.0)

        lobj = bpy.data.objects.new(name, ldata)
        loc = Vector(spec["location"])
        tgt = Vector(spec["target"])
        lobj.location = loc
        lobj.rotation_euler = (tgt - loc).to_track_quat("-Z", "Y").to_euler()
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
    """Build all 8 canonical VFX meshes, 12 glTF+Cycles VFX materials, and 12 lab lights."""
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

    # 1. Generate and pack all 12 pure-NumPy RGBA VFX textures via Method A
    raw_vfx_tex = generate_vfx_textures()
    vfx_mats: dict[str, Any] = {}
    scroll_mats = {
        "Mat_VFX_Carbon_Plume_Core",
        "Mat_VFX_Carbon_Plume_Outer",
        "Mat_VFX_Hydrogen_Plume",
    }
    transient_mats = {
        "Mat_VFX_Argon_Arc",
        "Mat_VFX_Hydrogen_Vortex",
        "Mat_VFX_Neon_Arc",
    }

    for mat_name, (img_name, rgba) in raw_vfx_tex.items():
        img = array_to_blender_image(img_name, rgba, colorspace="sRGB")
        vfx_mats[mat_name] = _build_vfx_material(
            mat_name,
            img,
            emission_strength=VFX_EMISSION_DEFAULTS[mat_name],
            emission_rgb_default=VFX_LINEAR_RGB_DEFAULTS[mat_name],
            scroll_uv=(mat_name in scroll_mats),
            alpha_linked=(mat_name not in transient_mats),
        )

    # 2. Build all 8 canonical VFX meshes in their canonical collections
    argon_x = STATIONS_BY_ID["argon"].x
    carbon_x = STATIONS_BY_ID["carbon"].x
    hydrogen_x = STATIONS_BY_ID["hydrogen"].x
    neon_x = STATIONS_BY_ID["neon"].x

    carbon_anc = anchors.get("carbon", {})
    hydrogen_anc = anchors.get("hydrogen", {})
    carbon_nozzle_z = float(carbon_anc.get("nozzle_tip", [carbon_x, 0.0, TIRRILL_SPEC.crown_z_max])[2])
    hydrogen_nozzle_z = float(hydrogen_anc.get("nozzle_tip", [hydrogen_x, 0.0, TIRRILL_SPEC.crown_z_max])[2])
    carbon_flame_h = float(carbon_anc.get("flame_target_height", 0.210))
    hydrogen_flame_h = float(hydrogen_anc.get("flame_target_height", 0.155))

    vfx_objs: list[Any] = [
        _build_plasma_core(
            "argon",
            argon_x,
            _get_col("Station_Argon"),
            vfx_mats["Mat_VFX_Argon_Core"],
            vfx_mats["Mat_VFX_Argon_Halo"],
            anchors.get("argon", {}),
        ),
        _build_breakdown_arcs(
            "argon",
            argon_x,
            _get_col("Station_Argon"),
            vfx_mats["Mat_VFX_Argon_Arc"],
        ),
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
        _build_breakdown_arcs(
            "neon",
            neon_x,
            _get_col("Station_Neon"),
            vfx_mats["Mat_VFX_Neon_Arc"],
        ),
    ]

    # Transient ignition effects start hidden & zero-alpha in steady mode
    for transient_name in ("Argon_Breakdown_Arcs", "Hydrogen_Flame_Vortex", "Neon_Breakdown_Arcs"):
        obj = bpy.data.objects.get(transient_name)
        if obj is not None:
            obj.hide_render = True
            obj.hide_viewport = True

    # 3. Build studio & station spill lights
    lights_created = _build_lights(_get_col("Lights"))

    # 4. Tune Cycles CPU scene optimization defaults (caustics off, clamp indirect, light tree off)
    if hasattr(scene, "cycles"):
        scene.cycles.caustics_reflective = False
        scene.cycles.caustics_refractive = False
        scene.cycles.sample_clamp_indirect = 10.0
        scene.cycles.blur_glossy = 1.0
        if hasattr(scene.cycles, "use_light_tree"):
            scene.cycles.use_light_tree = False
    scene.render.use_persistent_data = True
    scene.render.dither_intensity = 0.0

    # Initialize persisted state dict on scene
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

        # 1. Mechanical toggle switch & faceted jewel lamp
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
        jewel_em = (18.0 * min(2.0, max(0.3, eff_intensity))) if enabled_bool else 0.0
        _set_jewel_emission(jewel_mat_name, jewel_em, clear_anim=clear_animation)
        actuators_report[f"PSU_{cap}_Jewel"] = {"material": jewel_mat_name, "emission": round(jewel_em, 4)}

        # 2. Contoured Plücker plasma core & breakdown arcs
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

        # Transient breakdown arcs always hidden in steady interactive state
        arc_name = f"{cap}_Breakdown_Arcs"
        arc_obj = bpy.data.objects.get(arc_name)
        if arc_obj is not None:
            if clear_animation:
                _clear_anim_data(arc_obj)
            arc_obj.hide_render = True
            arc_obj.hide_viewport = True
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

        # 2. Flame VFX meshes & shaders
        plume_scale_z = (0.85 + 0.15 * min(2.5, gain)) if lit else 1.0
        turb_uv_scale = 0.75 + 0.45 * eff_turb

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
                        set_vfx_mapping_scale(mat, turb_uv_scale)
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
                        set_vfx_mapping_scale(mat, turb_uv_scale)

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
