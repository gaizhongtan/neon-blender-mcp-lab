"""Canonical metric configuration, verbatim text specs, and anchors for Milestone M2.

Pure Python standard library ONLY (zero ``bpy``, ``bmesh``, ``mathutils``, or ``numpy``
imports) so host ``.venv`` Python 3.12 unit tests and M1 ``create_default_registry()``
can import ``scene_builder`` cleanly without requiring Blender.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Canonical Collections & M2 Object Inventory (PROJECT.md Section 4)
# ---------------------------------------------------------------------------

CANONICAL_COLLECTIONS: tuple[str, ...] = (
    "Bench_Environment",
    "Station_Argon",
    "Station_Carbon",
    "Station_Hydrogen",
    "Station_Neon",
    "HV_Power_Supplies",
    "Gas_Plumbing",
    "Tape_Labels",
    "Cameras",
    "Lights",
)

# Exact 21 canonical M2 objects from PROJECT.md Section 4 (the remaining 6 are M3 VFX).
CANONICAL_M2_OBJECTS: tuple[str, ...] = (
    "Bench_Top",
    "Bench_Backsplash",
    "Wall_Panels",
    "PSU_Argon_G5000",
    "PSU_Neon_G5000",
    "PSU_Argon_Toggle",
    "PSU_Neon_Toggle",
    "PSU_Argon_Jewel",
    "PSU_Neon_Jewel",
    "Argon_Tube_Glass",
    "Neon_Tube_Glass",
    "Carbon_Burner_Base",
    "Carbon_Valve_Handle",
    "Carbon_Needle_Knob",
    "Hydrogen_Burner_Base",
    "Hydrogen_Valve_Handle",
    "Tape_Argon",
    "Tape_Carbon",
    "Tape_Carbon_CH4",
    "Tape_Hydrogen",
    "Tape_Neon",
)

# Forbidden M3 VFX placeholder names that MUST NOT exist in M2 base scene.
M3_RESERVED_VFX_OBJECTS: tuple[str, ...] = (
    "Argon_Plasma_Core",
    "Argon_Breakdown_Arcs",
    "Carbon_Flame_Cone",
    "Carbon_Flame_Plume",
    "Hydrogen_Flame_Vortex",
    "Hydrogen_Flame_Plume",
    "Neon_Plasma_Core",
    "Neon_Breakdown_Arcs",
)

# ---------------------------------------------------------------------------
# Bench, Room & Bokeh Glassware Geometry (F07)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchSpec:
    width: float = 2.20
    x_min: float = -1.10
    x_max: float = 1.10
    depth: float = 0.80
    y_min: float = -0.30
    y_max: float = 0.50
    top_z: float = 0.00
    thickness: float = 0.06
    z_min: float = -0.06
    front_chamfer: float = 0.008
    backsplash_y_front: float = 0.46
    backsplash_y_back: float = 0.50
    backsplash_height: float = 0.12
    rear_shelf_x_half: float = 1.60
    rear_shelf_y_front: float = 0.50
    rear_shelf_y_back: float = 1.35
    wall_x_half: float = 2.40
    wall_y_front: float = 1.35
    wall_y_back: float = 1.40
    wall_z_min: float = -0.40
    wall_z_max: float = 1.55
    wall_panel_count: int = 24
    wall_slat_width: float = 0.190
    wall_slat_pitch: float = 0.200


BENCH_SPEC = BenchSpec()


@dataclass(frozen=True)
class BokehPropSpec:
    name: str
    kind: str  # "amber_bottle" | "red_stopper_bottle" | "erlenmeyer"
    x: float
    y: float
    radius: float
    height: float


BOKEH_PROPS: tuple[BokehPropSpec, ...] = (
    BokehPropSpec("Bokeh_Amber_Bottle_L", "amber_bottle", -1.140, 0.620, 0.048, 0.255),
    BokehPropSpec("Bokeh_RedStopper_Bottle_L", "red_stopper_bottle", -0.680, 0.660, 0.038, 0.325),
    BokehPropSpec("Bokeh_Amber_Bottle_R", "amber_bottle", 0.690, 0.650, 0.046, 0.245),
    BokehPropSpec("Bokeh_Erlenmeyer_R", "erlenmeyer", 1.150, 0.640, 0.062, 0.270),
)

# ---------------------------------------------------------------------------
# 4-Station Symmetrical Cartesian Grid (F08)
# ---------------------------------------------------------------------------

STATION_PITCH: float = 0.36
STATION_Y: float = 0.00
VALVE_Y: float = 0.340
VALVE_CAP_TEXT: str = "GAS"


@dataclass(frozen=True)
class StationSpec:
    station_id: str
    title: str
    collection: str
    kind: str  # "discharge_tube" | "bunsen_burner"
    x: float
    y: float
    air_collar_deg: float  # 0.0 = 100% open, 27.0 = ~25% open, 45.0 = 0% closed
    valve_connected: bool
    has_spud_jet: bool
    has_crown: bool
    psu_key: str | None


STATIONS: tuple[StationSpec, ...] = (
    StationSpec(
        station_id="argon",
        title="Argon",
        collection="Station_Argon",
        kind="discharge_tube",
        x=-0.54,
        y=STATION_Y,
        air_collar_deg=45.0,
        valve_connected=False,
        has_spud_jet=False,
        has_crown=False,
        psu_key="argon",
    ),
    StationSpec(
        station_id="carbon",
        title="Carbon",
        collection="Station_Carbon",
        kind="bunsen_burner",
        x=-0.18,
        y=STATION_Y,
        air_collar_deg=27.0,
        valve_connected=True,
        has_spud_jet=True,
        has_crown=True,
        psu_key=None,
    ),
    StationSpec(
        station_id="hydrogen",
        title="Hydrogen",
        collection="Station_Hydrogen",
        kind="bunsen_burner",
        x=0.18,
        y=STATION_Y,
        air_collar_deg=0.0,
        valve_connected=True,
        has_spud_jet=True,
        has_crown=True,
        psu_key=None,
    ),
    StationSpec(
        station_id="neon",
        title="Neon",
        collection="Station_Neon",
        kind="discharge_tube",
        x=0.54,
        y=STATION_Y,
        air_collar_deg=45.0,
        valve_connected=False,
        has_spud_jet=False,
        has_crown=False,
        psu_key="neon",
    ),
)

STATIONS_BY_ID: dict[str, StationSpec] = {s.station_id: s for s in STATIONS}

# ---------------------------------------------------------------------------
# Hero Tirrill Bunsen Burner & Shared Lower Stand Specs (F09)
# ---------------------------------------------------------------------------

BASE_EMBOSS_LINE1: str = "H-4000"
BASE_EMBOSS_LINE2: str = "TIRRILL USA"


@dataclass(frozen=True)
class TirrillSpec:
    # Pebbled cast-iron hexagonal flanged base
    base_z_min: float = 0.000
    base_flange_z: float = 0.007
    base_slope_top_z: float = 0.025
    base_top_z: float = 0.032
    base_flange_r: float = 0.0660  # vertex radius; flat-to-front Y = -0.05716 m
    base_slope_bot_r: float = 0.0615
    base_slope_top_r: float = 0.0355
    base_neck_bot_r: float = 0.0220
    base_neck_top_r: float = 0.0170
    # Brass T-manifold & fittings
    manifold_z_min: float = 0.032
    manifold_z_max: float = 0.066
    manifold_axis_z: float = 0.048
    manifold_r: float = 0.0145
    hose_barb_angle_deg: float = 130.0
    hose_barb_dist: float = 0.0580
    # Needle-valve wheel (rotatable around local +X)
    needle_pivot_dx: float = 0.0560
    needle_wheel_r: float = 0.0220
    needle_length: float = 0.0360  # world X_max = X_st + 0.0920
    needle_axis: str = "X"
    needle_rest_rad: float = 0.0
    needle_open_rad: float = math.radians(35.0)
    # Rotary slotted brass air collar & internal conical spud jet
    collar_z_min: float = 0.066
    collar_z_max: float = 0.098
    throat_r_in: float = 0.0095
    throat_r_out: float = 0.0115
    collar_r_in: float = 0.0117
    collar_r_out: float = 0.0140
    collar_grip_r: float = 0.0152
    collar_slot_z_min: float = 0.073
    collar_slot_z_max: float = 0.091
    collar_slot_span_deg: float = 36.0
    spud_z_min: float = 0.066
    spud_z_max: float = 0.088
    spud_r_bot: float = 0.0065
    spud_r_top: float = 0.0018
    # Twin-grooved heat-tempered steel chimney barrel
    barrel_z_min: float = 0.098
    burner_barrel_z_max: float = 0.214
    tube_barrel_z_max: float = 0.155
    burner_barrel_r_out: float = 0.0092
    burner_barrel_r_in: float = 0.0074
    tube_barrel_r_out: float = 0.0095
    groove_z1: float = 0.112
    groove_z2: float = 0.118
    # Slotted 16-fin stainless flame-stabilizer crown (Carbon & Hydrogen)
    crown_z_min: float = 0.214
    crown_ferrule_z_max: float = 0.220
    crown_slot_z_min: float = 0.223
    crown_z_max: float = 0.235
    crown_ferrule_r: float = 0.0108
    crown_r_out: float = 0.0128
    crown_r_in: float = 0.0085
    crown_slot_count: int = 16


TIRRILL_SPEC = TirrillSpec()

# ---------------------------------------------------------------------------
# Plücker Glass Discharge Tube & Brass HV Socket Specs (F10)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DischargeTubeSpec:
    # Machined brass HV socket adapter
    socket_z_min: float = 0.155
    socket_hex_z_max: float = 0.165
    socket_hex_r: float = 0.0145
    oring_z: float = 0.16675
    oring_r_major: float = 0.0135
    oring_r_minor: float = 0.0018
    socket_body_z_min: float = 0.1685
    socket_body_z_max: float = 0.1845
    socket_body_r: float = 0.0190
    socket_rib_r: float = 0.0215
    socket_rib_zs: tuple[float, ...] = (0.1715, 0.1765, 0.1815)
    socket_screw_z: float = 0.1765
    socket_lug_z: float = 0.1680
    socket_lug_dx: float = 0.0220  # +/-0.022 from station X => -0.562 / +0.562
    knurl_z_min: float = 0.1845
    knurl_z_max: float = 0.2010
    knurl_r: float = 0.0225
    phenolic_z_min: float = 0.2010
    phenolic_z_max: float = 0.2050
    phenolic_r_out: float = 0.0205
    phenolic_r_in: float = 0.0152
    # Double-walled borosilicate Plücker glass tube (IOR 1.47)
    glass_ior: float = 1.47
    glass_z_min: float = 0.200
    glass_lower_bulb_z_max: float = 0.260
    capillary_z_min: float = 0.278
    capillary_z_max: float = 0.352
    glass_upper_bulb_z_min: float = 0.370
    glass_dome_z_min: float = 0.412
    glass_z_max: float = 0.427
    bulb_r_out: float = 0.0150
    bulb_r_in: float = 0.0132
    capillary_r_out: float = 0.0068
    capillary_r_in: float = 0.0052
    # Internal hollow dark metallic cathode & anode cups
    cathode_z_min: float = 0.208
    cathode_z_max: float = 0.246
    anode_z_min: float = 0.378
    anode_z_max: float = 0.410
    electrode_r_out: float = 0.0095
    electrode_r_in: float = 0.0080
    # Top HV clip & black rubber insulating boot
    clip_z_min: float = 0.424
    clip_z_max: float = 0.448
    clip_cable_z: float = 0.438
    clip_cable_dx: float = 0.0090  # +/-0.009 from station X => -0.549 / +0.549


DISCHARGE_TUBE_SPEC = DischargeTubeSpec()

# ---------------------------------------------------------------------------
# Dual Mirrored MODEL G-5000 HV Power Supply Specs (F11)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlaqueTextSpec:
    channel_key: str
    header: str
    line1: str
    line2: str
    line3: str
    line4: str
    footer_left: str
    footer_center: str
    footer_right: str


PLAQUE_TEXTS: dict[str, PlaqueTextSpec] = {
    "argon": PlaqueTextSpec(
        channel_key="argon",
        header="DANGER",
        line1="5,000 V AC \u00b7 HIGH VOLTAGE",
        line2="CH. 1 \u2014 ARGON (Ar) TUBE",
        line3="NOBLE GAS DISCHARGE \u00b7 4.2 Torr \u00b7 18 mA RMS",
        line4="CENTRAL SCIENTIFIC CO. \u00b7 CHICAGO, USA \u00b7 LUMINOUS SPECTRUM SUPPLY",
        footer_left="MODEL G-5000 \u00b7 60 Hz",
        footer_center="DISCONNECT BEFORE SERVICING",
        footer_right="S/N 54-0017",
    ),
    "neon": PlaqueTextSpec(
        channel_key="neon",
        header="DANGER",
        line1="5,000 V AC \u00b7 HIGH VOLTAGE",
        line2="CH. 4 \u2014 NEON (Ne) TUBE",
        line3="NOBLE GAS DISCHARGE \u00b7 5.5 Torr \u00b7 18 mA RMS",
        line4="CENTRAL SCIENTIFIC CO. \u00b7 CHICAGO, USA \u00b7 LUMINOUS SPECTRUM SUPPLY",
        footer_left="MODEL G-5000 \u00b7 60 Hz",
        footer_center="DISCONNECT BEFORE SERVICING",
        footer_right="S/N 54-0024",
    ),
}


@dataclass(frozen=True)
class PowerSupplySpec:
    key: str
    name: str
    station_id: str
    center: tuple[float, float, float]
    yaw_deg: float
    white_insulator_local_x: float
    maroon_insulator_local_x: float
    insulator_local_y: float
    white_shed_count: int
    maroon_shed_count: int
    white_finial_z: float
    maroon_finial_z: float
    jewel_name: str
    jewel_material: str
    toggle_name: str
    plaque_name: str
    plaque_material: str
    dial_name: str
    dial_scale_name: str
    white_insulator_name: str
    maroon_insulator_name: str
    cable_upper_name: str
    cable_lower_name: str


PSU_CHASSIS_FLANGE_W: float = 0.196
PSU_CHASSIS_FLANGE_D: float = 0.166
PSU_CHASSIS_FLANGE_H: float = 0.010
PSU_CHASSIS_BODY_W: float = 0.180
PSU_CHASSIS_BODY_D: float = 0.150
PSU_CHASSIS_BODY_Z_MAX: float = 0.214
PSU_CHASSIS_LID_W: float = 0.184
PSU_CHASSIS_LID_D: float = 0.154
PSU_CHASSIS_LID_Z_MAX: float = 0.220
PSU_PLAQUE_W: float = 0.152
PSU_PLAQUE_H: float = 0.110
PSU_PLAQUE_Z_MIN: float = 0.090
PSU_PLAQUE_Z_MAX: float = 0.200
PSU_PLAQUE_LOCAL_Y: float = -0.0758
PSU_CTRL_Z: float = 0.044
PSU_TOGGLE_LOCAL_POS: tuple[float, float, float] = (-0.050, -0.079, PSU_CTRL_Z)
PSU_JEWEL_LOCAL_POS: tuple[float, float, float] = (0.000, -0.075, PSU_CTRL_Z)
PSU_DIAL_LOCAL_POS: tuple[float, float, float] = (0.050, -0.075, PSU_CTRL_Z)
# RHR around local +X for lever pointing along -Y:
# +25 deg => tip points DOWN (-Z, -Y) [OFF]; -25 deg => tip points UP (+Z, -Y) [ON]
PSU_TOGGLE_AXIS: str = "X"
PSU_TOGGLE_OFF_RAD: float = math.radians(25.0)
PSU_TOGGLE_ON_RAD: float = -math.radians(25.0)
HV_CABLE_RADIUS: float = 0.0022

POWER_SUPPLIES: dict[str, PowerSupplySpec] = {
    "argon": PowerSupplySpec(
        key="argon",
        name="PSU_Argon_G5000",
        station_id="argon",
        center=(-0.840, 0.060, 0.000),
        yaw_deg=12.0,
        white_insulator_local_x=-0.044,  # outward (-X)
        maroon_insulator_local_x=0.044,  # inward (+X)
        insulator_local_y=0.015,
        white_shed_count=4,
        maroon_shed_count=6,
        white_finial_z=0.276,
        maroon_finial_z=0.308,
        jewel_name="PSU_Argon_Jewel",
        jewel_material="Mat_Jewel_Amethyst",
        toggle_name="PSU_Argon_Toggle",
        plaque_name="PSU_Argon_Plaque",
        plaque_material="Mat_Plaque_Argon",
        dial_name="PSU_Argon_Dial",
        dial_scale_name="PSU_Argon_Dial_Scale",
        white_insulator_name="PSU_Argon_Insulator_White",
        maroon_insulator_name="PSU_Argon_Insulator_Maroon",
        cable_upper_name="PSU_Argon_Cable_Upper",
        cable_lower_name="PSU_Argon_Cable_Lower",
    ),
    "neon": PowerSupplySpec(
        key="neon",
        name="PSU_Neon_G5000",
        station_id="neon",
        center=(0.840, 0.060, 0.000),
        yaw_deg=-12.0,
        white_insulator_local_x=0.044,  # outward (+X) — exact horizontal mirror!
        maroon_insulator_local_x=-0.044,  # inward (-X) — exact horizontal mirror!
        insulator_local_y=0.015,
        white_shed_count=4,
        maroon_shed_count=6,
        white_finial_z=0.276,
        maroon_finial_z=0.308,
        jewel_name="PSU_Neon_Jewel",
        jewel_material="Mat_Jewel_Ruby",
        toggle_name="PSU_Neon_Toggle",
        plaque_name="PSU_Neon_Plaque",
        plaque_material="Mat_Plaque_Neon",
        dial_name="PSU_Neon_Dial",
        dial_scale_name="PSU_Neon_Dial_Scale",
        white_insulator_name="PSU_Neon_Insulator_White",
        maroon_insulator_name="PSU_Neon_Insulator_Maroon",
        cable_upper_name="PSU_Neon_Cable_Upper",
        cable_lower_name="PSU_Neon_Cable_Lower",
    ),
}

# ---------------------------------------------------------------------------
# Rear Brass GAS Turret Valves & Rubber Gas Hoses (F08)
# ---------------------------------------------------------------------------

VALVE_BASE_R: float = 0.028
VALVE_BASE_H: float = 0.008
VALVE_BODY_R: float = 0.0165
VALVE_BODY_TOP_Z: float = 0.0792
VALVE_MEDALLION_Z: float = 0.0794
VALVE_MEDALLION_R: float = 0.0145
VALVE_HANDLE_PIVOT_Z: float = 0.0685
VALVE_LEVER_LEN: float = 0.062
VALVE_BARB_TIP_Y: float = 0.2960
VALVE_BARB_TIP_Z: float = 0.0520
VALVE_AXIS: str = "Z"
VALVE_CLOSED_RAD: float = 0.0  # 9 o'clock (-X)
VALVE_OPEN_RAD: float = math.pi * 0.5  # +90 deg CCW => 6 o'clock (-Y)
GAS_HOSE_RADIUS: float = 0.0065  # 13 mm OD

# ---------------------------------------------------------------------------
# Hand-Torn Crinkled Crepe Masking Tape Bench Labels (F12)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TapeSpec:
    name: str
    station_id: str
    texture_key: str
    material_name: str
    text: str
    x: float
    y: float
    length: float
    width: float
    yaw_deg: float
    seed: int


TAPE_Z_NOMINAL: float = 0.00040
TAPE_Z_TOP_NOMINAL: float = 0.00056
TAPE_THICKNESS: float = 0.00018
TAPE_CRINKLE_AMP: float = 0.00010
TAPE_TEAR_AMP: float = 0.0040

TAPE_SPECS: tuple[TapeSpec, ...] = (
    TapeSpec(
        name="Tape_Argon",
        station_id="argon",
        texture_key="tape_argon",
        material_name="Mat_Tape_Argon",
        text="Argon",
        x=-0.540,
        y=-0.155,
        length=0.096,
        width=0.026,
        yaw_deg=1.2,
        seed=101,
    ),
    TapeSpec(
        name="Tape_Carbon",
        station_id="carbon",
        texture_key="tape_carbon",
        material_name="Mat_Tape_Carbon",
        text="Carbon",
        x=-0.180,
        y=-0.155,
        length=0.104,
        width=0.026,
        yaw_deg=-0.8,
        seed=202,
    ),
    TapeSpec(
        name="Tape_Carbon_CH4",
        station_id="carbon",
        texture_key="tape_carbon_ch4",
        material_name="Mat_Tape_Carbon_CH4",
        text="(CH\u2084)",
        x=-0.180,
        y=-0.195,
        length=0.074,
        width=0.023,
        yaw_deg=1.5,
        seed=203,
    ),
    TapeSpec(
        name="Tape_Hydrogen",
        station_id="hydrogen",
        texture_key="tape_hydrogen",
        material_name="Mat_Tape_Hydrogen",
        text="Hydrogen",
        x=0.180,
        y=-0.155,
        length=0.118,
        width=0.026,
        yaw_deg=-1.1,
        seed=304,
    ),
    TapeSpec(
        name="Tape_Neon",
        station_id="neon",
        texture_key="tape_neon",
        material_name="Mat_Tape_Neon",
        text="Neon",
        x=0.540,
        y=-0.155,
        length=0.090,
        width=0.026,
        yaw_deg=0.9,
        seed=405,
    ),
)

TAPE_SPECS_BY_NAME: dict[str, TapeSpec] = {t.name: t for t in TAPE_SPECS}

# ---------------------------------------------------------------------------
# Procedural Texture Metadata Specs (Clean Bare ASCII Filenames for M1 Export)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TextureSpec:
    key: str
    image_name: str
    width: int
    height: int
    colorspace: str  # "sRGB" | "Non-Color"


TEXTURE_SPECS: dict[str, TextureSpec] = {
    "plaque_argon": TextureSpec("plaque_argon", "plaque_argon_g5000.png", 1024, 742, "sRGB"),
    "plaque_neon": TextureSpec("plaque_neon", "plaque_neon_g5000.png", 1024, 742, "sRGB"),
    "plaque_orm": TextureSpec("plaque_orm", "plaque_orm.png", 1024, 742, "Non-Color"),
    "tape_argon": TextureSpec("tape_argon", "tape_argon.png", 512, 192, "sRGB"),
    "tape_carbon": TextureSpec("tape_carbon", "tape_carbon.png", 512, 192, "sRGB"),
    "tape_carbon_ch4": TextureSpec("tape_carbon_ch4", "tape_carbon_ch4.png", 512, 192, "sRGB"),
    "tape_hydrogen": TextureSpec("tape_hydrogen", "tape_hydrogen.png", 512, 192, "sRGB"),
    "tape_neon": TextureSpec("tape_neon", "tape_neon.png", 512, 192, "sRGB"),
    "tape_crepe_normal": TextureSpec(
        "tape_crepe_normal", "tape_crepe_normal.png", 512, 192, "Non-Color"
    ),
    "gas_cap_medallion": TextureSpec("gas_cap_medallion", "gas_cap_medallion.png", 256, 256, "sRGB"),
    "bakelite_dial_ticks": TextureSpec(
        "bakelite_dial_ticks", "bakelite_dial_ticks.png", 512, 512, "sRGB"
    ),
    "steel_heat_temper": TextureSpec("steel_heat_temper", "steel_heat_temper.png", 64, 256, "sRGB"),
    "steel_heat_temper_subtle": TextureSpec(
        "steel_heat_temper_subtle", "steel_heat_temper_subtle.png", 64, 256, "sRGB"
    ),
    "bench_epoxy_albedo": TextureSpec(
        "bench_epoxy_albedo", "bench_epoxy_albedo.png", 256, 256, "sRGB"
    ),
    "bench_epoxy_orm": TextureSpec(
        "bench_epoxy_orm", "bench_epoxy_orm.png", 256, 256, "Non-Color"
    ),
}

# ---------------------------------------------------------------------------
# Default Camera Preset Alignment (matches M1 DEFAULT_CAMERA_PRESETS["hero_wide"])
# ---------------------------------------------------------------------------

DEFAULT_HERO_CAMERA: dict[str, object] = {
    "name": "Cam_Hero_Wide",
    "location": (0.0, -1.65, 0.42),
    "target": (0.0, 0.0, 0.22),
    "lens_mm": 28.0,
    "dof_fstop": 5.6,
}

# Font path for 3D embossed cast-iron lettering (removed from bpy.data.fonts after mesh conversion)
SYSTEM_EMBOSS_FONT_PATH: str = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def psu_local_to_world(spec: PowerSupplySpec, local_pt: tuple[float, float, float]) -> tuple[float, float, float]:
    """Deterministic rigid transform from PSU local coordinates to world coordinates."""
    rad = math.radians(spec.yaw_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    lx, ly, lz = local_pt
    cx, cy, cz = spec.center
    return (
        cx + lx * c - ly * s,
        cy + lx * s + ly * c,
        cz + lz,
    )


def burner_hose_barb_world(station_x: float, station_y: float = STATION_Y) -> tuple[float, float, float]:
    """Exact world coordinate of a Tirrill burner's rear-left serrated hose barb tip."""
    rad = math.radians(TIRRILL_SPEC.hose_barb_angle_deg)
    return (
        station_x + TIRRILL_SPEC.hose_barb_dist * math.cos(rad),
        station_y + TIRRILL_SPEC.hose_barb_dist * math.sin(rad),
        TIRRILL_SPEC.manifold_axis_z,
    )
