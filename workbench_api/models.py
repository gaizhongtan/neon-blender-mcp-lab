"""Strict Pydantic v2 request/response schemas and storyboard metadata for `workbench_api`."""

from __future__ import annotations

import datetime
import math
import re
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

# Verified in Pydantic 2.14.4:
# - Accepts int (1 -> 1.0) and finite float (1.5)
# - Strictly rejects bool (True/False), str ("1.5"), NaN, +Inf, -Inf
StrictFiniteFloat = Annotated[StrictFloat, Field(allow_inf_nan=False)]
Vec3 = Annotated[list[StrictFiniteFloat], Field(min_length=3, max_length=3)]

ElementName = Literal["argon", "carbon", "hydrogen", "neon"]
LabPreset = Literal[
    "full_lit",
    "triptych_unlit_neon",
    "argon_solo",
    "all_off",
    "animated_20shot",
]
CameraPreset = Literal[
    "hero_wide",
    "triptych_maxres",
    "argon_closeup",
    "carbon_closeup",
    "hydrogen_closeup",
    "neon_closeup",
    "overhead",
    "S01",
    "S02",
    "S03",
    "S04",
    "S05",
    "S06",
    "S07",
    "S08",
    "S09",
    "S10",
    "S11",
    "S12",
    "S13",
    "S14",
    "S15",
    "S16",
    "S17",
    "S18",
    "S19",
]
RenderPreset = Literal["preview", "hero"]
ExportFormat = Literal["glb", "blend"]
WsEventType = Literal[
    "mcp_call",
    "render_progress",
    "render_complete",
    "scene_updated",
    "bridge_status",
]

ELEMENT_NAMES: tuple[ElementName, ...] = ("argon", "carbon", "hydrogen", "neon")

WS_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "mcp_call",
        "render_progress",
        "render_complete",
        "scene_updated",
        "bridge_status",
    }
)

CAMERA_PRESETS: tuple[str, ...] = (
    "hero_wide",
    "triptych_maxres",
    "argon_closeup",
    "carbon_closeup",
    "hydrogen_closeup",
    "neon_closeup",
    "overhead",
    *(f"S{i:02d}" for i in range(1, 20)),
)

_SAFE_CAMERA_RE = r"^[A-Za-z0-9][A-Za-z0-9_.-]*$"
_SAFE_OUTPUT_NAME_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_./-]*$")


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format ending in 'Z'."""
    return (
        datetime.datetime.now(datetime.timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )


def validate_finite_json(
    value: Any,
    path: str = "arguments",
    *,
    max_depth: int = 32,
    _depth: int = 0,
) -> Any:
    """Recursively validate arbitrary JSON payloads against NaN/Inf and excessive depth."""
    if _depth > max_depth:
        raise ValueError(f"JSON nesting depth exceeded ({max_depth}) at {path}")
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float value ({value!r}) is not allowed at {path}")
        return value
    if isinstance(value, dict):
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(f"JSON object keys must be strings at {path}")
            validate_finite_json(v, f"{path}.{k}", max_depth=max_depth, _depth=_depth + 1)
        return value
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            validate_finite_json(item, f"{path}[{idx}]", max_depth=max_depth, _depth=_depth + 1)
        return value
    return value


def sanitize_for_json(obj: Any, *, max_depth: int = 64, _depth: int = 0) -> Any:
    """Recursively sanitize values so `json.dumps(..., allow_nan=False)` never raises."""
    if _depth > max_depth:
        return "<max-depth-exceeded>"
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)
    if isinstance(obj, (bytes, bytearray)):
        return obj.decode("utf-8", errors="replace")
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, BaseException):
        return str(obj)
    if isinstance(obj, dict):
        return {
            str(k): sanitize_for_json(v, max_depth=max_depth, _depth=_depth + 1)
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [
            sanitize_for_json(item, max_depth=max_depth, _depth=_depth + 1)
            for item in obj
        ]
    return str(obj)


# ---------------------------------------------------------------------------
# Health & Scene Models
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    """Response model for `GET /api/health` (PROJECT.md § 5)."""

    status: Literal["ok", "degraded"] = "ok"
    blender_connected: bool
    blender_version: str = ""
    daemon_pid: int | None = None
    oidn_available: bool = False
    active_job: dict[str, Any] | str | None = None
    artifacts_dir: str


class StationState(BaseModel):
    """Per-station state returned inside `GET /api/scene` and `PATCH /api/stations/{element}`."""

    element: ElementName
    enabled: bool
    intensity: float = Field(default=1.0, ge=0.0, le=3.0)
    voltage_kv: float | None = Field(default=None, ge=0.0, le=20.0)
    flame_turbulence: float | None = Field(default=None, ge=0.0, le=5.0)
    label: str = ""
    symbol: str = ""
    apparatus: str = ""
    hex_color: str = ""


class StationsMap(BaseModel):
    """Canonical 4-station map (Argon, Carbon, Hydrogen, Neon)."""

    argon: StationState
    carbon: StationState
    hydrogen: StationState
    neon: StationState

    def get_station(self, element: ElementName) -> StationState:
        return getattr(self, element)


def default_stations_map() -> StationsMap:
    """Return fresh default station states aligned with `mcp_server/server.py` `ELEMENTS_SPEC`."""
    return StationsMap(
        argon=StationState(
            element="argon",
            enabled=True,
            intensity=1.0,
            voltage_kv=5.0,
            flame_turbulence=None,
            label="Argon",
            symbol="Ar",
            apparatus="Plucker discharge tube + G-5000 PSU (CH. 1, 4.2 Torr)",
            hex_color="#6A4CFF",
        ),
        carbon=StationState(
            element="carbon",
            enabled=True,
            intensity=1.0,
            voltage_kv=None,
            flame_turbulence=1.0,
            label="Carbon (CH\u2084)",
            symbol="C (CH\u2084)",
            apparatus="Tirrill H-4000 Bunsen burner (partially closed air collar)",
            hex_color="#FFAA22",
        ),
        hydrogen=StationState(
            element="hydrogen",
            enabled=True,
            intensity=1.0,
            voltage_kv=None,
            flame_turbulence=1.0,
            label="Hydrogen",
            symbol="H\u2082",
            apparatus="Tirrill H-4000 Bunsen burner (fully open air collar)",
            hex_color="#74A8FF",
        ),
        neon=StationState(
            element="neon",
            enabled=True,
            intensity=1.0,
            voltage_kv=5.0,
            flame_turbulence=None,
            label="Neon",
            symbol="Ne",
            apparatus="Plucker discharge tube + G-5000 PSU (CH. 4, 5.5 Torr)",
            hex_color="#FF2A18",
        ),
    )


class RenderPlate(BaseModel):
    """Single discovered Cycles/Blender render plate under `artifacts/`."""

    name: str
    url: str
    camera: str
    width: int = Field(ge=0)
    height: int = Field(ge=0)
    sha256: str
    created_at: str


class StoryboardShot(BaseModel):
    """Single shot in the canonical 20-shot `S01–S20` (24 fps, 840-frame, 35.00 s) film."""

    id: str
    act: str
    title: str
    frame_start: int = Field(ge=0)
    frame_end: int = Field(ge=0)
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    duration_sec: float = Field(gt=0.0)
    camera: str
    element: Literal["argon", "carbon", "hydrogen", "neon", "all"] | None = None
    description: str
    audio_cue: str


# Exact 20-shot storyboard from `spec_miner_survey_2 § 1.3` (24.0 fps, f000–f839 = 840 frames = 35.00 s)
STORYBOARD_SHOTS: tuple[StoryboardShot, ...] = (
    StoryboardShot(
        id="S01",
        act="Act 1: Argon",
        title="Argon Tape Label Macro",
        frame_start=0,
        frame_end=40,
        start_sec=0.00,
        end_sec=1.71,
        duration_sec=1.71,
        camera="S01",
        element="argon",
        description=(
            "Macro shallow-DOF low angle with gentle drift on hand-torn crepe tape "
            "Argon; blurred cast-iron hex base & brass valve behind"
        ),
        audio_cue="Quiet dark ambient low harmonic drone (-40 -> -30 dBFS)",
    ),
    StoryboardShot(
        id="S02",
        act="Act 1: Argon",
        title="Left G-5000 PSU Toggle & Amethyst Jewel",
        frame_start=41,
        frame_end=74,
        start_sec=1.71,
        end_sec=3.12,
        duration_sec=1.42,
        camera="S02",
        element="argon",
        description=(
            "Tight macro 3/4 arc on Left HV PSU (CH. 1 - ARGON); chrome toggle flips "
            "DOWN->UP (f065-f070) and faceted amethyst jewel lights lavender-white"
        ),
        audio_cue="Crisp metal toggle CLACK + transformer power-on hum (-28 -> -26 dBFS)",
    ),
    StoryboardShot(
        id="S03",
        act="Act 1: Argon",
        title="Argon Breakdown Arcs & Striated Plasma",
        frame_start=75,
        frame_end=113,
        start_sec=3.12,
        end_sec=4.75,
        duration_sec=1.62,
        camera="S03",
        element="argon",
        description=(
            "Extreme macro on Argon brass HV socket & lower glass tube; jagged white-violet "
            "breakdown arcs (f078-f085) rise into blue-violet striated plasma"
        ),
        audio_cue="High-voltage electrical ZAP/CRACKLE (-21.9 dBFS peak) into 60 Hz hum",
    ),
    StoryboardShot(
        id="S04",
        act="Act 1: Argon",
        title="Argon Station Reveal",
        frame_start=114,
        frame_end=148,
        start_sec=4.75,
        end_sec=6.21,
        duration_sec=1.46,
        camera="S04",
        element="argon",
        description=(
            "Medium reveal drift showing glowing blue-violet Argon Plucker tube, active "
            "Left HV PSU with arched leads, unlit Carbon burner & bokeh glassware"
        ),
        audio_cue="Steady 60 Hz HV electrical hum (-24.7 dBFS)",
    ),
    StoryboardShot(
        id="S05",
        act="Act 2: Carbon",
        title="Carbon (CH\u2084) Double Tape Macro",
        frame_start=149,
        frame_end=184,
        start_sec=6.21,
        end_sec=7.71,
        duration_sec=1.50,
        camera="S05",
        element="carbon",
        description=(
            "Macro shallow-DOF low angle on stacked hand-torn crepe tape Carbon + (CH\u2084); "
            "blurred Tirrill base & brass thumbscrew behind"
        ),
        audio_cue="Quiet ambient bed + distant hum (-33 dBFS)",
    ),
    StoryboardShot(
        id="S06",
        act="Act 2: Carbon",
        title="Carbon Rear Brass GAS Valve (90\u00b0 CCW)",
        frame_start=185,
        frame_end=212,
        start_sec=7.71,
        end_sec=8.88,
        duration_sec=1.17,
        camera="S06",
        element="carbon",
        description=(
            "Macro high 3/4 push on Carbon rear brass turret valve (GAS enamel cap); "
            "tapered lever rotates 90 deg CCW from closed (9 o'clock) to open (6 o'clock)"
        ),
        audio_cue="Metallic brass valve turn + pressurized gas HISS (-28.4 dBFS)",
    ),
    StoryboardShot(
        id="S07",
        act="Act 2: Carbon",
        title="Tirrill H-4000 Base & Needle Valve Knob",
        frame_start=213,
        frame_end=241,
        start_sec=8.88,
        end_sec=10.08,
        duration_sec=1.21,
        camera="S07",
        element="carbon",
        description=(
            "Macro orbit on cast-iron H-4000 / TIRRILL USA base & knurled brass needle-valve "
            "wheel rotating ~35 deg CCW; partially closed air collar above"
        ),
        audio_cue="Fine brass screw click/turn + rising gas flow hiss (-32 -> -29 dBFS)",
    ),
    StoryboardShot(
        id="S08",
        act="Act 2: Carbon",
        title="Carbon Ignition: C\u2082 Swan Cone & Soot Plume",
        frame_start=242,
        frame_end=266,
        start_sec=10.08,
        end_sec=11.12,
        duration_sec=1.04,
        camera="S08",
        element="carbon",
        description=(
            "Macro on slotted steel crown; 5-frame gas-travel pause (f242-f246), then erupts "
            "into electric cyan-turquoise C\u2082 Swan cone + billowing golden-orange soot flame"
        ),
        audio_cue="Dramatic Bunsen ignition WHOOSH + turbulent flame roar (-17.0 dBFS peak)",
    ),
    StoryboardShot(
        id="S09",
        act="Act 2: Carbon",
        title="Argon + Carbon + Unlit Hydrogen Reveal",
        frame_start=267,
        frame_end=308,
        start_sec=11.12,
        end_sec=12.88,
        duration_sec=1.75,
        camera="S09",
        element="carbon",
        description=(
            "Medium-wide 3-station tracking drift: glowing violet Argon (left), flickering "
            "orange/cyan Carbon with faint smoke wisp (center), unlit Hydrogen (right)"
        ),
        audio_cue="Layered flame roar + Argon 60 Hz hum (-20 to -23 dBFS)",
    ),
    StoryboardShot(
        id="S10",
        act="Act 3: Hydrogen",
        title="Hydrogen Tape Label Macro",
        frame_start=309,
        frame_end=344,
        start_sec=12.88,
        end_sec=14.38,
        duration_sec=1.50,
        camera="S10",
        element="hydrogen",
        description=(
            "Macro shallow-DOF low angle with gentle drift on hand-torn crepe tape Hydrogen; "
            "blurred Tirrill base behind"
        ),
        audio_cue="Quiet bed (-31 dBFS)",
    ),
    StoryboardShot(
        id="S11",
        act="Act 3: Hydrogen",
        title="Hydrogen Rear Brass GAS Valve (90\u00b0 CCW)",
        frame_start=345,
        frame_end=369,
        start_sec=14.38,
        end_sec=15.42,
        duration_sec=1.04,
        camera="S11",
        element="hydrogen",
        description=(
            "Macro top-front push on Hydrogen rear brass turret valve (GAS cap); brass lever "
            "rotates 90 deg CCW to inline open with clamped black rubber hose"
        ),
        audio_cue="Brass valve turn + crisp high-pressure H\u2082 gas hiss (-28.1 dBFS)",
    ),
    StoryboardShot(
        id="S12",
        act="Act 3: Hydrogen",
        title="Hydrogen Tirrill Burner Portrait & Heat Bluing",
        frame_start=370,
        frame_end=399,
        start_sec=15.42,
        end_sec=16.67,
        duration_sec=1.25,
        camera="S12",
        element="hydrogen",
        description=(
            "Medium-close portrait of Hydrogen H-4000 / TIRRILL USA burner showing fully open "
            "air collar exposing conical brass spud jet & rainbow heat-blued barrel"
        ),
        audio_cue="Rising pressurized H\u2082 jet hiss (-31 -> -29 dBFS)",
    ),
    StoryboardShot(
        id="S13",
        act="Act 3: Hydrogen",
        title="Hydrogen Vortex Ring & Pale Blue Flame",
        frame_start=400,
        frame_end=423,
        start_sec=16.67,
        end_sec=17.67,
        duration_sec=1.00,
        camera="S13",
        element="hydrogen",
        description=(
            "Macro on Hydrogen flame-stabilizer crown; ignites with buoyant pale-blue starting "
            "vortex puff (f405) settling into slender translucent sapphire-blue flame"
        ),
        audio_cue="Sharp crisp H\u2082 ignition WHOOSH + high-pitched steady jet hiss (-20.1 dBFS)",
    ),
    StoryboardShot(
        id="S14",
        act="Act 3: Hydrogen",
        title="Carbon + Hydrogen + Unlit Neon Triptych",
        frame_start=424,
        frame_end=464,
        start_sec=17.67,
        end_sec=19.38,
        duration_sec=1.71,
        camera="S14",
        element="hydrogen",
        description=(
            "Medium-wide 3-station drift: luminous Carbon (left), slender translucent blue "
            "Hydrogen (center), unlit clear borosilicate Neon tube (right)"
        ),
        audio_cue="Combined dual-flame roar/hiss (-21 to -22 dBFS)",
    ),
    StoryboardShot(
        id="S15",
        act="Act 4: Neon",
        title="Neon Tape Label Macro",
        frame_start=465,
        frame_end=499,
        start_sec=19.38,
        end_sec=20.83,
        duration_sec=1.46,
        camera="S15",
        element="neon",
        description=(
            "Macro shallow-DOF low angle with gentle drift on hand-torn crepe tape Neon; "
            "blurred hex base behind"
        ),
        audio_cue="Quiet bed (-31 dBFS)",
    ),
    StoryboardShot(
        id="S16",
        act="Act 4: Neon",
        title="Right G-5000 PSU Toggle & Ruby Jewel",
        frame_start=500,
        frame_end=530,
        start_sec=20.83,
        end_sec=22.12,
        duration_sec=1.29,
        camera="S16",
        element="neon",
        description=(
            "Tight macro 3/4 arc on Right HV PSU (CH. 4 - NEON); chrome toggle flips DOWN->UP "
            "and faceted ruby-red jewel lights warm neon orange-amber"
        ),
        audio_cue="Crisp toggle CLACK + transformer power-on buzz (-25.0 dBFS)",
    ),
    StoryboardShot(
        id="S17",
        act="Act 4: Neon",
        title="Neon Breakdown Filament & Crimson Plasma",
        frame_start=531,
        frame_end=571,
        start_sec=22.12,
        end_sec=23.83,
        duration_sec=1.71,
        camera="S17",
        element="neon",
        description=(
            "Extreme macro on Neon brass HV socket & lower glass tube; white-peach vertical "
            "breakdown arc (f536-f545) expands into fiery crimson striated plasma"
        ),
        audio_cue="Sharp HV arc ZAP/CRACKLE (-19.5 dBFS) into 60 Hz hum",
    ),
    StoryboardShot(
        id="S18",
        act="Act 4: Neon",
        title="Hydrogen + Neon + Right PSU Reveal",
        frame_start=572,
        frame_end=603,
        start_sec=23.83,
        end_sec=25.17,
        duration_sec=1.33,
        camera="S18",
        element="neon",
        description=(
            "Medium reveal of right bench: pale-blue Hydrogen (left), vivid scarlet/crimson "
            "Neon discharge tube (center), active Right HV PSU & warm bokeh glassware"
        ),
        audio_cue="Layered flames + dual HV hum (-22.6 dBFS)",
    ),
    StoryboardShot(
        id="S19",
        act="Act 5: Finale",
        title="Wide 4-Element Hero Dolly-Out & Fade",
        frame_start=604,
        frame_end=714,
        start_sec=25.17,
        end_sec=29.75,
        duration_sec=4.62,
        camera="S19",
        element="all",
        description=(
            "Wide symmetrical slow dolly-out showing all 4 active elements, both mirrored "
            "G-5000 PSUs, 4 rear valves, 4-color epoxy bench reflections, fade to black f696-f714"
        ),
        audio_cue="Full 4-element soundscape (-19.7 dBFS peak) cross-fading down from 29.0s",
    ),
    StoryboardShot(
        id="S20",
        act="End Card",
        title="Gemini 4 Neon Brand End Card",
        frame_start=715,
        frame_end=839,
        start_sec=29.79,
        end_sec=35.00,
        duration_sec=5.21,
        camera="S20",
        element=None,
        description=(
            "Fade-in (29.79-30.25s) to radiant royal-blue gradient, 4-color Gemini sparkle "
            "reveals & locks left of white Gemini 4 Neon, smooth fade to black (34.25-34.88s)"
        ),
        audio_cue="Warm resonant musical chord/pad swell (-22.2 dBFS) decaying cleanly to silence",
    ),
)


class SceneResponse(BaseModel):
    """Response model for `GET /api/scene` (PROJECT.md § 5)."""

    built: bool
    stations: StationsMap
    active_camera: str
    cameras: list[str]
    glb_url: str | None = None
    blend_url: str | None = None
    film_url: str | None = None
    renders: list[RenderPlate] = Field(default_factory=list)
    storyboard_shots: list[StoryboardShot]


# ---------------------------------------------------------------------------
# Action Request & Response Models (Strict Validation, extra="forbid")
# ---------------------------------------------------------------------------


class StationBuildOverride(BaseModel):
    """Optional per-station overrides accepted by `POST /api/scene/build`."""

    model_config = ConfigDict(extra="forbid")

    enabled: StrictBool | None = None
    intensity: StrictFiniteFloat | None = Field(default=None, ge=0.0, le=3.0)
    voltage_kv: StrictFiniteFloat | None = Field(default=None, ge=0.0, le=20.0)
    flame_turbulence: StrictFiniteFloat | None = Field(default=None, ge=0.0, le=5.0)


class SceneBuildRequest(BaseModel):
    """Request body for `POST /api/scene/build`."""

    model_config = ConfigDict(extra="forbid")

    preset: LabPreset = "full_lit"
    stations: dict[ElementName, StationBuildOverride] | None = None
    reset_scene: StrictBool = True
    export_glb: StrictBool = True


class SceneBuildResponse(BaseModel):
    """Response model for `POST /api/scene/build`."""

    status: Literal["ok"] = "ok"
    preset: LabPreset
    built: bool
    stations: StationsMap
    glb_url: str | None = None
    glb_sha256: str | None = None
    glb_bytes: int | None = None
    duration_ms: int
    details: dict[str, Any] = Field(default_factory=dict)


class StationPatchRequest(BaseModel):
    """Request body for `PATCH /api/stations/{element}`."""

    model_config = ConfigDict(extra="forbid")

    enabled: StrictBool | None = None
    intensity: StrictFiniteFloat | None = Field(default=None, ge=0.0, le=3.0)
    voltage_kv: StrictFiniteFloat | None = Field(default=None, ge=0.0, le=20.0)
    flame_turbulence: StrictFiniteFloat | None = Field(default=None, ge=0.0, le=5.0)
    refresh_glb: StrictBool = False


class StationPatchResponse(BaseModel):
    """Response model for `PATCH /api/stations/{element}`."""

    element: ElementName
    station: StationState
    glb_url: str | None = None
    duration_ms: int
    details: dict[str, Any] = Field(default_factory=dict)


class CameraRequest(BaseModel):
    """Request body for `POST /api/camera`."""

    model_config = ConfigDict(extra="forbid")

    preset: CameraPreset | None = None
    location: Vec3 | None = None
    target: Vec3 | None = None
    lens_mm: StrictFiniteFloat | None = Field(default=None, gt=0.0, le=500.0)
    dof_fstop: StrictFiniteFloat | None = Field(default=None, gt=0.0, le=128.0)

    @model_validator(mode="after")
    def _validate_camera_args(self) -> CameraRequest:
        if (
            self.preset is None
            and self.location is None
            and self.target is None
            and self.lens_mm is None
            and self.dof_fstop is None
        ):
            raise ValueError(
                "At least one of preset, location, target, lens_mm, or dof_fstop is required"
            )
        if self.location is not None and self.target is not None:
            dx = self.target[0] - self.location[0]
            dy = self.target[1] - self.location[1]
            dz = self.target[2] - self.location[2]
            if (dx * dx + dy * dy + dz * dz) ** 0.5 < 1e-6:
                raise ValueError("location and target must not be identical")
        return self


class CameraResponse(BaseModel):
    """Response model for `POST /api/camera`."""

    active_camera: str
    camera: str
    preset: str | None = None
    location: list[float] | None = None
    target: list[float] | None = None
    lens_mm: float | None = None
    dof_fstop: float | None = None
    duration_ms: int


class RenderRequest(BaseModel):
    """Request body for `POST /api/render`."""

    model_config = ConfigDict(extra="forbid")

    camera: StrictStr | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=_SAFE_CAMERA_RE,
    )
    frame: StrictInt | None = Field(default=None, ge=0, le=10000)
    preset: RenderPreset = "preview"
    width: StrictInt | None = Field(default=None, ge=64, le=3840)
    height: StrictInt | None = Field(default=None, ge=64, le=2160)
    samples: StrictInt | None = Field(default=None, ge=1, le=512)
    glare: StrictBool = True
    denoise: StrictBool = True

    def effective_dimensions_and_samples(self) -> tuple[int, int, int]:
        if self.preset == "hero":
            return (
                self.width if self.width is not None else 1280,
                self.height if self.height is not None else 720,
                self.samples if self.samples is not None else 64,
            )
        return (
            self.width if self.width is not None else 640,
            self.height if self.height is not None else 360,
            self.samples if self.samples is not None else 24,
        )


class RenderResponse(BaseModel):
    """Response model for `POST /api/render` (PROJECT.md § 5)."""

    render_id: str
    image_url: str
    duration_ms: int
    camera: str
    width: int
    height: int
    samples: int
    sha256: str
    frame: int | None = None
    preset: RenderPreset
    relative_path: str = ""
    engine: str = "CYCLES"
    bytes: int = 0
    denoise_used: bool | None = None
    glare_used: bool | None = None


class ExportRequest(BaseModel):
    """Request body for `POST /api/export`."""

    model_config = ConfigDict(extra="forbid")

    format: ExportFormat
    output_name: StrictStr | None = Field(default=None, min_length=1, max_length=128)
    apply_modifiers: StrictBool = True
    draco: StrictBool = False

    @model_validator(mode="after")
    def _validate_output_name(self) -> ExportRequest:
        expected_ext = f".{self.format}"
        if self.output_name is None:
            self.output_name = f"neon_elements_lab{expected_ext}"
            return self
        name = self.output_name
        if (
            not name.strip()
            or name.strip() != name
            or name.startswith("/")
            or "\\" in name
            or "\x00" in name
            or ".." in name.split("/")
            or "//" in name
            or not _SAFE_OUTPUT_NAME_RE.match(name)
        ):
            raise ValueError(f"Unsafe output_name: {name!r}")
        if not name.lower().endswith(expected_ext):
            raise ValueError(
                f"output_name must end with {expected_ext!r} for format {self.format!r}"
            )
        return self


class ExportResponse(BaseModel):
    """Response model for `POST /api/export` (PROJECT.md § 5)."""

    format: ExportFormat
    download_url: str
    bytes: int
    sha256: str
    relative_path: str = ""
    object_count: int | None = None
    duration_ms: int


class McpCallRequest(BaseModel):
    """Request body for `POST /api/mcp/call`."""

    model_config = ConfigDict(extra="forbid")

    name: StrictStr = Field(min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _non_blank_name(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("'name' must be non-empty")
        return stripped

    @field_validator("arguments")
    @classmethod
    def _finite_arguments(cls, v: dict[str, Any]) -> dict[str, Any]:
        return validate_finite_json(v, path="arguments")


class McpCallResponse(BaseModel):
    """Response model for `POST /api/mcp/call` (PROJECT.md § 5)."""

    isError: bool
    content: list[dict[str, Any]]
    structuredContent: dict[str, Any] | None = None
    duration_ms: int


class WsEnvelope(BaseModel):
    """WebSocket event envelope emitted on `WS /ws/events` (PROJECT.md § 5)."""

    type: WsEventType
    timestamp: str
    payload: dict[str, Any]
