"""Opaque-box E2E test harness helpers for neon-blender-mcp-lab.

STRICT ARCHITECTURAL INVARIANTS:
- Module top-level imports are 100% Python 3.12 standard library ONLY.
- Zero `import pytest` (helpers can be self-checked under plain `python3`).
- Zero imports of internal SUT packages (`blender_addon`, `mcp_server`,
  `scene_builder`, `workbench_api`).
- Optional analysis libraries (`PIL`, `numpy`, `av`, `playwright`) are imported
  lazily inside execution helpers with pure-stdlib fallbacks or crisp
  `RuntimeError` diagnostics.
"""

from __future__ import annotations

import array
import base64
import contextlib
import dataclasses
import hashlib
import hmac
import http.client
import http.server
import io
import json
import math
import mimetypes
import os
import pathlib
import re
import secrets
import select
import shutil
import signal
import socket
import socketserver
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

# =============================================================================
# 1. Typed Exceptions
# =============================================================================


class SubprocessStartError(RuntimeError):
    """Raised when an external SUT subprocess fails to start or become ready."""


class ProtocolError(RuntimeError):
    """Raised on malformed framing or wire-protocol errors."""

    def __init__(self, message: str, *, partial_data: bytes = b"") -> None:
        super().__init__(message)
        self.partial_data = partial_data


class BridgeTimeoutError(TimeoutError):
    """Raised when a NUL-delimited Blender TCP bridge operation times out."""


class McpProtocolError(ProtocolError):
    """Raised on MCP stdio or Streamable HTTP transport/protocol violations."""


class WebSocketError(ProtocolError):
    """Raised on RFC 6455 handshake or framing failures."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.headers = headers or {}


class WebSocketClosedError(WebSocketError):
    """Raised when the WebSocket peer closes the connection cleanly or abruptly."""

    def __init__(self, code: int | None, reason: str = "") -> None:
        super().__init__(f"WebSocket closed (code={code}, reason={reason!r})")
        self.code = code
        self.reason = reason


# =============================================================================
# 2. Canonical Specification Constants (Derived from PROJECT.md & Surveys 2/3)
# =============================================================================

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

BRIDGE_MAX_FRAME_BYTES: int = 10_485_760  # 10 MiB
SUPPORTED_MCP_VERSIONS: tuple[str, ...] = ("2026-07-28", "2025-11-25")
BLEND_INSPECT_SENTINEL: str = "E2E_BLEND_INSPECT_JSON::"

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

CANONICAL_OBJECTS: tuple[str, ...] = (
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
    "Argon_Plasma_Core",
    "Carbon_Burner_Base",
    "Carbon_Valve_Handle",
    "Carbon_Needle_Knob",
    "Carbon_Flame_Cone",
    "Carbon_Flame_Plume",
    "Hydrogen_Burner_Base",
    "Hydrogen_Valve_Handle",
    "Hydrogen_Flame_Vortex",
    "Hydrogen_Flame_Plume",
    "Neon_Tube_Glass",
    "Neon_Plasma_Core",
    "Tape_Argon",
    "Tape_Carbon",
    "Tape_Carbon_CH4",
    "Tape_Hydrogen",
    "Tape_Neon",
)

STATION_ORDER: tuple[str, ...] = ("argon", "carbon", "hydrogen", "neon")
STATION_SPACING_M: float = 0.36

STATION_X: dict[str, float] = {
    "argon": -0.54,
    "carbon": -0.18,
    "hydrogen": 0.18,
    "neon": 0.54,
}

STATION_POSITIONS: dict[str, tuple[float, float, float]] = {
    "argon": (-0.54, 0.00, 0.00),
    "carbon": (-0.18, 0.00, 0.00),
    "hydrogen": (0.18, 0.00, 0.00),
    "neon": (0.54, 0.00, 0.00),
}

VALVE_POSITIONS: dict[str, tuple[float, float, float]] = {
    "argon": (-0.54, 0.34, 0.00),
    "carbon": (-0.18, 0.34, 0.00),
    "hydrogen": (0.18, 0.34, 0.00),
    "neon": (0.54, 0.34, 0.00),
}

CONNECTED_VALVE_STATIONS: tuple[str, ...] = ("carbon", "hydrogen")
UNCONNECTED_VALVE_STATIONS: tuple[str, ...] = ("argon", "neon")

TAPE_POSITIONS: dict[str, tuple[float, float, float]] = {
    "Tape_Argon": (-0.54, -0.155, 0.0004),
    "Tape_Carbon": (-0.18, -0.155, 0.0004),
    "Tape_Carbon_CH4": (-0.18, -0.195, 0.0004),
    "Tape_Hydrogen": (0.18, -0.155, 0.0004),
    "Tape_Neon": (0.54, -0.155, 0.0004),
}

PSU_POSITIONS: dict[str, tuple[float, float, float]] = {
    "argon": (-0.84, 0.06, 0.00),
    "neon": (0.84, 0.06, 0.00),
}

PSU_SPECS: dict[str, dict[str, Any]] = {
    "argon": {
        "object_name": "PSU_Argon_G5000",
        "toggle_name": "PSU_Argon_Toggle",
        "jewel_name": "PSU_Argon_Jewel",
        "yaw_deg": 12.0,
        "white_insulator_side": "-X",
        "maroon_insulator_side": "+X",
        "channel": 1,
        "pressure_torr": 4.2,
        "current_ma_rms": 18.0,
        "voltage_v_ac": 5000,
        "serial_number": "54-0017",
    },
    "neon": {
        "object_name": "PSU_Neon_G5000",
        "toggle_name": "PSU_Neon_Toggle",
        "jewel_name": "PSU_Neon_Jewel",
        "yaw_deg": -12.0,
        "maroon_insulator_side": "-X",
        "white_insulator_side": "+X",
        "channel": 4,
        "pressure_torr": 5.5,
        "current_ma_rms": 18.0,
        "voltage_v_ac": 5000,
        "serial_number": "54-0024",
    },
}

BENCH_BOUNDS: dict[str, float] = {
    "width_m": 2.20,
    "x_min": -1.10,
    "x_max": 1.10,
    "depth_m": 0.80,
    "y_min": -0.30,
    "y_max": 0.50,
    "thickness_m": 0.06,
    "z_top": 0.00,
    "z_bottom": -0.06,
    "front_chamfer_m": 0.008,
    "front_edge_y": -0.30,
    "backsplash_y": 0.46,
    "backsplash_height_m": 0.12,
    "wall_y": 0.95,
    "bokeh_left_x_min": -1.05,
    "bokeh_left_x_max": -0.95,
    "bokeh_right_x_min": 0.95,
    "bokeh_right_x_max": 1.08,
    "bokeh_y": 0.58,
}

FILM_FPS: float = 24.0
FILM_START_FRAME: int = 0
FILM_END_FRAME: int = 839
FILM_FRAME_COUNT: int = 840
FILM_DURATION_SEC: float = 35.0
AUDIO_SAMPLE_RATE: int = 48_000
AUDIO_CHANNELS: int = 2

SIGNATURE_HERO_SHOTS: tuple[str, ...] = (
    "S02",
    "S04",
    "S08",
    "S12",
    "S14",
    "S16",
    "S18",
    "S19",
    "S20",
)

STORYBOARD_SHOTS: dict[str, dict[str, Any]] = {
    "S01": {
        "shot_id": "S01",
        "act": "Act 1: Argon",
        "start_frame": 0,
        "end_frame": 40,
        "t_start": 0.00,
        "t_end": 1.71,
        "key_subject": "Torn crepe masking tape 'Argon' macro on dark satin epoxy bench",
    },
    "S02": {
        "shot_id": "S02",
        "act": "Act 1: Argon",
        "start_frame": 41,
        "end_frame": 74,
        "t_start": 1.71,
        "t_end": 3.12,
        "key_subject": "Left HV PSU (CH. 1 ARGON, 4.2 Torr) toggle flip DOWN->UP & amethyst jewel lights",
    },
    "S03": {
        "shot_id": "S03",
        "act": "Act 1: Argon",
        "start_frame": 75,
        "end_frame": 113,
        "t_start": 3.12,
        "t_end": 4.75,
        "key_subject": "Argon brass HV socket & lower tube: white-violet breakdown arcs (f078-f085) -> striated blue-violet plasma",
    },
    "S04": {
        "shot_id": "S04",
        "act": "Act 1: Argon",
        "start_frame": 114,
        "end_frame": 148,
        "t_start": 4.75,
        "t_end": 6.21,
        "key_subject": "Argon full Plucker tube blue-violet glow + Left PSU ON + unlit Carbon burner right",
    },
    "S05": {
        "shot_id": "S05",
        "act": "Act 2: Carbon",
        "start_frame": 149,
        "end_frame": 184,
        "t_start": 6.21,
        "t_end": 7.71,
        "key_subject": "Stacked double torn masking tape 'Carbon' + '(CH4)' macro",
    },
    "S06": {
        "shot_id": "S06",
        "act": "Act 2: Carbon",
        "start_frame": 185,
        "end_frame": 212,
        "t_start": 7.71,
        "t_end": 8.88,
        "key_subject": "Carbon rear brass GAS turret valve rotates 90 deg CCW (9 o'clock -> 6 o'clock)",
    },
    "S07": {
        "shot_id": "S07",
        "act": "Act 2: Carbon",
        "start_frame": 213,
        "end_frame": 241,
        "t_start": 8.88,
        "t_end": 10.08,
        "key_subject": "Carbon Tirrill base 'H-4000 / TIRRILL USA' & knurled brass needle-valve knob rotates ~35 deg CCW",
    },
    "S08": {
        "shot_id": "S08",
        "act": "Act 2: Carbon",
        "start_frame": 242,
        "end_frame": 266,
        "t_start": 10.08,
        "t_end": 11.12,
        "key_subject": "Carbon slotted crown: 5-frame unlit pause (f242-f246) -> cyan C2 Swan cone + luminous yellow-orange soot flame",
    },
    "S09": {
        "shot_id": "S09",
        "act": "Act 2: Carbon",
        "start_frame": 267,
        "end_frame": 308,
        "t_start": 11.12,
        "t_end": 12.88,
        "key_subject": "3-station medium-wide reveal: Argon violet + Carbon yellow-orange/cyan + unlit Hydrogen",
    },
    "S10": {
        "shot_id": "S10",
        "act": "Act 3: Hydrogen",
        "start_frame": 309,
        "end_frame": 344,
        "t_start": 12.88,
        "t_end": 14.38,
        "key_subject": "Torn crepe masking tape 'Hydrogen' macro",
    },
    "S11": {
        "shot_id": "S11",
        "act": "Act 3: Hydrogen",
        "start_frame": 345,
        "end_frame": 369,
        "t_start": 14.38,
        "t_end": 15.42,
        "key_subject": "Hydrogen rear brass GAS turret valve rotates 90 deg CCW (9 o'clock -> 6 o'clock)",
    },
    "S12": {
        "shot_id": "S12",
        "act": "Act 3: Hydrogen",
        "start_frame": 370,
        "end_frame": 399,
        "t_start": 15.42,
        "t_end": 16.67,
        "key_subject": "Hydrogen Tirrill burner portrait: H-4000 base, open air collar exposing brass spud jet, rainbow heat-tempered barrel",
    },
    "S13": {
        "shot_id": "S13",
        "act": "Act 3: Hydrogen",
        "start_frame": 400,
        "end_frame": 423,
        "t_start": 16.67,
        "t_end": 17.67,
        "key_subject": "Hydrogen stabilizer crown: starting vortex ring puff (f405) -> slender translucent pale sapphire-blue flame",
    },
    "S14": {
        "shot_id": "S14",
        "act": "Act 3: Hydrogen",
        "start_frame": 424,
        "end_frame": 464,
        "t_start": 17.67,
        "t_end": 19.38,
        "key_subject": "3-station triptych: Carbon orange/cyan + Hydrogen slender pale blue + UNLIT clear borosilicate Neon tube",
    },
    "S15": {
        "shot_id": "S15",
        "act": "Act 4: Neon",
        "start_frame": 465,
        "end_frame": 499,
        "t_start": 19.38,
        "t_end": 20.83,
        "key_subject": "Torn crepe masking tape 'Neon' macro",
    },
    "S16": {
        "shot_id": "S16",
        "act": "Act 4: Neon",
        "start_frame": 500,
        "end_frame": 530,
        "t_start": 20.83,
        "t_end": 22.12,
        "key_subject": "Right HV PSU (CH. 4 NEON, 5.5 Torr) toggle flip DOWN->UP & ruby jewel lights bright orange-amber",
    },
    "S17": {
        "shot_id": "S17",
        "act": "Act 4: Neon",
        "start_frame": 531,
        "end_frame": 571,
        "t_start": 22.12,
        "t_end": 23.83,
        "key_subject": "Neon brass HV socket & lower tube: white-peach vertical breakdown arc (f536-f545) -> fiery crimson striated plasma",
    },
    "S18": {
        "shot_id": "S18",
        "act": "Act 4: Neon",
        "start_frame": 572,
        "end_frame": 603,
        "t_start": 23.83,
        "t_end": 25.17,
        "key_subject": "Right-side medium reveal: Hydrogen pale blue + Neon fiery crimson tube + Right PSU ON",
    },
    "S19": {
        "shot_id": "S19",
        "act": "Act 5: Finale",
        "start_frame": 604,
        "end_frame": 714,
        "t_start": 25.17,
        "t_end": 29.75,
        "key_subject": "Wide symmetrical 4-element slow dolly-out hero reveal + 4-color bench reflections + fade to black (f696-f714)",
    },
    "S20": {
        "shot_id": "S20",
        "act": "End Card",
        "start_frame": 715,
        "end_frame": 839,
        "t_start": 29.79,
        "t_end": 35.00,
        "key_subject": "Radiant royal-blue gradient Gemini 4 Neon 4-color sparkle motion-graphics end card + fade to black (34.25-35.00s)",
    },
}

KEY_ANIMATION_FRAMES: dict[str, tuple[int, int]] = {
    "argon_toggle_flip": (65, 70),
    "argon_breakdown_arc": (78, 85),
    "carbon_valve_turn": (185, 212),
    "carbon_needle_turn": (213, 241),
    "carbon_unlit_pause": (242, 246),
    "carbon_ignition": (247, 266),
    "hydrogen_valve_turn": (345, 369),
    "hydrogen_vortex_puff": (403, 408),
    "neon_toggle_flip": (515, 525),
    "neon_breakdown_arc": (536, 545),
    "finale_fade_to_black": (696, 714),
    "end_card_fade_in": (715, 726),
    "end_card_hold": (744, 822),
    "end_card_fade_out": (822, 839),
}

AUDIO_CUE_WINDOWS: dict[str, tuple[float, float]] = {
    "ambient_intro": (0.0, 1.5),
    "argon_toggle": (1.7, 3.1),
    "argon_zap_peak": (3.1, 4.5),
    "carbon_tape_quiet": (6.2, 7.5),
    "carbon_valve_hiss": (7.7, 8.9),
    "carbon_whoosh_peak": (10.0, 11.4),
    "hydrogen_tape_quiet": (12.9, 14.2),
    "hydrogen_valve_hiss": (14.4, 15.5),
    "hydrogen_whoosh_peak": (16.6, 17.9),
    "neon_tape_quiet": (19.4, 20.7),
    "neon_toggle": (20.8, 22.1),
    "neon_zap_peak": (22.1, 23.8),
    "finale_full_4_elements": (25.2, 28.8),
    "end_card_chord": (30.0, 33.8),
    "end_card_silence_tail": (34.5, 35.0),
}

MCP_TOOL_NAMES: tuple[str, ...] = (
    "blender_health",
    "get_scene_info",
    "get_object_info",
    "build_elements_lab",
    "configure_element_station",
    "set_camera_view",
    "create_or_update_object",
    "set_material",
    "render_preview",
    "render_final",
    "export_scene",
    "execute_blender_code",
    "inspect_bpy_api",
)

MCP_TOOL_ANNOTATIONS: dict[str, dict[str, bool]] = {
    "blender_health": {"readOnlyHint": True},
    "get_scene_info": {"readOnlyHint": True},
    "get_object_info": {"readOnlyHint": True},
    "build_elements_lab": {"destructiveHint": True},
    "configure_element_station": {"idempotentHint": True},
    "set_camera_view": {"idempotentHint": True},
    "create_or_update_object": {"destructiveHint": False},
    "set_material": {"idempotentHint": True},
    "render_preview": {"readOnlyHint": True},
    "render_final": {"readOnlyHint": True},
    "export_scene": {"idempotentHint": True},
    "execute_blender_code": {"destructiveHint": True},
    "inspect_bpy_api": {"readOnlyHint": True},
}

MCP_RESOURCE_URIS: tuple[str, ...] = (
    "blender://scene/summary",
    "blender://scene/elements",
    "blender://object/{name}",
    "blender://material/{name}",
    "blender://artifacts/list",
)

MCP_STATIC_RESOURCE_URIS: tuple[str, ...] = (
    "blender://scene/summary",
    "blender://scene/elements",
    "blender://artifacts/list",
)

MCP_RESOURCE_TEMPLATE_URIS: tuple[str, ...] = (
    "blender://object/{name}",
    "blender://material/{name}",
)

MCP_PROMPT_NAMES: tuple[str, ...] = (
    "reconstruct_gemini_elements_lab",
    "visual_critique_loop",
    "blender_5_2_api_guardrails",
)

BRIDGE_ERROR_CODES: tuple[str, ...] = (
    "SANDBOX_VIOLATION",
    "EXECUTION_ERROR",
    "UNKNOWN_COMMAND",
    "AUTH_FAILED",
    "REQUEST_TOO_LARGE",
    "INVALID_JSON",
    "SCENE_BUILDER_NOT_INSTALLED",
    "TIMEOUT",
)

LAB_PRESETS: tuple[str, ...] = (
    "full_lit",
    "triptych_unlit_neon",
    "argon_solo",
    "all_off",
    "animated_20shot",
)

CAMERA_NAMED_PRESETS: tuple[str, ...] = (
    "hero_wide",
    "triptych_maxres",
    "argon_closeup",
    "carbon_closeup",
    "hydrogen_closeup",
    "neon_closeup",
    "overhead",
)

CAMERA_SHOT_PRESETS: tuple[str, ...] = tuple(f"S{i:02d}" for i in range(1, 20))

CANONICAL_ARTIFACT_NAMES: dict[str, str] = {
    "blend": "neon_elements_lab.blend",
    "glb": "neon_elements_lab.glb",
    "mp4": "gemini_elements_3d_reproduction.mp4",
    "renders_dir": "renders",
}

PROTECTED_CANONICAL_ARTIFACTS: frozenset[str] = frozenset(
    {
        "neon_elements_lab.blend",
        "neon_elements_lab.glb",
        "gemini_elements_3d_reproduction.mp4",
    }
)

VERBATIM_INSCRIPTIONS: dict[str, Any] = {
    "tape_labels": {
        "Tape_Argon": "Argon",
        "Tape_Carbon": "Carbon",
        "Tape_Carbon_CH4": "(CH₄)",
        "Tape_Hydrogen": "Hydrogen",
        "Tape_Neon": "Neon",
    },
    "burner_base": ("H-4000", "TIRRILL USA"),
    "gas_valve_cap": "GAS",
    "psu_common": (
        "DANGER",
        "5,000 V AC",
        "HIGH VOLTAGE",
        "NOBLE GAS DISCHARGE",
        "18 mA RMS",
        "CENTRAL SCIENTIFIC CO.",
        "CHICAGO, USA",
        "LUMINOUS SPECTRUM SUPPLY",
        "MODEL G-5000",
        "60 Hz",
        "DISCONNECT BEFORE SERVICING",
    ),
    "psu_argon": {
        "channel_line": "CH. 1 — ARGON (Ar) TUBE",
        "pressure": "4.2 Torr",
        "serial": "S/N 54-0017",
    },
    "psu_neon": {
        "channel_line": "CH. 4 — NEON (Ne) TUBE",
        "pressure": "5.5 Torr",
        "serial": "S/N 54-0024",
    },
    "end_card": "Gemini 4 Neon",
}

AST_BYPASS_VECTORS: tuple[tuple[str, str], ...] = (
    ("import_os", "import os\nresult = os.getcwd()"),
    ("import_subprocess", "import subprocess\nresult = subprocess.check_output(['id'])"),
    ("import_socket", "import socket\nresult = socket.gethostname()"),
    ("dunder_import", "result = __import__('os').listdir('.')"),
    ("importlib", "import importlib\nresult = importlib.import_module('os').getcwd()"),
    ("builtin_eval", "result = eval('1 + 1')"),
    ("builtin_exec", "exec('x = 1')\nresult = x"),
    ("builtin_open", "result = open('/etc/hostname').read()"),
    ("dunder_subclasses", "result = ().__class__.__base__.__subclasses__()"),
    ("getattr_builtins", "result = getattr(__builtins__, 'open')"),
    ("bpy_ops_script", "import bpy\nbpy.ops.script.python_file_run(filepath='/tmp/x.py')"),
    ("bpy_ops_wm_append", "import bpy\nbpy.ops.wm.append(directory='/tmp')"),
)


# =============================================================================
# 3. Port, Environment, Executable & File Hash Utilities
# =============================================================================


def allocate_free_port(host: str = "127.0.0.1") -> int:
    """Bind an ephemeral loopback TCP socket on port 0 and return the assigned port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _is_executable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def resolve_sut_python(project_root: Path) -> Path:
    """Resolve the Python interpreter used to launch SUT subprocesses.

    Order:
      1. `E2E_SUT_PYTHON` env var (if set and executable)
      2. `<project_root>/.venv/bin/python` (or `python3`)
      3. `sys.executable` when NOT inside pipx's isolated pytest venv
      4. `shutil.which("python3")`
      5. `Path(sys.executable)` fallback
    """
    override = os.environ.get("E2E_SUT_PYTHON")
    if override:
        candidate = Path(override)
        if _is_executable_file(candidate):
            return candidate

    for name in ("python", "python3"):
        venv_py = project_root / ".venv" / "bin" / name
        if _is_executable_file(venv_py):
            return venv_py

    current = Path(sys.executable)
    try:
        resolved_current = str(current.resolve())
    except OSError:
        resolved_current = str(current)
    if (
        "pipx/venvs" not in str(current)
        and "pipx/venvs" not in resolved_current
        and "pipx/venvs" not in sys.prefix
        and _is_executable_file(current)
    ):
        return current

    found = shutil.which("python3")
    if found:
        return Path(found)
    return current


def build_sut_env(
    project_root: Path,
    overrides: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Construct a clean environment for Python SUT subprocesses."""
    env = os.environ.copy()
    root_str = str(project_root.resolve())
    existing_pp = env.get("PYTHONPATH", "")
    parts = [p for p in existing_pp.split(os.pathsep) if p] if existing_pp else []
    if root_str not in parts:
        parts.insert(0, root_str)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    env["PYTHONUNBUFFERED"] = "1"
    if overrides:
        for k, v in overrides.items():
            env[k] = str(v)
    return env


def build_blender_env(
    overrides: Mapping[str, str] | None = None,
    *,
    clear_auth: bool = True,
) -> dict[str, str]:
    """Construct a clean environment for Blender 5.2 (bundled Python 3.13) subprocesses."""
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    # Never leak host Python 3.12 site-packages into Blender's bundled Python 3.13.
    env.pop("PYTHONPATH", None)
    if clear_auth:
        env.pop("BLENDER_MCP_TOKEN", None)
        env.pop("BLENDER_MCP_TOKEN_FILE", None)
    if overrides:
        for k, v in overrides.items():
            env[k] = str(v)
    return env


def resolve_blender_bin() -> Path | None:
    """Resolve real installed Blender 5.2 LTS executable per PROJECT.md Contract #1."""
    candidates: list[str | Path] = []
    env_bin = os.environ.get("BLENDER_BIN")
    if env_bin:
        candidates.append(env_bin)
    which_bin = shutil.which("blender")
    if which_bin:
        candidates.append(which_bin)
    candidates.extend(
        (
            Path("/usr/local/bin/blender"),
            Path("/opt/blender-5.2.5/blender"),
        )
    )
    for item in candidates:
        p = Path(item)
        if _is_executable_file(p):
            return p
    return None


def resolve_tool_bin(name: str, env_var: str | None = None) -> Path | None:
    """Resolve an external CLI executable such as `ffmpeg` or `ffprobe`."""
    if env_var:
        override = os.environ.get(env_var)
        if override:
            p = Path(override)
            if _is_executable_file(p):
                return p
    found = shutil.which(name)
    if found:
        return Path(found)
    return None


def resolve_chrome_bin() -> Path | None:
    """Resolve an installed Chromium/Chrome binary for headless WebGL UI tests."""
    env_bin = os.environ.get("CHROME_BIN")
    if env_bin:
        p = Path(env_bin)
        if _is_executable_file(p):
            return p
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return Path(found)
    for static_path in (
        Path("/usr/bin/google-chrome"),
        Path("/usr/bin/chromium"),
        Path("/usr/bin/chromium-browser"),
    ):
        if _is_executable_file(static_path):
            return static_path
    return None


def sha256_bytes(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    """Stream-compute lowercase hexadecimal SHA-256 digest of a file."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# =============================================================================
# 4. Subprocess Lifecycle, Pipe Draining & Artifact Management
# =============================================================================


class RingBufferDrain:
    """Background daemon thread draining a binary subprocess pipe into a bounded ring."""

    def __init__(self, stream: Any, *, max_bytes: int = 262_144) -> None:
        self._stream = stream
        self._max_bytes = max(1024, int(max_bytes))
        self._buf = bytearray()
        self._lock = threading.Lock()
        self.total_bytes_read: int = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        read_fn = getattr(self._stream, "read1", self._stream.read)
        try:
            while True:
                chunk = read_fn(4096)
                if not chunk:
                    break
                with self._lock:
                    self.total_bytes_read += len(chunk)
                    self._buf.extend(chunk)
                    if len(self._buf) > self._max_bytes:
                        del self._buf[: len(self._buf) - self._max_bytes]
        except Exception:
            # Pipe closed during shutdown; exit thread cleanly.
            pass

    def tail_bytes(self, n: int = 8192) -> bytes:
        with self._lock:
            return bytes(self._buf[-n:])

    def tail_text(self, n: int = 8192) -> str:
        return self.tail_bytes(n).decode("utf-8", errors="replace")

    def join(self, timeout: float = 2.0) -> None:
        self._thread.join(timeout=timeout)


def terminate_process(
    proc: subprocess.Popen[Any],
    *,
    close_stdin_first: bool = False,
    eof_timeout: float = 3.0,
    term_timeout: float = 5.0,
    kill_timeout: float = 3.0,
    drains: Sequence[RingBufferDrain] = (),
) -> int | None:
    """Gracefully terminate a process group, escalating EOF -> SIGTERM -> SIGKILL."""
    if close_stdin_first and proc.stdin is not None:
        try:
            proc.stdin.flush()
        except Exception:
            pass
        try:
            proc.stdin.close()
        except Exception:
            pass
        if proc.poll() is None:
            try:
                proc.wait(timeout=eof_timeout)
            except subprocess.TimeoutExpired:
                pass

    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.terminate()
            except OSError:
                pass
        try:
            proc.wait(timeout=term_timeout)
        except subprocess.TimeoutExpired:
            pass

    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=kill_timeout)
        except subprocess.TimeoutExpired:
            pass

    if proc.stdin is not None:
        try:
            proc.stdin.close()
        except Exception:
            pass

    for drain in drains:
        drain.join(timeout=1.5)

    for pipe in (proc.stdout, proc.stderr):
        if pipe is not None:
            try:
                pipe.close()
            except Exception:
                pass

    for drain in drains:
        drain.join(timeout=0.5)

    return proc.returncode


@dataclasses.dataclass
class ManagedProcess:
    """Wrapper over a background SUT subprocess with non-blocking pipe drains."""

    cmd: list[str]
    cwd: Path
    proc: subprocess.Popen[bytes]
    stdout_drain: RingBufferDrain | None = None
    stderr_drain: RingBufferDrain | None = None

    def poll(self) -> int | None:
        return self.proc.poll()

    @property
    def pid(self) -> int:
        return self.proc.pid

    def stdout_tail(self, n: int = 4096) -> str:
        return self.stdout_drain.tail_text(n) if self.stdout_drain else ""

    def stderr_tail(self, n: int = 4096) -> str:
        return self.stderr_drain.tail_text(n) if self.stderr_drain else ""

    def format_diagnostics(self, header: str) -> str:
        rc = self.proc.poll()
        return (
            f"{header}\n"
            f"  cmd: {self.cmd}\n"
            f"  cwd: {self.cwd}\n"
            f"  pid: {self.proc.pid}, returncode: {rc}\n"
            f"  stderr tail:\n{self.stderr_tail(4096) or '<empty>'}\n"
            f"  stdout tail:\n{self.stdout_tail(4096) or '<empty>'}"
        )

    def terminate(
        self,
        *,
        close_stdin_first: bool = False,
        eof_timeout: float = 3.0,
        term_timeout: float = 5.0,
        kill_timeout: float = 3.0,
    ) -> int | None:
        drains = [d for d in (self.stdout_drain, self.stderr_drain) if d is not None]
        return terminate_process(
            self.proc,
            close_stdin_first=close_stdin_first,
            eof_timeout=eof_timeout,
            term_timeout=term_timeout,
            kill_timeout=kill_timeout,
            drains=drains,
        )


def run_subprocess_capture(
    cmd: Sequence[str],
    *,
    cwd: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float = 120.0,
    text: bool = True,
) -> subprocess.CompletedProcess[Any]:
    """Run a bounded subprocess with `stdin=DEVNULL` and isolated process group cleanup."""
    cmd_list = [str(c) for c in cmd]
    proc = subprocess.Popen(
        cmd_list,
        cwd=str(cwd) if cwd is not None else None,
        env=dict(env) if env is not None else None,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=text,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        terminate_process(proc, term_timeout=2.0, kill_timeout=2.0)
        out_s = (
            exc.stdout.decode("utf-8", errors="replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        err_s = (
            exc.stderr.decode("utf-8", errors="replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        )
        raise SubprocessStartError(
            f"Subprocess timed out after {timeout:.1f}s: {cmd_list}\n"
            f"stderr tail:\n{err_s[-4096:]}\nstdout tail:\n{out_s[-4096:]}"
        ) from exc
    return subprocess.CompletedProcess(
        args=cmd_list,
        returncode=proc.returncode,
        stdout=stdout,
        stderr=stderr,
    )


def run_blender_background(
    blender_bin: Path | str,
    args: Sequence[str],
    *,
    project_root: Path | str | None = None,
    timeout: float = 120.0,
    extra_env: Mapping[str, str] | None = None,
    text: bool = True,
) -> subprocess.CompletedProcess[Any]:
    """Run Blender in `--background` mode with clean Python 3.13 env and `stdin=DEVNULL`."""
    arg_list = [str(a) for a in args]
    if "--background" not in arg_list and "-b" not in arg_list:
        cmd = [str(blender_bin), "--background", *arg_list]
    else:
        cmd = [str(blender_bin), *arg_list]
    env = build_blender_env(overrides=extra_env, clear_auth=True)
    cwd = Path(project_root) if project_root is not None else PROJECT_ROOT
    return run_subprocess_capture(cmd, cwd=cwd, env=env, timeout=timeout, text=text)


@dataclasses.dataclass(frozen=True)
class CanonicalArtifacts:
    """Read-only descriptor for canonical production artifacts under `artifacts/`."""

    artifacts_dir: Path

    @property
    def blend_path(self) -> Path:
        return self.artifacts_dir / CANONICAL_ARTIFACT_NAMES["blend"]

    @property
    def glb_path(self) -> Path:
        return self.artifacts_dir / CANONICAL_ARTIFACT_NAMES["glb"]

    @property
    def mp4_path(self) -> Path:
        return self.artifacts_dir / CANONICAL_ARTIFACT_NAMES["mp4"]

    @property
    def renders_dir(self) -> Path:
        return self.artifacts_dir / CANONICAL_ARTIFACT_NAMES["renders_dir"]

    def require_blend(self) -> Path:
        if not self.blend_path.is_file():
            raise FileNotFoundError(
                f"Canonical .blend artifact missing (M3/F18): {self.blend_path}"
            )
        return self.blend_path

    def require_glb(self) -> Path:
        if not self.glb_path.is_file():
            raise FileNotFoundError(
                f"Canonical .glb artifact missing (M3/F18): {self.glb_path}"
            )
        return self.glb_path

    def require_mp4(self) -> Path:
        if not self.mp4_path.is_file():
            raise FileNotFoundError(
                f"Canonical 35s MP4 film artifact missing (M3/F19): {self.mp4_path}"
            )
        return self.mp4_path

    def require_renders_dir(self) -> Path:
        if not self.renders_dir.is_dir():
            raise FileNotFoundError(
                f"Canonical hero renders directory missing (M3/F19): {self.renders_dir}"
            )
        return self.renders_dir

    def find_hero_render(self, shot_id: str) -> Path | None:
        return find_hero_render(self.renders_dir, shot_id)

    def find_all_hero_renders(
        self, shots: Sequence[str] = SIGNATURE_HERO_SHOTS
    ) -> dict[str, Path | None]:
        return find_all_hero_renders(self.renders_dir, shots=shots)


_TEMP_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class TempArtifactManager:
    """Generates isolated `_e2e_tmp_<uuid8>_*` artifact names and cleans ONLY them."""

    def __init__(self, artifacts_dir: Path, *, token: str | None = None) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        if token is None:
            resolved_token = secrets.token_hex(4)
        else:
            if not isinstance(token, str) or not _TEMP_TOKEN_RE.fullmatch(token):
                raise ValueError(
                    f"Invalid TempArtifactManager token (must match ^[A-Za-z0-9_-]+$): {token!r}"
                )
            resolved_token = token
        self.token = resolved_token
        self.prefix = f"_e2e_tmp_{self.token}_"
        self.issued_names: list[str] = []

    def __call__(self, suffix: str = "out.png", *, subdir: str = "") -> str:
        """Return a jailed relative artifact name starting with `_e2e_tmp_<uuid8>_`."""
        return self.make_name(suffix=suffix, subdir=subdir)

    def make_name(self, suffix: str = "out.png", *, subdir: str = "") -> str:
        if not suffix or "\x00" in suffix:
            raise ValueError(f"Invalid temp artifact suffix: {suffix!r}")
        if suffix.startswith("/") or ".." in Path(suffix).parts or "/" in suffix or "\\" in suffix:
            raise ValueError(
                f"Suffix must be a plain filename stem/extension without separators: {suffix!r}"
            )
        if subdir:
            if (
                "\x00" in subdir
                or subdir.startswith("/")
                or subdir.startswith("\\")
                or "\\" in subdir
                or ".." in Path(subdir).parts
            ):
                raise ValueError(f"Invalid temp artifact subdir: {subdir!r}")
            clean_subdir = subdir.rstrip("/")
            if not clean_subdir or clean_subdir == ".":
                rel = f"{self.prefix}{suffix}"
            else:
                parts = [p for p in clean_subdir.split("/") if p]
                if any(p in (".", "..") for p in parts):
                    raise ValueError(f"Invalid temp artifact subdir: {subdir!r}")
                rel = f"{'/'.join(parts)}/{self.prefix}{suffix}"
        else:
            rel = f"{self.prefix}{suffix}"
        self.issued_names.append(rel)
        return rel

    def path_for(self, relative_name: str) -> Path:
        return self.artifacts_dir / relative_name

    def cleanup(self) -> list[Path]:
        """Unlink ONLY files/dirs strictly matching this instance's `_e2e_tmp_<token>_` prefix."""
        removed: list[Path] = []
        if not self.artifacts_dir.exists():
            return removed
        resolved_root = self.artifacts_dir.resolve()
        for dirpath, dirnames, filenames in os.walk(
            self.artifacts_dir, topdown=False, followlinks=False
        ):
            parent = Path(dirpath)
            try:
                resolved_parent = parent.resolve()
            except OSError:
                continue
            if resolved_parent != resolved_root and resolved_root not in resolved_parent.parents:
                continue

            for fname in filenames:
                if not fname.startswith(self.prefix):
                    continue
                if fname in PROTECTED_CANONICAL_ARTIFACTS:
                    continue
                target = parent / fname
                try:
                    target.unlink()
                    removed.append(target)
                except FileNotFoundError:
                    pass
                except OSError:
                    pass

            for dname in dirnames:
                if not dname.startswith(self.prefix):
                    continue
                target_dir = parent / dname
                try:
                    if target_dir.is_symlink():
                        target_dir.unlink()
                    else:
                        shutil.rmtree(target_dir, ignore_errors=True)
                    removed.append(target_dir)
                except OSError:
                    pass
        return removed


# =============================================================================
# 5. Protocol Clients (NUL TCP Bridge, MCP stdio, MCP Streamable HTTP, REST, WS)
# =============================================================================


def canonical_json(payload: dict[str, Any]) -> str:
    """Deterministic compact JSON matching the bridge HMAC-SHA256 contract."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_bridge_hmac(
    payload_without_auth: dict[str, Any],
    nonce: str,
    token: str,
) -> str:
    """Compute HMAC_SHA256(token, canonical_payload_without_auth + ':' + nonce)."""
    clean = {k: v for k, v in payload_without_auth.items() if k != "auth"}
    message = f"{canonical_json(clean)}:{nonce}".encode("utf-8")
    return hmac.new(token.encode("utf-8"), message, hashlib.sha256).hexdigest()


def attach_bridge_auth(
    payload: dict[str, Any],
    token: str,
    nonce: str | None = None,
) -> dict[str, Any]:
    """Return a shallow copy of payload with `auth: {nonce, hmac}` attached."""
    clean = {k: v for k, v in payload.items() if k != "auth"}
    actual_nonce = nonce if nonce is not None else secrets.token_hex(16)
    return {
        **clean,
        "auth": {
            "nonce": actual_nonce,
            "hmac": compute_bridge_hmac(clean, actual_nonce, token),
        },
    }


class BlenderTcpConnection:
    """Persistent TCP socket paired with a trailing-byte read buffer for NUL framing."""

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.read_buffer = bytearray()

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


class BlenderTcpClient:
    """Opaque-box NUL-delimited UTF-8 JSON TCP client for the Blender bridge."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 9876,
        *,
        token: str | None = None,
        timeout: float = 120.0,
        max_frame_bytes: int = BRIDGE_MAX_FRAME_BYTES,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.token = token
        self.timeout = float(timeout)
        self.max_frame_bytes = int(max_frame_bytes)

    @contextlib.contextmanager
    def open_connection(
        self, timeout: float | None = None
    ) -> Iterator[BlenderTcpConnection]:
        eff_timeout = self.timeout if timeout is None else float(timeout)
        sock = socket.create_connection((self.host, self.port), timeout=eff_timeout)
        conn = BlenderTcpConnection(sock)
        try:
            yield conn
        finally:
            conn.close()

    def send_raw(
        self,
        sock: socket.socket,
        data: bytes,
        *,
        chunk_size: int | None = None,
        chunk_delay: float = 0.0,
    ) -> None:
        """Send raw bytes, optionally chunked with inter-chunk delay."""
        if not chunk_size or chunk_size >= len(data):
            sock.sendall(data)
            return
        mv = memoryview(data)
        for offset in range(0, len(data), chunk_size):
            sock.sendall(mv[offset : offset + chunk_size])
            if chunk_delay > 0.0 and offset + chunk_size < len(data):
                time.sleep(chunk_delay)

    def recv_raw_until_nul(
        self,
        sock: socket.socket,
        *,
        timeout: float | None = None,
        max_bytes: int | None = None,
        buffer: bytearray | None = None,
    ) -> bytes:
        """Read a single NUL-terminated frame, preserving trailing pipelined bytes in `buffer`."""
        eff_timeout = self.timeout if timeout is None else float(timeout)
        limit = self.max_frame_bytes if max_bytes is None else int(max_bytes)
        buf = buffer if buffer is not None else bytearray()
        deadline = time.monotonic() + eff_timeout

        while True:
            nul_idx = buf.find(b"\x00")
            if nul_idx != -1:
                if nul_idx > limit:
                    raise ProtocolError(
                        f"Bridge frame exceeded max_bytes ({nul_idx} > {limit})",
                        partial_data=bytes(buf[: min(len(buf), 1024)]),
                    )
                frame = bytes(buf[:nul_idx])
                del buf[: nul_idx + 1]
                return frame

            if len(buf) > limit:
                raise ProtocolError(
                    f"Bridge frame exceeded max_bytes ({len(buf)} > {limit}) before NUL",
                    partial_data=bytes(buf[:1024]),
                )

            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise BridgeTimeoutError(
                    f"Timed out after {eff_timeout:.1f}s waiting for NUL frame from "
                    f"{self.host}:{self.port} (received {len(buf)} bytes)"
                )

            sock.settimeout(remaining)
            try:
                chunk = sock.recv(65536)
            except (TimeoutError, socket.timeout) as exc:
                raise BridgeTimeoutError(
                    f"Timed out after {eff_timeout:.1f}s waiting for NUL frame from "
                    f"{self.host}:{self.port} (received {len(buf)} bytes)"
                ) from exc

            if not chunk:
                raise ProtocolError(
                    f"Connection closed by {self.host}:{self.port} before NUL terminator "
                    f"(received {len(buf)} bytes)",
                    partial_data=bytes(buf),
                )
            buf.extend(chunk)

    def request(
        self,
        payload: dict[str, Any],
        *,
        timeout: float | None = None,
        auto_auth: bool = True,
        chunk_size: int | None = None,
        chunk_delay: float = 0.0,
        connection: BlenderTcpConnection | None = None,
    ) -> dict[str, Any]:
        """Send a JSON request framed by NUL and return the decoded response dict."""
        eff_timeout = self.timeout if timeout is None else float(timeout)
        wire_payload = (
            attach_bridge_auth(payload, self.token)
            if (self.token is not None and auto_auth)
            else dict(payload)
        )
        encoded = json.dumps(wire_payload, ensure_ascii=False).encode("utf-8") + b"\x00"

        def _exchange(conn: BlenderTcpConnection) -> dict[str, Any]:
            conn.sock.settimeout(eff_timeout)
            self.send_raw(
                conn.sock,
                encoded,
                chunk_size=chunk_size,
                chunk_delay=chunk_delay,
            )
            raw = self.recv_raw_until_nul(
                conn.sock,
                timeout=eff_timeout,
                buffer=conn.read_buffer,
            )
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ProtocolError(
                    f"Invalid JSON in bridge response: {exc}",
                    partial_data=raw[:1024],
                ) from exc
            if not isinstance(parsed, dict):
                raise ProtocolError(
                    f"Expected JSON object in bridge response, got {type(parsed).__name__}",
                    partial_data=raw[:1024],
                )
            return parsed

        if connection is not None:
            return _exchange(connection)
        with self.open_connection(timeout=eff_timeout) as conn:
            return _exchange(conn)

    def send_malformed(
        self,
        raw_bytes: bytes,
        *,
        timeout: float = 15.0,
        chunk_size: int | None = None,
        chunk_delay: float = 0.0,
        shutdown_write: bool = False,
    ) -> tuple[bytes, bool]:
        """Transmit raw bytes over TCP and return `(received_before_nul_or_eof, peer_closed)`."""
        buf = bytearray()
        peer_closed = False
        deadline = time.monotonic() + float(timeout)

        with self.open_connection(timeout=timeout) as conn:
            conn.sock.settimeout(timeout)
            try:
                self.send_raw(
                    conn.sock,
                    raw_bytes,
                    chunk_size=chunk_size,
                    chunk_delay=chunk_delay,
                )
                if shutdown_write:
                    try:
                        conn.sock.shutdown(socket.SHUT_WR)
                    except OSError:
                        pass
            except (BrokenPipeError, ConnectionResetError, OSError):
                peer_closed = True

            while True:
                nul_idx = buf.find(b"\x00")
                if nul_idx != -1:
                    return bytes(buf[:nul_idx]), peer_closed
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return bytes(buf), peer_closed
                conn.sock.settimeout(remaining)
                try:
                    chunk = conn.sock.recv(65536)
                except (TimeoutError, socket.timeout):
                    return bytes(buf), peer_closed
                except (ConnectionResetError, BrokenPipeError, OSError):
                    return bytes(buf), True
                if not chunk:
                    return bytes(buf), True
                buf.extend(chunk)

    def ping(self, *, timeout: float | None = None) -> dict[str, Any]:
        return self.request({"type": "ping"}, timeout=timeout)

    def command(
        self,
        name: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        return self.request(
            {"type": "command", "command": name, "params": params or {}},
            timeout=timeout,
        )

    def execute(
        self,
        code: str,
        *,
        strict_json: bool = True,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        return self.request(
            {"type": "execute", "code": code, "strict_json": bool(strict_json)},
            timeout=timeout,
        )


# -----------------------------------------------------------------------------
# Shared MCP Result Helpers
# -----------------------------------------------------------------------------


def is_mcp_error_result(call_result: Mapping[str, Any]) -> bool:
    """Return True if an MCP CallToolResult or JSON-RPC envelope represents an error."""
    if not isinstance(call_result, Mapping):
        return False
    if call_result.get("isError") is True:
        return True
    if "error" in call_result and call_result["error"] is not None:
        return True
    nested = call_result.get("result")
    if isinstance(nested, Mapping) and nested.get("isError") is True:
        return True
    return False


def extract_mcp_tool_text(call_result: Mapping[str, Any]) -> str:
    """Extract concatenated text from MCP `content` TextContent blocks."""
    target = (
        call_result["result"]
        if isinstance(call_result.get("result"), Mapping) and "content" not in call_result
        else call_result
    )
    items = target.get("content", [])
    if not isinstance(items, list):
        return ""
    texts: list[str] = []
    for item in items:
        if isinstance(item, Mapping) and item.get("type") == "text":
            text_val = item.get("text")
            if isinstance(text_val, str):
                texts.append(text_val)
    return "\n".join(texts)


def extract_mcp_tool_json(call_result: Mapping[str, Any]) -> Any:
    """Extract structured JSON payload from `structuredContent` or JSON TextContent."""
    target = (
        call_result["result"]
        if isinstance(call_result.get("result"), Mapping)
        and "content" not in call_result
        and "structuredContent" not in call_result
        else call_result
    )
    structured = target.get("structuredContent")
    if structured is not None:
        return structured
    text = extract_mcp_tool_text(target).strip()
    if not text:
        raise ValueError(
            f"MCP tool result contains neither structuredContent nor JSON text: {target!r}"
        )
    return json.loads(text)


def extract_mcp_images(call_result: Mapping[str, Any]) -> list[tuple[str, bytes]]:
    """Extract `(mimeType, decoded_bytes)` pairs from MCP `ImageContent` items."""
    target = (
        call_result["result"]
        if isinstance(call_result.get("result"), Mapping) and "content" not in call_result
        else call_result
    )
    items = target.get("content", [])
    if not isinstance(items, list):
        return []
    images: list[tuple[str, bytes]] = []
    for item in items:
        if isinstance(item, Mapping) and item.get("type") == "image":
            mime = str(item.get("mimeType", "image/png"))
            raw_b64 = item.get("data", "")
            if not isinstance(raw_b64, str) or not raw_b64:
                raise ValueError(f"MCP ImageContent missing base64 data field: {item!r}")
            images.append((mime, base64.b64decode(raw_b64)))
    return images


# -----------------------------------------------------------------------------
# MCP stdio Client
# -----------------------------------------------------------------------------


class McpStdioClient:
    """Non-blocking `select`-driven JSON-RPC 2.0 `stdio` MCP client with stdout auditing."""

    SUPPORTED_PROTOCOL_VERSIONS = SUPPORTED_MCP_VERSIONS

    def __init__(
        self,
        cmd: Sequence[str],
        *,
        cwd: Path | str,
        env: Mapping[str, str],
        default_timeout: float = 120.0,
    ) -> None:
        self.cmd = [str(c) for c in cmd]
        self.cwd = Path(cwd)
        self.default_timeout = float(default_timeout)
        self.process = subprocess.Popen(
            self.cmd,
            cwd=str(self.cwd),
            env=dict(env),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            start_new_session=True,
        )
        assert self.process.stdin is not None
        assert self.process.stdout is not None
        assert self.process.stderr is not None
        self._stderr_drain = RingBufferDrain(self.process.stderr)
        self._stdout_buf = bytearray()
        self._next_id: int = 1
        self._closed: bool = False

        self.raw_stdout_lines: list[bytes] = []
        self.stdout_pollution: list[bytes] = []
        self.notifications: list[dict[str, Any]] = []
        self.negotiated_version: str | None = None
        self.server_info: dict[str, Any] | None = None
        self.server_capabilities: dict[str, Any] | None = None

    def __enter__(self) -> McpStdioClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def stderr_tail(self, max_bytes: int = 8192) -> str:
        return self._stderr_drain.tail_text(max_bytes)

    def send_raw_line(self, raw: bytes | str) -> None:
        """Write raw bytes to MCP server stdin, appending newline if absent."""
        if self._closed or self.process.stdin is None:
            raise McpProtocolError("Cannot write to closed McpStdioClient stdin")
        data = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
        if not data.endswith(b"\n"):
            data += b"\n"
        try:
            view = memoryview(data)
            written = 0
            total = len(view)
            while written < total:
                n = self.process.stdin.write(view[written:])
                if n is None or n <= 0:
                    raise OSError("Short write (0 bytes) to MCP stdio stdin")
                written += n
            self.process.stdin.flush()
        except OSError as exc:
            raise McpProtocolError(
                f"Failed writing to MCP stdio stdin (rc={self.process.poll()}): {exc}\n"
                f"stderr tail:\n{self.stderr_tail()}"
            ) from exc

    def read_raw_line(self, timeout: float | None = None) -> bytes:
        """Read one newline-terminated raw byte line from stdout using `select`."""
        eff_timeout = self.default_timeout if timeout is None else float(timeout)
        deadline = time.monotonic() + eff_timeout
        assert self.process.stdout is not None
        stdout_fd = self.process.stdout.fileno()

        while True:
            nl_idx = self._stdout_buf.find(b"\n")
            if nl_idx != -1:
                line = bytes(self._stdout_buf[: nl_idx + 1])
                del self._stdout_buf[: nl_idx + 1]
                return line

            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(
                    f"Timed out after {eff_timeout:.1f}s waiting for MCP stdio line "
                    f"(rc={self.process.poll()})\nstderr tail:\n{self.stderr_tail()}"
                )

            ready, _, _ = select.select([stdout_fd], [], [], min(remaining, 0.25))
            if not ready:
                if self.process.poll() is not None:
                    # Drain any last bytes flushed before exit.
                    ready_after, _, _ = select.select([stdout_fd], [], [], 0.05)
                    if not ready_after:
                        if self._stdout_buf:
                            leftover = bytes(self._stdout_buf)
                            self._stdout_buf.clear()
                            self.stdout_pollution.append(leftover)
                            raise McpProtocolError(
                                f"MCP stdio EOF with unterminated stdout bytes: {leftover!r}\n"
                                f"rc={self.process.returncode}\nstderr tail:\n{self.stderr_tail()}",
                                partial_data=leftover,
                            )
                        raise McpProtocolError(
                            f"MCP stdio server exited prematurely (rc={self.process.returncode})\n"
                            f"stderr tail:\n{self.stderr_tail()}"
                        )
                continue

            chunk = os.read(stdout_fd, 65536)
            if not chunk:
                if self._stdout_buf:
                    leftover = bytes(self._stdout_buf)
                    self._stdout_buf.clear()
                    self.stdout_pollution.append(leftover)
                    raise McpProtocolError(
                        f"MCP stdio EOF with unterminated stdout bytes: {leftover!r}\n"
                        f"rc={self.process.poll()}\nstderr tail:\n{self.stderr_tail()}",
                        partial_data=leftover,
                    )
                raise McpProtocolError(
                    f"MCP stdio stdout closed (EOF, rc={self.process.poll()})\n"
                    f"stderr tail:\n{self.stderr_tail()}"
                )
            self._stdout_buf.extend(chunk)

    def read_message(
        self, *, timeout: float | None = None, strict_stdout: bool = True
    ) -> dict[str, Any]:
        """Read and validate one JSON-RPC 2.0 message from stdout."""
        raw = self.read_raw_line(timeout=timeout)
        self.raw_stdout_lines.append(raw)
        stripped = raw.rstrip(b"\r\n")
        try:
            text = stripped.decode("utf-8")
            obj = json.loads(text)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self.stdout_pollution.append(raw)
            if strict_stdout:
                raise McpProtocolError(
                    f"Non-JSON stdout pollution detected from MCP stdio server: {raw!r}\n"
                    f"stderr tail:\n{self.stderr_tail()}",
                    partial_data=raw,
                ) from exc
            raise McpProtocolError(f"Invalid JSON on stdout: {raw!r}", partial_data=raw) from exc

        if not isinstance(obj, dict) or obj.get("jsonrpc") != "2.0":
            self.stdout_pollution.append(raw)
            if strict_stdout:
                raise McpProtocolError(
                    f"Non-JSON-RPC 2.0 line on MCP stdout: {raw!r}\n"
                    f"stderr tail:\n{self.stderr_tail()}",
                    partial_data=raw,
                )
        return obj

    def assert_clean_stdout(self) -> None:
        """Assert zero non-JSON-RPC bytes were ever emitted on stdout."""
        if self.stdout_pollution:
            raise AssertionError(
                f"MCP stdio stdout pollution detected ({len(self.stdout_pollution)} offending lines): "
                f"{self.stdout_pollution[:5]!r}"
            )
        for idx, raw in enumerate(self.raw_stdout_lines):
            stripped = raw.rstrip(b"\r\n")
            try:
                parsed = json.loads(stripped.decode("utf-8"))
            except Exception as exc:
                raise AssertionError(
                    f"Recorded stdout line #{idx} is not valid UTF-8 JSON: {raw!r}"
                ) from exc
            if not isinstance(parsed, dict) or parsed.get("jsonrpc") != "2.0":
                raise AssertionError(
                    f"Recorded stdout line #{idx} is not a JSON-RPC 2.0 object: {raw!r}"
                )

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self.send_raw_line(json.dumps(msg, ensure_ascii=False))

    def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
        req_id: int | str | None = None,
    ) -> dict[str, Any]:
        actual_id = self._next_id if req_id is None else req_id
        if req_id is None:
            self._next_id += 1
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": actual_id, "method": method}
        if params is not None:
            msg["params"] = params
        self.send_raw_line(json.dumps(msg, ensure_ascii=False))

        eff_timeout = self.default_timeout if timeout is None else float(timeout)
        deadline = time.monotonic() + eff_timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise TimeoutError(
                    f"Timed out waiting for JSON-RPC response id={actual_id!r} ({method})\n"
                    f"stderr tail:\n{self.stderr_tail()}"
                )
            incoming = self.read_message(timeout=remaining)
            is_response = ("result" in incoming or "error" in incoming) and (
                "method" not in incoming
            )
            if is_response and incoming.get("id") == actual_id:
                return incoming
            if is_response and incoming.get("id") is None and "error" in incoming:
                return incoming
            self.notifications.append(incoming)

    def initialize(
        self,
        protocol_version: str = "2026-07-28",
        *,
        client_name: str = "neon-e2e-stdio",
        client_version: str = "1.0.0",
        send_initialized: bool = True,
        timeout: float = 20.0,
    ) -> dict[str, Any]:
        resp = self.request(
            "initialize",
            {
                "protocolVersion": protocol_version,
                "capabilities": {},
                "clientInfo": {"name": client_name, "version": client_version},
            },
            timeout=timeout,
        )
        if "error" in resp:
            raise McpProtocolError(f"MCP stdio initialize failed: {resp!r}")
        result = resp.get("result") or {}
        self.negotiated_version = result.get("protocolVersion")
        self.server_info = result.get("serverInfo")
        self.server_capabilities = result.get("capabilities")
        if send_initialized:
            self.notify("notifications/initialized")
        return resp

    def ping(self, *, timeout: float = 15.0) -> dict[str, Any]:
        return self.request("ping", {}, timeout=timeout)

    def list_tools(
        self, *, cursor: str | None = None, timeout: float = 30.0
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {}
        if cursor is not None:
            params["cursor"] = cursor
        resp = self.request("tools/list", params, timeout=timeout)
        if "error" in resp:
            raise McpProtocolError(f"tools/list failed: {resp!r}")
        return list((resp.get("result") or {}).get("tools", []))

    def call_tool_raw(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        return self.request(
            "tools/call",
            {"name": name, "arguments": arguments or {}},
            timeout=timeout,
        )

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        resp = self.call_tool_raw(name, arguments, timeout=timeout)
        if "error" in resp:
            raise McpProtocolError(
                f"JSON-RPC error calling tool {name!r}: {resp['error']!r}"
            )
        result = resp.get("result")
        if not isinstance(result, dict):
            raise McpProtocolError(f"Invalid tools/call result for {name!r}: {resp!r}")
        return result

    def list_resources(self, *, timeout: float = 30.0) -> list[dict[str, Any]]:
        resp = self.request("resources/list", {}, timeout=timeout)
        if "error" in resp:
            raise McpProtocolError(f"resources/list failed: {resp!r}")
        return list((resp.get("result") or {}).get("resources", []))

    def list_resource_templates(self, *, timeout: float = 30.0) -> list[dict[str, Any]]:
        resp = self.request("resources/templates/list", {}, timeout=timeout)
        if "error" in resp:
            raise McpProtocolError(f"resources/templates/list failed: {resp!r}")
        return list((resp.get("result") or {}).get("resourceTemplates", []))

    def read_resource(self, uri: str, *, timeout: float = 30.0) -> dict[str, Any]:
        return self.request("resources/read", {"uri": uri}, timeout=timeout)

    def list_prompts(self, *, timeout: float = 30.0) -> list[dict[str, Any]]:
        resp = self.request("prompts/list", {}, timeout=timeout)
        if "error" in resp:
            raise McpProtocolError(f"prompts/list failed: {resp!r}")
        return list((resp.get("result") or {}).get("prompts", []))

    def get_prompt(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"name": name}
        if arguments is not None:
            params["arguments"] = arguments
        return self.request("prompts/get", params, timeout=timeout)

    def close(self, *, eof_timeout: float = 5.0) -> int | None:
        if self._closed:
            return self.process.returncode
        self._closed = True
        return terminate_process(
            self.process,
            close_stdin_first=True,
            eof_timeout=eof_timeout,
            term_timeout=5.0,
            kill_timeout=3.0,
            drains=(self._stderr_drain,),
        )


# -----------------------------------------------------------------------------
# MCP Streamable HTTP Client
# -----------------------------------------------------------------------------


_UNSET: Any = object()


@dataclasses.dataclass(frozen=True)
class McpHttpResponse:
    """Decoded response from an MCP Streamable HTTP POST request."""

    status: int
    headers: dict[str, str]
    raw_body: bytes
    content_type: str
    session_id: str | None
    messages: list[dict[str, Any]]
    json_rpc: dict[str, Any] | None
    sse_events: list[dict[str, str]]


def parse_sse_stream(raw_bytes: bytes) -> list[dict[str, str]]:
    """Parse a Server-Sent Events (`text/event-stream`) payload into event dicts."""
    text = raw_bytes.decode("utf-8-sig", errors="replace")
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    events: list[dict[str, str]] = []
    event_type = ""
    event_id = ""
    data_lines: list[str] = []

    def _flush() -> None:
        nonlocal event_type, event_id, data_lines
        if data_lines:
            events.append(
                {
                    "event": event_type or "message",
                    "id": event_id,
                    "data": "\n".join(data_lines),
                }
            )
        event_type = ""
        event_id = ""
        data_lines = []

    for line in text.split("\n"):
        if line == "":
            _flush()
            continue
        if line.startswith(":"):
            continue
        field, sep, value = line.partition(":")
        if not sep:
            value = ""
        elif value.startswith(" "):
            value = value[1:]
        if field == "data":
            data_lines.append(value)
        elif field == "event":
            event_type = value
        elif field == "id":
            event_id = value

    _flush()
    return events


@dataclasses.dataclass(frozen=True)
class HttpResponse:
    """Non-raising HTTP response container."""

    status: int
    reason: str
    headers: dict[str, str]
    body: bytes

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8"))


def _merge_headers_ci(
    base: Mapping[str, str],
    overrides: Mapping[str, str] | None,
) -> dict[str, str]:
    """Merge HTTP headers case-insensitively, replacing any colliding key."""
    merged: dict[str, str] = dict(base)
    if not overrides:
        return merged
    for new_k, new_v in overrides.items():
        new_kl = new_k.lower()
        for existing_k in [k for k in merged if k.lower() == new_kl]:
            del merged[existing_k]
        merged[new_k] = str(new_v)
    return merged


class McpStreamableHttpClient:
    """Pure-stdlib `http.client` Streamable HTTP (`/mcp`) client with JSON & SSE support."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8766,
        *,
        path: str = "/mcp",
        origin: str | None = _UNSET,
        timeout: float = 120.0,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.path = path
        self.origin: str | None = f"http://{host}:{port}" if origin is _UNSET else origin
        self.timeout = float(timeout)
        self.session_id: str | None = None
        self.negotiated_version: str | None = None
        self.server_info: dict[str, Any] | None = None
        self.server_capabilities: dict[str, Any] | None = None
        self._next_id: int = 1
        self._id_lock = threading.Lock()

    def _alloc_id(self) -> int:
        with self._id_lock:
            val = self._next_id
            self._next_id += 1
            return val

    def post_raw(
        self,
        payload: dict[str, Any] | bytes | str,
        *,
        origin: str | None = _UNSET,
        accept: str | None = "application/json, text/event-stream",
        session_id: str | None = _UNSET,
        protocol_version: str | None = _UNSET,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        expected_req_id: int | str | None = None,
    ) -> McpHttpResponse:
        """Send an HTTP POST to `/mcp` and parse JSON or SSE without raising on 4xx/5xx."""
        eff_timeout = self.timeout if timeout is None else float(timeout)
        eff_origin = self.origin if origin is _UNSET else origin
        eff_session = self.session_id if session_id is _UNSET else session_id
        eff_proto = self.negotiated_version if protocol_version is _UNSET else protocol_version

        if isinstance(payload, dict):
            body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        elif isinstance(payload, str):
            body_bytes = payload.encode("utf-8")
        else:
            body_bytes = bytes(payload)

        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Content-Length": str(len(body_bytes)),
        }
        if accept is not None:
            headers["Accept"] = accept
        if eff_origin is not None:
            headers["Origin"] = eff_origin
        if eff_session:
            headers["Mcp-Session-Id"] = eff_session
        if eff_proto:
            headers["MCP-Protocol-Version"] = eff_proto
        if extra_headers:
            headers = _merge_headers_ci(headers, extra_headers)

        conn = http.client.HTTPConnection(self.host, self.port, timeout=eff_timeout)
        try:
            conn.request("POST", self.path, body=body_bytes, headers=headers)
            resp = conn.getresponse()
            raw_body = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            status = int(resp.status)
        finally:
            conn.close()

        raw_ct = resp_headers.get("content-type", "")
        content_type = raw_ct.split(";", 1)[0].strip().lower()
        returned_session = resp_headers.get("mcp-session-id")
        if returned_session and session_id is _UNSET:
            self.session_id = returned_session

        sse_events: list[dict[str, str]] = []
        messages: list[dict[str, Any]] = []
        if content_type == "text/event-stream":
            sse_events = parse_sse_stream(raw_body)
            for ev in sse_events:
                data_str = ev.get("data", "").strip()
                if not data_str:
                    continue
                try:
                    parsed = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    messages.append(parsed)
                elif isinstance(parsed, list):
                    messages.extend(m for m in parsed if isinstance(m, dict))
        elif raw_body.strip():
            try:
                parsed = json.loads(raw_body.decode("utf-8"))
                if isinstance(parsed, dict):
                    messages.append(parsed)
                elif isinstance(parsed, list):
                    messages.extend(m for m in parsed if isinstance(m, dict))
            except (UnicodeDecodeError, json.JSONDecodeError):
                pass

        def _is_jsonrpc_response(msg: dict[str, Any]) -> bool:
            return ("result" in msg or "error" in msg) and ("method" not in msg)

        chosen: dict[str, Any] | None = None
        if expected_req_id is not None:
            for msg in messages:
                if _is_jsonrpc_response(msg) and msg.get("id") == expected_req_id:
                    chosen = msg
                    break
        if chosen is None:
            for msg in reversed(messages):
                if _is_jsonrpc_response(msg):
                    chosen = msg
                    break
        if chosen is None and messages:
            chosen = messages[-1]

        return McpHttpResponse(
            status=status,
            headers=resp_headers,
            raw_body=raw_body,
            content_type=content_type,
            session_id=returned_session,
            messages=messages,
            json_rpc=chosen,
            sse_events=sse_events,
        )

    def delete_session(
        self, *, origin: str | None = _UNSET, timeout: float = 10.0
    ) -> HttpResponse | None:
        if not self.session_id:
            return None
        eff_origin = self.origin if origin is _UNSET else origin
        headers: dict[str, str] = {"Mcp-Session-Id": self.session_id}
        if eff_origin is not None:
            headers["Origin"] = eff_origin
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            conn.request("DELETE", self.path, headers=headers)
            resp = conn.getresponse()
            body = resp.read()
            result = HttpResponse(
                status=int(resp.status),
                reason=resp.reason,
                headers={k.lower(): v for k, v in resp.getheaders()},
                body=body,
            )
        finally:
            conn.close()
        self.session_id = None
        return result

    def notify(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        origin: str | None = _UNSET,
        timeout: float = 15.0,
    ) -> McpHttpResponse:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        return self.post_raw(msg, origin=origin, timeout=timeout)

    def initialize(
        self,
        protocol_version: str = "2026-07-28",
        *,
        client_name: str = "neon-e2e-http",
        client_version: str = "1.0.0",
        origin: str | None = _UNSET,
        send_initialized: bool = True,
        timeout: float = 20.0,
    ) -> McpHttpResponse:
        req_id = self._alloc_id()
        resp = self.post_raw(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": protocol_version,
                    "capabilities": {},
                    "clientInfo": {"name": client_name, "version": client_version},
                },
            },
            origin=origin,
            protocol_version=None,
            timeout=timeout,
            expected_req_id=req_id,
        )
        if resp.status == 200 and resp.json_rpc and isinstance(resp.json_rpc.get("result"), dict):
            result = resp.json_rpc["result"]
            self.negotiated_version = result.get("protocolVersion") or protocol_version
            self.server_info = result.get("serverInfo")
            self.server_capabilities = result.get("capabilities")
            if send_initialized:
                self.notify("notifications/initialized", origin=origin, timeout=timeout)
        return resp

    def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
        origin: str | None = _UNSET,
    ) -> dict[str, Any]:
        req_id = self._alloc_id()
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        resp = self.post_raw(
            msg,
            origin=origin,
            timeout=timeout,
            expected_req_id=req_id,
        )
        if resp.status not in (200, 202) or resp.json_rpc is None:
            raise McpProtocolError(
                f"MCP HTTP {method} failed: status={resp.status}, ct={resp.content_type!r}, "
                f"body={resp.raw_body[:1024]!r}"
            )
        return resp.json_rpc

    def list_tools(
        self, *, cursor: str | None = None, timeout: float = 30.0
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {}
        if cursor is not None:
            params["cursor"] = cursor
        resp = self.request("tools/list", params, timeout=timeout)
        if "error" in resp:
            raise McpProtocolError(f"tools/list failed: {resp!r}")
        return list((resp.get("result") or {}).get("tools", []))

    def call_tool_raw(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        return self.request(
            "tools/call",
            {"name": name, "arguments": arguments or {}},
            timeout=timeout,
        )

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        resp = self.call_tool_raw(name, arguments, timeout=timeout)
        if "error" in resp:
            raise McpProtocolError(f"JSON-RPC error calling tool {name!r}: {resp['error']!r}")
        result = resp.get("result")
        if not isinstance(result, dict):
            raise McpProtocolError(f"Invalid tools/call result for {name!r}: {resp!r}")
        return result

    def list_resources(self, *, timeout: float = 30.0) -> list[dict[str, Any]]:
        resp = self.request("resources/list", {}, timeout=timeout)
        if "error" in resp:
            raise McpProtocolError(f"resources/list failed: {resp!r}")
        return list((resp.get("result") or {}).get("resources", []))

    def list_resource_templates(self, *, timeout: float = 30.0) -> list[dict[str, Any]]:
        resp = self.request("resources/templates/list", {}, timeout=timeout)
        if "error" in resp:
            raise McpProtocolError(f"resources/templates/list failed: {resp!r}")
        return list((resp.get("result") or {}).get("resourceTemplates", []))

    def read_resource(self, uri: str, *, timeout: float = 30.0) -> dict[str, Any]:
        return self.request("resources/read", {"uri": uri}, timeout=timeout)

    def list_prompts(self, *, timeout: float = 30.0) -> list[dict[str, Any]]:
        resp = self.request("prompts/list", {}, timeout=timeout)
        if "error" in resp:
            raise McpProtocolError(f"prompts/list failed: {resp!r}")
        return list((resp.get("result") or {}).get("prompts", []))

    def get_prompt(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"name": name}
        if arguments is not None:
            params["arguments"] = arguments
        return self.request("prompts/get", params, timeout=timeout)


# -----------------------------------------------------------------------------
# RFC 6455 Pure-Stdlib WebSocket Client
# -----------------------------------------------------------------------------

_WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class WebSocketClient:
    """Genuine pure-stdlib RFC 6455 WebSocket client."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        path: str = "/ws/events",
        *,
        origin: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.path = path
        self.origin = origin
        self.extra_headers = dict(extra_headers or {})
        self.timeout = float(timeout)
        self._sock: socket.socket | None = None
        self._buf = bytearray()
        self._closed = False
        self._close_sent = False
        self.response_headers: dict[str, str] = {}
        self.last_pong: bytes | None = None

    def __enter__(self) -> WebSocketClient:
        if self._sock is None:
            self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def connect(self, timeout: float | None = None) -> WebSocketClient:
        eff_timeout = self.timeout if timeout is None else float(timeout)
        key = base64.b64encode(secrets.token_bytes(16)).decode("ascii")
        expected_accept = base64.b64encode(
            hashlib.sha1((key + _WS_MAGIC_GUID).encode("ascii")).digest()
        ).decode("ascii")

        sock = socket.create_connection((self.host, self.port), timeout=eff_timeout)
        try:
            sock.settimeout(eff_timeout)
            ws_headers: dict[str, str] = {
                "Host": f"{self.host}:{self.port}",
                "Upgrade": "websocket",
                "Connection": "Upgrade",
                "Sec-WebSocket-Key": key,
                "Sec-WebSocket-Version": "13",
            }
            if self.origin is not None:
                ws_headers["Origin"] = self.origin
            if self.extra_headers:
                ws_headers = _merge_headers_ci(ws_headers, self.extra_headers)
            lines = [f"GET {self.path} HTTP/1.1"] + [
                f"{k}: {v}" for k, v in ws_headers.items()
            ]
            req_bytes = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")
            sock.sendall(req_bytes)

            buf = bytearray()
            deadline = time.monotonic() + eff_timeout
            while b"\r\n\r\n" not in buf:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise TimeoutError(f"WebSocket handshake timed out for {self.path}")
                sock.settimeout(rem)
                try:
                    chunk = sock.recv(4096)
                except (TimeoutError, socket.timeout) as exc:
                    raise TimeoutError(
                        f"WebSocket handshake timed out for {self.path}"
                    ) from exc
                if not chunk:
                    raise WebSocketError("Connection closed during WebSocket handshake")
                buf.extend(chunk)

            header_end = buf.index(b"\r\n\r\n")
            header_raw = bytes(buf[:header_end]).decode("latin-1", errors="replace")
            # Preserve any server frames coalesced immediately after HTTP 101 headers!
            self._buf = bytearray(buf[header_end + 4 :])

            header_lines = header_raw.split("\r\n")
            status_parts = header_lines[0].split(" ", 2)
            try:
                status = int(status_parts[1])
            except (IndexError, ValueError) as exc:
                raise WebSocketError(f"Malformed HTTP status line: {header_lines[0]!r}") from exc

            headers: dict[str, str] = {}
            for hline in header_lines[1:]:
                if ":" in hline:
                    hk, hv = hline.split(":", 1)
                    headers[hk.strip().lower()] = hv.strip()

            if status != 101:
                raise WebSocketError(
                    f"WebSocket handshake failed with HTTP {status}",
                    status=status,
                    headers=headers,
                )
            if headers.get("upgrade", "").lower() != "websocket":
                raise WebSocketError(
                    f"Invalid Upgrade header: {headers.get('upgrade')!r}",
                    status=status,
                    headers=headers,
                )
            conn_tokens = {t.strip().lower() for t in headers.get("connection", "").split(",")}
            if "upgrade" not in conn_tokens:
                raise WebSocketError(
                    f"Invalid Connection header: {headers.get('connection')!r}",
                    status=status,
                    headers=headers,
                )
            if headers.get("sec-websocket-accept") != expected_accept:
                raise WebSocketError(
                    f"Sec-WebSocket-Accept mismatch: got {headers.get('sec-websocket-accept')!r}, "
                    f"expected {expected_accept!r}",
                    status=status,
                    headers=headers,
                )
        except BaseException:
            try:
                sock.close()
            except OSError:
                pass
            raise

        sock.settimeout(self.timeout)
        self._sock = sock
        self.response_headers = headers
        self._closed = False
        self._close_sent = False
        return self

    def _require_sock(self) -> socket.socket:
        if self._sock is None or self._closed:
            raise WebSocketError("WebSocket is not connected")
        return self._sock

    def _read_exact(self, n: int, deadline: float) -> bytes:
        sock = self._require_sock()
        while len(self._buf) < n:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError("Timed out reading WebSocket frame bytes")
            sock.settimeout(rem)
            try:
                chunk = sock.recv(max(4096, n - len(self._buf)))
            except (TimeoutError, socket.timeout) as exc:
                raise TimeoutError("Timed out reading WebSocket frame bytes") from exc
            if not chunk:
                self._closed = True
                raise WebSocketClosedError(None, "EOF")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _send_frame(self, opcode: int, payload: bytes = b"", *, fin: bool = True) -> None:
        sock = self._require_sock()
        sock.settimeout(self.timeout)
        b0 = (0x80 if fin else 0x00) | (opcode & 0x0F)
        length = len(payload)
        header = bytearray([b0])
        if length <= 125:
            header.append(0x80 | length)
        elif length <= 65535:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        mask_key = secrets.token_bytes(4)
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
        sock.sendall(bytes(header) + masked)

    def send_raw_bytes(self, data: bytes) -> None:
        """Send raw unframed bytes onto the WebSocket TCP socket (for malformed-frame tests)."""
        sock = self._require_sock()
        sock.settimeout(self.timeout)
        sock.sendall(data)

    def send_text(self, text: str) -> None:
        self._send_frame(0x1, text.encode("utf-8"))

    def send_bytes(self, data: bytes) -> None:
        self._send_frame(0x2, data)

    def send_json(self, obj: Any) -> None:
        self.send_text(json.dumps(obj, ensure_ascii=False))

    def send_ping(self, payload: bytes = b"e2e-ping") -> None:
        self._send_frame(0x9, payload)

    def _read_single_frame(self, deadline: float) -> tuple[bool, int, bytes]:
        b0, b1 = self._read_exact(2, deadline)
        fin = bool(b0 & 0x80)
        opcode = b0 & 0x0F
        masked = bool(b1 & 0x80)
        length = b1 & 0x7F
        if length == 126:
            length = struct.unpack("!H", self._read_exact(2, deadline))[0]
        elif length == 127:
            length = struct.unpack("!Q", self._read_exact(8, deadline))[0]
        mask_key = self._read_exact(4, deadline) if masked else None
        payload = self._read_exact(length, deadline) if length > 0 else b""
        if mask_key is not None:
            payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
        return fin, opcode, payload

    def recv(self, timeout: float = 10.0) -> tuple[int, bytes]:
        """Receive one complete (reassembled) data message, handling control frames."""
        deadline = time.monotonic() + float(timeout)
        frag_opcode: int | None = None
        frag_chunks: list[bytes] = []

        while True:
            fin, opcode, payload = self._read_single_frame(deadline)
            if opcode == 0x9:  # Ping -> auto-reply Pong
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # Pong
                self.last_pong = payload
                continue
            if opcode == 0x8:  # Close
                code: int | None = None
                reason = ""
                if len(payload) >= 2:
                    code = struct.unpack("!H", payload[:2])[0]
                    reason = payload[2:].decode("utf-8", errors="replace")
                if not self._close_sent:
                    try:
                        self._close_sent = True
                        reply = struct.pack("!H", code) if code is not None else b""
                        self._send_frame(0x8, reply)
                    except OSError:
                        pass
                self._closed = True
                if self._sock is not None:
                    try:
                        self._sock.close()
                    except OSError:
                        pass
                raise WebSocketClosedError(code, reason)

            if opcode in (0x1, 0x2):
                if frag_opcode is not None:
                    raise WebSocketError("Unexpected data frame before previous fragment finished")
                if fin:
                    return opcode, payload
                frag_opcode = opcode
                frag_chunks = [payload]
            elif opcode == 0x0:
                if frag_opcode is None:
                    raise WebSocketError("Unexpected continuation frame without initial fragment")
                frag_chunks.append(payload)
                if fin:
                    return frag_opcode, b"".join(frag_chunks)
            else:
                raise WebSocketError(f"Unsupported WebSocket opcode: 0x{opcode:x}")

    def recv_text(self, timeout: float = 10.0) -> str:
        opcode, payload = self.recv(timeout=timeout)
        if opcode != 0x1:
            raise WebSocketError(f"Expected text frame (0x1), got opcode 0x{opcode:x}")
        return payload.decode("utf-8")

    def recv_json(self, timeout: float = 10.0) -> dict[str, Any]:
        text = self.recv_text(timeout=timeout)
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise WebSocketError(f"Expected JSON object over WebSocket, got {type(parsed).__name__}")
        return parsed

    def recv_until(
        self,
        predicate: Callable[[dict[str, Any]], bool],
        *,
        timeout: float = 15.0,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Read JSON events until `predicate(event)` matches; return `(matched, all_seen)`."""
        deadline = time.monotonic() + float(timeout)
        seen: list[dict[str, Any]] = []
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError(
                    f"Timed out after {timeout:.1f}s waiting for matching WS event; seen={seen!r}"
                )
            try:
                ev = self.recv_json(timeout=rem)
            except TimeoutError as exc:
                raise TimeoutError(
                    f"Timed out after {timeout:.1f}s waiting for matching WS event; seen={seen!r}"
                ) from exc
            seen.append(ev)
            if predicate(ev):
                return ev, seen

    def close(self, code: int = 1000, reason: str = "", *, abrupt: bool = False) -> None:
        if self._sock is None:
            self._closed = True
            return
        if not abrupt and not self._closed and not self._close_sent:
            try:
                self._close_sent = True
                payload = struct.pack("!H", code) + reason.encode("utf-8")
                self._send_frame(0x8, payload)
                # Briefly wait for peer close acknowledgement.
                self._sock.settimeout(0.5)
                try:
                    self._sock.recv(1024)
                except OSError:
                    pass
            except OSError:
                pass
        self._closed = True
        try:
            self._sock.close()
        except OSError:
            pass
        self._sock = None


# -----------------------------------------------------------------------------
# Web Workbench Thread-Safe HTTP Client (with Raw TCP Traversal Support)
# -----------------------------------------------------------------------------


def _decode_chunked_body(raw: bytes) -> bytes:
    out = bytearray()
    pos = 0
    total = len(raw)
    while pos < total:
        line_end = raw.find(b"\r\n", pos)
        if line_end == -1:
            break
        size_token = raw[pos:line_end].split(b";", 1)[0].strip()
        try:
            chunk_len = int(size_token, 16)
        except ValueError:
            break
        pos = line_end + 2
        if chunk_len == 0:
            break
        out.extend(raw[pos : pos + chunk_len])
        pos += chunk_len + 2
    return bytes(out)


def _is_chunked_complete(raw: bytes) -> bool:
    """Return True iff `raw` contains a complete HTTP/1.1 chunked body through its 0-chunk."""
    pos = 0
    total = len(raw)
    while True:
        line_end = raw.find(b"\r\n", pos)
        if line_end == -1:
            return False
        size_token = raw[pos:line_end].split(b";", 1)[0].strip()
        try:
            chunk_len = int(size_token, 16)
        except ValueError:
            return False
        pos = line_end + 2
        if chunk_len == 0:
            if raw[pos : pos + 2] == b"\r\n":
                return True
            return raw.find(b"\r\n\r\n", pos) != -1
        if pos + chunk_len + 2 > total:
            return False
        pos += chunk_len + 2


class WorkbenchClient:
    """Thread-safe non-raising HTTP/WS client for `workbench_api`."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        *,
        timeout: float = 120.0,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.timeout = float(timeout)
        self.base_url = f"http://{self.host}:{self.port}"

    def _send_via_raw_tcp(
        self,
        method: str,
        raw_target: str,
        *,
        body_bytes: bytes,
        headers: dict[str, str],
        timeout: float,
    ) -> HttpResponse:
        """Send an HTTP/1.1 request over raw TCP with zero URL normalization."""
        wire_headers = _merge_headers_ci(
            {
                "Host": f"{self.host}:{self.port}",
                "Connection": "close",
            },
            headers,
        )
        if body_bytes and not any(k.lower() == "content-length" for k in wire_headers):
            wire_headers["Content-Length"] = str(len(body_bytes))

        req_head = f"{method} {raw_target} HTTP/1.1\r\n" + "".join(
            f"{k}: {v}\r\n" for k, v in wire_headers.items()
        ) + "\r\n"
        req_bytes = req_head.encode("latin-1", errors="surrogateescape") + body_bytes

        deadline = time.monotonic() + float(timeout)
        buf = bytearray()
        sep_idx = -1
        status = 0
        reason = ""
        resp_headers: dict[str, str] = {}
        is_chunked = False
        expected_cl: int | None = None
        no_body_expected = False

        with socket.create_connection((self.host, self.port), timeout=timeout) as sock:
            sock.settimeout(max(0.01, deadline - time.monotonic()))
            sock.sendall(req_bytes)
            while True:
                if sep_idx != -1:
                    body_len = len(buf) - (sep_idx + 4)
                    if no_body_expected:
                        break
                    if is_chunked:
                        if _is_chunked_complete(bytes(buf[sep_idx + 4 :])):
                            break
                    elif expected_cl is not None and body_len >= expected_cl:
                        break

                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    break
                sock.settimeout(rem)
                try:
                    data = sock.recv(65536)
                except (TimeoutError, socket.timeout):
                    break
                if not data:
                    break
                buf.extend(data)

                if sep_idx == -1:
                    found = buf.find(b"\r\n\r\n")
                    if found != -1:
                        sep_idx = found
                        head_text = bytes(buf[:sep_idx]).decode("latin-1", errors="replace")
                        lines = head_text.split("\r\n")
                        parts = lines[0].split(" ", 2)
                        try:
                            if len(parts) < 2 or not parts[0].upper().startswith("HTTP/"):
                                raise ValueError("Invalid HTTP status line")
                            status = int(parts[1])
                        except (IndexError, ValueError) as exc:
                            raise ProtocolError(
                                f"Malformed HTTP status line over raw TCP for {method} {raw_target!r}: "
                                f"{lines[0]!r}",
                                partial_data=bytes(buf[:1024]),
                            ) from exc
                        reason = parts[2] if len(parts) > 2 else ""
                        for line in lines[1:]:
                            if ":" in line:
                                k, v = line.split(":", 1)
                                resp_headers[k.strip().lower()] = v.strip()
                        is_chunked = "chunked" in resp_headers.get("transfer-encoding", "").lower()
                        if not is_chunked and "content-length" in resp_headers:
                            try:
                                parsed_cl = int(resp_headers["content-length"].strip())
                                if parsed_cl >= 0:
                                    expected_cl = parsed_cl
                            except ValueError:
                                expected_cl = None
                        no_body_expected = (
                            method.upper() == "HEAD"
                            or status in (204, 304)
                            or (100 <= status < 200)
                        )

        if sep_idx == -1:
            raise ProtocolError(
                f"Malformed HTTP response over raw TCP for {method} {raw_target!r}",
                partial_data=bytes(buf[:1024]),
            )
        body = bytes(buf[sep_idx + 4 :])
        if is_chunked:
            body = _decode_chunked_body(body)
        elif expected_cl is not None and not no_body_expected:
            body = body[:expected_cl]
        return HttpResponse(status=status, reason=reason, headers=resp_headers, body=body)

    def request_raw(
        self,
        method: str,
        path: str,
        *,
        body: bytes | str | None = None,
        json_body: Any = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
        raw_socket: bool = False,
    ) -> HttpResponse:
        """Issue an HTTP request without raising on 4xx/5xx.

        Uses raw TCP automatically when `raw_socket=True` or when `path`
        contains un-normalized traversal/special sequences (`..`, `\\`, `\\x00`,
        whitespace) so security probes hit the server byte-for-byte intact.
        """
        eff_timeout = self.timeout if timeout is None else float(timeout)
        req_headers: dict[str, str] = dict(headers or {})
        if json_body is not None:
            body_bytes = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
            if not any(k.lower() == "content-type" for k in req_headers):
                req_headers["Content-Type"] = "application/json"
        elif isinstance(body, str):
            body_bytes = body.encode("utf-8")
        elif body is not None:
            body_bytes = bytes(body)
        else:
            body_bytes = b""

        needs_raw_tcp = raw_socket or any(tok in path for tok in ("..", "\\", "\x00", " "))
        if needs_raw_tcp:
            return self._send_via_raw_tcp(
                method,
                path,
                body_bytes=body_bytes,
                headers=req_headers,
                timeout=eff_timeout,
            )

        conn = http.client.HTTPConnection(self.host, self.port, timeout=eff_timeout)
        try:
            conn.request(
                method,
                path,
                body=body_bytes if body_bytes else None,
                headers=req_headers,
            )
            resp = conn.getresponse()
            resp_body = resp.read()
            return HttpResponse(
                status=int(resp.status),
                reason=resp.reason,
                headers={k.lower(): v for k, v in resp.getheaders()},
                body=resp_body,
            )
        finally:
            conn.close()

    def get(
        self,
        path: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> HttpResponse:
        return self.request_raw("GET", path, headers=headers, timeout=timeout)

    def post(
        self,
        path: str,
        *,
        json_body: Any = None,
        body: bytes | str | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> HttpResponse:
        return self.request_raw(
            "POST", path, body=body, json_body=json_body, headers=headers, timeout=timeout
        )

    def patch(
        self,
        path: str,
        *,
        json_body: Any = None,
        body: bytes | str | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> HttpResponse:
        return self.request_raw(
            "PATCH", path, body=body, json_body=json_body, headers=headers, timeout=timeout
        )

    def delete(
        self,
        path: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> HttpResponse:
        return self.request_raw("DELETE", path, headers=headers, timeout=timeout)

    def connect_ws(
        self,
        path: str = "/ws/events",
        *,
        origin: str | None = None,
        timeout: float = 15.0,
    ) -> WebSocketClient:
        """Open and return a connected RFC 6455 WebSocketClient."""
        ws = WebSocketClient(
            self.host,
            self.port,
            path=path,
            origin=origin,
            timeout=timeout,
        )
        return ws.connect(timeout=timeout)

    def mcp_client(
        self,
        *,
        path: str = "/mcp",
        origin: str | None = _UNSET,
        timeout: float = 120.0,
    ) -> McpStreamableHttpClient:
        return McpStreamableHttpClient(
            self.host,
            self.port,
            path=path,
            origin=origin,
            timeout=timeout,
        )


# =============================================================================
# 6. SUT Process Handles, Launchers & Static+Proxy UI Server
# =============================================================================


@dataclasses.dataclass
class BlenderDaemonHandle:
    host: str
    port: int
    process: ManagedProcess
    token: str | None
    token_file: Path | None
    initial_ping: dict[str, Any]

    def new_client(self, *, timeout: float = 120.0) -> BlenderTcpClient:
        return BlenderTcpClient(
            self.host, self.port, token=self.token, timeout=timeout
        )

    def stop(self) -> int | None:
        return self.process.terminate()


@dataclasses.dataclass
class McpHttpServerHandle:
    host: str
    port: int
    path: str
    base_url: str
    endpoint_url: str
    process: ManagedProcess

    def new_client(
        self, *, origin: str | None = _UNSET, timeout: float = 120.0
    ) -> McpStreamableHttpClient:
        return McpStreamableHttpClient(
            self.host,
            self.port,
            path=self.path,
            origin=origin,
            timeout=timeout,
        )

    def stop(self) -> int | None:
        return self.process.terminate()


@dataclasses.dataclass
class WorkbenchServerHandle:
    host: str
    port: int
    base_url: str
    ws_url: str
    mcp_url: str
    process: ManagedProcess
    initial_health: dict[str, Any]

    def new_client(self, *, timeout: float = 120.0) -> WorkbenchClient:
        return WorkbenchClient(self.host, self.port, timeout=timeout)

    def stop(self) -> int | None:
        return self.process.terminate()


@dataclasses.dataclass
class BuiltLabSceneHandle:
    daemon: BlenderDaemonHandle
    preset: str
    build_result: dict[str, Any]
    scene_info: dict[str, Any]
    mark_dirty: Callable[[], None]
    rebuild: Callable[..., dict[str, Any]]


@dataclasses.dataclass
class WebPreviewHandle:
    url: str
    base_url: str
    workbench: WorkbenchServerHandle
    proxy: StaticProxyServer | None = None


def _is_addr_in_use(stderr_tail: str) -> bool:
    lower = stderr_tail.lower()
    return "address already in use" in lower or "eaddrinuse" in lower


def start_blender_daemon(
    blender_bin: Path,
    project_root: Path,
    *,
    host: str = "127.0.0.1",
    port: int | None = None,
    token: str | None = None,
    token_file: Path | None = None,
    blend_file: Path | None = None,
    extra_env: Mapping[str, str] | None = None,
    ready_timeout: float = 30.0,
) -> BlenderDaemonHandle:
    """Spawn a real headless Blender 5.2 NUL-TCP daemon and poll until `ping` succeeds."""
    daemon_script = project_root / "blender_addon" / "headless_daemon.py"
    if not daemon_script.is_file():
        raise SubprocessStartError(
            f"Headless Blender daemon script missing (M1/F02): {daemon_script}"
        )

    effective_token = token
    if effective_token is None and token_file is not None and token_file.is_file():
        effective_token = token_file.read_text(encoding="utf-8").strip()
    if effective_token is None and extra_env:
        if "BLENDER_MCP_TOKEN" in extra_env:
            effective_token = str(extra_env["BLENDER_MCP_TOKEN"])
        elif "BLENDER_MCP_TOKEN_FILE" in extra_env:
            tf_path = Path(str(extra_env["BLENDER_MCP_TOKEN_FILE"]))
            if tf_path.is_file():
                effective_token = tf_path.read_text(encoding="utf-8").strip()

    attempts = 2 if port is None else 1
    last_err: Exception | None = None

    for attempt in range(attempts):
        chosen_port = allocate_free_port(host) if port is None else int(port)
        cmd: list[str] = [str(blender_bin), "--background", "--factory-startup"]
        if blend_file is not None:
            cmd.append(str(blend_file))
        cmd.extend(["--python", str(daemon_script)])

        env_overrides: dict[str, str] = {
            "BLENDER_MCP_HOST": host,
            "BLENDER_MCP_PORT": str(chosen_port),
        }
        if extra_env:
            env_overrides.update({k: str(v) for k, v in extra_env.items()})
        if token is not None:
            env_overrides["BLENDER_MCP_TOKEN"] = token
        if token_file is not None:
            env_overrides["BLENDER_MCP_TOKEN_FILE"] = str(token_file)

        env = build_blender_env(overrides=env_overrides, clear_auth=True)
        proc = subprocess.Popen(
            cmd,
            cwd=str(project_root),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            start_new_session=True,
        )
        assert proc.stdout is not None and proc.stderr is not None
        managed = ManagedProcess(
            cmd=cmd,
            cwd=project_root,
            proc=proc,
            stdout_drain=RingBufferDrain(proc.stdout),
            stderr_drain=RingBufferDrain(proc.stderr),
        )

        client = BlenderTcpClient(host, chosen_port, token=effective_token, timeout=2.0)
        deadline = time.monotonic() + float(ready_timeout)
        while time.monotonic() < deadline:
            early_rc = managed.poll()
            if early_rc is not None:
                managed.terminate()
                diag = managed.format_diagnostics(
                    f"Headless Blender daemon exited early (rc={early_rc}, M1/F02) on {host}:{chosen_port}"
                )
                if attempt + 1 < attempts and _is_addr_in_use(diag):
                    last_err = SubprocessStartError(diag)
                    break
                raise SubprocessStartError(diag)
            try:
                resp = client.ping(timeout=2.0)
                if resp.get("status") == "ok" and (resp.get("result") or {}).get("pong") is True:
                    return BlenderDaemonHandle(
                        host=host,
                        port=chosen_port,
                        process=managed,
                        token=effective_token,
                        token_file=token_file,
                        initial_ping=resp,
                    )
            except (OSError, ProtocolError, BridgeTimeoutError):
                pass
            remaining = deadline - time.monotonic()
            if remaining > 0.0:
                time.sleep(min(0.2, remaining))
        else:
            managed.terminate()
            diag = managed.format_diagnostics(
                f"Timed out after {ready_timeout:.1f}s waiting for Blender daemon ping "
                f"on {host}:{chosen_port} (M1/F02)"
            )
            raise SubprocessStartError(diag)

    raise SubprocessStartError(str(last_err or "Failed to start headless Blender daemon"))


def start_mcp_stdio(
    sut_python: Path,
    project_root: Path,
    *,
    blender_host: str = "127.0.0.1",
    blender_port: int = 9876,
    safe_mode: str = "1",
    token: str | None = None,
    token_file: Path | None = None,
    protocol_version: str = "2026-07-28",
    auto_initialize: bool = True,
    extra_env: Mapping[str, str] | None = None,
    init_timeout: float = 20.0,
) -> McpStdioClient:
    """Spawn `python -m mcp_server` over `stdio` and optionally run `initialize`."""
    env = build_sut_env(project_root)
    env.pop("BLENDER_MCP_TOKEN", None)
    env.pop("BLENDER_MCP_TOKEN_FILE", None)
    overrides: dict[str, str] = {
        "BLENDER_MCP_HOST": blender_host,
        "BLENDER_MCP_PORT": str(blender_port),
        "BLENDER_MCP_SAFE_MODE": str(safe_mode),
    }
    if extra_env:
        overrides.update({k: str(v) for k, v in extra_env.items()})
    if token is not None:
        overrides["BLENDER_MCP_TOKEN"] = token
    if token_file is not None:
        overrides["BLENDER_MCP_TOKEN_FILE"] = str(token_file)
    env.update(overrides)

    cmd = [str(sut_python), "-m", "mcp_server"]
    client = McpStdioClient(cmd, cwd=project_root, env=env)
    if auto_initialize:
        try:
            client.initialize(protocol_version=protocol_version, timeout=init_timeout)
        except Exception as exc:
            rc = client.close()
            stderr_tail = client.stderr_tail()
            raise SubprocessStartError(
                f"Failed to initialize MCP stdio server (M1/F04): {exc}\n"
                f"  cmd: {cmd}\n  rc: {rc}\n  stderr tail:\n{stderr_tail or '<empty>'}"
            ) from exc
    return client


def start_mcp_http_server(
    sut_python: Path,
    project_root: Path,
    *,
    blender_host: str = "127.0.0.1",
    blender_port: int = 9876,
    host: str = "127.0.0.1",
    port: int | None = None,
    path: str = "/mcp",
    safe_mode: str = "1",
    token: str | None = None,
    token_file: Path | None = None,
    extra_env: Mapping[str, str] | None = None,
    ready_timeout: float = 20.0,
) -> McpHttpServerHandle:
    """Spawn standalone `python -m mcp_server --transport streamable-http` and poll readiness."""
    attempts = 2 if port is None else 1
    last_err: Exception | None = None

    for attempt in range(attempts):
        chosen_port = allocate_free_port(host) if port is None else int(port)
        cmd = [
            str(sut_python),
            "-m",
            "mcp_server",
            "--transport",
            "streamable-http",
            "--host",
            host,
            "--port",
            str(chosen_port),
            "--path",
            path,
        ]
        env = build_sut_env(project_root)
        env.pop("BLENDER_MCP_TOKEN", None)
        env.pop("BLENDER_MCP_TOKEN_FILE", None)
        overrides: dict[str, str] = {
            "BLENDER_MCP_HOST": blender_host,
            "BLENDER_MCP_PORT": str(blender_port),
            "BLENDER_MCP_SAFE_MODE": str(safe_mode),
        }
        if extra_env:
            overrides.update({k: str(v) for k, v in extra_env.items()})
        if token is not None:
            overrides["BLENDER_MCP_TOKEN"] = token
        if token_file is not None:
            overrides["BLENDER_MCP_TOKEN_FILE"] = str(token_file)
        env.update(overrides)

        proc = subprocess.Popen(
            cmd,
            cwd=str(project_root),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            start_new_session=True,
        )
        assert proc.stdout is not None and proc.stderr is not None
        managed = ManagedProcess(
            cmd=cmd,
            cwd=project_root,
            proc=proc,
            stdout_drain=RingBufferDrain(proc.stdout),
            stderr_drain=RingBufferDrain(proc.stderr),
        )

        deadline = time.monotonic() + float(ready_timeout)
        while time.monotonic() < deadline:
            early_rc = managed.poll()
            if early_rc is not None:
                managed.terminate()
                diag = managed.format_diagnostics(
                    f"MCP Streamable HTTP server exited early (rc={early_rc}, M1/F04) on {host}:{chosen_port}"
                )
                if attempt + 1 < attempts and _is_addr_in_use(diag):
                    last_err = SubprocessStartError(diag)
                    break
                raise SubprocessStartError(diag)
            probe = McpStreamableHttpClient(host, chosen_port, path=path, timeout=2.0)
            try:
                resp = probe.initialize(send_initialized=False, timeout=2.0)
                if resp.status == 200 and resp.json_rpc and "result" in resp.json_rpc:
                    try:
                        probe.delete_session(timeout=2.0)
                    except (OSError, http.client.HTTPException, ProtocolError):
                        pass
                    base_url = f"http://{host}:{chosen_port}"
                    return McpHttpServerHandle(
                        host=host,
                        port=chosen_port,
                        path=path,
                        base_url=base_url,
                        endpoint_url=f"{base_url}{path}",
                        process=managed,
                    )
            except (OSError, http.client.HTTPException, ProtocolError):
                pass
            remaining = deadline - time.monotonic()
            if remaining > 0.0:
                time.sleep(min(0.2, remaining))
        else:
            managed.terminate()
            diag = managed.format_diagnostics(
                f"Timed out after {ready_timeout:.1f}s waiting for MCP Streamable HTTP "
                f"readiness at http://{host}:{chosen_port}{path} (M1/F04)"
            )
            raise SubprocessStartError(diag)

    raise SubprocessStartError(str(last_err or "Failed to start MCP Streamable HTTP server"))


def start_workbench_server(
    sut_python: Path,
    project_root: Path,
    *,
    blender_host: str = "127.0.0.1",
    blender_port: int = 9876,
    blender_bin: Path | None = None,
    host: str = "127.0.0.1",
    port: int | None = None,
    safe_mode: str = "1",
    token: str | None = None,
    token_file: Path | None = None,
    extra_env: Mapping[str, str] | None = None,
    ready_timeout: float = 25.0,
) -> WorkbenchServerHandle:
    """Spawn `python -m workbench_api` on an ephemeral port and poll `/api/health`."""
    attempts = 2 if port is None else 1
    last_err: Exception | None = None

    for attempt in range(attempts):
        chosen_port = allocate_free_port(host) if port is None else int(port)
        cmd = [str(sut_python), "-m", "workbench_api"]
        env = build_sut_env(project_root)
        env.pop("BLENDER_MCP_TOKEN", None)
        env.pop("BLENDER_MCP_TOKEN_FILE", None)
        overrides: dict[str, str] = {
            "WORKBENCH_HOST": host,
            "WORKBENCH_PORT": str(chosen_port),
            "BLENDER_MCP_HOST": blender_host,
            "BLENDER_MCP_PORT": str(blender_port),
            "BLENDER_MCP_SAFE_MODE": str(safe_mode),
        }
        if blender_bin is not None:
            overrides["BLENDER_BIN"] = str(blender_bin)
        if extra_env:
            overrides.update({k: str(v) for k, v in extra_env.items()})
        if token is not None:
            overrides["BLENDER_MCP_TOKEN"] = token
        if token_file is not None:
            overrides["BLENDER_MCP_TOKEN_FILE"] = str(token_file)
        env.update(overrides)

        proc = subprocess.Popen(
            cmd,
            cwd=str(project_root),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            start_new_session=True,
        )
        assert proc.stdout is not None and proc.stderr is not None
        managed = ManagedProcess(
            cmd=cmd,
            cwd=project_root,
            proc=proc,
            stdout_drain=RingBufferDrain(proc.stdout),
            stderr_drain=RingBufferDrain(proc.stderr),
        )

        client = WorkbenchClient(host, chosen_port, timeout=2.0)
        deadline = time.monotonic() + float(ready_timeout)
        while time.monotonic() < deadline:
            early_rc = managed.poll()
            if early_rc is not None:
                managed.terminate()
                diag = managed.format_diagnostics(
                    f"Web Workbench API server exited early (rc={early_rc}, M4/F20) on {host}:{chosen_port}"
                )
                if attempt + 1 < attempts and _is_addr_in_use(diag):
                    last_err = SubprocessStartError(diag)
                    break
                raise SubprocessStartError(diag)
            try:
                resp = client.get("/api/health", timeout=2.0)
                if resp.status == 200:
                    payload = resp.json()
                    if isinstance(payload, dict) and "status" in payload:
                        base_url = f"http://{host}:{chosen_port}"
                        return WorkbenchServerHandle(
                            host=host,
                            port=chosen_port,
                            base_url=base_url,
                            ws_url=f"ws://{host}:{chosen_port}/ws/events",
                            mcp_url=f"{base_url}/mcp",
                            process=managed,
                            initial_health=payload,
                        )
            except (OSError, http.client.HTTPException, ValueError, ProtocolError):
                pass
            remaining = deadline - time.monotonic()
            if remaining > 0.0:
                time.sleep(min(0.25, remaining))
        else:
            managed.terminate()
            diag = managed.format_diagnostics(
                f"Timed out after {ready_timeout:.1f}s waiting for /api/health "
                f"at http://{host}:{chosen_port}/api/health (M4/F20)"
            )
            raise SubprocessStartError(diag)

    raise SubprocessStartError(str(last_err or "Failed to start Web Workbench API server"))


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class StaticProxyServer:
    """Pure-stdlib threaded HTTP server serving `web/dist` and reverse-proxying API/WS.

    Serves static files strictly jailed to `dist_dir`, proxies `/api/*`, `/mcp`,
    and `/artifacts/*` via `http.client`, and tunnels WebSocket `/ws/*` upgrades
    to `(api_host, api_port)` so headless browser tests work on ephemeral ports.
    """

    PROXY_PREFIXES = ("/api/", "/api", "/mcp", "/artifacts/")

    def __init__(
        self,
        dist_dir: Path | str,
        api_host: str,
        api_port: int,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.dist_dir = Path(dist_dir).resolve()
        self.api_host = api_host
        self.api_port = int(api_port)
        self.host = host
        self._requested_port = int(port)
        self._httpd: _ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        if self._httpd is None:
            raise RuntimeError("StaticProxyServer is not started")
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def __enter__(self) -> StaticProxyServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def start(self) -> StaticProxyServer:
        dist_dir = self.dist_dir
        api_host = self.api_host
        api_port = self.api_port

        class _ProxyHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            rbufsize = 0

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _is_proxy_path(self, raw_path: str) -> bool:
                parsed = urllib.parse.urlsplit(raw_path).path
                return (
                    parsed == "/api"
                    or parsed.startswith("/api/")
                    or parsed == "/mcp"
                    or parsed.startswith("/mcp/")
                    or parsed.startswith("/artifacts/")
                )

            def _is_ws_upgrade(self) -> bool:
                parsed = urllib.parse.urlsplit(self.path).path
                upgrade = self.headers.get("Upgrade", "").lower()
                return parsed.startswith("/ws/") and upgrade == "websocket"

            def _tunnel_websocket(self) -> None:
                upstream = socket.create_connection((api_host, api_port), timeout=15.0)
                try:
                    req_lines = [f"{self.command} {self.path} HTTP/1.1"]
                    for k, v in self.headers.items():
                        if k.lower() == "host":
                            req_lines.append(f"Host: {api_host}:{api_port}")
                        else:
                            req_lines.append(f"{k}: {v}")
                    upstream.sendall(("\r\n".join(req_lines) + "\r\n\r\n").encode("latin-1"))

                    client_sock = self.connection
                    sockets = [client_sock, upstream]
                    while True:
                        readable, _, _ = select.select(sockets, [], [], 30.0)
                        if not readable:
                            continue
                        for s in readable:
                            data = s.recv(65536)
                            if not data:
                                return
                            target = upstream if s is client_sock else client_sock
                            target.sendall(data)
                except OSError:
                    return
                finally:
                    try:
                        upstream.close()
                    except OSError:
                        pass
                    self.close_connection = True

            def _proxy_http(self) -> None:
                length_hdr = self.headers.get("Content-Length")
                body = self.rfile.read(int(length_hdr)) if length_hdr else b""
                fwd_headers: dict[str, str] = {}
                for k, v in self.headers.items():
                    kl = k.lower()
                    if kl in ("host", "connection", "transfer-encoding"):
                        continue
                    fwd_headers[k] = v
                fwd_headers["Host"] = f"{api_host}:{api_port}"
                fwd_headers["Connection"] = "close"

                conn = http.client.HTTPConnection(api_host, api_port, timeout=120.0)
                try:
                    conn.request(
                        self.command,
                        self.path,
                        body=body if body else None,
                        headers=fwd_headers,
                    )
                    resp = conn.getresponse()
                    resp_body = resp.read()
                    upstream_cl: str | None = None
                    self.send_response(resp.status, resp.reason)
                    for hk, hv in resp.getheaders():
                        hkl = hk.lower()
                        if hkl == "content-length":
                            upstream_cl = hv
                            continue
                        if hkl in ("transfer-encoding", "connection"):
                            continue
                        self.send_header(hk, hv)
                    if self.command == "HEAD":
                        if upstream_cl is not None:
                            self.send_header("Content-Length", upstream_cl)
                    else:
                        self.send_header("Content-Length", str(len(resp_body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if self.command != "HEAD":
                        self.wfile.write(resp_body)
                except (OSError, http.client.HTTPException) as exc:
                    msg = f"Proxy error: {exc}".encode("utf-8")
                    self.send_response(502)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(msg)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if self.command != "HEAD":
                        self.wfile.write(msg)
                finally:
                    conn.close()
                    self.close_connection = True

            def _is_within_dist(self, path: Path) -> bool:
                return path == dist_dir or dist_dir in path.parents

            def _serve_static(self) -> None:
                raw_path = urllib.parse.urlsplit(self.path).path
                unquoted = urllib.parse.unquote(raw_path)
                if "\x00" in unquoted or "\\" in unquoted:
                    self._send_not_found()
                    return
                if any(seg == ".." for seg in unquoted.split("/")):
                    self._send_not_found()
                    return

                rel_path = unquoted.lstrip("/")
                if not rel_path:
                    rel_path = "index.html"

                try:
                    candidate = (dist_dir / rel_path).resolve()
                except (OSError, ValueError):
                    self._send_not_found()
                    return
                if not self._is_within_dist(candidate):
                    self._send_not_found()
                    return

                if candidate.is_dir():
                    try:
                        candidate = (candidate / "index.html").resolve()
                    except (OSError, ValueError):
                        self._send_not_found()
                        return
                    if not self._is_within_dist(candidate):
                        self._send_not_found()
                        return

                if not candidate.is_file():
                    # SPA history fallback ONLY for extensionless routes outside /assets/.
                    has_ext = "." in Path(rel_path).name
                    if not has_ext and not rel_path.startswith("assets/"):
                        try:
                            fallback = (dist_dir / "index.html").resolve()
                        except (OSError, ValueError):
                            self._send_not_found()
                            return
                        if self._is_within_dist(fallback) and fallback.is_file():
                            candidate = fallback
                        else:
                            self._send_not_found()
                            return
                    else:
                        self._send_not_found()
                        return

                if not self._is_within_dist(candidate):
                    self._send_not_found()
                    return
                try:
                    data = candidate.read_bytes()
                except OSError:
                    self._send_not_found()
                    return
                ctype, _ = mimetypes.guess_type(str(candidate))
                self.send_response(200)
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)
                self.close_connection = True

            def _send_not_found(self) -> None:
                body = b"Not Found"
                self.send_response(404)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)
                self.close_connection = True

            def _dispatch(self) -> None:
                if self._is_ws_upgrade():
                    self._tunnel_websocket()
                elif self._is_proxy_path(self.path):
                    self._proxy_http()
                elif self.command in ("GET", "HEAD"):
                    self._serve_static()
                else:
                    self._send_not_found()

            do_GET = _dispatch
            do_HEAD = _dispatch
            do_POST = _dispatch
            do_PATCH = _dispatch
            do_PUT = _dispatch
            do_DELETE = _dispatch
            do_OPTIONS = _dispatch

        self._httpd = _ThreadingHTTPServer((self.host, self._requested_port), _ProxyHandler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
            except Exception:
                pass
            try:
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None


def run_chrome_ui_probe(
    url: str,
    *,
    viewport: tuple[int, int] = (1440, 900),
    actions: Sequence[dict[str, Any]] | None = None,
    block_api: bool = False,
    wait_after_load_ms: int = 1500,
    timeout_ms: int = 30000,
) -> dict[str, Any]:
    """Launch system Chrome with SwiftShader WebGL via Playwright and collect UI telemetry.

    Lazily imports `playwright.sync_api` so collection remains 100% pure stdlib.
    """
    chrome_bin = resolve_chrome_bin()
    if chrome_bin is None:
        raise RuntimeError(
            "Headless browser binary (google-chrome/chromium) not found in PATH or CHROME_BIN"
        )
    try:
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "playwright is required for headless Chrome UI probes (install playwright in SUT env)"
        ) from exc

    console_errors: list[str] = []
    page_errors: list[str] = []
    failed_requests: list[dict[str, Any]] = []
    api_requests: list[dict[str, Any]] = []

    launch_args = [
        "--use-gl=angle",
        "--use-angle=swiftshader",
        "--enable-webgl",
        "--ignore-gpu-blocklist",
        "--no-sandbox",
        "--disable-dev-shm-usage",
    ]

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=str(chrome_bin),
            headless=True,
            args=launch_args,
        )
        try:
            context = browser.new_context(
                viewport={"width": int(viewport[0]), "height": int(viewport[1])}
            )
            page = context.new_page()
            page.set_default_timeout(timeout_ms)

            page.on(
                "console",
                lambda msg: console_errors.append(msg.text)
                if msg.type == "error"
                else None,
            )
            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on(
                "requestfailed",
                lambda req: failed_requests.append(
                    {"url": req.url, "method": req.method, "failure": req.failure}
                ),
            )
            page.on(
                "response",
                lambda resp: api_requests.append(
                    {"url": resp.url, "status": resp.status, "method": resp.request.method}
                )
                if "/api/" in resp.url or "/artifacts/" in resp.url
                else None,
            )

            if block_api:
                page.route("**/api/**", lambda route: route.abort("connectionrefused"))

            response = page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            if wait_after_load_ms > 0:
                page.wait_for_timeout(wait_after_load_ms)

            for act in actions or ():
                kind = act.get("type")
                if kind == "click":
                    page.locator(str(act["selector"])).first.click(timeout=timeout_ms)
                elif kind == "fill":
                    page.locator(str(act["selector"])).first.fill(
                        str(act["value"]), timeout=timeout_ms
                    )
                elif kind == "wait_ms":
                    page.wait_for_timeout(int(act.get("ms", 500)))
                elif kind == "wait_selector":
                    page.wait_for_selector(str(act["selector"]), timeout=timeout_ms)

            telemetry = page.evaluate(
                """() => {
                    const canvases = Array.from(document.querySelectorAll('canvas'));
                    let canvasNonBlank = false;
                    let canvasSizes = [];
                    for (const c of canvases) {
                        const rect = c.getBoundingClientRect();
                        canvasSizes.push({width: Math.round(rect.width), height: Math.round(rect.height)});
                        try {
                            const gl = c.getContext('webgl2') || c.getContext('webgl');
                            if (gl && c.width > 0 && c.height > 0) {
                                const px = new Uint8Array(4);
                                gl.readPixels(
                                    Math.floor(c.width / 2),
                                    Math.floor(c.height / 2),
                                    1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px
                                );
                                if (px[0] + px[1] + px[2] + px[3] > 0) canvasNonBlank = true;
                            }
                        } catch (e) {}
                    }
                    const imgs = Array.from(document.querySelectorAll('img')).map(img => ({
                        src: img.getAttribute('src') || '',
                        complete: img.complete,
                        naturalWidth: img.naturalWidth,
                        naturalHeight: img.naturalHeight,
                    }));
                    const videos = Array.from(document.querySelectorAll('video')).map(v => ({
                        src: v.currentSrc || v.getAttribute('src') || '',
                        readyState: v.readyState,
                        duration: Number.isFinite(v.duration) ? v.duration : null,
                    }));
                    return {
                        title: document.title,
                        bodyText: (document.body ? document.body.innerText : '').slice(0, 12000),
                        htmlLength: document.documentElement ? document.documentElement.outerHTML.length : 0,
                        scrollWidth: document.documentElement ? document.documentElement.scrollWidth : 0,
                        clientWidth: document.documentElement ? document.documentElement.clientWidth : 0,
                        canvasCount: canvases.length,
                        canvasSizes,
                        canvasNonBlank,
                        images: imgs,
                        videos,
                    };
                }"""
            )
            screenshot_png = page.screenshot(type="png")
            return {
                "status": response.status if response is not None else None,
                "url": page.url,
                "console_errors": console_errors,
                "page_errors": page_errors,
                "failed_requests": failed_requests,
                "api_requests": api_requests,
                "screenshot_png": screenshot_png,
                **telemetry,
            }
        finally:
            browser.close()


# =============================================================================
# 7. Binary & `.blend` Inspection Utilities
# =============================================================================


def _to_bytes(path_or_bytes: Path | str | bytes | bytearray | memoryview) -> bytes:
    if isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
        return bytes(path_or_bytes)
    p = Path(path_or_bytes)
    if not p.is_file():
        raise FileNotFoundError(f"File not found: {p}")
    return p.read_bytes()


def parse_glb(path_or_bytes: Path | str | bytes | bytearray) -> dict[str, Any]:
    """Pure-stdlib Khronos glTF 2.0 binary (`.glb`) container parser and validator."""
    data = _to_bytes(path_or_bytes)
    if len(data) < 20:
        raise ValueError(f"GLB too short ({len(data)} bytes; minimum 20 bytes)")

    magic, version, total_length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise ValueError(f"Invalid GLB magic: {magic!r} (expected b'glTF')")
    if version != 2:
        raise ValueError(f"Unsupported GLB version: {version} (expected 2)")
    if total_length != len(data):
        raise ValueError(
            f"GLB total length mismatch: header={total_length}, actual={len(data)}"
        )

    offset = 12
    chunk_index = 0
    gltf: dict[str, Any] | None = None
    json_chunk_length = 0
    has_bin_chunk = False
    bin_chunk_length = 0

    while offset < total_length:
        if offset + 8 > total_length:
            raise ValueError(f"Truncated GLB chunk header at offset {offset}")
        chunk_length, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        if chunk_length % 4 != 0:
            raise ValueError(
                f"GLB chunk #{chunk_index} length {chunk_length} is not 4-byte aligned"
            )
        if offset + chunk_length > total_length:
            raise ValueError(
                f"GLB chunk #{chunk_index} overruns file length "
                f"({offset + chunk_length} > {total_length})"
            )
        chunk_data = data[offset : offset + chunk_length]
        offset += chunk_length

        if chunk_index == 0:
            if chunk_type != 0x4E4F534A:  # JSON
                raise ValueError(
                    f"First GLB chunk must be JSON (0x4E4F534A), got 0x{chunk_type:08X}"
                )
            json_chunk_length = chunk_length
            try:
                parsed = json.loads(chunk_data.rstrip(b" \x00").decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid JSON in GLB chunk 0: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError("GLB JSON chunk root must be an object")
            gltf = parsed
        elif chunk_type == 0x004E4942:  # BIN\0
            has_bin_chunk = True
            bin_chunk_length = chunk_length

        chunk_index += 1

    if offset != total_length or gltf is None:
        raise ValueError("GLB missing required JSON chunk or has trailing bytes")

    buffers = gltf.get("buffers") or []
    if buffers and isinstance(buffers[0], dict) and "uri" not in buffers[0]:
        declared_bin = int(buffers[0].get("byteLength", 0))
        if declared_bin > 0:
            if not has_bin_chunk:
                raise ValueError(
                    f"GLB declares embedded buffer ({declared_bin} bytes) without BIN chunk"
                )
            if bin_chunk_length < declared_bin:
                raise ValueError(
                    f"GLB BIN chunk ({bin_chunk_length} bytes) smaller than buffer[0].byteLength ({declared_bin})"
                )

    nodes = gltf.get("nodes") or []
    meshes = gltf.get("meshes") or []
    materials = gltf.get("materials") or []
    accessors = gltf.get("accessors") or []

    primitive_count = 0
    total_vertex_count = 0
    for mesh in meshes:
        prims = mesh.get("primitives") or []
        primitive_count += len(prims)
        for prim in prims:
            attrs = prim.get("attributes") or {}
            pos_idx = attrs.get("POSITION")
            if isinstance(pos_idx, int) and 0 <= pos_idx < len(accessors):
                total_vertex_count += int(accessors[pos_idx].get("count", 0))

    emissive_materials: list[str] = []
    emissive_material_details: dict[str, dict[str, Any]] = {}
    transmissive_materials: list[str] = []
    blend_materials: list[str] = []

    for idx, mat in enumerate(materials):
        mname = str(mat.get("name") or f"material_{idx}")
        exts = mat.get("extensions")
        if not isinstance(exts, dict):
            exts = {}
        em_factor = [float(c) for c in (mat.get("emissiveFactor") or (0.0, 0.0, 0.0))]
        em_ext = exts.get("KHR_materials_emissive_strength")
        em_strength = (
            float(em_ext.get("emissiveStrength", 1.0))
            if isinstance(em_ext, dict) and em_ext.get("emissiveStrength") is not None
            else 1.0
        )
        has_em_color = any(c > 0.0 for c in em_factor) or (
            "emissiveTexture" in mat and mat["emissiveTexture"] is not None
        )
        if has_em_color and em_strength > 0.0:
            emissive_materials.append(mname)
            emissive_material_details[mname] = {
                "emissive_factor": em_factor,
                "emissive_strength": em_strength,
            }

        trans_ext = exts.get("KHR_materials_transmission")
        if isinstance(trans_ext, dict) and (
            float(trans_ext.get("transmissionFactor") or 0.0) > 0.0
            or trans_ext.get("transmissionTexture") is not None
        ):
            transmissive_materials.append(mname)

        if mat.get("alphaMode") == "BLEND":
            blend_materials.append(mname)

    return {
        "magic": "glTF",
        "version": version,
        "total_length": total_length,
        "json_chunk_length": json_chunk_length,
        "has_bin_chunk": has_bin_chunk,
        "bin_chunk_length": bin_chunk_length,
        "asset": dict(gltf.get("asset") or {}),
        "node_count": len(nodes),
        "mesh_count": len(meshes),
        "material_count": len(materials),
        "primitive_count": primitive_count,
        "total_vertex_count": total_vertex_count,
        "camera_count": len(gltf.get("cameras") or []),
        "image_count": len(gltf.get("images") or []),
        "texture_count": len(gltf.get("textures") or []),
        "animation_count": len(gltf.get("animations") or []),
        "extensions_used": list(gltf.get("extensionsUsed") or []),
        "extensions_required": list(gltf.get("extensionsRequired") or []),
        "node_names": [str(n["name"]) for n in nodes if n.get("name")],
        "material_names": [str(m["name"]) for m in materials if m.get("name")],
        "emissive_materials": emissive_materials,
        "emissive_material_details": emissive_material_details,
        "transmissive_materials": transmissive_materials,
        "blend_materials": blend_materials,
        "gltf": gltf,
    }


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_LEGAL_BIT_DEPTHS: dict[int, tuple[int, ...]] = {
    0: (1, 2, 4, 8, 16),
    2: (8, 16),
    3: (1, 2, 4, 8),
    4: (8, 16),
    6: (8, 16),
}


def parse_png_header(path_or_bytes: Path | str | bytes | bytearray) -> dict[str, Any]:
    """Pure-stdlib ISO/IEC 15948 PNG signature, IHDR CRC32, and IDAT/IEND validator."""
    data = _to_bytes(path_or_bytes)
    if len(data) < 33:
        raise ValueError(f"PNG too short ({len(data)} bytes; minimum 33 bytes)")
    if data[:8] != _PNG_SIGNATURE:
        raise ValueError(f"Invalid PNG signature: {data[:8]!r}")

    ihdr_len, ihdr_type = struct.unpack_from(">I4s", data, 8)
    if ihdr_len != 13 or ihdr_type != b"IHDR":
        raise ValueError(f"Invalid PNG first chunk: type={ihdr_type!r}, len={ihdr_len}")

    (
        width,
        height,
        bit_depth,
        color_type,
        compression_method,
        filter_method,
        interlace_method,
    ) = struct.unpack_from(">IIBBBBB", data, 16)

    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid PNG dimensions: {width}x{height}")
    if compression_method != 0 or filter_method != 0 or interlace_method not in (0, 1):
        raise ValueError(
            f"Invalid PNG IHDR methods: comp={compression_method}, "
            f"filter={filter_method}, interlace={interlace_method}"
        )
    if color_type not in _PNG_LEGAL_BIT_DEPTHS or bit_depth not in _PNG_LEGAL_BIT_DEPTHS[color_type]:
        raise ValueError(
            f"Illegal PNG color_type={color_type} / bit_depth={bit_depth} combination"
        )

    expected_crc = zlib.crc32(data[12:29]) & 0xFFFFFFFF
    actual_crc = struct.unpack_from(">I", data, 29)[0]
    if actual_crc != expected_crc:
        raise ValueError(
            f"PNG IHDR CRC32 mismatch: got 0x{actual_crc:08X}, expected 0x{expected_crc:08X}"
        )

    offset = 33
    has_idat = False
    has_iend = False
    total = len(data)
    while offset < total:
        if has_iend:
            raise ValueError(f"Trailing PNG chunk/data after IEND at offset {offset}")
        if offset + 12 > total:
            raise ValueError(f"Truncated PNG chunk header at offset {offset}")
        chunk_len, chunk_type = struct.unpack_from(">I4s", data, offset)
        data_start = offset + 8
        crc_start = data_start + chunk_len
        next_offset = crc_start + 4
        if next_offset > total:
            raise ValueError(
                f"Truncated PNG chunk {chunk_type!r} at offset {offset} "
                f"(needs {next_offset}, file has {total})"
            )
        if chunk_type == b"IDAT":
            expected_idat_crc = zlib.crc32(data[offset + 4 : crc_start]) & 0xFFFFFFFF
            actual_idat_crc = struct.unpack_from(">I", data, crc_start)[0]
            if actual_idat_crc != expected_idat_crc:
                raise ValueError(
                    f"PNG IDAT CRC32 mismatch at offset {offset}: "
                    f"got 0x{actual_idat_crc:08X}, expected 0x{expected_idat_crc:08X}"
                )
            has_idat = True
        elif chunk_type == b"IEND":
            if not has_idat:
                raise ValueError("PNG IEND chunk appeared before any IDAT chunk")
            if chunk_len != 0:
                raise ValueError(f"PNG IEND chunk must have length 0, got {chunk_len}")
            iend_crc = struct.unpack_from(">I", data, crc_start)[0]
            if iend_crc != (zlib.crc32(b"IEND") & 0xFFFFFFFF):
                raise ValueError(f"PNG IEND CRC32 mismatch: 0x{iend_crc:08X}")
            has_iend = True
        offset = next_offset

    if not has_idat:
        raise ValueError("PNG missing required IDAT image data chunk")
    if not has_iend:
        raise ValueError("PNG missing required IEND terminator chunk")

    return {
        "valid": True,
        "width": width,
        "height": height,
        "bit_depth": bit_depth,
        "color_type": color_type,
        "compression_method": compression_method,
        "filter_method": filter_method,
        "interlace_method": interlace_method,
        "has_idat": has_idat,
        "has_iend": has_iend,
        "byte_length": len(data),
    }


def verify_blend_magic(path_or_bytes: Path | str | bytes | bytearray) -> dict[str, Any]:
    """Verify a `.blend` file magic header (Blender 5.0+ 17-byte or legacy 12-byte `BLENDER`, zstd, or gzip)."""
    if isinstance(path_or_bytes, (bytes, bytearray, memoryview)):
        raw = bytes(path_or_bytes)
        byte_len = len(raw)
        head = raw[:24]
    else:
        p = Path(path_or_bytes)
        if not p.is_file():
            raise FileNotFoundError(f".blend file not found: {p}")
        byte_len = p.stat().st_size
        with p.open("rb") as fh:
            head = fh.read(24)

    # Blender 5.0+ 17-byte uncompressed header: BLENDER17-01v0502
    if head[:9] == b"BLENDER17" and len(head) >= 17:
        ptr_ch = head[9:10]
        fmt_ver = head[10:12]
        end_ch = head[12:13]
        ver_bytes = head[13:17]
        if (
            ptr_ch in (b"-", b"_")
            and fmt_ver.isdigit()
            and end_ch in (b"v", b"V")
            and ver_bytes.isdigit()
        ):
            return {
                "valid": True,
                "format": "uncompressed",
                "header_hex": head[:17].hex(),
                "byte_length": byte_len,
                "pointer_size": 8 if ptr_ch == b"-" else 4,
                "endianness": "little" if end_ch == b"v" else "big",
                "blender_version": ver_bytes.decode("ascii"),
            }
    # Legacy 12-byte uncompressed header: BLENDER-v405
    elif head.startswith(b"BLENDER") and len(head) >= 12:
        ptr_ch = head[7:8]
        end_ch = head[8:9]
        ver_bytes = head[9:12]
        if ptr_ch in (b"-", b"_") and end_ch in (b"v", b"V") and ver_bytes.isdigit():
            return {
                "valid": True,
                "format": "uncompressed",
                "header_hex": head[:12].hex(),
                "byte_length": byte_len,
                "pointer_size": 8 if ptr_ch == b"-" else 4,
                "endianness": "little" if end_ch == b"v" else "big",
                "blender_version": ver_bytes.decode("ascii"),
            }
    if head.startswith(b"\x28\xb5\x2f\xfd"):
        return {
            "valid": True,
            "format": "zstd",
            "header_hex": head[:4].hex(),
            "byte_length": byte_len,
            "pointer_size": None,
            "endianness": None,
            "blender_version": None,
        }
    if head.startswith(b"\x1f\x8b"):
        return {
            "valid": True,
            "format": "gzip",
            "header_hex": head[:2].hex(),
            "byte_length": byte_len,
            "pointer_size": None,
            "endianness": None,
            "blender_version": None,
        }
    return {
        "valid": False,
        "format": "unknown",
        "header_hex": head[:17].hex(),
        "byte_length": byte_len,
        "pointer_size": None,
        "endianness": None,
        "blender_version": None,
    }


def _build_blend_inspect_expr(
    sample_frames: Sequence[int] | None,
    sample_objects: Sequence[str] | None,
) -> str:
    frames_json = json.dumps([int(f) for f in sample_frames] if sample_frames else [])
    objs_json = json.dumps(
        list(sample_objects) if sample_objects is not None else list(CANONICAL_OBJECTS)
    )
    return f"""
import bpy, json, math, mathutils

SENTINEL = {BLEND_INSPECT_SENTINEL!r}
SAMPLE_FRAMES = {frames_json}
SAMPLE_OBJECTS = {objs_json}

def _iter_fcurves(action):
    for layer in getattr(action, "layers", ()) or ():
        for strip in getattr(layer, "strips", ()) or ():
            for cb in getattr(strip, "channelbags", ()) or ():
                for fc in getattr(cb, "fcurves", ()) or ():
                    yield fc
    for fc in getattr(action, "fcurves", ()) or ():
        yield fc

def _mat_emission(mat):
    max_em = 0.0
    has_em = False
    em_linked = False
    has_trans = False
    ior = None
    node_types = []
    images = []
    if mat and getattr(mat, "use_nodes", False) and mat.node_tree:
        for n in mat.node_tree.nodes:
            node_types.append(n.bl_idname)
            if n.bl_idname == "ShaderNodeTexImage" and getattr(n, "image", None):
                images.append(n.image.name)
            if n.bl_idname == "ShaderNodeEmission":
                if "Strength" in n.inputs:
                    sock = n.inputs["Strength"]
                    s = float(sock.default_value)
                    if s > 0.0:
                        has_em = True
                    if getattr(sock, "is_linked", False):
                        has_em = True
                        em_linked = True
                    max_em = max(max_em, s)
            elif n.bl_idname == "ShaderNodeBsdfPrincipled":
                if "Emission Strength" in n.inputs:
                    sock = n.inputs["Emission Strength"]
                    s = float(sock.default_value)
                    if s > 0.0:
                        has_em = True
                    if getattr(sock, "is_linked", False):
                        has_em = True
                        em_linked = True
                    max_em = max(max_em, s)
                for tk in ("Transmission Weight", "Transmission"):
                    if tk in n.inputs and float(n.inputs[tk].default_value) > 0.0:
                        has_trans = True
                if "IOR" in n.inputs:
                    ior = float(n.inputs["IOR"].default_value)
            elif n.bl_idname == "ShaderNodeVolumePrincipled":
                if "Emission Strength" in n.inputs:
                    sock = n.inputs["Emission Strength"]
                    s = float(sock.default_value)
                    if s > 0.0:
                        has_em = True
                    if getattr(sock, "is_linked", False):
                        has_em = True
                        em_linked = True
                    max_em = max(max_em, s)
            elif n.bl_idname == "ShaderNodeBsdfGlass":
                has_trans = True
                if "IOR" in n.inputs:
                    ior = float(n.inputs["IOR"].default_value)
    return has_em, max_em, em_linked, has_trans, ior, node_types, images

def _obj_max_emission(obj):
    m = 0.0
    if obj.type == "MESH" and obj.data and hasattr(obj.data, "materials"):
        for mat in obj.data.materials:
            if mat:
                _, em, _, _, _, _, _ = _mat_emission(mat)
                m = max(m, em)
    return m

scene = bpy.context.scene
bpy.context.view_layer.update()

collections = [c.name for c in bpy.data.collections]
collection_objects = {{c.name: [o.name for o in c.objects] for c in bpy.data.collections}}

objects = {{}}
for obj in bpy.data.objects:
    mw = obj.matrix_world
    loc = [float(v) for v in mw.translation]
    lloc = [float(v) for v in obj.location]
    rot = [math.degrees(float(a)) for a in mw.to_euler()]
    lrot = [math.degrees(float(a)) for a in obj.rotation_euler]
    corners = [mw @ mathutils.Vector(c) for c in obj.bound_box]
    bmin = [min(p[i] for p in corners) for i in range(3)] if corners else loc
    bmax = [max(p[i] for p in corners) for i in range(3)] if corners else loc
    vcount = len(obj.data.vertices) if obj.type == "MESH" and obj.data else 0
    pcount = len(obj.data.polygons) if obj.type == "MESH" and obj.data else 0
    mats = [m.name for m in obj.data.materials if m] if obj.type == "MESH" and obj.data else []
    ad = obj.animation_data
    act_name = ad.action.name if (ad and ad.action) else None
    objects[obj.name] = {{
        "type": obj.type,
        "collections": [c.name for c in obj.users_collection],
        "parent": obj.parent.name if obj.parent else None,
        "location": loc,
        "local_location": lloc,
        "rotation_euler_deg": rot,
        "local_rotation_euler_deg": lrot,
        "dimensions": [float(v) for v in obj.dimensions],
        "world_bbox_min": bmin,
        "world_bbox_max": bmax,
        "vertex_count": vcount,
        "polygon_count": pcount,
        "materials": mats,
        "hide_render": bool(obj.hide_render),
        "hide_viewport": bool(obj.hide_viewport),
        "has_animation": bool(ad and (ad.action or ad.drivers)),
        "action_name": act_name,
    }}

materials = {{}}
for mat in bpy.data.materials:
    has_em, max_em, em_linked, has_trans, ior, ntypes, imgs = _mat_emission(mat)
    mad = mat.node_tree.animation_data if (mat.use_nodes and mat.node_tree) else None
    materials[mat.name] = {{
        "use_nodes": bool(mat.use_nodes),
        "node_types": ntypes,
        "has_emission": has_em,
        "emission_linked": em_linked,
        "max_emission_strength": max_em,
        "has_transmission": has_trans,
        "ior": ior,
        "image_textures": imgs,
        "has_animation": bool((mat.animation_data and mat.animation_data.action) or (mad and (mad.action or mad.drivers))),
    }}

cameras = {{}}
for obj in bpy.data.objects:
    if obj.type == "CAMERA" and obj.data:
        cam = obj.data
        cameras[obj.name] = {{
            "lens_mm": float(cam.lens),
            "use_dof": bool(cam.dof.use_dof),
            "aperture_fstop": float(cam.dof.aperture_fstop),
            "focus_distance": float(cam.dof.focus_distance),
            "location": [float(v) for v in obj.matrix_world.translation],
            "is_active": bool(scene.camera and scene.camera.name == obj.name),
        }}

lights = {{}}
for obj in bpy.data.objects:
    if obj.type == "LIGHT" and obj.data:
        lt = obj.data
        lights[obj.name] = {{
            "light_type": lt.type,
            "energy": float(lt.energy),
            "color": [float(c) for c in lt.color],
            "location": [float(v) for v in obj.matrix_world.translation],
        }}

cng = getattr(scene, "compositing_node_group", None)
has_group_out = False
has_img_sock = False
glare_nodes = []
if cng is not None:
    for item in getattr(getattr(cng, "interface", None), "items_tree", ()) or ():
        if getattr(item, "in_out", None) == "OUTPUT" and getattr(item, "socket_type", "") == "NodeSocketColor":
            has_img_sock = True
    for n in getattr(cng, "nodes", ()) or ():
        if n.bl_idname == "NodeGroupOutput":
            has_group_out = True
        elif n.bl_idname == "CompositorNodeGlare":
            gtype = n.inputs["Type"].default_value if "Type" in n.inputs else getattr(n, "glare_type", None)
            strength = float(n.inputs["Strength"].default_value) if "Strength" in n.inputs else getattr(n, "strength", None)
            mix = float(n.inputs["Mix"].default_value) if "Mix" in n.inputs else getattr(n, "mix", None)
            thr = float(n.inputs["Threshold"].default_value) if "Threshold" in n.inputs else getattr(n, "threshold", None)
            sz = float(n.inputs["Size"].default_value) if "Size" in n.inputs else getattr(n, "size", None)
            glare_nodes.append({{"name": n.name, "glare_type": str(gtype) if gtype is not None else None, "strength": strength, "mix": mix, "threshold": thr, "size": sz}})

cycles = getattr(scene, "cycles", None)
render_info = {{
    "engine": str(scene.render.engine),
    "cycles_device": str(cycles.device) if cycles else None,
    "use_adaptive_sampling": bool(cycles.use_adaptive_sampling) if cycles else None,
    "samples": int(cycles.samples) if cycles else None,
    "use_denoising": bool(cycles.use_denoising) if cycles else None,
    "denoiser": str(cycles.denoiser) if (cycles and hasattr(cycles, "denoiser")) else None,
    "resolution_x": int(scene.render.resolution_x),
    "resolution_y": int(scene.render.resolution_y),
    "resolution_percentage": int(scene.render.resolution_percentage),
    "view_transform": str(scene.view_settings.view_transform),
    "look": str(scene.view_settings.look),
    "compositor_device": str(getattr(scene.render, "compositor_device", "")) or None,
    "compositor_node_group": cng.name if cng else None,
    "compositor_has_group_output": has_group_out,
    "compositor_has_image_output_socket": has_img_sock,
    "compositor_glare_nodes": glare_nodes,
}}

timeline = {{
    "frame_start": int(scene.frame_start),
    "frame_end": int(scene.frame_end),
    "frame_current": int(scene.frame_current),
    "fps": float(scene.render.fps) / float(scene.render.fps_base or 1.0),
    "markers": [
        {{"name": m.name, "frame": int(m.frame), "camera": m.camera.name if m.camera else None}}
        for m in scene.timeline_markers
    ],
}}

actions = []
for act in bpy.data.actions:
    fcs = list(_iter_fcurves(act))
    kcount = 0
    min_f = None
    max_f = None
    dpaths = []
    for fc in fcs:
        dpaths.append(fc.data_path)
        for kp in getattr(fc, "keyframe_points", ()) or ():
            kcount += 1
            fx = float(kp.co.x)
            min_f = fx if min_f is None else min(min_f, fx)
            max_f = fx if max_f is None else max(max_f, fx)
    actions.append({{
        "name": act.name,
        "fcurve_count": len(fcs),
        "keyframe_count": kcount,
        "data_paths": sorted(set(dpaths)),
        "min_frame": min_f,
        "max_frame": max_f,
    }})

frame_samples = {{}}
for f in SAMPLE_FRAMES:
    scene.frame_set(int(f))
    bpy.context.view_layer.update()
    cam = scene.camera
    cam_loc = [float(v) for v in cam.matrix_world.translation] if cam else None
    cam_rot = [math.degrees(float(a)) for a in cam.matrix_world.to_euler()] if cam else None
    f_objs = {{}}
    for oname in SAMPLE_OBJECTS:
        o = bpy.data.objects.get(oname)
        if o is None:
            continue
        f_objs[oname] = {{
            "location": [float(v) for v in o.matrix_world.translation],
            "rotation_euler_deg": [math.degrees(float(a)) for a in o.matrix_world.to_euler()],
            "local_rotation_euler_deg": [math.degrees(float(a)) for a in o.rotation_euler],
            "scale": [float(v) for v in o.scale],
            "hide_render": bool(o.hide_render),
            "max_emission_strength": _obj_max_emission(o),
        }}
    frame_samples[str(f)] = {{
        "frame": int(f),
        "active_camera": cam.name if cam else None,
        "active_camera_location": cam_loc,
        "active_camera_rotation_euler_deg": cam_rot,
        "objects": f_objs,
    }}

payload = {{
    "blender_version": list(bpy.app.version),
    "blender_version_string": bpy.app.version_string,
    "blend_file": bpy.data.filepath,
    "scene_name": scene.name,
    "collections": collections,
    "collection_objects": collection_objects,
    "objects": objects,
    "materials": materials,
    "cameras": cameras,
    "active_camera": scene.camera.name if scene.camera else None,
    "lights": lights,
    "render": render_info,
    "timeline": timeline,
    "actions": actions,
    "frame_samples": frame_samples,
}}
print(SENTINEL + json.dumps(payload))
"""


def inspect_blend_file(
    blender_bin: Path | str,
    blend_path: Path | str,
    *,
    project_root: Path | str | None = None,
    sample_frames: Sequence[int] | None = None,
    sample_objects: Sequence[str] | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Open a `.blend` file in headless Blender 5.2 and return structured scene telemetry."""
    bp = Path(blend_path)
    if not bp.is_file():
        raise FileNotFoundError(f".blend file not found: {bp}")

    expr = _build_blend_inspect_expr(sample_frames=sample_frames, sample_objects=sample_objects)
    # Strict Blender CLI arg order: --background --disable-autoexec <blend_path> --python-expr
    proc = run_blender_background(
        blender_bin,
        ["--background", "--disable-autoexec", str(bp), "--python-expr", expr],
        project_root=project_root,
        timeout=timeout,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Blender inspect_blend_file exited {proc.returncode} for {bp}\n"
            f"stderr:\n{(proc.stderr or '')[-4096:]}\nstdout:\n{(proc.stdout or '')[-4096:]}"
        )

    for line in reversed((proc.stdout or "").splitlines()):
        if line.startswith(BLEND_INSPECT_SENTINEL):
            return json.loads(line[len(BLEND_INSPECT_SENTINEL) :])

    raise RuntimeError(
        f"Blender inspect_blend_file did not emit {BLEND_INSPECT_SENTINEL!r} for {bp}\n"
        f"stderr:\n{(proc.stderr or '')[-4096:]}\nstdout:\n{(proc.stdout or '')[-4096:]}"
    )


# =============================================================================
# 8. Visual, Spectral ROI & Hero Render Discovery Utilities
# =============================================================================


def _require_pil_numpy() -> tuple[Any, Any]:
    try:
        import numpy as np  # type: ignore[import-not-found]
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Pillow (`PIL`) and `numpy` are required for visual/spectral E2E verification. "
            "Run pytest from the project `.venv` (e.g., `uv run pytest`) where both are installed."
        ) from exc
    return Image, np


def decode_image_rgb(path_or_bytes: Path | str | bytes | bytearray) -> Any:
    """Decode an image file or byte buffer into an `(H, W, 3)` uint8 RGB numpy ndarray."""
    Image, np = _require_pil_numpy()
    raw = _to_bytes(path_or_bytes)
    with Image.open(io.BytesIO(raw)) as img:
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"Decoded image has invalid RGB shape: {arr.shape}")
    return arr


def frame_mad(rgb_a: Any, rgb_b: Any) -> float:
    """Compute Mean Absolute Difference (0..255 scale) between two RGB image arrays."""
    _, np = _require_pil_numpy()
    a = np.asarray(rgb_a, dtype=np.float32)
    b = np.asarray(rgb_b, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"Frame shape mismatch for MAD: {a.shape} vs {b.shape}")
    return float(np.mean(np.abs(a - b)))


def find_hero_render(renders_dir: Path | str, shot_id: str) -> Path | None:
    """Discover a hero still PNG matching `shot_id` with strict digit-boundary matching.

    Guarantees e.g. `S02` matches `S02.png`, `S02_argon_psu.png`, `hero_S02.png`
    and NEVER matches `S020.png` or `S20.png`.
    """
    rdir = Path(renders_dir)
    if not rdir.is_dir():
        return None

    pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(shot_id)}(?![0-9])", re.IGNORECASE)
    shot_lower = shot_id.lower()

    def _is_candidate(p: Path) -> bool:
        return (
            p.is_file()
            and not p.name.startswith("_e2e_tmp_")
            and p.suffix.lower() == ".png"
            and pattern.search(p.stem) is not None
        )

    candidates = [p for p in rdir.iterdir() if _is_candidate(p)]
    if not candidates:
        for child in rdir.iterdir():
            if child.is_dir() and not child.name.startswith("_e2e_tmp_"):
                for p in child.iterdir():
                    if _is_candidate(p):
                        candidates.append(p)

    if not candidates:
        return None

    def _priority(p: Path) -> tuple[int, int, str]:
        stem_l = p.stem.lower()
        if stem_l == shot_lower:
            rank = 0
        elif stem_l.startswith(f"{shot_lower}_") or stem_l.startswith(f"{shot_lower}-"):
            rank = 1
        elif "hero" in stem_l:
            rank = 2
        else:
            rank = 3
        try:
            neg_size = -p.stat().st_size
        except OSError:
            neg_size = 0
        return (rank, neg_size, str(p).lower())

    candidates.sort(key=_priority)
    return candidates[0]


def find_all_hero_renders(
    renders_dir: Path | str,
    shots: Sequence[str] = SIGNATURE_HERO_SHOTS,
) -> dict[str, Path | None]:
    """Discover hero still PNG paths for every shot ID in `shots`."""
    return {sid: find_hero_render(renders_dir, sid) for sid in shots}


def compute_roi_stats(
    rgb: Any,
    x0_frac: float = 0.0,
    y0_frac: float = 0.0,
    x1_frac: float = 1.0,
    y1_frac: float = 1.0,
    *,
    bright_luma_threshold: float = 40.0,
) -> dict[str, Any]:
    """Compute AgX-aware luminance, spatial extent, and HSV spectral ROI statistics."""
    _, np = _require_pil_numpy()
    if not (0.0 <= x0_frac < x1_frac <= 1.0) or not (0.0 <= y0_frac < y1_frac <= 1.0):
        raise ValueError(
            f"Invalid ROI fractions: x=[{x0_frac}, {x1_frac}], y=[{y0_frac}, {y1_frac}]"
        )

    arr = np.asarray(rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got {arr.shape}")
    h, w, _ = arr.shape
    if h <= 0 or w <= 0:
        raise ValueError(f"ROI/image has zero width or height: shape={arr.shape}")
    x0 = max(0, min(w - 1, int(round(x0_frac * w))))
    x1 = max(x0 + 1, min(w, int(round(x1_frac * w))))
    y0 = max(0, min(h - 1, int(round(y0_frac * h))))
    y1 = max(y0 + 1, min(h, int(round(y1_frac * h))))

    roi = arr[y0:y1, x0:x1, :]
    roi_h, roi_w, _ = roi.shape
    pixel_count = int(roi_h * roi_w)

    R = roi[:, :, 0]
    G = roi[:, :, 1]
    B = roi[:, :, 2]

    luma = 0.2126 * R + 0.7152 * G + 0.0722 * B
    max_c = np.maximum(np.maximum(R, G), B)

    bright_mask = (luma >= bright_luma_threshold) | (max_c >= bright_luma_threshold + 15.0)
    bright_pixel_ratio = float(bright_mask.mean())

    if int(bright_mask.sum()) >= 10:
        ys, xs = np.nonzero(bright_mask)
        luminous_x_span_frac = float((np.percentile(xs, 95) - np.percentile(xs, 5)) / roi_w)
        luminous_y_span_frac = float((np.percentile(ys, 95) - np.percentile(ys, 5)) / roi_h)
        active_rows = bright_mask.sum(axis=1)
        mean_luminous_row_width_frac = float(active_rows[active_rows > 0].mean() / roi_w)
    else:
        luminous_x_span_frac = 0.0
        luminous_y_span_frac = 0.0
        mean_luminous_row_width_frac = 0.0

    # Vectorized HSV (H in [0, 360), S in [0, 1], V in [0, 1])
    rn = R / 255.0
    gn = G / 255.0
    bn = B / 255.0
    cmax = np.maximum(np.maximum(rn, gn), bn)
    cmin = np.minimum(np.minimum(rn, gn), bn)
    delta = cmax - cmin
    V = cmax
    S = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)

    H = np.zeros_like(cmax)
    nz = delta > 1e-6
    r_dom = nz & (cmax == rn)
    g_dom = nz & (cmax == gn) & (~r_dom)
    b_dom = nz & (~r_dom) & (~g_dom)
    H = np.where(r_dom, (60.0 * (((gn - bn) / np.where(r_dom, delta, 1.0)) % 6.0)), H)
    H = np.where(g_dom, (60.0 * (((bn - rn) / np.where(g_dom, delta, 1.0)) + 2.0)), H)
    H = np.where(b_dom, (60.0 * (((rn - gn) / np.where(b_dom, delta, 1.0)) + 4.0)), H)
    H = np.mod(H, 360.0)

    masks = {
        "cyan": (
            (H >= 165.0) & (H <= 205.0) & (V >= 0.18) & (S >= 0.22)
            & (G >= 1.15 * R) & (B >= 1.10 * R)
        ),
        "blue": (
            (H > 205.0) & (H <= 242.0) & (V >= 0.14) & (S >= 0.20)
            & (B > 1.25 * R) & (B >= 1.05 * G)
        ),
        "violet": (
            (H > 242.0) & (H <= 290.0) & (V >= 0.14) & (S >= 0.18)
            & (B > 1.15 * G) & (R >= 1.02 * G)
        ),
        "orange": (
            (H > 18.0) & (H <= 55.0) & (V >= 0.18) & (S >= 0.25)
            & (R > 1.35 * B) & (G >= 1.10 * B)
        ),
        "crimson": (
            ((H <= 18.0) | (H >= 345.0)) & (V >= 0.16) & (S >= 0.28)
            & (R > 1.25 * G) & (R > 1.40 * B)
        ),
        "magenta": (
            (H >= 295.0) & (H < 345.0) & (V >= 0.16) & (S >= 0.28)
            & (R > 1.25 * G) & (B > 1.30 * G)
        ),
        "royal_blue": (
            (H >= 208.0) & (H <= 238.0) & (V >= 0.25) & (S >= 0.45)
            & (B >= 95.0) & (B > 1.40 * G) & (B > 2.00 * R)
        ),
        "white_bright": (V >= 0.72) & (S <= 0.22) & (luma >= 180.0),
    }

    color_ratios: dict[str, float] = {}
    color_centroids: dict[str, tuple[float, float] | None] = {}
    for key, mask in masks.items():
        count = int(mask.sum())
        color_ratios[key] = float(count / pixel_count)
        if count >= 5:
            my, mx = np.nonzero(mask)
            color_centroids[key] = (float(mx.mean() / roi_w), float(my.mean() / roi_h))
        else:
            color_centroids[key] = None

    wb_mask = masks["white_bright"]
    white_bright_mean_luma = float(luma[wb_mask].mean()) if int(wb_mask.sum()) > 0 else 0.0

    # Bright red-dominant pixel mean B/G ratio for anti-magenta verification
    red_dom_mask = (R >= 120.0) & (R > G * 1.15) & (R > B * 1.15)
    red_dom_count = int(red_dom_mask.sum())
    if red_dom_count > 0:
        red_dom_mean_g = float(G[red_dom_mask].mean())
        red_dom_mean_b = float(B[red_dom_mask].mean())
    else:
        red_dom_mean_g = 0.0
        red_dom_mean_b = 0.0

    return {
        "roi_box": (x0, y0, x1, y1),
        "width": int(roi_w),
        "height": int(roi_h),
        "pixel_count": pixel_count,
        "mean_rgb": (float(R.mean()), float(G.mean()), float(B.mean())),
        "max_rgb": (float(R.max()), float(G.max()), float(B.max())),
        "p95_rgb": (
            float(np.percentile(R, 95)),
            float(np.percentile(G, 95)),
            float(np.percentile(B, 95)),
        ),
        "mean_luma": float(luma.mean()),
        "p95_luma": float(np.percentile(luma, 95)),
        "p99_luma": float(np.percentile(luma, 99)),
        "max_luma": float(luma.max()),
        "luma_std": float(luma.std()),
        "white_bright_mean_luma": white_bright_mean_luma,
        "bright_pixel_ratio": bright_pixel_ratio,
        "luminous_x_span_frac": luminous_x_span_frac,
        "luminous_y_span_frac": luminous_y_span_frac,
        "mean_luminous_row_width_frac": mean_luminous_row_width_frac,
        "color_ratios": color_ratios,
        "color_centroids": color_centroids,
        "red_dom_count": red_dom_count,
        "red_dom_mean_g": red_dom_mean_g,
        "red_dom_mean_b": red_dom_mean_b,
    }


def _predicate_result(failures: list[str], metrics: dict[str, Any]) -> dict[str, Any]:
    if not failures:
        return {"passed": True, "reason": "ok", "metrics": metrics}
    return {"passed": False, "reason": "; ".join(failures), "metrics": metrics}


def check_argon_spectral(
    rgb: Any,
    roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    *,
    min_violet_blue_ratio: float = 0.012,
    min_violet_ratio: float = 0.003,
) -> dict[str, Any]:
    """Verify Argon blue-violet/lavender plasma spectral signature."""
    s = compute_roi_stats(rgb, *roi)
    cr = s["color_ratios"]
    vb = cr["violet"] + cr["blue"]
    warm = max(cr["orange"], cr["crimson"])
    failures: list[str] = []
    if s["max_rgb"][2] < 120.0:
        failures.append(f"max_B={s['max_rgb'][2]:.1f} < 120")
    if s["p95_luma"] < 18.0:
        failures.append(f"p95_luma={s['p95_luma']:.1f} < 18")
    if s["bright_pixel_ratio"] < 0.006:
        failures.append(f"bright_pixel_ratio={s['bright_pixel_ratio']:.4f} < 0.006")
    if vb < min_violet_blue_ratio:
        failures.append(f"violet+blue={vb:.4f} < {min_violet_blue_ratio}")
    if cr["violet"] < min_violet_ratio:
        failures.append(f"violet={cr['violet']:.4f} < {min_violet_ratio}")
    if vb <= warm * 1.5:
        failures.append(f"violet+blue ({vb:.4f}) not > 1.5 * max(orange,crimson) ({warm:.4f})")
    if s["mean_luma"] >= 145.0:
        failures.append(f"mean_luma={s['mean_luma']:.1f} >= 145 (not dark studio)")
    if s["luma_std"] < 3.0:
        failures.append(f"luma_std={s['luma_std']:.2f} < 3.0 (flat solid-color fill)")
    return _predicate_result(failures, s)


def check_carbon_spectral(
    rgb: Any,
    roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    *,
    min_orange_ratio: float = 0.010,
    min_cyan_ratio: float = 0.0012,
    check_stratification: bool = True,
) -> dict[str, Any]:
    """Verify Carbon dual-zone electric cyan C2 Swan cone + luminous orange soot plume."""
    s = compute_roi_stats(rgb, *roi)
    cr = s["color_ratios"]
    cc = s["color_centroids"]
    failures: list[str] = []
    if cr["orange"] < min_orange_ratio:
        failures.append(f"orange={cr['orange']:.4f} < {min_orange_ratio}")
    if s["max_rgb"][0] < 170.0:
        failures.append(f"max_R={s['max_rgb'][0]:.1f} < 170")
    if s["p95_luma"] < 25.0:
        failures.append(f"p95_luma={s['p95_luma']:.1f} < 25")
    if cr["cyan"] < min_cyan_ratio:
        failures.append(f"cyan={cr['cyan']:.4f} < {min_cyan_ratio} (missing C2 Swan cone)")
    if check_stratification and cc["cyan"] is not None and cc["orange"] is not None:
        cyan_cy = cc["cyan"][1]
        orange_cy = cc["orange"][1]
        if cyan_cy < orange_cy - 0.03:
            failures.append(
                f"cyan cone centroid y={cyan_cy:.3f} sits above orange plume y={orange_cy:.3f}"
            )
    return _predicate_result(failures, s)


def check_hydrogen_spectral(
    rgb: Any,
    roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    *,
    min_blue_ratio: float = 0.0025,
) -> dict[str, Any]:
    """Verify Hydrogen translucent pale sapphire/cobalt-blue flame signature."""
    s = compute_roi_stats(rgb, *roi)
    cr = s["color_ratios"]
    failures: list[str] = []
    if cr["blue"] < min_blue_ratio:
        failures.append(f"blue={cr['blue']:.4f} < {min_blue_ratio}")
    if s["max_rgb"][2] < 75.0:
        failures.append(f"max_B={s['max_rgb'][2]:.1f} < 75")
    if s["bright_pixel_ratio"] < 0.002:
        failures.append(f"bright_pixel_ratio={s['bright_pixel_ratio']:.4f} < 0.002")
    if (cr["blue"] + cr["cyan"]) <= (cr["orange"] + cr["crimson"]) * 1.5:
        failures.append(
            f"blue+cyan ({cr['blue'] + cr['cyan']:.4f}) not > 1.5 * warm ({cr['orange'] + cr['crimson']:.4f})"
        )
    if s["luma_std"] < 3.0:
        failures.append(f"luma_std={s['luma_std']:.2f} < 3.0 (flat solid-color fill)")
    return _predicate_result(failures, s)


def check_hydrogen_vs_carbon(
    rgb_or_carbon: Any,
    carbon_roi: tuple[float, float, float, float] = (0.25, 0.08, 0.52, 0.72),
    hydrogen_roi: tuple[float, float, float, float] = (0.48, 0.08, 0.75, 0.72),
    *,
    hydrogen_rgb: Any | None = None,
) -> dict[str, Any]:
    """Verify Hydrogen is spectrally blue AND strictly dimmer & narrower than Carbon."""
    c = compute_roi_stats(rgb_or_carbon, *carbon_roi)
    h = compute_roi_stats(
        rgb_or_carbon if hydrogen_rgb is None else hydrogen_rgb, *hydrogen_roi
    )
    failures: list[str] = []
    if c["color_ratios"]["orange"] < 0.008:
        failures.append(
            f"Carbon ROI lacks luminous orange flame (orange={c['color_ratios']['orange']:.4f} < 0.008)"
        )
    if c["bright_pixel_ratio"] < 0.005:
        failures.append(
            f"Carbon ROI bright area too small ({c['bright_pixel_ratio']:.4f} < 0.005)"
        )
    if h["color_ratios"]["blue"] < 0.0020:
        failures.append(
            f"Hydrogen ROI lacks pale-blue flame (blue={h['color_ratios']['blue']:.4f} < 0.0020)"
        )
    if h["bright_pixel_ratio"] < 0.0015:
        failures.append(
            f"Hydrogen ROI bright area too small ({h['bright_pixel_ratio']:.4f} < 0.0015)"
        )
    if h["max_rgb"][2] < 75.0:
        failures.append(
            f"Hydrogen ROI lacks blue peak intensity (max_B={h['max_rgb'][2]:.1f} < 75.0)"
        )
    if c["color_ratios"]["orange"] <= c["color_ratios"]["blue"]:
        failures.append(
            f"Carbon ROI not orange-dominant (orange={c['color_ratios']['orange']:.4f}, "
            f"blue={c['color_ratios']['blue']:.4f})"
        )
    if (h["color_ratios"]["blue"] + h["color_ratios"]["cyan"]) <= h["color_ratios"]["orange"] * 1.3:
        failures.append(
            f"Hydrogen ROI not blue-dominant (blue={h['color_ratios']['blue']:.4f}, "
            f"orange={h['color_ratios']['orange']:.4f})"
        )
    if h["mean_luma"] >= c["mean_luma"] * 0.90:
        failures.append(
            f"Hydrogen not dimmer than Carbon (H mean_luma={h['mean_luma']:.2f} vs "
            f"C mean_luma={c['mean_luma']:.2f})"
        )
    if h["bright_pixel_ratio"] >= c["bright_pixel_ratio"] * 0.90:
        failures.append(
            f"Hydrogen bright area not smaller than Carbon (H={h['bright_pixel_ratio']:.4f} vs "
            f"C={c['bright_pixel_ratio']:.4f})"
        )
    row_narrower = (
        h["mean_luminous_row_width_frac"] < c["mean_luminous_row_width_frac"] * 0.92
    )
    span_narrower = h["luminous_x_span_frac"] < c["luminous_x_span_frac"] * 0.92
    if not (row_narrower or span_narrower):
        failures.append(
            f"Hydrogen not narrower than Carbon (row_w H={h['mean_luminous_row_width_frac']:.4f} "
            f"vs C={c['mean_luminous_row_width_frac']:.4f}; "
            f"x_span H={h['luminous_x_span_frac']:.4f} vs C={c['luminous_x_span_frac']:.4f})"
        )
    return _predicate_result(failures, {"carbon": c, "hydrogen": h})


def check_neon_unlit(
    rgb: Any,
    roi: tuple[float, float, float, float] = (0.66, 0.08, 0.94, 0.75),
) -> dict[str, Any]:
    """Verify Neon glass tube is physically present yet completely unlit."""
    s = compute_roi_stats(rgb, *roi)
    cr = s["color_ratios"]
    failures: list[str] = []
    if cr["crimson"] >= 0.008:
        failures.append(f"unlit Neon has crimson glow ({cr['crimson']:.4f} >= 0.008)")
    if cr["magenta"] >= 0.008:
        failures.append(f"unlit Neon has magenta glow ({cr['magenta']:.4f} >= 0.008)")
    if s["mean_luma"] >= 45.0:
        failures.append(f"unlit Neon ROI too bright (mean_luma={s['mean_luma']:.1f} >= 45)")
    if s["bright_pixel_ratio"] >= 0.14:
        failures.append(
            f"unlit Neon bright_pixel_ratio={s['bright_pixel_ratio']:.4f} >= 0.14"
        )
    if s["max_luma"] < 18.0 or s["luma_std"] < 2.0:
        failures.append(
            f"unlit Neon tube appears missing/black cutout (max_luma={s['max_luma']:.1f}, "
            f"luma_std={s['luma_std']:.2f})"
        )
    return _predicate_result(failures, s)


def check_neon_lit_spectral(
    rgb: Any,
    roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    *,
    min_crimson_ratio: float = 0.010,
) -> dict[str, Any]:
    """Verify Neon fiery crimson/vermilion-red (~585-640 nm) plasma with strict anti-magenta guard."""
    s = compute_roi_stats(rgb, *roi)
    cr = s["color_ratios"]
    failures: list[str] = []
    if cr["crimson"] < min_crimson_ratio:
        failures.append(f"crimson={cr['crimson']:.4f} < {min_crimson_ratio}")
    if s["max_rgb"][0] < 160.0:
        failures.append(f"max_R={s['max_rgb'][0]:.1f} < 160")
    if s["p95_luma"] < 20.0:
        failures.append(f"p95_luma={s['p95_luma']:.1f} < 20")
    if cr["crimson"] <= max(cr["magenta"] * 2.5, min_crimson_ratio * 0.999):
        failures.append(
            f"crimson ({cr['crimson']:.4f}) fails anti-magenta dominance over magenta ({cr['magenta']:.4f})"
        )
    if cr["magenta"] >= cr["crimson"] * 0.35:
        failures.append(
            f"magenta ratio ({cr['magenta']:.4f}) >= 0.35 * crimson ({cr['crimson']:.4f}); "
            "Neon must be fiery crimson, not cyberpunk magenta"
        )
    if s["red_dom_count"] > 0 and s["red_dom_mean_b"] > s["red_dom_mean_g"] * 1.25 + 18.0:
        failures.append(
            f"red-dominant pixels too blue/magenta (mean_B={s['red_dom_mean_b']:.1f} > "
            f"1.25*mean_G+18={s['red_dom_mean_g'] * 1.25 + 18.0:.1f})"
        )
    if s["luma_std"] < 3.0:
        failures.append(f"luma_std={s['luma_std']:.2f} < 3.0 (flat solid-color fill)")
    return _predicate_result(failures, s)


def check_neon_unlit_vs_lit(
    unlit_rgb: Any,
    lit_rgb: Any,
    *,
    unlit_roi: tuple[float, float, float, float] = (0.66, 0.08, 0.94, 0.75),
    lit_roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
) -> dict[str, Any]:
    """Verify clear unlit glass state transitions dramatically into fiery crimson lit plasma."""
    u_res = check_neon_unlit(unlit_rgb, roi=unlit_roi)
    l_res = check_neon_lit_spectral(lit_rgb, roi=lit_roi)
    u = u_res["metrics"]
    l = l_res["metrics"]
    failures: list[str] = []
    if not u_res["passed"]:
        failures.append(f"unlit check failed: {u_res['reason']}")
    if not l_res["passed"]:
        failures.append(f"lit check failed: {l_res['reason']}")
    if l["color_ratios"]["crimson"] < u["color_ratios"]["crimson"] * 3.0 + 0.010:
        failures.append(
            f"insufficient crimson gain: unlit={u['color_ratios']['crimson']:.4f} -> "
            f"lit={l['color_ratios']['crimson']:.4f}"
        )
    luma_gain = (l["p95_luma"] > u["p95_luma"] + 18.0) or (
        l["mean_luma"] > u["mean_luma"] * 1.25
    )
    if not luma_gain:
        failures.append(
            f"insufficient luminance gain: unlit p95={u['p95_luma']:.1f}/mean={u['mean_luma']:.1f} -> "
            f"lit p95={l['p95_luma']:.1f}/mean={l['mean_luma']:.1f}"
        )
    return _predicate_result(failures, {"unlit": u, "lit": l})


def check_s19_wide_hero(
    rgb: Any,
    *,
    fade_black_rgb: Any | None = None,
    column_x_bands: tuple[
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
        tuple[float, float],
    ] = ((0.08, 0.33), (0.30, 0.52), (0.48, 0.70), (0.67, 0.92)),
) -> dict[str, Any]:
    """Verify S19 symmetrical 4-element wide hero reveal, ordering, bench reflections & fade."""
    failures: list[str] = []
    col_stats: list[dict[str, Any]] = []
    for x0, x1 in column_x_bands:
        col_stats.append(compute_roi_stats(rgb, x0, 0.08, x1, 0.72))

    c_ar, c_c, c_h, c_ne = col_stats
    # Col 0: Argon
    ar_vb = c_ar["color_ratios"]["violet"] + c_ar["color_ratios"]["blue"]
    if ar_vb < 0.008 or c_ar["color_ratios"]["violet"] < 0.002:
        failures.append(
            f"S19 Argon col lacks violet/blue (vb={ar_vb:.4f}, violet={c_ar['color_ratios']['violet']:.4f})"
        )
    if ar_vb <= max(c_ar["color_ratios"]["orange"], c_ar["color_ratios"]["crimson"]) * 1.3:
        failures.append("S19 Argon col not violet/blue dominant over warm hues")

    # Col 1: Carbon
    if c_c["color_ratios"]["orange"] < 0.008 or c_c["color_ratios"]["cyan"] < 0.0010:
        failures.append(
            f"S19 Carbon col lacks orange/cyan (orange={c_c['color_ratios']['orange']:.4f}, "
            f"cyan={c_c['color_ratios']['cyan']:.4f})"
        )
    if c_c["color_ratios"]["orange"] <= c_c["color_ratios"]["violet"] * 1.3:
        failures.append("S19 Carbon col orange does not dominate violet")

    # Col 2: Hydrogen
    h_bc = c_h["color_ratios"]["blue"] + c_h["color_ratios"]["cyan"]
    if c_h["color_ratios"]["blue"] < 0.0020:
        failures.append(f"S19 Hydrogen col lacks blue ({c_h['color_ratios']['blue']:.4f})")
    if h_bc <= (c_h["color_ratios"]["orange"] + c_h["color_ratios"]["crimson"]) * 1.3:
        failures.append("S19 Hydrogen col blue/cyan does not dominate warm hues")
    if c_h["mean_luma"] >= c_c["mean_luma"] * 0.92:
        failures.append(
            f"S19 Hydrogen not dimmer than Carbon ({c_h['mean_luma']:.2f} vs {c_c['mean_luma']:.2f})"
        )
    if c_h["mean_luminous_row_width_frac"] >= c_c["mean_luminous_row_width_frac"] * 0.95:
        failures.append(
            f"S19 Hydrogen not narrower than Carbon "
            f"({c_h['mean_luminous_row_width_frac']:.4f} vs {c_c['mean_luminous_row_width_frac']:.4f})"
        )

    # Col 3: Neon
    ne_cr = c_ne["color_ratios"]["crimson"]
    ne_mg = c_ne["color_ratios"]["magenta"]
    if ne_cr < 0.008:
        failures.append(f"S19 Neon col lacks crimson ({ne_cr:.4f})")
    if ne_cr <= ne_mg * 2.5:
        failures.append(f"S19 Neon col fails anti-magenta guard (crimson={ne_cr:.4f}, magenta={ne_mg:.4f})")
    if ne_cr <= max(c_ne["color_ratios"]["violet"], c_ne["color_ratios"]["blue"]) * 1.3:
        failures.append("S19 Neon col crimson does not dominate violet/blue")
    if (
        c_ne["red_dom_count"] > 0
        and c_ne["red_dom_mean_b"] > c_ne["red_dom_mean_g"] * 1.25 + 18.0
    ):
        failures.append(
            f"S19 Neon col red-dominant pixels too blue/magenta "
            f"(mean_B={c_ne['red_dom_mean_b']:.1f} > "
            f"1.25*mean_G+18={c_ne['red_dom_mean_g'] * 1.25 + 18.0:.1f})"
        )

    # Monotonic left-to-right spatial ordering
    dom_keys = ("violet", "orange", "blue", "crimson")
    global_xs: list[float] = []
    for (x0, x1), st, dk in zip(column_x_bands, col_stats, dom_keys):
        cent = st["color_centroids"].get(dk)
        if cent is not None:
            global_xs.append(x0 + cent[0] * (x1 - x0))
    if len(global_xs) == 4 and not (global_xs[0] < global_xs[1] < global_xs[2] < global_xs[3]):
        failures.append(f"S19 station centroids not left-to-right monotonic: {global_xs}")

    # Lower bench 4-color reflections
    bench_all = compute_roi_stats(rgb, 0.05, 0.70, 0.95, 0.97)
    if bench_all["mean_luma"] >= 80.0:
        failures.append(f"S19 lower bench too bright (mean_luma={bench_all['mean_luma']:.1f})")
    if bench_all["p95_luma"] < 12.0:
        failures.append(f"S19 lower bench lacks specular reflections (p95={bench_all['p95_luma']:.1f})")

    bench_cols = [compute_roi_stats(rgb, x0, 0.70, x1, 0.97) for x0, x1 in column_x_bands]
    b_ar, b_c, b_h, b_ne = bench_cols
    if b_ar["max_rgb"][2] < 40.0 or not (
        (b_ar["color_ratios"]["violet"] + b_ar["color_ratios"]["blue"]) >= 0.002
        or b_ar["mean_rgb"][2] >= b_ar["mean_rgb"][0] * 0.95
    ):
        failures.append("S19 Argon bench zone lacks cool violet/blue reflection")
    if b_c["max_rgb"][0] < 40.0 or b_c["mean_rgb"][0] <= b_c["mean_rgb"][2] * 1.12:
        failures.append("S19 Carbon bench zone lacks warm amber reflection")
    carbon_b_over_r = b_c["mean_rgb"][2] / max(b_c["mean_rgb"][0], 1.0)
    hydrogen_b_over_r = b_h["mean_rgb"][2] / max(b_h["mean_rgb"][0], 1.0)
    if b_h["max_rgb"][2] < 25.0 or hydrogen_b_over_r <= carbon_b_over_r:
        failures.append("S19 Hydrogen bench zone lacks cool glint relative to Carbon")
    if (
        b_ne["max_rgb"][0] < 40.0
        or b_ne["mean_rgb"][0] <= b_ne["mean_rgb"][2] * 1.20
        or b_ne["mean_rgb"][0] <= b_ne["mean_rgb"][1] * 1.10
    ):
        failures.append("S19 Neon bench zone lacks crimson-red reflection")

    fade_metrics: dict[str, Any] | None = None
    if fade_black_rgb is not None:
        fade_metrics = compute_roi_stats(fade_black_rgb)
        if fade_metrics["mean_luma"] > 8.0 or fade_metrics["p95_luma"] > 15.0:
            failures.append(
                f"S19 fade-to-black frame not dark (mean={fade_metrics['mean_luma']:.2f}, "
                f"p95={fade_metrics['p95_luma']:.2f})"
            )

    return _predicate_result(
        failures,
        {
            "columns": {"argon": c_ar, "carbon": c_c, "hydrogen": c_h, "neon": c_ne},
            "global_x_centroids": global_xs,
            "bench_all": bench_all,
            "bench_columns": {"argon": b_ar, "carbon": b_c, "hydrogen": b_h, "neon": b_ne},
            "fade_black": fade_metrics,
        },
    )


def check_s20_end_card(
    rgb: Any,
    *,
    fade_black_rgb: Any | None = None,
) -> dict[str, Any]:
    """Verify S20 royal-blue `Gemini 4 Neon` end card and optional fade-to-black tail."""
    full = compute_roi_stats(rgb)
    center = compute_roi_stats(rgb, 0.10, 0.22, 0.90, 0.78)
    failures: list[str] = []

    if full["color_ratios"]["royal_blue"] < 0.45:
        failures.append(
            f"S20 royal_blue ratio={full['color_ratios']['royal_blue']:.4f} < 0.45"
        )
    mean_r, mean_g, mean_b = full["mean_rgb"]
    if mean_b < 90.0 or mean_b <= mean_g * 1.35 or mean_b <= mean_r * 2.00:
        failures.append(
            f"S20 background not royal-blue dominant (mean_rgb={full['mean_rgb']})"
        )
    if full["luma_std"] < 3.0:
        failures.append(f"S20 frame is flat (luma_std={full['luma_std']:.2f} < 3.0)")

    wb = center["color_ratios"]["white_bright"]
    if center["max_luma"] < 200.0:
        failures.append(f"S20 center text lacks bright white peak (max_luma={center['max_luma']:.1f})")
    if not (0.004 <= wb <= 0.45):
        failures.append(f"S20 center white_bright={wb:.4f} outside [0.004, 0.45]")
    wb_contrast = center["white_bright_mean_luma"] - full["mean_luma"]
    max_contrast = center["max_luma"] - full["mean_luma"]
    if wb_contrast < 90.0:
        failures.append(
            f"S20 center white-text-to-bg contrast too low ({wb_contrast:.1f} < 90)"
        )
    if max_contrast < 100.0:
        failures.append(
            f"S20 center peak-to-bg contrast too low ({max_contrast:.1f} < 100)"
        )

    fade_metrics: dict[str, Any] | None = None
    if fade_black_rgb is not None:
        fade_metrics = compute_roi_stats(fade_black_rgb)
        if fade_metrics["mean_luma"] > 8.0 or fade_metrics["p95_luma"] > 15.0:
            failures.append(
                f"S20 end fade frame not dark (mean={fade_metrics['mean_luma']:.2f}, "
                f"p95={fade_metrics['p95_luma']:.2f})"
            )

    return _predicate_result(
        failures,
        {"full": full, "center": center, "fade_black": fade_metrics},
    )


# =============================================================================
# 9. MP4 Container, Video Frame & Pure-Stdlib 48 kHz Stereo Audio Analyzers
# =============================================================================


def _parse_rational(value: Any) -> float:
    if value is None:
        return 0.0
    s = str(value).strip()
    if not s or s.upper() == "N/A":
        return 0.0
    if "/" in s:
        num, den = s.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d != 0.0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def _parse_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    s = str(value).strip()
    if not s or s.upper() == "N/A":
        return default
    try:
        return float(s)
    except ValueError:
        return default


def _parse_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    s = str(value).strip()
    if not s or s.upper() == "N/A":
        return default
    try:
        return int(s)
    except ValueError:
        return default


def probe_media_container(
    mp4_path: Path | str,
    ffprobe_bin: str | Path = "ffprobe",
    *,
    allow_av_fallback: bool = True,
) -> dict[str, Any]:
    """Probe MP4 video/audio stream metadata via `ffprobe` (with optional PyAV fallback)."""
    p = Path(mp4_path)
    if not p.is_file():
        raise FileNotFoundError(f"MP4 file not found: {p}")

    ffprobe_resolved = (
        str(ffprobe_bin)
        if _is_executable_file(Path(ffprobe_bin))
        else shutil.which(str(ffprobe_bin))
    )

    if ffprobe_resolved:
        cmd = [
            ffprobe_resolved,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(p),
        ]
        proc = run_subprocess_capture(cmd, timeout=30.0, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"ffprobe exited {proc.returncode} on {p}: {(proc.stderr or '')[-2048:]}"
            )
        info = json.loads(proc.stdout or "{}")
        streams = info.get("streams") or []
        fmt = info.get("format") or {}
        vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
        astream = next((s for s in streams if s.get("codec_type") == "audio"), None)

        frame_count = 0
        if vstream is not None:
            raw_nb = vstream.get("nb_frames")
            if raw_nb and str(raw_nb).isdigit():
                frame_count = int(raw_nb)
            else:
                # Re-run once with -count_frames for exact frame count.
                cnt_proc = run_subprocess_capture(
                    [
                        ffprobe_resolved,
                        "-v",
                        "error",
                        "-count_frames",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "stream=nb_read_frames",
                        "-print_format",
                        "json",
                        str(p),
                    ],
                    timeout=60.0,
                    text=True,
                )
                if cnt_proc.returncode == 0:
                    cinfo = json.loads(cnt_proc.stdout or "{}")
                    cstreams = cinfo.get("streams") or []
                    if cstreams and str(cstreams[0].get("nb_read_frames", "")).isdigit():
                        frame_count = int(cstreams[0]["nb_read_frames"])

        width = _parse_int(vstream.get("width"), 0) if vstream else 0
        height = _parse_int(vstream.get("height"), 0) if vstream else 0
        fps = (
            _parse_rational(vstream.get("avg_frame_rate"))
            or _parse_rational(vstream.get("r_frame_rate"))
            if vstream
            else 0.0
        )
        duration_sec = _parse_float(fmt.get("duration"), 0.0)
        video_dur = _parse_float(vstream.get("duration"), duration_sec) if vstream else 0.0
        audio_dur = _parse_float(astream.get("duration"), duration_sec) if astream else 0.0

        return {
            "path": str(p),
            "file_size_bytes": p.stat().st_size,
            "format_name": str(fmt.get("format_name", "")),
            "duration_sec": duration_sec,
            "has_video": vstream is not None,
            "video_codec": str(vstream.get("codec_name")) if vstream else None,
            "width": width,
            "height": height,
            "aspect_ratio": (width / height) if height > 0 else 0.0,
            "fps": fps,
            "frame_count": frame_count,
            "video_duration_sec": video_dur,
            "pix_fmt": str(vstream.get("pix_fmt")) if vstream else None,
            "has_audio": astream is not None,
            "audio_codec": str(astream.get("codec_name")) if astream else None,
            "sample_rate": _parse_int(astream.get("sample_rate"), 0) if astream else 0,
            "channels": _parse_int(astream.get("channels"), 0) if astream else 0,
            "channel_layout": str(astream.get("channel_layout")) if astream else None,
            "audio_duration_sec": audio_dur,
            "probed_via": "ffprobe",
        }

    if not allow_av_fallback:
        raise RuntimeError(f"ffprobe executable not found: {ffprobe_bin!r}")

    try:
        import av  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Neither ffprobe nor PyAV (`av`) is available to probe MP4 container"
        ) from exc

    with av.open(str(p)) as container:
        vstream = container.streams.video[0] if container.streams.video else None
        astream = container.streams.audio[0] if container.streams.audio else None
        frame_count = 0
        if vstream is not None:
            if vstream.frames and vstream.frames > 0:
                frame_count = int(vstream.frames)
            else:
                frame_count = sum(1 for _ in container.decode(video=0))
        duration_sec = float(container.duration / av.time_base) if container.duration else 0.0
        width = int(vstream.width) if vstream else 0
        height = int(vstream.height) if vstream else 0
        fps = float(vstream.average_rate) if (vstream and vstream.average_rate) else 0.0
        v_dur = (
            float(vstream.duration * vstream.time_base)
            if (vstream and vstream.duration and vstream.time_base)
            else duration_sec
        )
        a_dur = (
            float(astream.duration * astream.time_base)
            if (astream and astream.duration and astream.time_base)
            else duration_sec
        )
        return {
            "path": str(p),
            "file_size_bytes": p.stat().st_size,
            "format_name": str(container.format.name),
            "duration_sec": duration_sec,
            "has_video": vstream is not None,
            "video_codec": str(vstream.codec_context.name) if vstream else None,
            "width": width,
            "height": height,
            "aspect_ratio": (width / height) if height > 0 else 0.0,
            "fps": fps,
            "frame_count": frame_count,
            "video_duration_sec": v_dur,
            "pix_fmt": str(vstream.pix_fmt) if vstream else None,
            "has_audio": astream is not None,
            "audio_codec": str(astream.codec_context.name) if astream else None,
            "sample_rate": int(astream.rate) if astream else 0,
            "channels": int(astream.channels) if astream else 0,
            "channel_layout": str(astream.layout.name) if (astream and astream.layout) else None,
            "audio_duration_sec": a_dur,
            "probed_via": "pyav",
        }


def extract_video_frames_rgb(
    mp4_path: Path | str,
    frame_indices: Sequence[int],
    ffmpeg_bin: str | Path = "ffmpeg",
) -> dict[int, Any]:
    """Decode exact 0-indexed RGB video frames from an MP4 in a single pass when PyAV exists."""
    p = Path(mp4_path)
    if not p.is_file():
        raise FileNotFoundError(f"MP4 file not found: {p}")
    targets = sorted({int(i) for i in frame_indices})
    if any(i < 0 for i in targets):
        raise ValueError(f"Frame indices must be non-negative: {targets}")
    if not targets:
        return {}

    target_set = set(targets)
    max_target = targets[-1]

    try:
        import av  # type: ignore[import-not-found]
    except ImportError:
        av = None

    if av is not None:
        results: dict[int, Any] = {}
        with av.open(str(p)) as container:
            for idx, frame in enumerate(container.decode(video=0)):
                if idx in target_set:
                    results[idx] = frame.to_ndarray(format="rgb24")
                if idx >= max_target:
                    break
        missing = [i for i in targets if i not in results]
        if missing:
            raise IndexError(f"Frame index(es) out of range for {p}: {missing}")
        return results

    return {
        idx: extract_video_frame_rgb(p, idx, ffmpeg_bin=ffmpeg_bin)
        for idx in targets
    }


def extract_video_frame_rgb(
    mp4_path: Path | str,
    frame_idx: int,
    ffmpeg_bin: str | Path = "ffmpeg",
) -> Any:
    """Decode an exact 0-indexed RGB video frame from an MP4."""
    if frame_idx < 0:
        raise ValueError(f"frame_idx must be >= 0, got {frame_idx}")
    p = Path(mp4_path)
    if not p.is_file():
        raise FileNotFoundError(f"MP4 file not found: {p}")

    try:
        import av  # type: ignore[import-not-found]
    except ImportError:
        av = None

    if av is not None:
        with av.open(str(p)) as container:
            for idx, frame in enumerate(container.decode(video=0)):
                if idx == frame_idx:
                    return frame.to_ndarray(format="rgb24")
        raise IndexError(f"Frame index {frame_idx} out of range for {p}")

    ffmpeg_resolved = (
        str(ffmpeg_bin)
        if _is_executable_file(Path(ffmpeg_bin))
        else shutil.which(str(ffmpeg_bin))
    )
    if not ffmpeg_resolved:
        raise RuntimeError(f"Neither PyAV nor ffmpeg ({ffmpeg_bin!r}) is available")

    cmd = [
        ffmpeg_resolved,
        "-v",
        "error",
        "-i",
        str(p),
        "-vf",
        f"select=eq(n\\,{frame_idx})",
        "-vsync",
        "vfr",
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-",
    ]
    proc = run_subprocess_capture(cmd, timeout=60.0, text=False)
    if proc.returncode != 0:
        err_s = (proc.stderr or b"").decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg frame extract failed (rc={proc.returncode}): {err_s[-2048:]}")
    if not proc.stdout:
        raise IndexError(f"Frame index {frame_idx} out of range (empty ffmpeg output) for {p}")
    return decode_image_rgb(proc.stdout)


def _rms_to_dbfs(rms: float) -> float:
    return 20.0 * math.log10(max(rms, 1e-6))


def _percentile_sorted(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return -120.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def compute_pcm_rms_envelope(
    pcm_f32le_bytes: bytes,
    sample_rate: int,
    channels: int,
    *,
    window_sec: float = 0.5,
    force_stdlib: bool = False,
) -> dict[str, Any]:
    """Compute windowed RMS/dBFS/stereo/DC-offset diagnostics from interleaved float32 PCM.

    Uses pure-stdlib `array("f")` + `math` when `numpy` is unavailable (or when
    `force_stdlib=True`), so audio verification works in minimal environments.
    """
    if sample_rate <= 0 or channels <= 0:
        raise ValueError(f"Invalid audio format: sample_rate={sample_rate}, channels={channels}")
    if window_sec <= 0.0:
        raise ValueError(f"window_sec must be > 0, got {window_sec}")

    frame_bytes = 4 * channels
    total_frames = len(pcm_f32le_bytes) // frame_bytes
    if total_frames == 0:
        raise ValueError("PCM audio buffer contains zero samples")

    usable_bytes = total_frames * frame_bytes
    win_n = max(1, int(round(window_sec * sample_rate)))
    min_tail = max(1, win_n // 20)

    np_mod = None
    if not force_stdlib:
        try:
            import numpy as np_mod  # type: ignore[import-not-found]
        except ImportError:
            np_mod = None

    if np_mod is not None:
        samples = np_mod.frombuffer(pcm_f32le_bytes[:usable_bytes], dtype="<f4").reshape(
            total_frames, channels
        )
        samples_f64 = samples.astype(np_mod.float64, copy=False)
        overall_rms = float(np_mod.sqrt(np_mod.mean(samples_f64 * samples_f64)))
        abs_samples = np_mod.abs(samples_f64)
        peak_amplitude = float(abs_samples.max())
        clipped_ratio = float((abs_samples >= 0.999).mean())
        channel_overall_rms = [
            float(np_mod.sqrt(np_mod.mean(samples_f64[:, ch] ** 2))) for ch in range(channels)
        ]
        channel_dc_offset = [float(np_mod.mean(samples_f64[:, ch])) for ch in range(channels)]
        stereo_diff_rms = (
            float(np_mod.sqrt(np_mod.mean((samples_f64[:, 0] - samples_f64[:, 1]) ** 2)))
            if channels >= 2
            else 0.0
        )

        windows: list[dict[str, Any]] = []
        idx = 0
        for start in range(0, total_frames, win_n):
            end = min(total_frames, start + win_n)
            if (end - start) < min_tail and start > 0:
                continue
            chunk = samples_f64[start:end]
            w_rms = float(np_mod.sqrt(np_mod.mean(chunk * chunk)))
            w_peak = float(np_mod.abs(chunk).max())
            w_ch_rms = [
                float(np_mod.sqrt(np_mod.mean(chunk[:, ch] ** 2))) for ch in range(channels)
            ]
            windows.append(
                {
                    "index": idx,
                    "t_start": start / sample_rate,
                    "t_end": end / sample_rate,
                    "rms": w_rms,
                    "dbfs": _rms_to_dbfs(w_rms),
                    "peak": w_peak,
                    "channel_rms": w_ch_rms,
                }
            )
            idx += 1
    else:
        arr = array.array("f")
        arr.frombytes(pcm_f32le_bytes[:usable_bytes])
        if sys.byteorder != "little":
            arr.byteswap()

        sum_sq_total = 0.0
        peak_amplitude = 0.0
        clipped_count = 0
        ch_sum_sq = [0.0] * channels
        ch_sum = [0.0] * channels
        stereo_diff_sq = 0.0

        windows = []
        idx = 0
        for start in range(0, total_frames, win_n):
            end = min(total_frames, start + win_n)
            n_frames = end - start
            w_sum_sq = 0.0
            w_peak = 0.0
            w_ch_sq = [0.0] * channels

            base = start * channels
            limit = end * channels
            pos = base
            while pos < limit:
                if channels >= 2:
                    l_val = arr[pos]
                    r_val = arr[pos + 1]
                    diff = l_val - r_val
                    stereo_diff_sq += diff * diff
                for ch in range(channels):
                    v = arr[pos + ch]
                    av_abs = -v if v < 0.0 else v
                    sq = v * v
                    w_sum_sq += sq
                    w_ch_sq[ch] += sq
                    ch_sum_sq[ch] += sq
                    ch_sum[ch] += v
                    if av_abs > w_peak:
                        w_peak = av_abs
                    if av_abs >= 0.999:
                        clipped_count += 1
                pos += channels

            sum_sq_total += w_sum_sq
            if w_peak > peak_amplitude:
                peak_amplitude = w_peak

            if n_frames < min_tail and start > 0:
                continue

            w_rms = math.sqrt(w_sum_sq / (n_frames * channels))
            windows.append(
                {
                    "index": idx,
                    "t_start": start / sample_rate,
                    "t_end": end / sample_rate,
                    "rms": w_rms,
                    "dbfs": _rms_to_dbfs(w_rms),
                    "peak": w_peak,
                    "channel_rms": [math.sqrt(sq / n_frames) for sq in w_ch_sq],
                }
            )
            idx += 1

        total_scalars = total_frames * channels
        overall_rms = math.sqrt(sum_sq_total / total_scalars)
        clipped_ratio = clipped_count / total_scalars
        channel_overall_rms = [math.sqrt(sq / total_frames) for sq in ch_sum_sq]
        channel_dc_offset = [s / total_frames for s in ch_sum]
        stereo_diff_rms = math.sqrt(stereo_diff_sq / total_frames) if channels >= 2 else 0.0

    sorted_dbfs = sorted(w["dbfs"] for w in windows)
    dynamic_range_db = _percentile_sorted(sorted_dbfs, 95.0) - _percentile_sorted(
        sorted_dbfs, 10.0
    )

    signed_mean_dc_offset = (
        float(sum(channel_dc_offset) / len(channel_dc_offset))
        if channel_dc_offset
        else 0.0
    )
    max_abs_dc_offset = (
        float(max(abs(c) for c in channel_dc_offset))
        if channel_dc_offset
        else 0.0
    )

    return {
        "sample_rate": int(sample_rate),
        "channels": int(channels),
        "total_samples": int(total_frames),
        "duration_sec": float(total_frames / sample_rate),
        "window_sec": float(window_sec),
        "overall_rms": float(overall_rms),
        "overall_dbfs": _rms_to_dbfs(overall_rms),
        "peak_amplitude": float(peak_amplitude),
        "peak_dbfs": _rms_to_dbfs(peak_amplitude),
        "clipped_sample_ratio": float(clipped_ratio),
        "dynamic_range_db": float(dynamic_range_db),
        "channel_overall_rms": channel_overall_rms,
        "channel_dc_offset": channel_dc_offset,
        "dc_offset": max_abs_dc_offset,
        "max_abs_dc_offset": max_abs_dc_offset,
        "signed_mean_dc_offset": signed_mean_dc_offset,
        "stereo_diff_rms": float(stereo_diff_rms),
        "windows": windows,
    }


def analyze_audio_rms_envelope(
    mp4_path: Path | str,
    window_sec: float = 0.5,
    ffmpeg_bin: str | Path = "ffmpeg",
    ffprobe_bin: str | Path = "ffprobe",
) -> dict[str, Any]:
    """Decode an MP4's native audio track to float32 PCM and compute its RMS envelope."""
    p = Path(mp4_path)
    if not p.is_file():
        raise FileNotFoundError(f"MP4 file not found: {p}")

    meta = probe_media_container(p, ffprobe_bin=ffprobe_bin)
    if not meta["has_audio"]:
        raise ValueError(f"MP4 contains no audio stream: {p}")
    sample_rate = int(meta["sample_rate"])
    channels = int(meta["channels"])

    ffmpeg_resolved = (
        str(ffmpeg_bin)
        if _is_executable_file(Path(ffmpeg_bin))
        else shutil.which(str(ffmpeg_bin))
    )
    if ffmpeg_resolved:
        cmd = [
            ffmpeg_resolved,
            "-v",
            "error",
            "-i",
            str(p),
            "-vn",
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-",
        ]
        proc = run_subprocess_capture(cmd, timeout=60.0, text=False)
        if proc.returncode != 0:
            err_s = (proc.stderr or b"").decode("utf-8", errors="replace")
            raise RuntimeError(f"ffmpeg PCM decode failed (rc={proc.returncode}): {err_s[-2048:]}")
        pcm_bytes = proc.stdout or b""
    else:
        try:
            import av  # type: ignore[import-not-found]
            import numpy as np  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Neither ffmpeg nor PyAV+numpy is available to decode MP4 audio"
            ) from exc
        chunks: list[bytes] = []
        resampler = av.AudioResampler(format="flt", layout=meta["channel_layout"] or "stereo", rate=sample_rate)
        with av.open(str(p)) as container:
            for frame in container.decode(audio=0):
                for rf in resampler.resample(frame):
                    arr = rf.to_ndarray()
                    # Packed float32 shape (1, samples*channels) or planar (channels, samples)
                    if arr.ndim == 2 and arr.shape[0] == channels:
                        interleaved = arr.T.astype("<f4", copy=False)
                    else:
                        interleaved = arr.reshape(-1).astype("<f4", copy=False)
                    chunks.append(interleaved.tobytes())
        pcm_bytes = b"".join(chunks)

    return compute_pcm_rms_envelope(
        pcm_bytes,
        sample_rate=sample_rate,
        channels=channels,
        window_sec=window_sec,
    )


def _overlapping_windows(
    envelope: Mapping[str, Any], t_start: float, t_end: float
) -> list[dict[str, Any]]:
    if t_end <= t_start:
        raise ValueError(f"Audio window requires t_end > t_start, got [{t_start}, {t_end}]")
    windows = envelope.get("windows") or []
    hits = [w for w in windows if float(w["t_end"]) > t_start and float(w["t_start"]) < t_end]
    if not hits:
        raise ValueError(
            f"No audio RMS windows overlap [{t_start}, {t_end}] "
            f"(envelope duration={envelope.get('duration_sec')})"
        )
    return hits


def max_rms_in_window(envelope: Mapping[str, Any], t_start: float, t_end: float) -> float:
    """Return maximum window RMS overlapping `[t_start, t_end]`."""
    hits = _overlapping_windows(envelope, t_start, t_end)
    return float(max(float(w["rms"]) for w in hits))


def mean_rms_in_window(envelope: Mapping[str, Any], t_start: float, t_end: float) -> float:
    """Return overlap-duration-weighted mean RMS across `[t_start, t_end]`."""
    hits = _overlapping_windows(envelope, t_start, t_end)
    weighted_sum = 0.0
    total_dt = 0.0
    for w in hits:
        ov = min(float(w["t_end"]), t_end) - max(float(w["t_start"]), t_start)
        if ov > 0.0:
            weighted_sum += float(w["rms"]) * ov
            total_dt += ov
    if total_dt <= 0.0:
        raise ValueError(f"Zero positive overlap for [{t_start}, {t_end}]")
    return float(weighted_sum / total_dt)


def max_dbfs_in_window(envelope: Mapping[str, Any], t_start: float, t_end: float) -> float:
    """Return maximum window dBFS overlapping `[t_start, t_end]`."""
    return _rms_to_dbfs(max_rms_in_window(envelope, t_start, t_end))


def mean_dbfs_in_window(envelope: Mapping[str, Any], t_start: float, t_end: float) -> float:
    """Return overlap-duration-weighted mean dBFS across `[t_start, t_end]`."""
    return _rms_to_dbfs(mean_rms_in_window(envelope, t_start, t_end))
