"""M3 MCP plugin hook & full laboratory scene assembly / rendering commands (Features F17-F18).

Loaded automatically by ``blender_addon/command_registry.py`` via
``registry.load_plugin_module("scene_builder.assemble")``.

Critical invariants:
- ZERO top-level ``bpy``, ``bmesh``, ``mathutils``, ``PIL``, ``scipy``, or ``av`` imports!
  Both module import AND ``register_commands(registry)`` MUST execute on host Python 3.12
  with ``"bpy" not in sys.modules``.
- Preserves 100% of M1 security guardrails by delegating to / wrapping M1's exact guarded
  helpers in ``blender_addon.command_registry`` (path jail pre-mkdir, symlink confinement,
  ``_assert_no_forbidden_compositor_output_nodes``, ``_guard_simulation_disk_caches``,
  ``_RENDER_DISABLE_FLAGS``, ``use_autopack=False``).
- Preserves exact M1 named-camera focal lengths (``hero_wide=42.0``, ``triptych_maxres=50.0``,
  ``*_closeup=65.0``, ``overhead=35.0``, raw default ``50.0``).
- Validates all station inputs strictly (including ``intensity in [0.0, 3.0]``).
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import string
import time
from pathlib import Path
from typing import Any

from blender_addon.command_registry import (
    _RENDER_DISABLE_FLAGS,
    _VALID_ENGINES,
    CommandError,
    CommandRegistry,
    _assert_no_escaping_symlinks_in_dir,
    _assert_no_forbidden_compositor_output_nodes,
    _assert_safe_output_path_pre_mkdir,
    _cmd_export_scene as _m1_export_scene,
    _cmd_render_final as _m1_render_final,
    _cmd_render_preview as _m1_render_preview,
    _find_camera_object,
    _guard_simulation_disk_caches,
    _has_symlink_loop_at,
    _is_path_within,
    _oidn_available,
    _sha256_file,
    ensure_repo_root_on_sys_path,
)
from blender_addon.protocol import (
    ERROR_EXECUTION_ERROR,
    ERROR_INVALID_PARAMS,
    ERROR_SANDBOX_VIOLATION,
)

from .animation import (
    CAMERA_PRESETS,
    CAMERA_CLIP_END,
    CAMERA_CLIP_START,
    DEFAULT_RAW_LENS_MM,
    FPS,
    FRAME_END,
    FRAME_START,
    NAMED_CAMERA_PRESETS,
    SENSOR_WIDTH_MM,
    SHOT_SPECS_BY_ID,
    apply_20shot_animation,
    build_all_cameras,
    clear_timeline_animation,
)
from .compositor import (
    COMPOSITOR_NAME,
    configure_color_management,
    is_lab_compositor_active,
    set_glare_state,
    setup_lab_compositor,
)
from .vfx import (
    INTENSITY_MAX,
    INTENSITY_MIN,
    STATION_METADATA,
    TURBULENCE_MAX,
    TURBULENCE_MIN,
    VALID_ELEMENTS,
    VALID_PRESETS,
    VOLTAGE_MAX,
    VOLTAGE_MIN,
    apply_preset_states,
    build_vfx_and_lights,
    configure_station_internal,
    get_persisted_stations_state,
    temporary_gltf_vfx_proxies,
)

_ALLOWED_STATION_KEYS: frozenset[str] = frozenset(
    {"enabled", "intensity", "voltage_kv", "flame_turbulence"}
)

_PRESET_DEFAULT_CAMERA: dict[str, str] = {
    "full_lit": "Cam_Hero_Wide",
    "triptych_unlit_neon": "Cam_Triptych_Maxres",
    "argon_solo": "Cam_Argon_Closeup",
    "all_off": "Cam_Hero_Wide",
    "animated_20shot": "Cam_S01",
}

_BUILTIN_CAMERA_NAMES: frozenset[str] = frozenset(
    spec["object_name"] for spec in CAMERA_PRESETS.values()
)


# ---------------------------------------------------------------------------
# Strict Input Validation Helpers (Pure Python)
# ---------------------------------------------------------------------------


def _strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"'{name}' must be a boolean, got {type(value).__name__}",
        )
    return value


def _strict_int(
    value: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"'{name}' must be an integer, got {type(value).__name__}",
        )
    if lo is not None and value < lo:
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"'{name}' must be >= {lo}, got {value}",
        )
    if hi is not None and value > hi:
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"'{name}' must be <= {hi}, got {value}",
        )
    return value


def _strict_float(
    value: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"'{name}' must be a finite number, got {type(value).__name__}",
        )
    f = float(value)
    if not math.isfinite(f):
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"'{name}' must be finite (not NaN/Inf), got {value!r}",
        )
    if lo is not None and f < lo:
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"'{name}' must be >= {lo}, got {f}",
        )
    if hi is not None and f > hi:
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"'{name}' must be <= {hi}, got {f}",
        )
    return f


def _strict_vec3(value: Any, name: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"'{name}' must be a 3-element list of numbers",
        )
    return (
        _strict_float(value[0], f"{name}[0]"),
        _strict_float(value[1], f"{name}[1]"),
        _strict_float(value[2], f"{name}[2]"),
    )


def _validate_stations_override(stations: Any) -> dict[str, dict[str, Any]]:
    if stations is None:
        return {}
    if not isinstance(stations, dict):
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"'stations' must be a JSON object mapping element names to settings, got {type(stations).__name__}",
        )
    cleaned: dict[str, dict[str, Any]] = {}
    for el, cfg in stations.items():
        if not isinstance(el, str) or el not in VALID_ELEMENTS:
            raise CommandError(
                ERROR_INVALID_PARAMS,
                f"Unknown element {el!r} in 'stations'; expected subset of {VALID_ELEMENTS}",
            )
        if not isinstance(cfg, dict):
            raise CommandError(
                ERROR_INVALID_PARAMS,
                f"stations[{el!r}] must be an object, got {type(cfg).__name__}",
            )
        unknown_keys = set(cfg.keys()) - _ALLOWED_STATION_KEYS
        if unknown_keys:
            raise CommandError(
                ERROR_INVALID_PARAMS,
                f"Unknown keys in stations[{el!r}]: {sorted(unknown_keys)}",
            )
        entry: dict[str, Any] = {}
        if "enabled" in cfg:
            entry["enabled"] = _strict_bool(cfg["enabled"], f"stations.{el}.enabled")
        if "intensity" in cfg and cfg["intensity"] is not None:
            entry["intensity"] = _strict_float(
                cfg["intensity"],
                f"stations.{el}.intensity",
                lo=INTENSITY_MIN,
                hi=INTENSITY_MAX,
            )
        if "voltage_kv" in cfg and cfg["voltage_kv"] is not None:
            entry["voltage_kv"] = _strict_float(
                cfg["voltage_kv"],
                f"stations.{el}.voltage_kv",
                lo=VOLTAGE_MIN,
                hi=VOLTAGE_MAX,
            )
        if "flame_turbulence" in cfg and cfg["flame_turbulence"] is not None:
            entry["flame_turbulence"] = _strict_float(
                cfg["flame_turbulence"],
                f"stations.{el}.flame_turbulence",
                lo=TURBULENCE_MIN,
                hi=TURBULENCE_MAX,
            )
        cleaned[el] = entry
    return cleaned


def _trusted_artifacts_roots() -> list[str]:
    env_art = os.environ.get("BLENDER_MCP_ARTIFACTS_DIR", "").strip()
    if env_art:
        return [os.path.realpath(env_art)]
    return [os.path.realpath(str(Path(__file__).resolve().parent.parent / "artifacts"))]


def _reject_blender_relative_path(raw_path: Any, context: str) -> None:
    """Reject Blender ``//`` relative-path prefixes and backslash ``\\`` path separators.

    POSIX ``os.path.abspath`` preserves leading ``//`` (which Blender resolves relative to
    ``bpy.data.filepath``), and Blender's C render-output path normalizer converts ``\\`` to
    ``/`` and collapses ``..`` segments after Python's POSIX path and symlink guards run.
    Preserves existing ``ERROR_INVALID_PARAMS`` / empty-path handling for non-string, empty,
    or whitespace-only values.
    """
    if isinstance(raw_path, str):
        if "\\" in raw_path:
            raise CommandError(
                ERROR_SANDBOX_VIOLATION,
                f"Backslash path separator is forbidden for {context}: {raw_path!r}",
            )
        if raw_path.startswith("//") or raw_path.strip().startswith("//"):
            raise CommandError(
                ERROR_SANDBOX_VIOLATION,
                f"Blender-relative '//' path is forbidden for {context}: {raw_path!r}",
            )


_SAFE_FRAME_FORMAT_SPEC_RE = re.compile(r"\A0?[0-9]{0,2}[doxX]?\Z", re.ASCII)
_MAX_SEQUENCE_PATTERN_SAMPLE_LEN = 200
_MAX_SEQUENCE_FILENAME_LEN = 255


def _has_unsafe_filename_chars(text: str) -> bool:
    return (
        "/" in text
        or "\\" in text
        or ".." in text
        or "\x00" in text
        or "\r" in text
        or "\n" in text
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in text)
    )


def _validate_sequence_filename_pattern(
    pattern: Any,
    frame_start: int,
    frame_end: int | None = None,
) -> str:
    """Strictly validate ``render_sequence.filename_pattern`` before creating any directory."""
    if (
        not isinstance(pattern, str)
        or not pattern.strip()
        or _has_unsafe_filename_chars(pattern)
    ):
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"Unsafe or invalid 'filename_pattern': {pattern!r}",
        )
    try:
        parsed = list(string.Formatter().parse(pattern))
    except ValueError as exc:
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"Malformed 'filename_pattern' {pattern!r}: {exc}",
        ) from exc

    for literal, field_name, format_spec, conversion in parsed:
        if literal and _has_unsafe_filename_chars(literal):
            raise CommandError(
                ERROR_INVALID_PARAMS,
                f"Unsafe literal segment {literal!r} in 'filename_pattern': {pattern!r}",
            )
        if field_name is None:
            continue
        if field_name != "frame":
            raise CommandError(
                ERROR_INVALID_PARAMS,
                f"Unsupported format field {field_name!r} in 'filename_pattern'; only {{frame}} is allowed",
            )
        if conversion is not None:
            raise CommandError(
                ERROR_INVALID_PARAMS,
                f"Format conversion !{conversion} is not allowed in 'filename_pattern'",
            )
        spec = format_spec or ""
        if "{" in spec or "}" in spec:
            raise CommandError(
                ERROR_INVALID_PARAMS,
                f"Nested format specifiers are not allowed in 'filename_pattern': {pattern!r}",
            )
        if not _SAFE_FRAME_FORMAT_SPEC_RE.fullmatch(spec):
            raise CommandError(
                ERROR_INVALID_PARAMS,
                f"Unsupported format specifier {spec!r} for {{frame}} in 'filename_pattern'; "
                "only bounded integer formats matching 0?[0-9]{0,2}[doxX]? are allowed",
            )

    probe_frames = [frame_start]
    if frame_end is not None and frame_end not in probe_frames:
        probe_frames.append(frame_end)
    max_probe = max(frame_start, frame_end if frame_end is not None else frame_start, 10_000)
    if max_probe not in probe_frames:
        probe_frames.append(max_probe)

    for probe_frame in probe_frames:
        try:
            sample = pattern.format(frame=probe_frame)
        except (KeyError, ValueError, IndexError, AttributeError, TypeError) as exc:
            raise CommandError(
                ERROR_INVALID_PARAMS,
                f"Invalid 'filename_pattern' {pattern!r}: {exc}",
            ) from exc

        if (
            not sample
            or not sample.strip()
            or sample in {".", ".."}
            or len(sample) > _MAX_SEQUENCE_PATTERN_SAMPLE_LEN
            or os.path.basename(sample) != sample
            or _has_unsafe_filename_chars(sample)
            or not sample.lower().endswith(".png")
            or os.path.splitext(sample)[1].lower() != ".png"
        ):
            raise CommandError(
                ERROR_INVALID_PARAMS,
                f"Unsafe or non-PNG formatted filename {sample!r} from 'filename_pattern': {pattern!r}",
            )
    return pattern


def _find_lab_camera_object(bpy_mod: Any, name: str) -> Any | None:
    """Resolve explicit camera names, ``Cam_<name>``, and all 26 Title_Case ``CAMERA_PRESETS``."""
    cam = _find_camera_object(bpy_mod, name)
    if cam is not None:
        return cam
    spec = CAMERA_PRESETS.get(name)
    if spec is not None:
        obj = bpy_mod.data.objects.get(spec["object_name"])
        if obj is not None and obj.type == "CAMERA":
            return obj
    return None


def _get_or_create_mcp_camera(bpy_mod: Any, scene: Any) -> Any:
    """Return or create the dedicated non-preset ``MCP_Camera`` object for custom/overridden poses."""
    existing = bpy_mod.data.objects.get("MCP_Camera")
    if existing is not None and existing.type == "CAMERA":
        if existing.name not in scene.objects:
            cameras_col = bpy_mod.data.collections.get("Cameras")
            if cameras_col is not None and cameras_col.name in scene.collection.children:
                cameras_col.objects.link(existing)
            else:
                scene.collection.objects.link(existing)
        return existing

    cam_data = bpy_mod.data.cameras.new("MCP_Camera")
    cam_data.sensor_width = SENSOR_WIDTH_MM
    cam_data.clip_start = CAMERA_CLIP_START
    cam_data.clip_end = CAMERA_CLIP_END
    cam = bpy_mod.data.objects.new("MCP_Camera", cam_data)
    cameras_col = bpy_mod.data.collections.get("Cameras")
    if cameras_col is not None and cameras_col.name in scene.collection.children:
        cameras_col.objects.link(cam)
    else:
        scene.collection.objects.link(cam)
    return cam


def _configure_camera_from_spec(cam: Any, spec: dict[str, Any]) -> None:
    """Apply a ``CAMERA_PRESETS`` entry to a non-preset camera object."""
    from mathutils import Vector

    loc = Vector(tuple(float(v) for v in spec["location"]))
    tgt = Vector(tuple(float(v) for v in spec["target"]))
    direction = tgt - loc
    cam.location = loc
    if direction.length >= 1e-6:
        cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = float(spec["lens_mm"])
    fstop = spec.get("dof_fstop")
    if fstop is not None:
        cam.data.dof.use_dof = True
        cam.data.dof.aperture_fstop = float(fstop)
        if direction.length >= 1e-6:
            cam.data.dof.focus_distance = float(direction.length)
    else:
        cam.data.dof.use_dof = False


@contextlib.contextmanager
def _suppress_timeline_marker_cameras(scene: Any):
    """Temporarily clear ``marker.camera`` bindings on ``scene.timeline_markers``.

    Blender 5.2.5 LTS invokes ``BKE_scene_camera_switch_update`` both inside
    ``bpy.ops.render.render(write_still=True)`` AND inside the RNA update hook
    on every ``marker.camera`` assignment. Saving and re-applying ``scene.camera``
    immediately after clearing all marker bindings (before ``yield``) and immediately
    after restoring them (in ``finally``) guarantees the intended camera is actually
    raytraced and never clobbered on entry or exit.
    """
    markers = getattr(scene, "timeline_markers", None)
    saved: list[tuple[Any, Any]] = []
    saved_camera = getattr(scene, "camera", None)
    camera_after_yield = saved_camera
    try:
        if markers is not None:
            for marker in markers:
                bound_cam = getattr(marker, "camera", None)
                if bound_cam is not None:
                    saved.append((marker, bound_cam))
                    marker.camera = None
            if saved:
                scene.camera = saved_camera
        yield
        camera_after_yield = getattr(scene, "camera", None)
    finally:
        for marker, bound_cam in saved:
            try:
                marker.camera = bound_cam
            except Exception:
                pass
        if saved:
            try:
                scene.camera = camera_after_yield
            except Exception:
                pass


def _assert_safe_sequence_output_dir(output_dir: Any) -> str:
    _reject_blender_relative_path(output_dir, "render_sequence output_dir")
    if not isinstance(output_dir, str) or not output_dir.strip():
        raise CommandError(ERROR_SANDBOX_VIOLATION, "'output_dir' must be a non-empty path")
    if (
        "\\" in output_dir
        or "\x00" in output_dir
        or "\r" in output_dir
        or "\n" in output_dir
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in output_dir)
    ):
        raise CommandError(ERROR_SANDBOX_VIOLATION, f"Unsafe 'output_dir': {output_dir!r}")

    abs_dir = os.path.abspath(output_dir)
    _reject_blender_relative_path(abs_dir, "render_sequence output_dir")
    if os.path.islink(abs_dir) or _has_symlink_loop_at(abs_dir):
        raise CommandError(
            ERROR_SANDBOX_VIOLATION,
            f"Symlink 'output_dir' is forbidden: {output_dir!r}",
        )

    # Check every existing ancestor up to root is not a symlink escaping the artifacts jail
    probe = abs_dir
    while True:
        if os.path.islink(probe):
            raise CommandError(
                ERROR_SANDBOX_VIOLATION,
                f"Symlink ancestor in 'output_dir' is forbidden: {output_dir!r}",
            )
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent

    real_dir = os.path.realpath(abs_dir)
    trusted = _trusted_artifacts_roots()
    if not trusted or not any(_is_path_within(root, real_dir) for root in trusted):
        raise CommandError(
            ERROR_SANDBOX_VIOLATION,
            f"'output_dir' must stay inside artifacts directory: {output_dir!r}",
        )

    os.makedirs(real_dir, exist_ok=True)
    _assert_no_escaping_symlinks_in_dir(
        real_dir,
        real_dir,
        reject_all_symlinks=False,
        context="render_sequence output",
    )
    return real_dir


def _resolve_safe_sequence_frame_path(real_out_dir: str, fname: Any) -> str:
    """Defense-in-depth per-frame filename & path-jail confinement inside ``real_out_dir``."""
    _reject_blender_relative_path(real_out_dir, "render_sequence output_dir")
    _reject_blender_relative_path(fname, "render_sequence frame")
    if (
        not isinstance(fname, str)
        or not fname
        or not fname.strip()
        or fname in {".", ".."}
        or len(fname) > _MAX_SEQUENCE_FILENAME_LEN
        or os.path.basename(fname) != fname
        or _has_unsafe_filename_chars(fname)
        or not fname.lower().endswith(".png")
        or os.path.splitext(fname)[1].lower() != ".png"
    ):
        raise CommandError(
            ERROR_SANDBOX_VIOLATION,
            f"Unsafe per-frame filename in render_sequence: {fname!r}",
        )

    if os.path.islink(real_out_dir) or _has_symlink_loop_at(real_out_dir):
        raise CommandError(
            ERROR_SANDBOX_VIOLATION,
            f"Symlink output_dir forbidden in render_sequence frame: {real_out_dir!r}",
        )

    frame_path = os.path.join(real_out_dir, fname)
    if os.path.islink(frame_path) or _has_symlink_loop_at(frame_path):
        raise CommandError(
            ERROR_SANDBOX_VIOLATION,
            f"Symlink target forbidden in render_sequence frame: {frame_path!r}",
        )

    safe_path, _ = _assert_safe_output_path_pre_mkdir(
        frame_path,
        "render_sequence frame",
    )
    _reject_blender_relative_path(safe_path, "render_sequence frame")
    if os.path.islink(safe_path) or _has_symlink_loop_at(safe_path):
        raise CommandError(
            ERROR_SANDBOX_VIOLATION,
            f"Symlink target forbidden in render_sequence frame: {safe_path!r}",
        )

    real_frame = os.path.realpath(safe_path)
    trusted = _trusted_artifacts_roots()
    if (
        os.path.dirname(real_frame) != real_out_dir
        or real_frame == real_out_dir
        or not _is_path_within(real_out_dir, real_frame)
        or not trusted
        or not any(_is_path_within(root, real_frame) for root in trusted)
    ):
        raise CommandError(
            ERROR_SANDBOX_VIOLATION,
            f"render_sequence frame escapes output_dir: {safe_path!r}",
        )
    return safe_path


# ---------------------------------------------------------------------------
# Command Handlers (Lazy bpy Imports Inside Function Bodies ONLY)
# ---------------------------------------------------------------------------


def _cmd_build_elements_lab(params: dict[str, Any]) -> dict[str, Any]:
    """Build the full 4-station dark lab scene, VFX, lights, 26 cameras, compositor & timeline."""
    import bpy

    from . import build_base_lab_scene

    preset = params.get("preset", "full_lit")
    if not isinstance(preset, str) or preset not in VALID_PRESETS:
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"Invalid preset {preset!r}; expected one of {VALID_PRESETS}",
        )

    reset_scene = _strict_bool(params.get("reset_scene", True), "reset_scene")
    stations_override = _validate_stations_override(params.get("stations"))

    scene = bpy.context.scene
    manifest: dict[str, Any] = {}
    base_exists = bpy.data.objects.get("Bench_Top") is not None

    if reset_scene or not base_exists:
        manifest = build_base_lab_scene(
            scene=scene,
            reset=reset_scene,
            include_default_camera_and_lights=False,
        )
        vfx_info = build_vfx_and_lights(scene, manifest=manifest)
    else:
        vfx_missing = any(
            bpy.data.objects.get(name) is None
            for name in (
                "Argon_Plasma_Core",
                "Carbon_Flame_Cone",
                "Carbon_Flame_Plume",
                "Hydrogen_Flame_Vortex",
                "Hydrogen_Flame_Plume",
                "Neon_Plasma_Core",
            )
        )
        if vfx_missing:
            vfx_info = build_vfx_and_lights(scene, manifest=manifest)
        else:
            vfx_info = {
                "vfx_objects": [
                    name
                    for el in VALID_ELEMENTS
                    for name in STATION_METADATA[el]["vfx_objects"]
                    if bpy.data.objects.get(name) is not None
                ],
                "lights": [
                    o.name
                    for o in bpy.data.objects
                    if o.type == "LIGHT"
                ],
            }

    comp_info = setup_lab_compositor(
        scene,
        glare_enabled=True,
        glare_quality="High",
        fade_factor=0.0,
        persistent_data=True,
    )

    cameras_created = build_all_cameras(scene, animate_shots=(preset == "animated_20shot"))

    scene.render.fps = FPS
    scene.render.fps_base = 1.0
    scene.frame_start = FRAME_START
    scene.frame_end = FRAME_END

    animation_info: dict[str, Any] | None = None
    if preset == "animated_20shot":
        animation_info = apply_20shot_animation(scene)
        # Apply explicit station overrides if caller supplied any on top of animated preset
        if stations_override:
            cur_states = get_persisted_stations_state(scene)
            for el, cfg in stations_override.items():
                prev = cur_states.get(el, {})
                configure_station_internal(
                    scene,
                    element=el,
                    enabled=bool(cfg.get("enabled", prev.get("enabled", True))),
                    intensity=float(cfg.get("intensity", prev.get("intensity", 1.0))),
                    flame_turbulence=float(
                        cfg.get("flame_turbulence", prev.get("flame_turbulence") or 1.0)
                    ),
                    voltage_kv=float(cfg.get("voltage_kv", prev.get("voltage_kv") or 5.0)),
                    clear_animation=True,
                )
    else:
        clear_timeline_animation(scene)
        stations_map = apply_preset_states(scene, preset)
        for el, cfg in stations_override.items():
            prev = stations_map[el]
            configure_station_internal(
                scene,
                element=el,
                enabled=bool(cfg.get("enabled", prev["enabled"])),
                intensity=float(cfg.get("intensity", prev["intensity"])),
                flame_turbulence=float(
                    cfg.get("flame_turbulence", prev.get("flame_turbulence") or 1.0)
                ),
                voltage_kv=float(cfg.get("voltage_kv", prev.get("voltage_kv") or 5.0)),
                clear_animation=True,
            )
        scene.frame_set(FRAME_START)

    target_cam_name = _PRESET_DEFAULT_CAMERA.get(preset, "Cam_Hero_Wide")
    active_cam_obj = bpy.data.objects.get(target_cam_name)
    if active_cam_obj is not None and active_cam_obj.type == "CAMERA":
        scene.camera = active_cam_obj

    stations_final = get_persisted_stations_state(scene)
    collections_map = {
        col.name: sorted(o.name for o in col.objects)
        for col in bpy.data.collections
    }

    return {
        "built": True,
        "preset": preset,
        "reset_scene": reset_scene,
        "stations": stations_final,
        "collections": collections_map,
        "object_count": len(bpy.data.objects),
        "vfx_objects": list(vfx_info.get("vfx_objects", [])),
        "lights": list(vfx_info.get("lights", [])),
        "cameras": cameras_created,
        "active_camera": scene.camera.name if scene.camera is not None else None,
        "frame_start": int(scene.frame_start),
        "frame_end": int(scene.frame_end),
        "fps": int(scene.render.fps),
        "anchors": manifest.get("anchors", {}),
        "actuators": manifest.get("actuators", {}),
        "compositor": comp_info["compositor"],
        "animation": animation_info,
    }


def _cmd_configure_element_station(params: dict[str, Any]) -> dict[str, Any]:
    """Configure an elemental station's VFX, lights, and mechanical actuators."""
    import bpy

    element = params.get("element")
    if not isinstance(element, str) or element not in VALID_ELEMENTS:
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"Invalid element {element!r}; expected one of {VALID_ELEMENTS}",
        )

    if "enabled" not in params:
        raise CommandError(ERROR_INVALID_PARAMS, "'enabled' boolean parameter is required")
    enabled = _strict_bool(params["enabled"], "enabled")

    intensity = _strict_float(
        params.get("intensity", 1.0),
        "intensity",
        lo=INTENSITY_MIN,
        hi=INTENSITY_MAX,
    )
    flame_turbulence = _strict_float(
        params.get("flame_turbulence", 1.0),
        "flame_turbulence",
        lo=TURBULENCE_MIN,
        hi=TURBULENCE_MAX,
    )
    voltage_kv = _strict_float(
        params.get("voltage_kv", 5.0),
        "voltage_kv",
        lo=VOLTAGE_MIN,
        hi=VOLTAGE_MAX,
    )

    if (
        bpy.data.objects.get("Bench_Top") is None
        or bpy.data.objects.get(STATION_METADATA[element]["vfx_objects"][0]) is None
    ):
        raise CommandError(
            ERROR_INVALID_PARAMS,
            "Elements lab scene is not built yet; call build_elements_lab first",
        )

    scene = bpy.context.scene
    return configure_station_internal(
        scene,
        element=element,
        enabled=enabled,
        intensity=intensity,
        flame_turbulence=flame_turbulence,
        voltage_kv=voltage_kv,
        clear_animation=True,
    )


def _cmd_set_camera_view(params: dict[str, Any]) -> dict[str, Any]:
    """Activate a named/shot camera preset (26 presets, M1 focal lengths) or custom pose.

    All 26 canonical built-in ``Cam_*`` cameras remain strictly immutable:
    - Case A: Built-in preset with no overrides activates that ``Cam_*`` read-only.
    - Case B: Overrides on a built-in preset, or raw custom poses while a built-in
      ``Cam_*`` is active, route onto the dedicated ``MCP_Camera`` object.
    - Case C: Non-built-in cameras / bare M1 factory scenes preserve 100% M1 behavior.
    """
    import bpy
    from mathutils import Euler, Vector

    scene = bpy.context.scene
    preset = params.get("preset")
    location_raw = params.get("location")
    target_raw = params.get("target")
    lens_raw = params.get("lens_mm")
    dof_raw = params.get("dof_fstop")

    if preset is not None and not isinstance(preset, str):
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"'preset' must be a string, got {type(preset).__name__}",
        )

    loc_override = _strict_vec3(location_raw, "location") if location_raw is not None else None
    target_override = _strict_vec3(target_raw, "target") if target_raw is not None else None
    lens_override = (
        _strict_float(lens_raw, "lens_mm", lo=5.0, hi=500.0) if lens_raw is not None else None
    )
    dof_override = (
        _strict_float(dof_raw, "dof_fstop", lo=0.5, hi=64.0) if dof_raw is not None else None
    )
    has_override = any(
        v is not None for v in (loc_override, target_override, lens_override, dof_override)
    )

    existing_cam: Any | None = None
    if preset is not None:
        existing_cam = _find_lab_camera_object(bpy, preset)
        if existing_cam is None and preset not in CAMERA_PRESETS:
            raise CommandError(
                ERROR_INVALID_PARAMS,
                f"Unknown camera preset or object: {preset!r}",
            )

    # Case A: Built-in canonical Cam_* preset with NO overrides -> activate strictly read-only.
    if (
        existing_cam is not None
        and existing_cam.name in _BUILTIN_CAMERA_NAMES
        and not has_override
    ):
        scene.camera = existing_cam
        return {
            "camera": existing_cam.name,
            "camera_name": existing_cam.name,
            "preset": preset,
            "location": [round(float(v), 6) for v in existing_cam.location],
            "target": (
                list(NAMED_CAMERA_PRESETS[preset]["target"])
                if preset in NAMED_CAMERA_PRESETS
                else None
            ),
            "rotation_euler": [round(float(v), 6) for v in existing_cam.rotation_euler],
            "lens_mm": float(existing_cam.data.lens),
            "dof_enabled": bool(existing_cam.data.dof.use_dof),
            "dof_fstop": (
                float(existing_cam.data.dof.aperture_fstop)
                if existing_cam.data.dof.use_dof
                else None
            ),
        }

    use_mcp_camera = False
    target_cam: Any | None = None
    eff_loc: tuple[float, float, float] | None = None
    eff_target: tuple[float, float, float] | None = None
    base_rot: tuple[float, float, float] | None = None
    base_focus_dist: float | None = None
    eff_lens: float = DEFAULT_RAW_LENS_MM
    eff_fstop: float | None = None
    preset_disables_dof: bool = False

    if existing_cam is not None and existing_cam.name in _BUILTIN_CAMERA_NAMES:
        # Case B1: Built-in Cam_* preset WITH explicit overrides -> seed onto MCP_Camera.
        use_mcp_camera = True
        if preset in CAMERA_PRESETS:
            spec = CAMERA_PRESETS[preset]
            eff_loc = tuple(float(v) for v in spec["location"])
            eff_target = tuple(float(v) for v in spec["target"])
            eff_lens = float(spec["lens_mm"])
            eff_fstop = spec["dof_fstop"]
            preset_disables_dof = eff_fstop is None
        else:
            eff_loc = tuple(float(v) for v in existing_cam.location)
            base_rot = tuple(float(v) for v in existing_cam.rotation_euler)
            eff_lens = float(existing_cam.data.lens)
            if existing_cam.data.dof.use_dof:
                eff_fstop = float(existing_cam.data.dof.aperture_fstop)
                base_focus_dist = float(existing_cam.data.dof.focus_distance)
                preset_disables_dof = False
            else:
                eff_fstop = None
                preset_disables_dof = True
    elif existing_cam is not None:
        # Case C1: Non-built-in existing camera ("Camera", "MCP_Camera", custom camera).
        target_cam = existing_cam
        eff_lens = float(existing_cam.data.lens)
        eff_fstop = (
            float(existing_cam.data.dof.aperture_fstop) if existing_cam.data.dof.use_dof else None
        )
    elif preset is not None:
        # Unbuilt M1 bare scene or missing built-in object for a valid preset name.
        spec = CAMERA_PRESETS[preset]
        eff_loc = tuple(float(v) for v in spec["location"])
        eff_target = tuple(float(v) for v in spec["target"])
        eff_lens = float(spec["lens_mm"])
        eff_fstop = spec["dof_fstop"]
        preset_disables_dof = eff_fstop is None
        active = scene.camera if (scene.camera is not None and scene.camera.type == "CAMERA") else None
        if active is not None and active.name not in _BUILTIN_CAMERA_NAMES:
            target_cam = active
        else:
            use_mcp_camera = True
    else:
        # Raw custom pose (preset is None).
        active = scene.camera if (scene.camera is not None and scene.camera.type == "CAMERA") else None
        if active is not None and active.name in _BUILTIN_CAMERA_NAMES:
            # Case B2: Active camera is a built-in Cam_* -> NEVER mutate it; route to MCP_Camera.
            if not has_override:
                return {
                    "camera": active.name,
                    "camera_name": active.name,
                    "preset": None,
                    "location": [round(float(v), 6) for v in active.location],
                    "target": None,
                    "rotation_euler": [round(float(v), 6) for v in active.rotation_euler],
                    "lens_mm": float(active.data.lens),
                    "dof_enabled": bool(active.data.dof.use_dof),
                    "dof_fstop": (
                        float(active.data.dof.aperture_fstop)
                        if active.data.dof.use_dof
                        else None
                    ),
                }
            use_mcp_camera = True
            if loc_override is None:
                eff_loc = tuple(float(v) for v in active.location)
            if target_override is None:
                base_rot = tuple(float(v) for v in active.rotation_euler)
            if loc_override is not None or target_override is not None:
                preset_disables_dof = True
            elif active.data.dof.use_dof:
                eff_fstop = float(active.data.dof.aperture_fstop)
                base_focus_dist = float(active.data.dof.focus_distance)
            else:
                preset_disables_dof = True
        elif active is not None:
            # Case C2: Bare M1 scene or already targeting non-built-in camera.
            target_cam = active
        else:
            use_mcp_camera = True

    if loc_override is not None:
        eff_loc = loc_override
    if target_override is not None:
        eff_target = target_override
        base_rot = None
    if lens_override is not None:
        eff_lens = lens_override
    if dof_override is not None:
        eff_fstop = dof_override
        preset_disables_dof = False

    # Validate non-degenerate look vector BEFORE creating or mutating any camera object.
    if eff_loc is not None:
        final_loc = Vector(eff_loc)
    elif target_cam is not None:
        final_loc = Vector(target_cam.location)
    else:
        existing_mcp = bpy.data.objects.get("MCP_Camera")
        if existing_mcp is not None and existing_mcp.type == "CAMERA":
            final_loc = Vector(existing_mcp.location)
        else:
            final_loc = Vector((0.0, 0.0, 0.0))

    focus_dist: float | None = base_focus_dist
    new_rot = None
    if eff_target is not None:
        direction = Vector(eff_target) - final_loc
        if direction.length < 1e-6:
            raise CommandError(
                ERROR_INVALID_PARAMS,
                "Camera 'location' and 'target' must not be identical",
            )
        new_rot = direction.to_track_quat("-Z", "Y").to_euler()
        focus_dist = float(direction.length)
    elif base_rot is not None:
        new_rot = Euler(base_rot)

    cam = _get_or_create_mcp_camera(bpy, scene) if use_mcp_camera else target_cam
    assert cam is not None

    if eff_loc is not None:
        cam.location = final_loc
    if new_rot is not None:
        cam.rotation_euler = new_rot

    cam.data.lens = float(eff_lens)
    if eff_fstop is not None:
        cam.data.dof.use_dof = True
        cam.data.dof.aperture_fstop = float(eff_fstop)
        if focus_dist is not None:
            cam.data.dof.focus_distance = focus_dist
    elif preset_disables_dof:
        cam.data.dof.use_dof = False
    elif focus_dist is not None and cam.data.dof.use_dof:
        cam.data.dof.focus_distance = focus_dist

    scene.camera = cam
    return {
        "camera": cam.name,
        "camera_name": cam.name,
        "preset": preset,
        "location": [round(float(v), 6) for v in cam.location],
        "target": list(eff_target) if eff_target is not None else None,
        "rotation_euler": [round(float(v), 6) for v in cam.rotation_euler],
        "lens_mm": float(cam.data.lens),
        "dof_enabled": bool(cam.data.dof.use_dof),
        "dof_fstop": float(cam.data.dof.aperture_fstop) if cam.data.dof.use_dof else None,
    }


def _configure_cycles_for_m3_render(
    bpy_mod: Any,
    scene: Any,
    *,
    samples: int,
    adaptive_threshold: float,
    denoise_req: bool,
    is_final: bool,
    params: dict[str, Any],
) -> tuple[bool, str]:
    """Configure optimized Blender 5.2 Cycles CPU + OIDN settings; returns (denoise_used, glare_quality)."""
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = float(adaptive_threshold)
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False
    scene.cycles.blur_glossy = 1.0
    if hasattr(scene.cycles, "use_light_tree"):
        scene.cycles.use_light_tree = False
    if hasattr(scene.cycles, "volume_biased"):
        scene.cycles.volume_biased = True

    # Choose optimal bounce, volume step-rate & OIDN profile per workload
    if hasattr(scene.cycles, "use_animated_seed"):
        scene.cycles.use_animated_seed = False

    if is_final:
        scene.cycles.max_bounces = int(params.get("max_bounces", 8))
        scene.cycles.diffuse_bounces = 3
        scene.cycles.glossy_bounces = 4
        scene.cycles.transmission_bounces = 8
        scene.cycles.transparent_max_bounces = 8
        scene.cycles.volume_bounces = int(params.get("volume_bounces", 1))
        if hasattr(scene.cycles, "volume_step_rate"):
            scene.cycles.volume_step_rate = float(params.get("volume_step_rate", 0.70))
        if hasattr(scene.cycles, "volume_max_steps"):
            scene.cycles.volume_max_steps = int(params.get("volume_max_steps", 64))
        scene.cycles.sample_clamp_indirect = 8.0
        if hasattr(scene.cycles, "use_fast_gi"):
            scene.cycles.use_fast_gi = False
        oidn_quality = str(params.get("oidn_quality", "HIGH"))
        oidn_prefilter = str(params.get("oidn_prefilter", "ACCURATE"))
        glare_quality = str(params.get("glare_quality", "High"))
    elif samples <= 6:
        # Fast genuine Cycles CPU film/preview profile (emissive volumes remain crisp with 0 multi-scatter)
        scene.cycles.max_bounces = int(params.get("max_bounces", 3))
        scene.cycles.diffuse_bounces = 1
        scene.cycles.glossy_bounces = 2
        scene.cycles.transmission_bounces = 6
        scene.cycles.transparent_max_bounces = 8
        scene.cycles.volume_bounces = int(params.get("volume_bounces", 0))
        if hasattr(scene.cycles, "volume_step_rate"):
            scene.cycles.volume_step_rate = float(params.get("volume_step_rate", 2.0))
        if hasattr(scene.cycles, "volume_max_steps"):
            scene.cycles.volume_max_steps = int(params.get("volume_max_steps", 24))
        scene.cycles.sample_clamp_indirect = 6.0
        if hasattr(scene.cycles, "use_fast_gi"):
            scene.cycles.use_fast_gi = bool(params.get("use_fast_gi", True))
        if hasattr(scene.cycles, "ao_bounces"):
            scene.cycles.ao_bounces = 1
        if hasattr(scene.cycles, "ao_bounces_render"):
            scene.cycles.ao_bounces_render = 1
        oidn_quality = str(params.get("oidn_quality", "FAST"))
        oidn_prefilter = str(params.get("oidn_prefilter", "FAST"))
        glare_quality = str(params.get("glare_quality", "Low"))
    else:
        # Interactive preview profile
        scene.cycles.max_bounces = int(params.get("max_bounces", 6))
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 3
        scene.cycles.transmission_bounces = 6
        scene.cycles.transparent_max_bounces = 8
        scene.cycles.volume_bounces = int(params.get("volume_bounces", 0))
        if hasattr(scene.cycles, "volume_step_rate"):
            scene.cycles.volume_step_rate = float(params.get("volume_step_rate", 1.35))
        if hasattr(scene.cycles, "volume_max_steps"):
            scene.cycles.volume_max_steps = int(params.get("volume_max_steps", 36))
        scene.cycles.sample_clamp_indirect = 8.0
        if hasattr(scene.cycles, "use_fast_gi"):
            scene.cycles.use_fast_gi = False
        oidn_quality = str(params.get("oidn_quality", "FAST"))
        oidn_prefilter = str(params.get("oidn_prefilter", "FAST"))
        glare_quality = str(params.get("glare_quality", "Medium"))

    denoise_used = False
    if denoise_req and _oidn_available(bpy_mod):
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        if hasattr(scene.cycles, "denoising_input_passes"):
            scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        if hasattr(scene.cycles, "denoising_quality"):
            try:
                scene.cycles.denoising_quality = oidn_quality
            except (TypeError, ValueError):
                pass
        if hasattr(scene.cycles, "denoising_prefilter"):
            try:
                scene.cycles.denoising_prefilter = oidn_prefilter
            except (TypeError, ValueError):
                pass
        denoise_used = True
    else:
        scene.cycles.use_denoising = False

    return denoise_used, glare_quality


def _render_still_m3(
    params: dict[str, Any],
    *,
    is_final: bool,
    default_width: int,
    default_height: int,
    default_samples: int,
    default_adaptive_threshold: float,
    default_glare_quality: str,
) -> dict[str, Any]:
    """Render a still preserving M3's ``LabCompositor`` (Fog Glow + FadeToBlack) AND M1 security."""
    render_ctx = "render_final" if is_final else "render_preview"
    raw_output_path = params.get("output_path")
    _reject_blender_relative_path(raw_output_path, render_ctx)
    if isinstance(raw_output_path, str) and raw_output_path.strip():
        _reject_blender_relative_path(os.path.abspath(raw_output_path), render_ctx)

    import bpy

    scene = bpy.context.scene

    # If M3's LabCompositor is NOT active (100% of M1 tests!), delegate directly to M1's exact handler.
    if not is_lab_compositor_active(scene):
        cam_param = params.get("camera")
        frame_param = params.get("frame")
        has_explicit_camera = (
            bool(cam_param.strip()) if isinstance(cam_param, str) else cam_param is not None
        )
        suppress_markers = has_explicit_camera or (frame_param is None)
        marker_ctx = (
            _suppress_timeline_marker_cameras(scene)
            if suppress_markers
            else contextlib.nullcontext()
        )
        m1_fn = _m1_render_final if is_final else _m1_render_preview

        if isinstance(cam_param, str):
            resolved_cam = _find_lab_camera_object(bpy, cam_param)
            if resolved_cam is not None:
                is_builtin_or_preset = (
                    resolved_cam.name in _BUILTIN_CAMERA_NAMES
                    or cam_param in CAMERA_PRESETS
                    or (scene.camera is not None and scene.camera.name in _BUILTIN_CAMERA_NAMES)
                )
                need_patch = _find_camera_object(bpy, cam_param) is None
                if need_patch or is_builtin_or_preset:
                    orig_camera = scene.camera
                    patched = dict(params) if need_patch else params
                    if need_patch:
                        patched["camera"] = resolved_cam.name
                    try:
                        with marker_ctx:
                            return m1_fn(patched)
                    finally:
                        if orig_camera is not None:
                            scene.camera = orig_camera
            elif cam_param in SHOT_SPECS_BY_ID:
                orig_camera = scene.camera
                try:
                    temp_cam = _get_or_create_mcp_camera(bpy, scene)
                    _configure_camera_from_spec(temp_cam, CAMERA_PRESETS[cam_param])
                    patched = dict(params)
                    patched["camera"] = temp_cam.name
                    with marker_ctx:
                        return m1_fn(patched)
                finally:
                    if orig_camera is not None:
                        scene.camera = orig_camera
        with marker_ctx:
            return m1_fn(params)

    t0 = time.monotonic()

    engine = str(params.get("engine", "CYCLES"))
    if is_final:
        engine = "CYCLES"
    if engine == "BLENDER_EEVEE_NEXT":
        raise CommandError(
            ERROR_INVALID_PARAMS,
            "BLENDER_EEVEE_NEXT was removed in Blender 5.0; use 'BLENDER_EEVEE' or 'CYCLES'",
        )
    if engine not in _VALID_ENGINES:
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"Unsupported render engine {engine!r}; expected one of {sorted(_VALID_ENGINES)}",
        )

    output_path = params.get("output_path")
    if not isinstance(output_path, str) or not output_path.strip():
        raise CommandError(ERROR_INVALID_PARAMS, "'output_path' must be provided")
    output_path, output_dir = _assert_safe_output_path_pre_mkdir(output_path, "render output")
    _reject_blender_relative_path(output_path, "render output")
    _reject_blender_relative_path(output_dir, "render output directory")
    os.makedirs(output_dir, exist_ok=True)
    real_output_dir = os.path.realpath(output_dir)
    _assert_no_escaping_symlinks_in_dir(
        real_output_dir,
        real_output_dir,
        reject_all_symlinks=False,
        context="render output",
    )
    if not output_path.lower().endswith(".png"):
        png_out = f"{output_path}.png"
        if (
            os.path.islink(png_out)
            or _has_symlink_loop_at(png_out)
            or os.path.dirname(os.path.realpath(png_out)) != real_output_dir
        ):
            raise CommandError(
                ERROR_SANDBOX_VIOLATION,
                f"Render output path escapes target directory via file extension: {png_out!r}",
            )

    width = _strict_int(params.get("width", default_width), "width", lo=16, hi=8192)
    height = _strict_int(params.get("height", default_height), "height", lo=16, hi=8192)
    samples = _strict_int(params.get("samples", default_samples), "samples", lo=1, hi=4096)

    frame_raw = params.get("frame")
    frame_int: int | None = None
    if frame_raw is not None:
        frame_int = _strict_int(frame_raw, "frame", lo=0, hi=100_000)

    _assert_no_forbidden_compositor_output_nodes(bpy)

    rendered_camera_name: str | None = None
    with _guard_simulation_disk_caches(bpy):
        saved_flags: list[tuple[Any, str, Any]] = []
        orig_camera: Any | None = None
        restore_camera = False
        scenes_to_guard = list(getattr(bpy.data, "scenes", ()))
        if scene not in scenes_to_guard:
            scenes_to_guard.append(scene)
        try:
            for sc in scenes_to_guard:
                sc_render = getattr(sc, "render", None)
                if sc_render is not None:
                    for flag in _RENDER_DISABLE_FLAGS:
                        if hasattr(sc_render, flag):
                            saved_flags.append((sc_render, flag, getattr(sc_render, flag)))
                            setattr(sc_render, flag, False)
                    img_settings = getattr(sc_render, "image_settings", None)
                    if img_settings is not None and hasattr(img_settings, "use_preview"):
                        saved_flags.append(
                            (img_settings, "use_preview", getattr(img_settings, "use_preview"))
                        )
                        img_settings.use_preview = False
                sc_cycles = getattr(sc, "cycles", None)
                if sc_cycles is not None:
                    for flag in ("use_texture_cache", "use_auto_generate_texture_cache"):
                        if hasattr(sc_cycles, flag):
                            saved_flags.append((sc_cycles, flag, getattr(sc_cycles, flag)))
                            setattr(sc_cycles, flag, False)
            for flag in ("use_file_extension", "use_overwrite"):
                if hasattr(scene.render, flag):
                    saved_flags.append((scene.render, flag, getattr(scene.render, flag)))
                    setattr(scene.render, flag, True)

            camera_param = params.get("camera")
            target_cam: Any | None = None
            if camera_param is not None:
                if not isinstance(camera_param, str) or not camera_param.strip():
                    raise CommandError(
                        ERROR_INVALID_PARAMS,
                        f"Invalid camera parameter: {camera_param!r}",
                    )
                target_cam = _find_lab_camera_object(bpy, camera_param)
                if target_cam is None and camera_param not in CAMERA_PRESETS:
                    raise CommandError(
                        ERROR_INVALID_PARAMS,
                        f"Camera not found: {camera_param!r}",
                    )

            # CRITICAL: Call frame_set FIRST so timeline_markers switch scene.camera,
            # then let an explicit camera parameter override temporarily without mutating cameras!
            if frame_int is not None:
                scene.frame_set(frame_int)

            if camera_param is not None:
                if target_cam is not None:
                    if scene.camera is not target_cam:
                        orig_camera = scene.camera
                        restore_camera = True
                        scene.camera = target_cam
                else:
                    orig_camera = scene.camera
                    restore_camera = True
                    temp_cam = _get_or_create_mcp_camera(bpy, scene)
                    _configure_camera_from_spec(temp_cam, CAMERA_PRESETS[camera_param])
                    scene.camera = temp_cam
            elif scene.camera is None:
                hw_cam = _find_lab_camera_object(bpy, "hero_wide")
                if hw_cam is not None:
                    scene.camera = hw_cam
                else:
                    _cmd_set_camera_view({"preset": "hero_wide"})

            rendered_camera_name = scene.camera.name if scene.camera is not None else None

            scene.render.engine = engine
            scene.render.resolution_x = width
            scene.render.resolution_y = height
            scene.render.resolution_percentage = 100
            scene.render.use_persistent_data = True
            scene.render.dither_intensity = 0.0
            if hasattr(scene.render.image_settings, "media_type"):
                scene.render.image_settings.media_type = "IMAGE"
            scene.render.image_settings.file_format = "PNG"
            scene.render.image_settings.color_mode = "RGBA"
            if hasattr(scene.render.image_settings, "use_preview"):
                scene.render.image_settings.use_preview = False

            denoise_req = bool(params.get("denoise", True))
            denoise_used = False
            eff_glare_quality = default_glare_quality
            if engine == "CYCLES":
                denoise_used, eff_glare_quality = _configure_cycles_for_m3_render(
                    bpy,
                    scene,
                    samples=samples,
                    adaptive_threshold=float(
                        params.get("adaptive_threshold", default_adaptive_threshold)
                    ),
                    denoise_req=denoise_req,
                    is_final=is_final,
                    params=params,
                )

            configure_color_management(scene)

            glare_req = bool(params.get("glare", True))
            glare_used = set_glare_state(
                scene,
                enabled=glare_req,
                quality=eff_glare_quality,
            )

            _assert_no_forbidden_compositor_output_nodes(bpy)
            scene.render.filepath = output_path

            render_kwargs: dict[str, Any] = {
                "animation": False,
                "write_still": True,
            }
            try:
                render_props = bpy.ops.render.render.get_rna_type().properties
            except Exception:
                render_props = ()
            if "use_viewport" in render_props:
                render_kwargs["use_viewport"] = False
            if "use_sequencer_scene" in render_props:
                render_kwargs["use_sequencer_scene"] = False
            with _suppress_timeline_marker_cameras(scene):
                bpy.ops.render.render(**render_kwargs)
        finally:
            if restore_camera:
                try:
                    scene.camera = orig_camera
                except Exception:
                    pass
            for target_obj, attr_name, prev_val in reversed(saved_flags):
                try:
                    setattr(target_obj, attr_name, prev_val)
                except Exception:
                    pass

    if not os.path.isfile(output_path):
        raise CommandError(
            ERROR_EXECUTION_ERROR,
            f"Render finished without writing output file: {output_path}",
        )

    duration_ms = int((time.monotonic() - t0) * 1000)
    return {
        "output_path": output_path,
        "camera": rendered_camera_name,
        "frame": int(scene.frame_current),
        "width": width,
        "height": height,
        "samples": samples,
        "engine": engine,
        "view_transform": str(scene.view_settings.view_transform),
        "look": str(scene.view_settings.look),
        "denoise_used": denoise_used,
        "glare_used": glare_used,
        "glare": glare_used,
        "compositor": COMPOSITOR_NAME,
        "bytes": os.path.getsize(output_path),
        "sha256": _sha256_file(output_path),
        "duration_ms": duration_ms,
    }


def _cmd_render_preview_m3(params: dict[str, Any]) -> dict[str, Any]:
    return _render_still_m3(
        params,
        is_final=False,
        default_width=640,
        default_height=360,
        default_samples=24,
        default_adaptive_threshold=0.03,
        default_glare_quality="Medium",
    )


def _cmd_render_final_m3(params: dict[str, Any]) -> dict[str, Any]:
    return _render_still_m3(
        params,
        is_final=True,
        default_width=1280,
        default_height=720,
        default_samples=64,
        default_adaptive_threshold=0.020,
        default_glare_quality="High",
    )


def _cmd_export_scene_m3(params: dict[str, Any]) -> dict[str, Any]:
    """Export scene with M1 guardrails, swapping Cycles volumes to glTF HDR proxies for GLB/glTF."""
    raw_output_path = params.get("output_path")
    _reject_blender_relative_path(raw_output_path, "export_scene")
    if isinstance(raw_output_path, str) and raw_output_path.strip():
        _reject_blender_relative_path(os.path.abspath(raw_output_path), "export_scene")

    fmt = str(params.get("format", "")).lower().lstrip(".")
    if fmt in ("glb", "gltf"):
        import bpy

        has_vol_mats = any(
            bpy.data.materials.get(mname) is not None
            for mname in ("Mat_VFX_Argon_Core", "Mat_VFX_Carbon_Plume_Core", "Mat_VFX_Neon_Core")
        )
        if has_vol_mats:
            with temporary_gltf_vfx_proxies(bpy):
                return _m1_export_scene(params)
    return _m1_export_scene(params)


def _cmd_render_sequence(params: dict[str, Any]) -> dict[str, Any]:
    """Bridge-only sequence renderer with full M1 path-jail, physics-guard & persistent BVH."""
    import bpy

    t0 = time.monotonic()

    frame_start = _strict_int(params.get("frame_start", 0), "frame_start", lo=0, hi=10_000)
    frame_end = _strict_int(params.get("frame_end", 714), "frame_end", lo=frame_start, hi=10_000)
    step = _strict_int(params.get("step", 1), "step", lo=1, hi=1_000)

    width = _strict_int(params.get("width", 640), "width", lo=16, hi=8192)
    height = _strict_int(params.get("height", 360), "height", lo=16, hi=8192)
    samples = _strict_int(params.get("samples", 4), "samples", lo=1, hi=4096)

    engine = str(params.get("engine", "CYCLES"))
    if engine == "BLENDER_EEVEE_NEXT":
        raise CommandError(
            ERROR_INVALID_PARAMS,
            "BLENDER_EEVEE_NEXT was removed in Blender 5.0; use 'BLENDER_EEVEE' or 'CYCLES'",
        )
    if engine not in _VALID_ENGINES:
        raise CommandError(
            ERROR_INVALID_PARAMS,
            f"Unsupported render engine {engine!r}; expected one of {sorted(_VALID_ENGINES)}",
        )

    pattern = _validate_sequence_filename_pattern(
        params.get("filename_pattern", "frame_{frame:04d}.png"),
        frame_start,
        frame_end=frame_end,
    )

    denoise_req = _strict_bool(params.get("denoise", True), "denoise")
    glare_req = _strict_bool(params.get("glare", True), "glare")
    adaptive_threshold = _strict_float(
        params.get("adaptive_threshold", 0.03),
        "adaptive_threshold",
        lo=0.0,
        hi=1.0,
    )

    camera_param = params.get("camera")
    if camera_param is not None:
        if not isinstance(camera_param, str) or not camera_param.strip():
            raise CommandError(
                ERROR_INVALID_PARAMS,
                f"Invalid camera parameter: {camera_param!r}",
            )
        if (
            _find_lab_camera_object(bpy, camera_param) is None
            and camera_param not in CAMERA_PRESETS
        ):
            raise CommandError(
                ERROR_INVALID_PARAMS,
                f"Camera not found: {camera_param!r}",
            )

    # Validate output_dir path jail & create dir ONLY AFTER all parameter validations pass.
    real_out_dir = _assert_safe_sequence_output_dir(params.get("output_dir"))

    scene = bpy.context.scene
    _assert_no_forbidden_compositor_output_nodes(bpy)

    files_written: list[str] = []
    with _guard_simulation_disk_caches(bpy):
        saved_flags: list[tuple[Any, str, Any]] = []
        orig_camera = scene.camera
        restore_camera = camera_param is not None
        scenes_to_guard = list(getattr(bpy.data, "scenes", ()))
        if scene not in scenes_to_guard:
            scenes_to_guard.append(scene)
        try:
            for sc in scenes_to_guard:
                sc_render = getattr(sc, "render", None)
                if sc_render is not None:
                    for flag in _RENDER_DISABLE_FLAGS:
                        if hasattr(sc_render, flag):
                            saved_flags.append((sc_render, flag, getattr(sc_render, flag)))
                            setattr(sc_render, flag, False)
                    img_settings = getattr(sc_render, "image_settings", None)
                    if img_settings is not None and hasattr(img_settings, "use_preview"):
                        saved_flags.append(
                            (img_settings, "use_preview", getattr(img_settings, "use_preview"))
                        )
                        img_settings.use_preview = False
                sc_cycles = getattr(sc, "cycles", None)
                if sc_cycles is not None:
                    for flag in ("use_texture_cache", "use_auto_generate_texture_cache"):
                        if hasattr(sc_cycles, flag):
                            saved_flags.append((sc_cycles, flag, getattr(sc_cycles, flag)))
                            setattr(sc_cycles, flag, False)
            for flag in ("use_file_extension", "use_overwrite"):
                if hasattr(scene.render, flag):
                    saved_flags.append((scene.render, flag, getattr(scene.render, flag)))
                    setattr(scene.render, flag, True)

            scene.render.engine = engine
            scene.render.resolution_x = width
            scene.render.resolution_y = height
            scene.render.resolution_percentage = 100
            scene.render.use_persistent_data = True
            scene.render.dither_intensity = 0.0
            if hasattr(scene.render.image_settings, "media_type"):
                scene.render.image_settings.media_type = "IMAGE"
            scene.render.image_settings.file_format = "PNG"
            scene.render.image_settings.color_mode = "RGBA"
            if hasattr(scene.render.image_settings, "use_preview"):
                scene.render.image_settings.use_preview = False

            eff_glare_quality = "Low"
            if engine == "CYCLES":
                _denoise_used, eff_glare_quality = _configure_cycles_for_m3_render(
                    bpy,
                    scene,
                    samples=samples,
                    adaptive_threshold=adaptive_threshold,
                    denoise_req=denoise_req,
                    is_final=False,
                    params=params,
                )

            configure_color_management(scene)
            if is_lab_compositor_active(scene):
                set_glare_state(scene, enabled=glare_req, quality=eff_glare_quality)
            else:
                setup_lab_compositor(
                    scene,
                    glare_enabled=glare_req,
                    glare_quality=eff_glare_quality,
                    persistent_data=True,
                )

            resolved_seq_cam: Any | None = None
            if camera_param is not None:
                resolved_seq_cam = _find_lab_camera_object(bpy, camera_param)
                if resolved_seq_cam is None:
                    resolved_seq_cam = _get_or_create_mcp_camera(bpy, scene)
                    _configure_camera_from_spec(resolved_seq_cam, CAMERA_PRESETS[camera_param])

            render_kwargs: dict[str, Any] = {"animation": False, "write_still": True}
            try:
                render_props = bpy.ops.render.render.get_rna_type().properties
            except Exception:
                render_props = ()
            if "use_viewport" in render_props:
                render_kwargs["use_viewport"] = False
            if "use_sequencer_scene" in render_props:
                render_kwargs["use_sequencer_scene"] = False

            marker_ctx = (
                _suppress_timeline_marker_cameras(scene)
                if resolved_seq_cam is not None
                else contextlib.nullcontext()
            )
            with marker_ctx:
                for frame in range(frame_start, frame_end + 1, step):
                    fname = pattern.format(frame=frame)
                    safe_path = _resolve_safe_sequence_frame_path(real_out_dir, fname)
                    scene.frame_set(frame)
                    if resolved_seq_cam is not None:
                        scene.camera = resolved_seq_cam
                    elif scene.camera is None:
                        hw_cam = _find_lab_camera_object(bpy, "hero_wide")
                        if hw_cam is not None:
                            scene.camera = hw_cam
                        else:
                            _cmd_set_camera_view({"preset": "hero_wide"})

                    _assert_no_forbidden_compositor_output_nodes(bpy)
                    scene.render.filepath = safe_path
                    bpy.ops.render.render(**render_kwargs)
                    if not os.path.isfile(safe_path):
                        raise CommandError(
                            ERROR_EXECUTION_ERROR,
                            f"Sequence frame failed to write: {safe_path}",
                        )
                    files_written.append(safe_path)
        finally:
            if restore_camera:
                try:
                    scene.camera = orig_camera
                except Exception:
                    pass
            for target_obj, attr_name, prev_val in reversed(saved_flags):
                try:
                    setattr(target_obj, attr_name, prev_val)
                except Exception:
                    pass

    return {
        "output_dir": real_out_dir,
        "frame_start": frame_start,
        "frame_end": frame_end,
        "step": step,
        "frames_rendered": len(files_written),
        "files": files_written,
        "engine": engine,
        "width": width,
        "height": height,
        "samples": samples,
        "duration_ms": int((time.monotonic() - t0) * 1000),
    }


# ---------------------------------------------------------------------------
# Plugin Entrypoint Invoked by blender_addon/command_registry.py
# ---------------------------------------------------------------------------


def register_commands(registry: CommandRegistry) -> None:
    """Register all M3 laboratory scene, camera, render & export handlers into ``registry``.

    Guaranteed 100% lazy-``bpy`` safe (zero Blender API access at registration time).
    """
    registry.register("build_elements_lab", _cmd_build_elements_lab, overwrite=True)
    registry.register("configure_element_station", _cmd_configure_element_station, overwrite=True)
    registry.register("set_camera_view", _cmd_set_camera_view, overwrite=True)
    registry.register("render_preview", _cmd_render_preview_m3, overwrite=True)
    registry.register("render_final", _cmd_render_final_m3, overwrite=True)
    registry.register("export_scene", _cmd_export_scene_m3, overwrite=True)
    registry.register("render_sequence", _cmd_render_sequence, overwrite=True)
