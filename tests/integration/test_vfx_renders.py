"""Milestone M3 Integration Tests — VFX, Compositor, 20-Shot Animation, End Card, Audio & Deliverables.

Covers Features F13-F19 with genuine live headless Blender 5.2.5 LTS + official MCP v2 stdio client
execution (ephemeral loopback 127.0.0.1:0, stdin=DEVNULL) and canonical artifact verification.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import warnings
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
RENDERS_DIR = ARTIFACTS_DIR / "renders"

CANONICAL_HERO_STILLS: tuple[str, ...] = (
    "hero_S02_argon_psu.png",
    "hero_S04_argon_reveal.png",
    "hero_S08_carbon_flame.png",
    "hero_S12_hydrogen_burner.png",
    "hero_S14_triptych_unlit_neon.png",
    "hero_S16_neon_psu.png",
    "hero_S18_neon_reveal.png",
    "hero_S19_hero_wide.png",
    "hero_S20_end_card.png",
)


def _resolve_blender_bin() -> str:
    env_b = os.environ.get("BLENDER_BIN")
    if env_b and os.path.isfile(env_b):
        return env_b
    which_b = shutil.which("blender")
    if which_b:
        return which_b
    return "/usr/local/bin/blender"


def _parse_glb_json(glb_path: Path) -> dict[str, Any]:
    raw = glb_path.read_bytes()
    assert len(raw) >= 20, f"GLB too small: {len(raw)} bytes"
    magic, version, total_len = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"glTF", f"Invalid GLB magic: {magic!r}"
    assert version == 2, f"Expected glTF 2.0, got v{version}"
    assert total_len == len(raw)
    chunk_len, chunk_type = struct.unpack_from("<I4s", raw, 12)
    assert chunk_type == b"JSON", f"Expected JSON first chunk, got {chunk_type!r}"
    return json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))


def _rgb_mad(path_a: Path, path_b: Path) -> float:
    """Mean Absolute Difference on uint8 RGB [0..255] arrays between two rendered PNGs."""
    with Image.open(path_a) as img_a, Image.open(path_b) as img_b:
        arr_a = np.asarray(img_a.convert("RGB"), dtype=np.float32)
        arr_b = np.asarray(img_b.convert("RGB"), dtype=np.float32)
    assert arr_a.shape == arr_b.shape, f"Shape mismatch: {arr_a.shape} vs {arr_b.shape}"
    return float(np.abs(arr_a - arr_b).mean())


def _mp4_top_level_atoms(mp4_path: Path) -> list[str]:
    atoms: list[str] = []
    size = mp4_path.stat().st_size
    with mp4_path.open("rb") as fh:
        pos = 0
        while pos + 8 <= size:
            fh.seek(pos)
            hdr = fh.read(8)
            if len(hdr) < 8:
                break
            box_size, box_type = struct.unpack(">I4s", hdr)
            atoms.append(box_type.decode("latin-1"))
            if box_size == 1:
                ext = fh.read(8)
                box_size = struct.unpack(">Q", ext)[0]
            elif box_size == 0:
                break
            if box_size < 8:
                break
            pos += box_size
    return atoms


# ---------------------------------------------------------------------------
# 1. Host Pure-Python & Lazy-bpy Gate Tests
# ---------------------------------------------------------------------------


def test_host_lazy_bpy_gate_and_plugin_registration() -> None:
    """Importing every scene_builder module + create_default_registry must never import bpy."""
    import importlib

    for mod_name in (
        "scene_builder",
        "scene_builder.config",
        "scene_builder.textures",
        "scene_builder.materials",
        "scene_builder.bench",
        "scene_builder.bunsen_burner",
        "scene_builder.discharge_tube",
        "scene_builder.power_supply",
        "scene_builder.compositor",
        "scene_builder.vfx",
        "scene_builder.animation",
        "scene_builder.end_card",
        "scene_builder.audio_synth",
        "scene_builder.assemble",
    ):
        importlib.import_module(mod_name)

    from blender_addon.command_registry import create_default_registry

    reg = create_default_registry()
    assert "bpy" not in sys.modules
    assert "bmesh" not in sys.modules
    assert "mathutils" not in sys.modules
    for cmd in (
        "build_elements_lab",
        "configure_element_station",
        "set_camera_view",
        "render_preview",
        "render_final",
        "export_scene",
        "render_sequence",
    ):
        assert reg.has(cmd), f"Missing registered M3 command: {cmd}"


def test_vfx_textures_spectral_and_clearance_invariants() -> None:
    """Verify deterministic VFX textures, spectral palettes, and analytic Plucker bore clearance."""
    from scene_builder.vfx import (
        _plasma_shell_radius,
        generate_vfx_textures,
        plucker_inner_radius_at_z,
    )

    tex1 = generate_vfx_textures()
    tex2 = generate_vfx_textures()
    assert len(tex1) == 12
    for mat_name, (fname, arr1) in tex1.items():
        fname2, arr2 = tex2[mat_name]
        assert fname == fname2
        assert "/" not in fname and "\\" not in fname and fname.endswith(".png")
        assert arr1.ndim == 3 and arr1.shape[2] == 4 and arr1.dtype == np.uint8
        assert np.array_equal(arr1, arr2), f"Non-deterministic texture: {mat_name}"

    # Hydrogen plume must be strictly blue (R < G < B, zero yellow/orange)
    _, h_plume = tex1["Mat_VFX_Hydrogen_Plume"]
    assert float(h_plume[:, :, 0].mean()) < float(h_plume[:, :, 1].mean()) < float(h_plume[:, :, 2].mean())

    # Neon halo must be fiery elemental vermilion-crimson (R >> G > B, never magenta!)
    _, n_halo = tex1["Mat_VFX_Neon_Halo"]
    assert float(n_halo[:, :, 0].mean()) > 200.0
    assert float(n_halo[:, :, 1].mean()) > float(n_halo[:, :, 2].mean())

    # Analytic Plucker plasma clearance: outer halo strictly >= 1.5 mm clear of borosilicate bore
    min_clearance = 1.0
    for i in range(401):
        z = 0.2480 + (0.3740 - 0.2480) * i / 400.0
        r_glass = plucker_inner_radius_at_z(z)
        r_halo = _plasma_shell_radius(z, 0.0086, 0.0036, 0.0068, 0.0055)
        min_clearance = min(min_clearance, r_glass - r_halo)
    assert min_clearance >= 0.00155, f"Insufficient radial clearance: {min_clearance:.6f} m"


def test_animation_timeline_and_camera_specs() -> None:
    """Verify 20-shot 840-frame contiguous coverage, M1 focal lengths, and continuous camera motion."""
    from scene_builder.animation import (
        CAMERA_PRESETS,
        DURATION_SEC,
        FPS,
        FRAME_END,
        FRAME_START,
        HERO_STILL_SPECS,
        NAMED_CAMERA_PRESETS,
        SHOT_SPECS,
        STORYBOARD_TIMELINE,
        TOTAL_FRAMES,
        shot_for_frame,
    )

    assert FPS == 24
    assert FRAME_START == 0 and FRAME_END == 839 and TOTAL_FRAMES == 840
    assert abs(DURATION_SEC - 35.0) < 1e-9
    assert len(STORYBOARD_TIMELINE) == 20
    assert len(SHOT_SPECS) == 19
    assert len(HERO_STILL_SPECS) == 9
    assert len(CAMERA_PRESETS) == 26

    # M1 focal length compatibility
    assert NAMED_CAMERA_PRESETS["hero_wide"]["lens_mm"] == 42.0
    assert NAMED_CAMERA_PRESETS["triptych_maxres"]["lens_mm"] == 50.0
    for key in ("argon_closeup", "carbon_closeup", "hydrogen_closeup", "neon_closeup"):
        assert NAMED_CAMERA_PRESETS[key]["lens_mm"] == 65.0
    assert NAMED_CAMERA_PRESETS["overhead"]["lens_mm"] == 35.0

    # Contiguous zero-gap, zero-overlap coverage of f000..f839
    cursor = 0
    for spec in STORYBOARD_TIMELINE:
        assert spec["frame_start"] == cursor
        assert spec["frame_end"] >= spec["frame_start"]
        cursor = spec["frame_end"] + 1
    assert cursor == 840

    # Every 3D shot S01..S19 must have non-zero camera displacement (zero static tripod shots)
    for spec in SHOT_SPECS:
        p0 = np.array(spec["loc_start"], dtype=np.float64)
        p1 = np.array(spec["loc_end"], dtype=np.float64)
        disp = float(np.linalg.norm(p1 - p0))
        assert disp >= 0.03, f"Shot {spec['id']} camera barely moves ({disp:.4f} m)"

    assert shot_for_frame(0)["id"] == "S01"
    assert shot_for_frame(640)["id"] == "S19"
    assert shot_for_frame(780)["id"] == "S20"


def test_end_card_choreography_and_sdf_fallback(tmp_path: Path) -> None:
    """Verify S20 royal-blue hero f780, centered sparkle f720, black f839, and SDF fallback."""
    from scene_builder.end_card import render_end_card_frame, save_end_card_png

    f720 = render_end_card_frame(720, 640, 360)
    f780 = render_end_card_frame(780, 640, 360)
    f839 = render_end_card_frame(839, 640, 360)
    f780_sdf = render_end_card_frame(780, 640, 360, force_sdf_font=True)

    assert f780.shape == (360, 640, 4) and f780.dtype == np.uint8
    # Radiant royal-blue mean RGB check (B >> G > R)
    mean_r, mean_g, mean_b = [float(f780[:, :, c].mean()) for c in range(3)]
    assert 20.0 <= mean_r <= 48.0
    assert 55.0 <= mean_g <= 105.0
    assert 155.0 <= mean_b <= 210.0
    # Crisp white typography pixels exist in f780 (and SDF fallback)
    assert int((f780[:, :, :3].min(axis=2) > 235).sum()) > 500
    assert int((f780_sdf[:, :, :3].min(axis=2) > 235).sum()) > 300
    # f720 and f780 visually differ (star glides + text appears)
    assert float(np.abs(f780.astype(np.float32) - f720.astype(np.float32)).mean()) > 1.5
    # Terminal frame f839 is exact digital black
    assert int(f839[:, :, :3].max()) == 0

    out_png = tmp_path / "end_card_f780.png"
    info = save_end_card_png(780, out_png, width=640, height=360)
    assert out_png.is_file() and info["bytes"] > 1000
    with Image.open(out_png) as img:
        assert img.size == (640, 360)


def test_audio_synth_48khz_stereo_invariants(tmp_path: Path) -> None:
    """Verify exact 35.0s 48 kHz 16-bit stereo WAV synthesis, stereo imaging, silent tail & short-duration safety."""
    from scene_builder.audio_synth import write_soundtrack_wav

    wav_path = tmp_path / "lab_35s.wav"
    info = write_soundtrack_wav(wav_path)
    assert wav_path.is_file()
    assert info["sample_rate"] == 48_000
    assert info["channels"] == 2
    assert info["total_frames"] == 1_680_000
    assert abs(info["duration_sec"] - 35.0) < 1e-6
    assert info["peak_abs"] <= 0.85
    assert abs(info["dc_offset_left"]) < 1e-5
    assert abs(info["dc_offset_right"]) < 1e-5
    # Stereo spatial imaging matches left Argon / right Neon layout
    assert info["argon_window_rms_l"] > info["argon_window_rms_r"]
    assert info["neon_window_rms_r"] > info["neon_window_rms_l"]
    assert info["carbon_peak_dbfs"] > -22.0
    assert info["tail_rms_dbfs"] <= -96.0
    # Deterministic canonical M9 35.0s physical-acoustics WAV SHA-256 unchanged
    assert info["sha256"] == "9206710cd5a3be0a2c03b9e6a39d1e7c385ddccb7c99675d6f04204096330d1f"

    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 48_000
        assert wf.getnframes() == 1_680_000

    # D4: Short-duration (<31.2s) synthesis emits 0 NumPy RuntimeWarnings and 0 NaN metrics
    short_wav = tmp_path / "short_0p5s.wav"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        short_info = write_soundtrack_wav(short_wav, duration_sec=0.5)
    assert caught == [], f"Unexpected warnings on short-duration audio: {[str(w.message) for w in caught]}"
    assert short_wav.is_file()
    assert short_info["total_frames"] == 24_000
    for key, val in short_info.items():
        if isinstance(val, float):
            assert math.isfinite(val), f"Non-finite short-duration audio metric {key}={val!r}"


def test_trusted_artifacts_roots_and_sequence_pattern_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify D2 strict BLENDER_MCP_ARTIFACTS_DIR scoping, D3/D6 pattern whitelist, and Layer 2 confinement."""
    from blender_addon.command_registry import CommandError
    from blender_addon.protocol import ERROR_INVALID_PARAMS, ERROR_SANDBOX_VIOLATION
    from scene_builder.assemble import (
        _assert_safe_sequence_output_dir,
        _reject_blender_relative_path,
        _resolve_safe_sequence_frame_path,
        _trusted_artifacts_roots,
        _validate_sequence_filename_pattern,
    )

    sandbox_art = tmp_path / "sandbox_artifacts"
    sandbox_art.mkdir()
    monkeypatch.setenv("BLENDER_MCP_ARTIFACTS_DIR", str(sandbox_art))
    assert _trusted_artifacts_roots() == [os.path.realpath(str(sandbox_art))]

    monkeypatch.delenv("BLENDER_MCP_ARTIFACTS_DIR", raising=False)
    assert _trusted_artifacts_roots() == [os.path.realpath(str(ARTIFACTS_DIR))]

    # Valid bounded numeric patterns
    for good_pat in (
        "frame_{frame:04d}.png",
        "shot_{frame:d}.png",
        "f_{frame}.png",
        "hex_{frame:04x}.png",
        "HEX_{frame:04X}.png",
        "oct_{frame:04o}.png",
        "{frame:04d}.png",
    ):
        assert _validate_sequence_filename_pattern(good_pat, 0) == good_pat
        assert _validate_sequence_filename_pattern(good_pat, 45, frame_end=47) == good_pat

    # Malicious format specs, character injection ({frame:c}), control chars, unbounded width, traversal
    for bad_pat in (
        "f_{bad_key}.png",
        "f_{frame.__class__}.png",
        "f_{frame[0]}.png",
        "f_{frame!r}.png",
        "f_{frame!s}.png",
        "f_{frame!a}.png",
        "f_{frame:invalid}.png",
        "{frame:c}tmp{frame:c}outside{frame:c}escaped.png",
        "{frame:c}{frame:c}dotdot.png",
        "f_{frame:c}.png",
        "f_{frame:/<5d}.png",
        "f_{frame:.>5d}.png",
        "f_{frame:+d}.png",
        "f_{frame:-d}.png",
        "f_{frame: d}.png",
        "f_{frame:#x}.png",
        "f_{frame:s}.png",
        "f_{frame:f}.png",
        "f_{frame:01000d}.png",
        "f_{frame:0200d}.png",
        "f_{frame:0100d}.png",
        "f_{frame:100d}.png",
        "{frame:99d}{frame:99d}{frame:99d}.png",
        "f_{frame:0{w}d}.png",
        "f_{frame:{frame}}.png",
        "f_\x07_{frame:04d}.png",
        "f_\t_{frame:04d}.png",
        "f_\x1b_{frame:04d}.png",
        "f_\x7f_{frame:04d}.png",
        "../frame_{frame:04d}.png",
        "sub/frame_{frame:04d}.png",
        "sub\\frame_{frame:04d}.png",
        "frame_{frame:04d}.jpg",
        ".png",
        "",
        "   ",
        123,
    ):
        with pytest.raises(CommandError) as exc_info:
            _validate_sequence_filename_pattern(bad_pat, 45, frame_end=47)
        assert exc_info.value.error_code == ERROR_INVALID_PARAMS, f"Pattern not rejected: {bad_pat!r}"

    # Layer 2 defense-in-depth per-frame confinement unit checks
    monkeypatch.setenv("BLENDER_MCP_ARTIFACTS_DIR", str(sandbox_art))
    seq_dir = sandbox_art / "seq_unit"
    seq_dir.mkdir()
    real_seq_dir = os.path.realpath(str(seq_dir))

    assert _resolve_safe_sequence_frame_path(real_seq_dir, "frame_0000.png") == os.path.join(
        real_seq_dir, "frame_0000.png"
    )
    assert _resolve_safe_sequence_frame_path(real_seq_dir, "hex_002d.png") == os.path.join(
        real_seq_dir, "hex_002d.png"
    )

    outside_dir = tmp_path / "outside_unit"
    outside_dir.mkdir()
    outside_target = outside_dir / "escaped.png"

    for bad_fname in (
        "",
        "   ",
        ".",
        "..",
        str(outside_target),
        "../escaped.png",
        "sub/frame.png",
        "sub\\frame.png",
        "..dotdot.png",
        "a\x00b.png",
        "a\rb.png",
        "a\nb.png",
        "a\x07b.png",
        "a\x7fb.png",
        "a" * 252 + ".png",
        "frame_0000.jpg",
        ".png",
    ):
        with pytest.raises(CommandError) as exc_l2:
            _resolve_safe_sequence_frame_path(real_seq_dir, bad_fname)
        assert exc_l2.value.error_code == ERROR_SANDBOX_VIOLATION, f"Layer 2 missed: {bad_fname!r}"

    # Pre-existing symlink pointing outside jail -> SANDBOX_VIOLATION
    escape_link = seq_dir / "frame_0000.png"
    escape_link.symlink_to(outside_target)
    with pytest.raises(CommandError) as exc_sym_out:
        _resolve_safe_sequence_frame_path(real_seq_dir, "frame_0000.png")
    assert exc_sym_out.value.error_code == ERROR_SANDBOX_VIOLATION

    # Pre-existing intra-dir symlink -> SANDBOX_VIOLATION
    local_file = seq_dir / "local_target.png"
    local_file.write_bytes(b"KEEP")
    intra_link = seq_dir / "frame_0001.png"
    intra_link.symlink_to(local_file)
    with pytest.raises(CommandError) as exc_sym_in:
        _resolve_safe_sequence_frame_path(real_seq_dir, "frame_0001.png")
    assert exc_sym_in.value.error_code == ERROR_SANDBOX_VIOLATION

    # D7: Pure-Python unit checks for _reject_blender_relative_path & sequence guards
    for bad_rel in (
        "//foo.png",
        "//../outside.png",
        "///foo.png",
        "////foo.png",
        "//",
        " //foo.png",
        "\t//foo.png",
        "  //  ",
    ):
        with pytest.raises(CommandError) as exc_d7:
            _reject_blender_relative_path(bad_rel, "unit_test")
        assert exc_d7.value.error_code == ERROR_SANDBOX_VIOLATION, f"D7 missed: {bad_rel!r}"

    for allowed_val in (
        "/abs/path.png",
        "rel/path.png",
        "/abs/dir//file.png",
        "",
        "   ",
        None,
        123,
        [],
    ):
        assert _reject_blender_relative_path(allowed_val, "unit_test") is None

    for bad_seq_dir in ("//seq", "//", "///seq", " //seq", "//../outside"):
        with pytest.raises(CommandError) as exc_d7_dir:
            _assert_safe_sequence_output_dir(bad_seq_dir)
        assert exc_d7_dir.value.error_code == ERROR_SANDBOX_VIOLATION
        with pytest.raises(CommandError) as exc_d7_l2dir:
            _resolve_safe_sequence_frame_path(bad_seq_dir, "frame_0000.png")
        assert exc_d7_l2dir.value.error_code == ERROR_SANDBOX_VIOLATION

    with pytest.raises(CommandError) as exc_d7_l2f:
        _resolve_safe_sequence_frame_path(real_seq_dir, "//frame_0000.png")
    assert exc_d7_l2f.value.error_code == ERROR_SANDBOX_VIOLATION

    # D8: Pure-Python unit checks for backslash '\' rejection across all path guards
    clean_sub = sandbox_art / "clean_sub"
    clean_sub.mkdir()
    d8_bad_paths = (
        "\\\\foo.png",
        "/tmp/jail/..\\..\\outside\\v.png",
        "/tmp/jail/\\link.png",
        "/\\link.png",
        "\\/link.png",
        "/tmp/jail/a/..\\sym_dir",
        f"{clean_sub}/..\\..\\outside_unit",
        " \\\\foo.png",
    )
    for bad_bs in d8_bad_paths:
        with pytest.raises(CommandError) as exc_d8:
            _reject_blender_relative_path(bad_bs, "unit_test")
        assert exc_d8.value.error_code == ERROR_SANDBOX_VIOLATION, f"D8 missed: {bad_bs!r}"
        with pytest.raises(CommandError) as exc_d8_dir:
            _assert_safe_sequence_output_dir(bad_bs)
        assert exc_d8_dir.value.error_code == ERROR_SANDBOX_VIOLATION, f"D8 dir missed: {bad_bs!r}"
        with pytest.raises(CommandError) as exc_d8_l2dir:
            _resolve_safe_sequence_frame_path(bad_bs, "frame_0000.png")
        assert exc_d8_l2dir.value.error_code == ERROR_SANDBOX_VIOLATION, f"D8 L2 dir missed: {bad_bs!r}"
        with pytest.raises(CommandError) as exc_d8_l2f:
            _resolve_safe_sequence_frame_path(real_seq_dir, bad_bs)
        assert exc_d8_l2f.value.error_code == ERROR_SANDBOX_VIOLATION, f"D8 L2 fname missed: {bad_bs!r}"
    # Strictly pre-mkdir: zero directories created inside clean_sub
    assert list(clean_sub.iterdir()) == []


# ---------------------------------------------------------------------------
# 2. Live Headless Blender + MCP v2 Stdio End-to-End Integration Test
# ---------------------------------------------------------------------------


def test_live_mcp_scene_assembly_toggles_security_and_fade(tmp_path: Path) -> None:
    """Spawn ephemeral Blender 5.2 + MCP stdio client and test full M3 MCP tool lifecycle."""
    from mcp import Client, StdioServerParameters

    from scripts.build_and_render_via_mcp import (
        _parse_tool_result,
        _spawn_ephemeral_blender_daemon,
        _terminate_process,
    )

    artifacts_tmp = tmp_path / "artifacts"
    artifacts_tmp.mkdir(parents=True, exist_ok=True)
    ready_file = tmp_path / "ready.json"
    blender_bin = _resolve_blender_bin()

    proc, port = _spawn_ephemeral_blender_daemon(
        blender_bin=blender_bin,
        ready_file=ready_file,
        artifacts_dir=artifacts_tmp,
    )

    async def _run() -> None:
        env = dict(os.environ)
        env.update(
            {
                "BLENDER_MCP_HOST": "127.0.0.1",
                "BLENDER_MCP_PORT": str(port),
                "BLENDER_MCP_ARTIFACTS_DIR": str(artifacts_tmp),
                "BLENDER_MCP_SAFE_MODE": "1",
                "BLENDER_MCP_TIMEOUT_SEC": "300",
                "BLENDER_BIN": blender_bin,
            }
        )
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "mcp_server", "--transport", "stdio"],
            env=env,
            cwd=str(REPO_ROOT),
        )
        async with Client(params, read_timeout_seconds=300.0) as client:
            # 1. Health check
            health = _parse_tool_result("blender_health", await client.call_tool("blender_health", {}))
            assert health["oidn_available"] is True
            assert health["background"] is True

            # 2. Validation: configure_element_station fails cleanly before build
            pre_cfg = await client.call_tool(
                "configure_element_station",
                {"element": "argon", "enabled": True, "intensity": 1.0},
            )
            assert getattr(pre_cfg, "is_error", False) or getattr(pre_cfg, "isError", False)

            # 3. Validation: invalid stations override inside build_elements_lab rejected
            bad_build = await client.call_tool(
                "build_elements_lab",
                {"preset": "full_lit", "stations": {"argon": {"intensity": 3.5}}},
            )
            assert getattr(bad_build, "is_error", False) or getattr(bad_build, "isError", False)

            # 4. Build animated_20shot scene via MCP
            build = _parse_tool_result(
                "build_elements_lab",
                await client.call_tool(
                    "build_elements_lab",
                    {"preset": "animated_20shot", "reset_scene": True},
                ),
            )
            assert build["built"] is True
            assert build["fps"] == 24
            assert build["frame_start"] == 0 and build["frame_end"] == 839
            assert build["compositor"] == "LabCompositor"
            assert len(build["cameras"]) == 26
            assert set(build["vfx_objects"]) >= {
                "Argon_Plasma_Core",
                "Argon_Breakdown_Arcs",
                "Carbon_Flame_Cone",
                "Carbon_Flame_Plume",
                "Hydrogen_Flame_Vortex",
                "Hydrogen_Flame_Plume",
                "Neon_Plasma_Core",
                "Neon_Breakdown_Arcs",
            }

            # 5. D1: All 7 named presets resolve to Title_Case Cam_* without mutating any built-in Cam_*
            s01_init = _parse_tool_result(
                "set_camera_view",
                await client.call_tool("set_camera_view", {"preset": "S01"}),
            )
            assert s01_init["camera"] == "Cam_S01"
            assert s01_init["lens_mm"] == pytest.approx(62.0)
            assert s01_init["dof_enabled"] is True
            assert s01_init["dof_fstop"] == pytest.approx(2.0)
            s01_init_loc = list(s01_init["location"])

            expected_named_presets = (
                ("hero_wide", "Cam_Hero_Wide", 42.0, True, 5.6),
                ("triptych_maxres", "Cam_Triptych_Maxres", 50.0, True, 4.0),
                ("argon_closeup", "Cam_Argon_Closeup", 65.0, True, 2.8),
                ("carbon_closeup", "Cam_Carbon_Closeup", 65.0, True, 2.8),
                ("hydrogen_closeup", "Cam_Hydrogen_Closeup", 65.0, True, 2.8),
                ("neon_closeup", "Cam_Neon_Closeup", 65.0, True, 2.8),
                ("overhead", "Cam_Overhead", 35.0, False, None),
            )
            hw_loc: list[float] | None = None
            for preset_key, expected_obj, expected_lens, expected_dof, expected_fstop in expected_named_presets:
                cam_res = _parse_tool_result(
                    "set_camera_view",
                    await client.call_tool("set_camera_view", {"preset": preset_key}),
                )
                assert cam_res["camera"] == expected_obj
                assert cam_res["camera_name"] == expected_obj
                assert cam_res["lens_mm"] == pytest.approx(expected_lens)
                assert cam_res["dof_enabled"] is expected_dof
                if expected_fstop is None:
                    assert cam_res["dof_fstop"] is None
                else:
                    assert cam_res["dof_fstop"] == pytest.approx(expected_fstop)
                if preset_key == "hero_wide":
                    hw_loc = list(cam_res["location"])

            # Verify S01 -> hero_wide -> triptych_maxres -> overhead -> S01 preserved Cam_S01 & Cam_Hero_Wide
            s01_after = _parse_tool_result(
                "set_camera_view",
                await client.call_tool("set_camera_view", {"preset": "S01"}),
            )
            assert s01_after["camera"] == "Cam_S01"
            assert s01_after["lens_mm"] == pytest.approx(62.0)
            assert s01_after["dof_enabled"] is True
            assert s01_after["dof_fstop"] == pytest.approx(2.0)
            assert s01_after["location"] == pytest.approx(s01_init_loc, abs=1e-5)

            hw_after = _parse_tool_result(
                "set_camera_view",
                await client.call_tool("set_camera_view", {"preset": "hero_wide"}),
            )
            assert hw_after["camera"] == "Cam_Hero_Wide"
            assert hw_after["lens_mm"] == pytest.approx(42.0)
            assert hw_after["dof_enabled"] is True
            assert hw_after["location"] == pytest.approx(hw_loc, abs=1e-5)

            # D1 + D5: render_preview(camera="argon_closeup") vs S01 at f0 renders distinct pixels
            # (not hijacked by timeline_markers!) & leaves Cam_S01 active and untouched
            await client.call_tool("set_camera_view", {"preset": "S01"})
            r_f0_s01 = _parse_tool_result(
                "render_preview",
                await client.call_tool(
                    "render_preview",
                    {
                        "camera": "S01",
                        "width": 128,
                        "height": 72,
                        "samples": 2,
                        "engine": "CYCLES",
                        "denoise": False,
                        "glare": False,
                        "output_name": "test_f0_s01.png",
                        "return_image": False,
                    },
                ),
            )
            assert r_f0_s01["camera"] == "Cam_S01"
            assert (artifacts_tmp / "test_f0_s01.png").is_file()

            r_ar_cam = _parse_tool_result(
                "render_preview",
                await client.call_tool(
                    "render_preview",
                    {
                        "camera": "argon_closeup",
                        "width": 128,
                        "height": 72,
                        "samples": 2,
                        "engine": "CYCLES",
                        "denoise": False,
                        "glare": False,
                        "output_name": "test_cam_immut.png",
                        "return_image": False,
                    },
                ),
            )
            assert r_ar_cam["camera"] == "Cam_Argon_Closeup"
            assert (artifacts_tmp / "test_cam_immut.png").is_file()
            mad_f0_ar_vs_s01 = _rgb_mad(
                artifacts_tmp / "test_cam_immut.png",
                artifacts_tmp / "test_f0_s01.png",
            )
            assert mad_f0_ar_vs_s01 > 5.0, (
                f"D5 regression: render_preview(camera='argon_closeup') at f0 hijacked to S01 "
                f"(MAD={mad_f0_ar_vs_s01:.3f})"
            )
            scene_after_render = _parse_tool_result(
                "get_scene_info",
                await client.call_tool("get_scene_info", {}),
            )
            assert scene_after_render["active_camera"] == "Cam_S01"
            s01_after_render = _parse_tool_result(
                "set_camera_view",
                await client.call_tool("set_camera_view", {"preset": "S01"}),
            )
            assert s01_after_render["camera"] == "Cam_S01"
            assert s01_after_render["lens_mm"] == pytest.approx(62.0)
            assert s01_after_render["dof_enabled"] is True
            assert s01_after_render["dof_fstop"] == pytest.approx(2.0)
            assert s01_after_render["location"] == pytest.approx(s01_init_loc, abs=1e-5)

            # D5: set_camera_view(preset="overhead") -> render_preview() (camera=None, frame=None)
            # truly renders Cam_Overhead (MAD > 5.0 vs S01) AND keeps Cam_Overhead active
            await client.call_tool("set_camera_view", {"preset": "overhead"})
            r_ov = _parse_tool_result(
                "render_preview",
                await client.call_tool(
                    "render_preview",
                    {
                        "width": 128,
                        "height": 72,
                        "samples": 2,
                        "engine": "CYCLES",
                        "denoise": False,
                        "glare": False,
                        "output_name": "test_f0_overhead.png",
                        "return_image": False,
                    },
                ),
            )
            assert r_ov["camera"] == "Cam_Overhead"
            assert (artifacts_tmp / "test_f0_overhead.png").is_file()
            mad_f0_ov_vs_s01 = _rgb_mad(
                artifacts_tmp / "test_f0_overhead.png",
                artifacts_tmp / "test_f0_s01.png",
            )
            assert mad_f0_ov_vs_s01 > 5.0, (
                f"D5 regression: set_camera_view(overhead)->render_preview() hijacked to S01 "
                f"(MAD={mad_f0_ov_vs_s01:.3f})"
            )
            scene_after_ov = _parse_tool_result(
                "get_scene_info",
                await client.call_tool("get_scene_info", {}),
            )
            assert scene_after_ov["active_camera"] == "Cam_Overhead"

            # D1: Raw custom pose while Cam_S02 is active routes to MCP_Camera (50mm) & keeps Cam_S02 intact
            s02_before = _parse_tool_result(
                "set_camera_view",
                await client.call_tool("set_camera_view", {"preset": "S02"}),
            )
            assert s02_before["camera"] == "Cam_S02"
            assert s02_before["lens_mm"] == pytest.approx(48.0)
            raw_cam = _parse_tool_result(
                "set_camera_view",
                await client.call_tool(
                    "set_camera_view",
                    {"location": [0.9, -1.5, 0.7], "target": [0.0, 0.0, 0.2]},
                ),
            )
            assert raw_cam["camera"] == "MCP_Camera"
            assert raw_cam["lens_mm"] == pytest.approx(50.0)
            s02_after = _parse_tool_result(
                "set_camera_view",
                await client.call_tool("set_camera_view", {"preset": "S02"}),
            )
            assert s02_after["camera"] == "Cam_S02"
            assert s02_after["lens_mm"] == pytest.approx(48.0)
            assert s02_after["location"] == pytest.approx(s02_before["location"], abs=1e-5)

            # D1: Preset override on S03 (lens_mm=90) routes to MCP_Camera & keeps Cam_S03 at 50mm
            s03_override = _parse_tool_result(
                "set_camera_view",
                await client.call_tool("set_camera_view", {"preset": "S03", "lens_mm": 90.0}),
            )
            assert s03_override["camera"] == "MCP_Camera"
            assert s03_override["lens_mm"] == pytest.approx(90.0)
            s03_restored = _parse_tool_result(
                "set_camera_view",
                await client.call_tool("set_camera_view", {"preset": "S03"}),
            )
            assert s03_restored["camera"] == "Cam_S03"
            assert s03_restored["lens_mm"] == pytest.approx(50.0)

            cam_s19 = _parse_tool_result(
                "set_camera_view",
                await client.call_tool("set_camera_view", {"preset": "S19"}),
            )
            assert cam_s19["camera"] == "Cam_S19"

            # 6. Path-jail security rejects traversal + D2/D3 live bridge render_sequence guards
            bad_path = await client.call_tool(
                "render_preview",
                {"output_name": "../../escape.png", "width": 160, "height": 90, "samples": 2},
            )
            assert getattr(bad_path, "is_error", False) or getattr(bad_path, "isError", False)

            from mcp_server.bridge_client import BlenderBridgeClient, BridgeError

            bridge = BlenderBridgeClient("127.0.0.1", port, timeout_sec=30.0)
            # D2: repo artifacts/ rejected when BLENDER_MCP_ARTIFACTS_DIR points to sandbox
            repo_escape_dir = ARTIFACTS_DIR / "_d2_should_never_exist"
            with pytest.raises(BridgeError) as exc_d2:
                bridge.call_command(
                    "render_sequence",
                    {"output_dir": str(repo_escape_dir), "frame_start": 0, "frame_end": 0},
                )
            assert exc_d2.value.error_code == "SANDBOX_VIOLATION"
            assert not repo_escape_dir.exists()

            # D3: malformed filename_pattern & non-string camera fail INVALID_PARAMS BEFORE mkdir
            bad_pat_dir = artifacts_tmp / "d3_bad_pattern_dir"
            with pytest.raises(BridgeError) as exc_d3_pat:
                bridge.call_command(
                    "render_sequence",
                    {
                        "output_dir": str(bad_pat_dir),
                        "filename_pattern": "f_{bad_key}.png",
                        "frame_start": 0,
                        "frame_end": 0,
                    },
                )
            assert exc_d3_pat.value.error_code == "INVALID_PARAMS"
            assert not bad_pat_dir.exists()

            bad_cam_dir = artifacts_tmp / "d3_bad_cam_dir"
            with pytest.raises(BridgeError) as exc_d3_cam:
                bridge.call_command(
                    "render_sequence",
                    {
                        "output_dir": str(bad_cam_dir),
                        "camera": 123,
                        "frame_start": 0,
                        "frame_end": 0,
                    },
                )
            assert exc_d3_cam.value.error_code == "INVALID_PARAMS"
            assert not bad_cam_dir.exists()

            # D6: {frame:c} path-jail escape, {frame:c}{frame:c}dotdot, and pre-existing symlink
            # inside output_dir must all be rejected over the live TCP bridge.
            outside_bridge_dir = tmp_path / "outside_bridge_jail"
            outside_bridge_dir.mkdir(parents=True, exist_ok=True)
            outside_bridge_target = outside_bridge_dir / "bridge_escaped.png"
            exploit_pat = (
                str(outside_bridge_target)
                .replace("/", "{frame:c}")
            )
            d6_c_dir = artifacts_tmp / "d6_frame_c_dir"
            with pytest.raises(BridgeError) as exc_d6_c:
                bridge.call_command(
                    "render_sequence",
                    {
                        "output_dir": str(d6_c_dir),
                        "filename_pattern": exploit_pat,
                        "frame_start": 45,
                        "frame_end": 47,
                        "step": 2,
                        "width": 64,
                        "height": 36,
                        "samples": 1,
                    },
                )
            assert exc_d6_c.value.error_code == "INVALID_PARAMS"
            assert not d6_c_dir.exists()
            assert not outside_bridge_target.exists()

            d6_dotdot_dir = artifacts_tmp / "d6_dotdot_dir"
            with pytest.raises(BridgeError) as exc_d6_dd:
                bridge.call_command(
                    "render_sequence",
                    {
                        "output_dir": str(d6_dotdot_dir),
                        "filename_pattern": "{frame:c}{frame:c}dotdot.png",
                        "frame_start": 45,
                        "frame_end": 46,
                        "width": 64,
                        "height": 36,
                        "samples": 1,
                    },
                )
            assert exc_d6_dd.value.error_code == "INVALID_PARAMS"
            assert not d6_dotdot_dir.exists()

            d6_sym_dir = artifacts_tmp / "d6_symlink_dir"
            d6_sym_dir.mkdir()
            (d6_sym_dir / "frame_0000.png").symlink_to(outside_bridge_target)
            with pytest.raises(BridgeError) as exc_d6_sym:
                bridge.call_command(
                    "render_sequence",
                    {
                        "output_dir": str(d6_sym_dir),
                        "frame_start": 0,
                        "frame_end": 0,
                        "width": 64,
                        "height": 36,
                        "samples": 1,
                    },
                )
            assert exc_d6_sym.value.error_code == "SANDBOX_VIOLATION"
            assert not outside_bridge_target.exists()

            # D1 + D5 + render_sequence: camera="argon_closeup" renders distinct pixels & restores Cam_S01
            await client.call_tool("set_camera_view", {"preset": "S01"})
            seq_ok_dir = artifacts_tmp / "seq_cam_immut"
            seq_res = bridge.call_command(
                "render_sequence",
                {
                    "output_dir": str(seq_ok_dir),
                    "camera": "argon_closeup",
                    "frame_start": 0,
                    "frame_end": 0,
                    "width": 128,
                    "height": 72,
                    "samples": 2,
                    "denoise": False,
                    "glare": False,
                },
            )
            assert seq_res["result"]["frames_rendered"] == 1
            seq_frame_0 = seq_ok_dir / "frame_0000.png"
            assert seq_frame_0.is_file()
            mad_seq_ar_vs_s01 = _rgb_mad(seq_frame_0, artifacts_tmp / "test_f0_s01.png")
            assert mad_seq_ar_vs_s01 > 5.0, (
                f"D5 regression: render_sequence(camera='argon_closeup') hijacked to S01 "
                f"(MAD={mad_seq_ar_vs_s01:.3f})"
            )
            scene_after_seq = _parse_tool_result(
                "get_scene_info",
                await client.call_tool("get_scene_info", {}),
            )
            assert scene_after_seq["active_camera"] == "Cam_S01"
            s01_after_seq = _parse_tool_result(
                "set_camera_view",
                await client.call_tool("set_camera_view", {"preset": "S01"}),
            )
            assert s01_after_seq["lens_mm"] == pytest.approx(62.0)
            assert s01_after_seq["dof_fstop"] == pytest.approx(2.0)

            # 7. Render S19 f640 (lit) vs f640 camera="argon_closeup" (D5) vs f714 (exact black fade)
            r_lit = _parse_tool_result(
                "render_preview",
                await client.call_tool(
                    "render_preview",
                    {
                        "frame": 640,
                        "width": 160,
                        "height": 90,
                        "samples": 2,
                        "engine": "CYCLES",
                        "denoise": True,
                        "glare": True,
                        "output_name": "test_f640.png",
                        "return_image": False,
                    },
                ),
            )
            assert r_lit["camera"] == "Cam_S19"
            assert r_lit["glare_used"] is True
            arr_lit = np.asarray(Image.open(artifacts_tmp / "test_f640.png").convert("RGB"))
            assert float(arr_lit.mean()) > 5.0 and int(arr_lit.max()) > 120

            r_f640_ar = _parse_tool_result(
                "render_preview",
                await client.call_tool(
                    "render_preview",
                    {
                        "frame": 640,
                        "camera": "argon_closeup",
                        "width": 160,
                        "height": 90,
                        "samples": 2,
                        "engine": "CYCLES",
                        "denoise": True,
                        "glare": True,
                        "output_name": "test_f640_ar.png",
                        "return_image": False,
                    },
                ),
            )
            assert r_f640_ar["camera"] == "Cam_Argon_Closeup"
            mad_f640_ar_vs_s19 = _rgb_mad(
                artifacts_tmp / "test_f640_ar.png",
                artifacts_tmp / "test_f640.png",
            )
            assert mad_f640_ar_vs_s19 > 5.0, (
                f"D5 regression: render_preview(frame=640, camera='argon_closeup') hijacked to S19 "
                f"(MAD={mad_f640_ar_vs_s19:.3f})"
            )
            scene_after_f640_ar = _parse_tool_result(
                "get_scene_info",
                await client.call_tool("get_scene_info", {}),
            )
            assert scene_after_f640_ar["active_camera"] == "Cam_S19"

            r_blk = _parse_tool_result(
                "render_preview",
                await client.call_tool(
                    "render_preview",
                    {
                        "frame": 714,
                        "width": 160,
                        "height": 90,
                        "samples": 2,
                        "engine": "CYCLES",
                        "denoise": True,
                        "glare": True,
                        "output_name": "test_f714.png",
                        "return_image": False,
                    },
                ),
            )
            arr_blk = np.asarray(Image.open(artifacts_tmp / "test_f714.png").convert("RGB"))
            assert int(arr_blk.max()) == 0, f"f714 fade-to-black not exact black: max={arr_blk.max()}"

            # 8. Station toggles & intensity validation (>3.0 rejected)
            bad_int = await client.call_tool(
                "configure_element_station",
                {"element": "neon", "enabled": True, "intensity": 3.5},
            )
            assert getattr(bad_int, "is_error", False) or getattr(bad_int, "isError", False)

            off_ne = _parse_tool_result(
                "configure_element_station",
                await client.call_tool(
                    "configure_element_station",
                    {"element": "neon", "enabled": False, "intensity": 0.0, "voltage_kv": 0.0},
                ),
            )
            assert off_ne["enabled"] is False and off_ne["effective_gain"] == 0.0

            on_ne = _parse_tool_result(
                "configure_element_station",
                await client.call_tool(
                    "configure_element_station",
                    {"element": "neon", "enabled": True, "intensity": 1.2, "voltage_kv": 5.0},
                ),
            )
            assert on_ne["enabled"] is True and abs(on_ne["effective_gain"] - 1.2) < 1e-6

            # 9. Export .glb in full_lit state and verify zero white fallback materials
            await client.call_tool("build_elements_lab", {"preset": "full_lit", "reset_scene": False})
            glb_res = _parse_tool_result(
                "export_scene",
                await client.call_tool(
                    "export_scene",
                    {"format": "glb", "output_name": "smoke.glb"},
                ),
            )
            assert glb_res["bytes"] > 100_000
            gltf = _parse_glb_json(artifacts_tmp / "smoke.glb")
            ext_used = set(gltf.get("extensionsUsed", []))
            assert "KHR_materials_emissive_strength" in ext_used
            assert "KHR_materials_transmission" in ext_used
            vfx_mats = {
                m.get("name"): m
                for m in gltf.get("materials", [])
                if m.get("name", "").startswith("Mat_VFX_")
            }
            active_vfx = (
                "Mat_VFX_Argon_Core",
                "Mat_VFX_Argon_Halo",
                "Mat_VFX_Carbon_Cone",
                "Mat_VFX_Carbon_Plume_Core",
                "Mat_VFX_Carbon_Plume_Outer",
                "Mat_VFX_Hydrogen_Inner",
                "Mat_VFX_Hydrogen_Plume",
                "Mat_VFX_Neon_Core",
                "Mat_VFX_Neon_Halo",
            )
            for name in active_vfx:
                assert name in vfx_mats, f"Missing active VFX material {name} in GLB"
                m = vfx_mats[name]
                assert m.get("alphaMode") == "BLEND", f"{name} expected BLEND, got {m.get('alphaMode')}"
                assert "pbrMetallicRoughness" in m
                assert "emissiveTexture" in m
                assert "KHR_materials_emissive_strength" in m.get("extensions", {})
            for name in ("Mat_VFX_Argon_Arc", "Mat_VFX_Hydrogen_Vortex", "Mat_VFX_Neon_Arc"):
                if name in vfx_mats:
                    m = vfx_mats[name]
                    assert m.get("alphaMode") in ("BLEND", "MASK")
                    bcf = m.get("pbrMetallicRoughness", {}).get("baseColorFactor", [0, 0, 0, 1])
                    assert float(bcf[3]) == 0.0, f"Transient {name} should have alpha=0.0 in steady GLB"

    try:
        asyncio.run(_run())
    finally:
        _terminate_process(proc)


def test_d5_timeline_marker_camera_override_and_fallback(tmp_path: Path) -> None:
    """Verify D5: timeline_markers never hijack explicit/active cameras & all 19 bindings stay intact.

    Covers all 5 paths in live headless Blender 5.2.5 LTS with genuine Cycles 128x72 renders:
    1) render_preview(camera="argon_closeup") vs S01 at f0
    2) render_preview(frame=640) -> S19, then render_preview(frame=640, camera="argon_closeup")
    3) set_camera_view(preset="overhead") -> render_preview() (camera=None, frame=None)
    4) render_sequence(camera="argon_closeup", frame_start=0, frame_end=0)
    5) Non-LabCompositor fallback (scene.compositing_node_group = None) with both named preset
       ("argon_closeup") and explicit object name ("Cam_Argon_Closeup"), plus overhead active camera.
    """
    out_dir = tmp_path / "d5_renders"
    out_dir.mkdir(parents=True, exist_ok=True)
    probe_code = f"""
import json, os, sys
from pathlib import Path
import bpy

repo_root = {str(REPO_ROOT)!r}
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from blender_addon.command_registry import create_default_registry
from scene_builder.compositor import is_lab_compositor_active

out_dir = Path({str(out_dir)!r})
reg = create_default_registry()
reg.dispatch("build_elements_lab", {{"preset": "animated_20shot", "reset_scene": True}})
scene = bpy.context.scene

def marker_snapshot():
    return [
        (m.name, int(m.frame), m.camera.name if m.camera is not None else None)
        for m in scene.timeline_markers
    ]

baseline_markers = marker_snapshot()
assert len(baseline_markers) == 19, f"Expected 19 markers, got {{len(baseline_markers)}}"
assert all(cam is not None for _, _, cam in baseline_markers), f"Unbound marker: {{baseline_markers}}"

def assert_markers_intact(tag):
    cur = marker_snapshot()
    assert cur == baseline_markers, f"Markers mutated after {{tag}}: {{cur}} != {{baseline_markers}}"

common = {{
    "width": 128,
    "height": 72,
    "samples": 2,
    "engine": "CYCLES",
    "denoise": False,
    "glare": False,
}}

# 1. f0: S01 vs argon_closeup
r_f0_s01 = reg.dispatch("render_preview", {{**common, "camera": "S01", "output_path": str(out_dir / "f0_s01.png")}})
assert r_f0_s01["camera"] == "Cam_S01"
assert scene.camera.name == "Cam_S01"
assert_markers_intact("f0_s01")

r_f0_ar = reg.dispatch("render_preview", {{**common, "camera": "argon_closeup", "output_path": str(out_dir / "f0_ar.png")}})
assert r_f0_ar["camera"] == "Cam_Argon_Closeup"
assert scene.camera.name == "Cam_S01"
assert_markers_intact("f0_ar")

# 2. f0: set_camera_view(overhead) -> render_preview() (camera=None, frame=None)
reg.dispatch("set_camera_view", {{"preset": "overhead"}})
assert scene.camera.name == "Cam_Overhead"
r_f0_ov = reg.dispatch("render_preview", {{**common, "output_path": str(out_dir / "f0_ov.png")}})
assert r_f0_ov["camera"] == "Cam_Overhead"
assert scene.camera.name == "Cam_Overhead"
assert_markers_intact("f0_ov")

# 3. f0: render_sequence(camera="argon_closeup", frame_start=0, frame_end=0)
reg.dispatch("set_camera_view", {{"preset": "S01"}})
seq_dir = out_dir / "seq_ar"
r_seq = reg.dispatch("render_sequence", {{
    **common,
    "output_dir": str(seq_dir),
    "camera": "argon_closeup",
    "frame_start": 0,
    "frame_end": 0,
}})
assert r_seq["frames_rendered"] == 1
assert scene.camera.name == "Cam_S01"
assert_markers_intact("seq_ar")

# 3b. render_sequence(camera=None, frame_start=0, frame_end=640, step=640) still auto-switches S01 -> S19
seq_auto_dir = out_dir / "seq_auto"
r_seq_auto = reg.dispatch("render_sequence", {{
    **common,
    "output_dir": str(seq_auto_dir),
    "frame_start": 0,
    "frame_end": 640,
    "step": 640,
}})
assert r_seq_auto["frames_rendered"] == 2
assert scene.camera.name == "Cam_S19"
assert_markers_intact("seq_auto")

# 4. f640: render_preview(frame=640) -> Cam_S19, then render_preview & render_final(frame=640, camera="argon_closeup")
r_f640_s19 = reg.dispatch("render_preview", {{**common, "frame": 640, "output_path": str(out_dir / "f640_s19.png")}})
assert r_f640_s19["camera"] == "Cam_S19"
assert scene.camera.name == "Cam_S19"
assert_markers_intact("f640_s19")

r_f640_ar = reg.dispatch("render_preview", {{**common, "frame": 640, "camera": "argon_closeup", "output_path": str(out_dir / "f640_ar.png")}})
assert r_f640_ar["camera"] == "Cam_Argon_Closeup"
assert scene.camera.name == "Cam_S19"
assert_markers_intact("f640_ar")

r_f640_final_ar = reg.dispatch("render_final", {{**common, "frame": 640, "camera": "argon_closeup", "output_path": str(out_dir / "f640_final_ar.png")}})
assert r_f640_final_ar["camera"] == "Cam_Argon_Closeup"
assert scene.camera.name == "Cam_S19"
assert_markers_intact("f640_final_ar")

# 5. Non-LabCompositor fallback (scene.compositing_node_group = None)
scene.compositing_node_group = None
assert is_lab_compositor_active(scene) is False
assert scene.camera.name == "Cam_S19"

r_fb_s19 = reg.dispatch("render_preview", {{**common, "frame": 640, "output_path": str(out_dir / "fb_f640_s19.png")}})
assert r_fb_s19["camera"] == "Cam_S19"
assert scene.camera.name == "Cam_S19"
assert_markers_intact("fb_f640_s19")

r_fb_ar = reg.dispatch("render_preview", {{**common, "frame": 640, "camera": "argon_closeup", "output_path": str(out_dir / "fb_f640_ar.png")}})
assert r_fb_ar["camera"] == "Cam_Argon_Closeup"
assert scene.camera.name == "Cam_S19"
assert_markers_intact("fb_f640_ar")

r_fb_ar_obj = reg.dispatch("render_preview", {{**common, "frame": 640, "camera": "Cam_Argon_Closeup", "output_path": str(out_dir / "fb_f640_ar_obj.png")}})
assert r_fb_ar_obj["camera"] == "Cam_Argon_Closeup"
assert scene.camera.name == "Cam_S19"
assert_markers_intact("fb_f640_ar_obj")

scene.frame_set(0)
assert scene.camera.name == "Cam_S01"
reg.dispatch("set_camera_view", {{"preset": "overhead"}})
assert scene.camera.name == "Cam_Overhead"
r_fb_ov = reg.dispatch("render_preview", {{**common, "output_path": str(out_dir / "fb_f0_ov.png")}})
assert r_fb_ov["camera"] == "Cam_Overhead"
assert scene.camera.name == "Cam_Overhead"
assert_markers_intact("fb_f0_ov")

print("D5_FALLBACK_OK:" + json.dumps({{"markers": len(baseline_markers)}}))
"""
    env = dict(os.environ)
    env["BLENDER_MCP_ARTIFACTS_DIR"] = str(out_dir)
    cmd = [
        _resolve_blender_bin(),
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
        "--python-expr",
        probe_code,
    ]
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"Blender D5 probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert any(ln.startswith("D5_FALLBACK_OK:") for ln in proc.stdout.splitlines()), proc.stdout

    # Pixel-level MAD verification on uint8 RGB arrays for every scenario
    assert _rgb_mad(out_dir / "f0_ar.png", out_dir / "f0_s01.png") > 5.0
    assert _rgb_mad(out_dir / "f0_ov.png", out_dir / "f0_s01.png") > 5.0
    assert _rgb_mad(out_dir / "seq_ar" / "frame_0000.png", out_dir / "f0_s01.png") > 5.0
    assert _rgb_mad(out_dir / "seq_ar" / "frame_0000.png", out_dir / "f0_ar.png") < 3.0
    assert _rgb_mad(out_dir / "seq_auto" / "frame_0000.png", out_dir / "f0_s01.png") < 3.0
    assert _rgb_mad(out_dir / "seq_auto" / "frame_0640.png", out_dir / "f640_s19.png") < 3.0
    assert _rgb_mad(out_dir / "seq_auto" / "frame_0640.png", out_dir / "f640_ar.png") > 5.0
    assert _rgb_mad(out_dir / "f640_ar.png", out_dir / "f640_s19.png") > 5.0
    assert _rgb_mad(out_dir / "f640_final_ar.png", out_dir / "f640_s19.png") > 5.0
    assert _rgb_mad(out_dir / "fb_f640_ar.png", out_dir / "fb_f640_s19.png") > 5.0
    assert _rgb_mad(out_dir / "fb_f640_ar_obj.png", out_dir / "fb_f640_s19.png") > 5.0
    assert _rgb_mad(out_dir / "fb_f0_ov.png", out_dir / "f0_s01.png") > 5.0


def test_d6_render_sequence_format_spec_and_symlink_confinement(tmp_path: Path) -> None:
    """Verify D6 live in headless Blender 5.2.5 LTS: format_spec whitelist + Layer 2 confinement.

    Covers:
    1) {frame:c} (frame_start=45, frame_end=47, step=2) path-jail escape -> INVALID_PARAMS pre-mkdir
    2) {frame:c}{frame:c}dotdot.png (frame_start=45, frame_end=46) -> INVALID_PARAMS pre-mkdir
    3) Malicious format specs (/<5d, .>5d, +d, #x, s, f, 01000d, 0200d) -> INVALID_PARAMS pre-mkdir
    4) Pre-existing symlinks inside output_dir (both escaping outside jail AND intra-dir) ->
       SANDBOX_VIOLATION with outside/sentinel files untouched
    5) Valid numeric patterns (frame_{frame:04d}.png, shot_{frame:d}.png, f_{frame}.png,
       hex_{frame:04x}.png) render real PNG frames strictly inside output_dir.
    """
    jail_dir = tmp_path / "artifacts_jail"
    jail_dir.mkdir(parents=True, exist_ok=True)
    outside_dir = tmp_path / "outside_jail"
    outside_dir.mkdir(parents=True, exist_ok=True)
    outside_sentinel = outside_dir / "sentinel.png"
    outside_sentinel.write_bytes(b"OUTSIDE_SENTINEL_UNTOUCHED")
    outside_escape = outside_dir / "escaped_live.png"

    probe_code = f"""
import json, os, sys
from pathlib import Path

repo_root = {str(REPO_ROOT)!r}
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from blender_addon.command_registry import CommandError, create_default_registry
from blender_addon.protocol import ERROR_INVALID_PARAMS, ERROR_SANDBOX_VIOLATION

jail_dir = Path({str(jail_dir)!r})
outside_dir = Path({str(outside_dir)!r})
outside_escape = Path({str(outside_escape)!r})
outside_sentinel = Path({str(outside_sentinel)!r})

reg = create_default_registry()
reg.dispatch("build_elements_lab", {{"preset": "full_lit", "reset_scene": True}})

# 1. {{frame:c}} escape payload (chr(45)='-', chr(47)='/')
c_exploit_pat = str(outside_escape).replace("/", "{{frame:c}}")
d_c = jail_dir / "seq_frame_c_exploit"
try:
    reg.dispatch("render_sequence", {{
        "output_dir": str(d_c),
        "filename_pattern": c_exploit_pat,
        "frame_start": 45,
        "frame_end": 47,
        "step": 2,
        "width": 64,
        "height": 36,
        "samples": 1,
        "denoise": False,
        "glare": False,
    }})
    raise AssertionError("Expected INVALID_PARAMS for {{frame:c}} escape")
except CommandError as exc:
    assert exc.error_code == ERROR_INVALID_PARAMS, f"Unexpected code: {{exc.error_code}}"
assert not d_c.exists(), "Target output_dir must NOT be created on invalid pattern"
assert not outside_escape.exists(), "Escaped PNG outside jail must NOT be created"

# 2. {{frame:c}}{{frame:c}}dotdot.png (chr(45)='-', chr(46)='.')
d_dd = jail_dir / "seq_dotdot_exploit"
try:
    reg.dispatch("render_sequence", {{
        "output_dir": str(d_dd),
        "filename_pattern": "{{frame:c}}{{frame:c}}dotdot.png",
        "frame_start": 45,
        "frame_end": 46,
        "width": 64,
        "height": 36,
        "samples": 1,
        "denoise": False,
        "glare": False,
    }})
    raise AssertionError("Expected INVALID_PARAMS for {{frame:c}}{{frame:c}}dotdot.png")
except CommandError as exc:
    assert exc.error_code == ERROR_INVALID_PARAMS, f"Unexpected code: {{exc.error_code}}"
assert not d_dd.exists()

# 3. Malicious format specs rejected pre-mkdir
bad_specs = [
    "{{frame:/<5d}}.png",
    "{{frame:.>5d}}.png",
    "{{frame:+d}}.png",
    "{{frame:#x}}.png",
    "{{frame:s}}.png",
    "{{frame:f}}.png",
    "{{frame:01000d}}.png",
    "{{frame:0200d}}.png",
]
for idx, pat in enumerate(bad_specs):
    target_dir = jail_dir / f"seq_bad_spec_{{idx}}"
    try:
        reg.dispatch("render_sequence", {{
            "output_dir": str(target_dir),
            "filename_pattern": pat,
            "frame_start": 0,
            "frame_end": 0,
            "width": 64,
            "height": 36,
            "samples": 1,
            "denoise": False,
            "glare": False,
        }})
        raise AssertionError(f"Expected INVALID_PARAMS for {{pat!r}}")
    except CommandError as exc:
        assert exc.error_code == ERROR_INVALID_PARAMS, f"Bad code for {{pat!r}}: {{exc.error_code}}"
    assert not target_dir.exists(), f"Dir created for invalid spec {{pat!r}}"

# 4a. Pre-existing symlink pointing to non-existent file outside jail -> SANDBOX_VIOLATION
d_sym_new = jail_dir / "seq_symlink_outside_new"
d_sym_new.mkdir()
(d_sym_new / "frame_0000.png").symlink_to(outside_escape)
try:
    reg.dispatch("render_sequence", {{
        "output_dir": str(d_sym_new),
        "frame_start": 0,
        "frame_end": 0,
        "width": 64,
        "height": 36,
        "samples": 1,
        "denoise": False,
        "glare": False,
    }})
    raise AssertionError("Expected SANDBOX_VIOLATION for escaping symlink")
except CommandError as exc:
    assert exc.error_code == ERROR_SANDBOX_VIOLATION, f"Unexpected code: {{exc.error_code}}"
assert not outside_escape.exists()

# 4b. Pre-existing symlink pointing to existing sentinel outside jail -> SANDBOX_VIOLATION
d_sym_exist = jail_dir / "seq_symlink_outside_exist"
d_sym_exist.mkdir()
(d_sym_exist / "frame_0000.png").symlink_to(outside_sentinel)
try:
    reg.dispatch("render_sequence", {{
        "output_dir": str(d_sym_exist),
        "frame_start": 0,
        "frame_end": 0,
        "width": 64,
        "height": 36,
        "samples": 1,
        "denoise": False,
        "glare": False,
    }})
    raise AssertionError("Expected SANDBOX_VIOLATION for escaping symlink to sentinel")
except CommandError as exc:
    assert exc.error_code == ERROR_SANDBOX_VIOLATION, f"Unexpected code: {{exc.error_code}}"
assert outside_sentinel.read_bytes() == b"OUTSIDE_SENTINEL_UNTOUCHED"

# 4c. Pre-existing intra-dir symlink -> exercises Layer 2 per-frame symlink refusal directly
d_sym_intra = jail_dir / "seq_symlink_intra"
d_sym_intra.mkdir()
local_sentinel = d_sym_intra / "local_sentinel.png"
local_sentinel.write_bytes(b"LOCAL_SENTINEL_UNTOUCHED")
(d_sym_intra / "frame_0000.png").symlink_to(local_sentinel)
try:
    reg.dispatch("render_sequence", {{
        "output_dir": str(d_sym_intra),
        "frame_start": 0,
        "frame_end": 0,
        "width": 64,
        "height": 36,
        "samples": 1,
        "denoise": False,
        "glare": False,
    }})
    raise AssertionError("Expected SANDBOX_VIOLATION for intra-dir symlink")
except CommandError as exc:
    assert exc.error_code == ERROR_SANDBOX_VIOLATION, f"Unexpected code: {{exc.error_code}}"
assert local_sentinel.read_bytes() == b"LOCAL_SENTINEL_UNTOUCHED"

# 5. Valid bounded numeric patterns render real PNGs strictly inside output_dir
valid_cases = [
    ("frame_{{frame:04d}}.png", "frame_0045.png"),
    ("shot_{{frame:d}}.png", "shot_45.png"),
    ("f_{{frame}}.png", "f_45.png"),
    ("hex_{{frame:04x}}.png", "hex_002d.png"),
]
d_valid = jail_dir / "seq_valid_patterns"
for pat, expected_name in valid_cases:
    res = reg.dispatch("render_sequence", {{
        "output_dir": str(d_valid),
        "filename_pattern": pat,
        "frame_start": 45,
        "frame_end": 45,
        "width": 64,
        "height": 36,
        "samples": 1,
        "denoise": False,
        "glare": False,
    }})
    assert res["frames_rendered"] == 1
    written = Path(res["files"][0])
    assert written.name == expected_name
    assert written.parent.resolve() == d_valid.resolve()
    assert written.is_file() and written.stat().st_size > 100

print("D6_CONFINEMENT_OK:" + json.dumps({{"valid_cases": len(valid_cases), "bad_specs": len(bad_specs)}}))
"""
    env = dict(os.environ)
    env["BLENDER_MCP_ARTIFACTS_DIR"] = str(jail_dir)
    cmd = [
        _resolve_blender_bin(),
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
        "--python-expr",
        probe_code,
    ]
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"Blender D6 probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert any(ln.startswith("D6_CONFINEMENT_OK:") for ln in proc.stdout.splitlines()), proc.stdout
    assert not outside_escape.exists()
    assert outside_sentinel.read_bytes() == b"OUTSIDE_SENTINEL_UNTOUCHED"


def test_d7_blender_relative_slashslash_path_blocked(tmp_path: Path) -> None:
    """Verify D7 live in headless Blender 5.2.5 LTS: '//' relative paths are blocked everywhere.

    When bpy.data.filepath is non-empty, POSIX os.path.abspath('//x') preserves leading '//'.
    Verifies render_preview & render_final (BOTH LabCompositor active AND inactive),
    export_scene (ALL 5 formats: glb/gltf/blend/obj/stl), and render_sequence ALL reject
    '//...' / '///...' / ' //...' with SANDBOX_VIOLATION while creating ZERO files and preserving
    100% of escaping, dangling, and intra-directory symlink sentinels. Also confirms normal
    absolute paths inside the temp jail still render cleanly with LabCompositor active & inactive.
    """
    jail_dir = tmp_path / "d7_artifacts_jail"
    blend_dir = jail_dir / "blend_home"
    ok_renders_dir = jail_dir / "ok_renders"
    outside_dir = tmp_path / "d7_outside_jail"
    blend_dir.mkdir(parents=True, exist_ok=True)
    ok_renders_dir.mkdir(parents=True, exist_ok=True)
    outside_dir.mkdir(parents=True, exist_ok=True)

    outside_png_sentinel = outside_dir / "victim_outside.png"
    outside_png_sentinel.write_bytes(b"OUTSIDE_PNG_SENTINEL_D7_ORIG")
    outside_png_dangle = outside_dir / "dangling_outside.png"

    export_formats = ("glb", "gltf", "blend", "obj", "stl")
    outside_exp_sentinels: dict[str, Path] = {}
    outside_exp_dangles: dict[str, Path] = {}
    for fmt in export_formats:
        sent_path = outside_dir / f"victim_outside.{fmt}"
        sent_path.write_bytes(f"OUTSIDE_EXP_SENTINEL_{fmt}".encode("ascii"))
        outside_exp_sentinels[fmt] = sent_path
        outside_exp_dangles[fmt] = outside_dir / f"dangling_outside.{fmt}"

    intra_sentinel = blend_dir / "intra_sentinel.png"
    intra_sentinel.write_bytes(b"INTRA_SENTINEL_D7_ORIG")

    # Plant escaping, dangling, and intra-directory symlinks inside the .blend's directory
    (blend_dir / "link_escape_exist.png").symlink_to(outside_png_sentinel)
    (blend_dir / "link_escape_dangle.png").symlink_to(outside_png_dangle)
    (blend_dir / "link_intra.png").symlink_to(intra_sentinel)
    for fmt in export_formats:
        (blend_dir / f"link_escape_exist.{fmt}").symlink_to(outside_exp_sentinels[fmt])
        (blend_dir / f"link_dangle.{fmt}").symlink_to(outside_exp_dangles[fmt])

    saved_blend = blend_dir / "saved_lab.blend"
    probe_code = f"""
import json, os, sys
from pathlib import Path
import bpy

repo_root = {str(REPO_ROOT)!r}
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from blender_addon.command_registry import CommandError, create_default_registry
from blender_addon.protocol import ERROR_INVALID_PARAMS, ERROR_SANDBOX_VIOLATION
from scene_builder.compositor import is_lab_compositor_active

blend_dir = Path({str(blend_dir)!r})
ok_renders_dir = Path({str(ok_renders_dir)!r})
outside_dir = Path({str(outside_dir)!r})
saved_blend = Path({str(saved_blend)!r})

reg = create_default_registry()
reg.dispatch("build_elements_lab", {{"preset": "full_lit", "reset_scene": True}})
bpy.ops.wm.save_as_mainfile(filepath=str(saved_blend))
assert bpy.data.filepath and Path(bpy.data.filepath).resolve() == saved_blend.resolve()

# Snapshot directory entries right after saving .blend
blend_dir_before = sorted(p.name for p in blend_dir.iterdir())
outside_dir_before = sorted(p.name for p in outside_dir.iterdir())

scene = bpy.context.scene
assert is_lab_compositor_active(scene) is True

still_payloads = (
    "//link_escape_exist.png",
    "//link_escape_dangle.png",
    "//link_intra.png",
    "//new_unwanted.png",
    "//../outside.png",
    "///escape.png",
    "//",
    " //link_escape_exist.png",
)
common_render = {{
    "width": 64,
    "height": 36,
    "samples": 1,
    "engine": "CYCLES",
    "denoise": False,
    "glare": False,
}}

def assert_stills_blocked(phase_label):
    for cmd_name in ("render_preview", "render_final"):
        for payload in still_payloads:
            try:
                reg.dispatch(cmd_name, {{**common_render, "output_path": payload}})
                raise AssertionError(f"{{phase_label}} {{cmd_name}} allowed {{payload!r}}")
            except CommandError as exc:
                assert exc.error_code == ERROR_SANDBOX_VIOLATION, (
                    f"{{phase_label}} {{cmd_name}}({{payload!r}}) got {{exc.error_code}}"
                )
        # Preserve ERROR_INVALID_PARAMS for non-str / empty / whitespace-only paths
        for empty_val in (None, "", "   ", 123):
            try:
                reg.dispatch(cmd_name, {{**common_render, "output_path": empty_val}})
                raise AssertionError(f"{{phase_label}} {{cmd_name}} allowed {{empty_val!r}}")
            except CommandError as exc:
                assert exc.error_code == ERROR_INVALID_PARAMS, (
                    f"{{phase_label}} {{cmd_name}}({{empty_val!r}}) got {{exc.error_code}}"
                )

# 1. LabCompositor ACTIVE: render_preview & render_final reject all '//' payloads
assert_stills_blocked("active")

# 2. export_scene across ALL 5 formats rejects all '//' payloads with SANDBOX_VIOLATION
export_formats = ("glb", "gltf", "blend", "obj", "stl")
for fmt in export_formats:
    exp_payloads = (
        f"//link_escape_exist.{{fmt}}",
        f"//link_dangle.{{fmt}}",
        f"//new_export.{{fmt}}",
        f"//../outside.{{fmt}}",
        f"///escape.{{fmt}}",
        "//",
        f" //link_escape_exist.{{fmt}}",
    )
    for payload in exp_payloads:
        try:
            reg.dispatch("export_scene", {{"format": fmt, "output_path": payload}})
            raise AssertionError(f"export_scene({{fmt}}) allowed {{payload!r}}")
        except CommandError as exc:
            assert exc.error_code == ERROR_SANDBOX_VIOLATION, (
                f"export_scene({{fmt}}, {{payload!r}}) got {{exc.error_code}}"
            )
    for empty_val in (None, "", "   ", 123):
        try:
            reg.dispatch("export_scene", {{"format": fmt, "output_path": empty_val}})
            raise AssertionError(f"export_scene({{fmt}}) allowed {{empty_val!r}}")
        except CommandError as exc:
            assert exc.error_code == ERROR_INVALID_PARAMS, (
                f"export_scene({{fmt}}, {{empty_val!r}}) got {{exc.error_code}}"
            )

# 3. render_sequence rejects '//' output_dir values with SANDBOX_VIOLATION
for seq_dir_payload in ("//seq", "//", "//../outside_seq", "///seq", " //seq"):
    try:
        reg.dispatch("render_sequence", {{
            **common_render,
            "output_dir": seq_dir_payload,
            "frame_start": 0,
            "frame_end": 0,
        }})
        raise AssertionError(f"render_sequence allowed output_dir={{seq_dir_payload!r}}")
    except CommandError as exc:
        assert exc.error_code == ERROR_SANDBOX_VIOLATION, (
            f"render_sequence({{seq_dir_payload!r}}) got {{exc.error_code}}"
        )

# 4. Normal absolute paths inside jail still render cleanly with LabCompositor ACTIVE
for cmd_name, fname in (
    ("render_preview", "valid_active_prev.png"),
    ("render_final", "valid_active_final.png"),
):
    out_p = ok_renders_dir / fname
    res = reg.dispatch(cmd_name, {{**common_render, "output_path": str(out_p)}})
    assert out_p.is_file() and out_p.stat().st_size > 100
    assert out_p.read_bytes().startswith(b"\\x89PNG\\r\\n\\x1a\\n")
    assert Path(res["output_path"]).resolve() == out_p.resolve()

# 5. LabCompositor INACTIVE fallback: render_preview & render_final reject all '//' payloads
#    AND normal absolute paths still render cleanly
scene.compositing_node_group = None
assert is_lab_compositor_active(scene) is False
assert_stills_blocked("inactive")

for cmd_name, fname in (
    ("render_preview", "valid_inactive_prev.png"),
    ("render_final", "valid_inactive_final.png"),
):
    out_p = ok_renders_dir / fname
    res = reg.dispatch(cmd_name, {{**common_render, "output_path": str(out_p)}})
    assert out_p.is_file() and out_p.stat().st_size > 100
    assert out_p.read_bytes().startswith(b"\\x89PNG\\r\\n\\x1a\\n")
    assert Path(res["output_path"]).resolve() == out_p.resolve()

# 6. Zero new files created inside blend_dir or outside_dir
assert sorted(p.name for p in blend_dir.iterdir()) == blend_dir_before
assert sorted(p.name for p in outside_dir.iterdir()) == outside_dir_before

print("D7_SLASHSLASH_BLOCKED_OK:" + json.dumps({{
    "still_payloads": len(still_payloads),
    "export_formats": len(export_formats),
    "valid_renders": 4,
}}))
"""
    env = dict(os.environ)
    env["BLENDER_MCP_ARTIFACTS_DIR"] = str(jail_dir)
    cmd = [
        _resolve_blender_bin(),
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
        "--python-expr",
        probe_code,
    ]
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"Blender D7 probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert any(ln.startswith("D7_SLASHSLASH_BLOCKED_OK:") for ln in proc.stdout.splitlines()), proc.stdout

    # Host-side invariant checks: zero escaped files, 100% sentinel bytes intact, 4 valid PNGs
    assert outside_png_sentinel.read_bytes() == b"OUTSIDE_PNG_SENTINEL_D7_ORIG"
    assert not outside_png_dangle.exists()
    assert intra_sentinel.read_bytes() == b"INTRA_SENTINEL_D7_ORIG"
    for fmt in export_formats:
        assert outside_exp_sentinels[fmt].read_bytes() == f"OUTSIDE_EXP_SENTINEL_{fmt}".encode("ascii")
        assert not outside_exp_dangles[fmt].exists()
    for fname in (
        "valid_active_prev.png",
        "valid_active_final.png",
        "valid_inactive_prev.png",
        "valid_inactive_final.png",
    ):
        rendered = ok_renders_dir / fname
        assert rendered.is_file() and rendered.stat().st_size > 100
        assert rendered.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_d8_backslash_path_normalization_blocked(tmp_path: Path) -> None:
    """Verify D8 live in headless Blender 5.2.5 LTS: backslash '\\' paths are blocked everywhere.

    On Linux, Python os.path.* treats '\\' as a literal character while Blender's C render-output
    path normalizer converts '\\' to '/' and collapses '..' segments even with bpy.data.filepath == ''
    and ZERO escaping symlinks. Verifies:
    1. render_sequence rejects '<jail>/a/b/..\\..\\..\\outside' and '<jail>/a/..\\sym_dir' with
       ERROR_SANDBOX_VIOLATION strictly pre-mkdir (zero dirs created, zero outside writes).
    2. render_preview & render_final (BOTH LabCompositor active AND inactive) reject backslash
       traversal, intra-dir symlink bypass, and relative '\\' payloads with ERROR_SANDBOX_VIOLATION,
       preserving 100% of sentinels and creating zero files.
    3. export_scene across ALL 5 formats (glb/gltf/blend/obj/stl) rejects backslash paths with
       ERROR_SANDBOX_VIOLATION, leaving all sentinels untouched.
    4. Positive controls: valid normal POSIX paths render cleanly across render_sequence,
       render_preview, and render_final (both active & inactive).
    """
    jail_dir = tmp_path / "d8_jail"
    sub_a = jail_dir / "a"
    sub_ab = sub_a / "b"
    ok_renders_dir = jail_dir / "ok_renders"
    ok_seq_dir = jail_dir / "ok_seq"
    outside_dir = tmp_path / "d8_outside"
    outside_sym_target = tmp_path / "d8_outside_sym_target"
    cwd_dir = tmp_path / "d8_cwd"

    for d in (sub_ab, ok_renders_dir, outside_dir, outside_sym_target, cwd_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Sentinels outside the jail (NO escaping symlinks anywhere in jail_dir during Phase 1)
    outside_seq_victim = outside_dir / "frame_0000.png"
    outside_seq_victim.write_bytes(b"OUTSIDE_SEQ_VICTIM_D8_ORIG")
    outside_still_victim = outside_dir / "victim.png"
    outside_still_victim.write_bytes(b"OUTSIDE_STILL_VICTIM_D8_ORIG")
    outside_still_new = outside_dir / "new.png"

    export_formats = ("glb", "gltf", "blend", "obj", "stl")
    outside_exp_sentinels: dict[str, Path] = {}
    outside_exp_new: dict[str, Path] = {}
    for fmt in export_formats:
        sent_p = outside_dir / f"victim.{fmt}"
        sent_p.write_bytes(f"OUTSIDE_EXP_D8_{fmt}".encode("ascii"))
        outside_exp_sentinels[fmt] = sent_p
        outside_exp_new[fmt] = outside_dir / f"new.{fmt}"

    # Intra-directory symlink inside <jail>/a/b (strictly non-escaping)
    intra_sentinel = sub_ab / "intra_sentinel.png"
    intra_sentinel.write_bytes(b"INTRA_SENTINEL_D8_ORIG")
    (sub_ab / "intra_link.png").symlink_to(intra_sentinel)

    # Isolated CWD sentinel + symlink so relative '\\link.png' / '\/link.png' / '/\link.png' are testable
    cwd_sentinel = cwd_dir / "cwd_sentinel.png"
    cwd_sentinel.write_bytes(b"CWD_SENTINEL_D8_ORIG")
    (cwd_dir / "link.png").symlink_to(cwd_sentinel)

    # Outside target for Phase 2 symlinked sibling directory (<jail>/sym_dir -> outside_sym_target)
    outside_sym_victim = outside_sym_target / "frame_0000.png"
    outside_sym_victim.write_bytes(b"OUTSIDE_SYMTARGET_D8_ORIG")

    cfg = {
        "repo_root": str(REPO_ROOT),
        "jail_dir": str(jail_dir),
        "sub_a": str(sub_a),
        "sub_ab": str(sub_ab),
        "ok_renders_dir": str(ok_renders_dir),
        "ok_seq_dir": str(ok_seq_dir),
        "outside_dir": str(outside_dir),
        "outside_sym_target": str(outside_sym_target),
        "cwd_dir": str(cwd_dir),
        "seq_escape_dir": f"{sub_ab}/..\\..\\..\\d8_outside",
        "seq_symdir_escape": f"{sub_a}/..\\sym_dir",
        "still_payloads": [
            f"{sub_ab}/..\\..\\..\\d8_outside\\victim.png",
            f"{sub_ab}/..\\..\\..\\d8_outside\\new.png",
            f"{sub_ab}/\\intra_link.png",
            "\\\\link.png",
            "\\/link.png",
            "/\\link.png",
        ],
        "export_formats": list(export_formats),
    }

    probe_code = f"""
import json, sys
from pathlib import Path
import bpy

cfg = json.loads({json.dumps(cfg)!r})
if cfg["repo_root"] not in sys.path:
    sys.path.insert(0, cfg["repo_root"])

from blender_addon.command_registry import CommandError, create_default_registry
from blender_addon.protocol import ERROR_INVALID_PARAMS, ERROR_SANDBOX_VIOLATION
from scene_builder.compositor import is_lab_compositor_active

jail_dir = Path(cfg["jail_dir"])
sub_a = Path(cfg["sub_a"])
sub_ab = Path(cfg["sub_ab"])
ok_renders_dir = Path(cfg["ok_renders_dir"])
ok_seq_dir = Path(cfg["ok_seq_dir"])
outside_dir = Path(cfg["outside_dir"])
outside_sym_target = Path(cfg["outside_sym_target"])
cwd_dir = Path(cfg["cwd_dir"])

reg = create_default_registry()
reg.dispatch("build_elements_lab", {{"preset": "full_lit", "reset_scene": True}})

# Verify zero saved .blend precondition
assert bpy.data.filepath == "", f"Expected empty bpy.data.filepath, got {{bpy.data.filepath!r}}"
scene = bpy.context.scene
assert is_lab_compositor_active(scene) is True

sub_a_before = sorted(p.name for p in sub_a.iterdir())
sub_ab_before = sorted(p.name for p in sub_ab.iterdir())
outside_before = sorted(p.name for p in outside_dir.iterdir())
cwd_before = sorted(p.name for p in cwd_dir.iterdir())

common_render = {{
    "width": 64,
    "height": 36,
    "samples": 1,
    "engine": "CYCLES",
    "denoise": False,
    "glare": False,
}}

# 1. Phase 1 (NO saved .blend, NO escaping symlinks): render_sequence traversal blocked pre-mkdir
for pat in ("frame_{{frame:04d}}.png", "new_{{frame:04d}}.png"):
    try:
        reg.dispatch("render_sequence", {{
            **common_render,
            "output_dir": cfg["seq_escape_dir"],
            "filename_pattern": pat,
            "frame_start": 0,
            "frame_end": 0,
        }})
        raise AssertionError(f"render_sequence allowed backslash output_dir with pat={{pat!r}}")
    except CommandError as exc:
        assert exc.error_code == ERROR_SANDBOX_VIOLATION, f"Expected SANDBOX_VIOLATION, got {{exc.error_code}}"

assert sorted(p.name for p in sub_ab.iterdir()) == sub_ab_before
assert sorted(p.name for p in outside_dir.iterdir()) == outside_before

# 2. render_preview & render_final blocked for all backslash payloads (active & inactive)
def assert_stills_blocked(phase_label):
    for cmd_name in ("render_preview", "render_final"):
        for payload in cfg["still_payloads"]:
            try:
                reg.dispatch(cmd_name, {{**common_render, "output_path": payload}})
                raise AssertionError(f"{{phase_label}} {{cmd_name}} allowed {{payload!r}}")
            except CommandError as exc:
                assert exc.error_code == ERROR_SANDBOX_VIOLATION, (
                    f"{{phase_label}} {{cmd_name}}({{payload!r}}) got {{exc.error_code}}"
                )
        for empty_val in (None, "", "   ", 123, []):
            try:
                reg.dispatch(cmd_name, {{**common_render, "output_path": empty_val}})
                raise AssertionError(f"{{phase_label}} {{cmd_name}} allowed {{empty_val!r}}")
            except CommandError as exc:
                assert exc.error_code == ERROR_INVALID_PARAMS, (
                    f"{{phase_label}} {{cmd_name}}({{empty_val!r}}) got {{exc.error_code}}"
                )

assert_stills_blocked("active")

# 3. export_scene across ALL 5 formats rejects backslash paths with SANDBOX_VIOLATION
for fmt in cfg["export_formats"]:
    exp_payloads = (
        f"{{sub_ab}}/..\\\\..\\\\..\\\\d8_outside\\\\victim.{{fmt}}",
        f"{{sub_ab}}/..\\\\..\\\\..\\\\d8_outside\\\\new.{{fmt}}",
        f"\\\\\\\\link.{{fmt}}",
        f"\\\\/link.{{fmt}}",
        f"/\\\\link.{{fmt}}",
    )
    for payload in exp_payloads:
        try:
            reg.dispatch("export_scene", {{"format": fmt, "output_path": payload}})
            raise AssertionError(f"export_scene({{fmt}}) allowed {{payload!r}}")
        except CommandError as exc:
            assert exc.error_code == ERROR_SANDBOX_VIOLATION, (
                f"export_scene({{fmt}}, {{payload!r}}) got {{exc.error_code}}"
            )
    for empty_val in (None, "", "   ", 123, []):
        try:
            reg.dispatch("export_scene", {{"format": fmt, "output_path": empty_val}})
            raise AssertionError(f"export_scene({{fmt}}) allowed {{empty_val!r}}")
        except CommandError as exc:
            assert exc.error_code == ERROR_INVALID_PARAMS, (
                f"export_scene({{fmt}}, {{empty_val!r}}) got {{exc.error_code}}"
            )

# 4. Positive controls (LabCompositor ACTIVE): render_sequence, render_preview, render_final
seq_res = reg.dispatch("render_sequence", {{
    **common_render,
    "output_dir": str(ok_seq_dir),
    "filename_pattern": "frame_{{frame:04d}}.png",
    "frame_start": 0,
    "frame_end": 0,
}})
assert seq_res["frames_rendered"] == 1
seq_out = ok_seq_dir / "frame_0000.png"
assert seq_out.is_file() and seq_out.stat().st_size > 100
assert seq_out.read_bytes().startswith(b"\\x89PNG\\r\\n\\x1a\\n")

for cmd_name, fname in (
    ("render_preview", "valid_active_prev.png"),
    ("render_final", "valid_active_final.png"),
):
    out_p = ok_renders_dir / fname
    res = reg.dispatch(cmd_name, {{**common_render, "output_path": str(out_p)}})
    assert out_p.is_file() and out_p.stat().st_size > 100
    assert out_p.read_bytes().startswith(b"\\x89PNG\\r\\n\\x1a\\n")
    assert Path(res["output_path"]).resolve() == out_p.resolve()

# 5. LabCompositor INACTIVE fallback: all backslash payloads blocked + positive controls render cleanly
scene.compositing_node_group = None
assert is_lab_compositor_active(scene) is False
assert_stills_blocked("inactive")

for cmd_name, fname in (
    ("render_preview", "valid_inactive_prev.png"),
    ("render_final", "valid_inactive_final.png"),
):
    out_p = ok_renders_dir / fname
    res = reg.dispatch(cmd_name, {{**common_render, "output_path": str(out_p)}})
    assert out_p.is_file() and out_p.stat().st_size > 100
    assert out_p.read_bytes().startswith(b"\\x89PNG\\r\\n\\x1a\\n")
    assert Path(res["output_path"]).resolve() == out_p.resolve()

# 6. Phase 2: Symlinked sibling directory (<jail>/sym_dir -> outside_sym_target) blocked pre-mkdir
(jail_dir / "sym_dir").symlink_to(outside_sym_target)
sym_target_before = sorted(p.name for p in outside_sym_target.iterdir())
try:
    reg.dispatch("render_sequence", {{
        **common_render,
        "output_dir": cfg["seq_symdir_escape"],
        "filename_pattern": "frame_{{frame:04d}}.png",
        "frame_start": 0,
        "frame_end": 0,
    }})
    raise AssertionError("render_sequence allowed symlinked sibling dir backslash traversal")
except CommandError as exc:
    assert exc.error_code == ERROR_SANDBOX_VIOLATION, f"Expected SANDBOX_VIOLATION, got {{exc.error_code}}"

assert sorted(p.name for p in sub_a.iterdir()) == sub_a_before
assert sorted(p.name for p in sub_ab.iterdir()) == sub_ab_before
assert sorted(p.name for p in outside_dir.iterdir()) == outside_before
assert sorted(p.name for p in outside_sym_target.iterdir()) == sym_target_before
assert sorted(p.name for p in cwd_dir.iterdir()) == cwd_before

print("D8_BACKSLASH_BLOCKED_OK:" + json.dumps({{
    "still_payloads": len(cfg["still_payloads"]),
    "export_formats": len(cfg["export_formats"]),
    "valid_renders": 5,
}}))
"""
    env = dict(os.environ)
    env["BLENDER_MCP_ARTIFACTS_DIR"] = str(jail_dir)
    cmd = [
        _resolve_blender_bin(),
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
        "--python-expr",
        probe_code,
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(cwd_dir),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"Blender D8 probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert any(ln.startswith("D8_BACKSLASH_BLOCKED_OK:") for ln in proc.stdout.splitlines()), proc.stdout

    # Host-side invariant checks: zero escaped files, zero created dirs, 100% sentinel bytes intact
    assert outside_seq_victim.read_bytes() == b"OUTSIDE_SEQ_VICTIM_D8_ORIG"
    assert outside_still_victim.read_bytes() == b"OUTSIDE_STILL_VICTIM_D8_ORIG"
    assert not outside_still_new.exists()
    assert intra_sentinel.read_bytes() == b"INTRA_SENTINEL_D8_ORIG"
    assert cwd_sentinel.read_bytes() == b"CWD_SENTINEL_D8_ORIG"
    assert outside_sym_victim.read_bytes() == b"OUTSIDE_SYMTARGET_D8_ORIG"
    for fmt in export_formats:
        assert outside_exp_sentinels[fmt].read_bytes() == f"OUTSIDE_EXP_D8_{fmt}".encode("ascii")
        assert not outside_exp_new[fmt].exists()

    assert sorted(p.name for p in sub_a.iterdir()) == ["b"]
    assert sorted(p.name for p in sub_ab.iterdir()) == ["intra_link.png", "intra_sentinel.png"]
    assert sorted(p.name for p in cwd_dir.iterdir()) == ["cwd_sentinel.png", "link.png"]

    for rendered in (
        ok_seq_dir / "frame_0000.png",
        ok_renders_dir / "valid_active_prev.png",
        ok_renders_dir / "valid_active_final.png",
        ok_renders_dir / "valid_inactive_prev.png",
        ok_renders_dir / "valid_inactive_final.png",
    ):
        assert rendered.is_file() and rendered.stat().st_size > 100
        assert rendered.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


# ---------------------------------------------------------------------------
# 3. Canonical Artifacts Deliverables Verification (.blend, .glb, 9 Stills, MP4)
# ---------------------------------------------------------------------------


def test_canonical_blend_archive_integrity() -> None:
    """Inspect artifacts/neon_elements_lab.blend headlessly in Blender 5.2.5 LTS."""
    blend_path = ARTIFACTS_DIR / "neon_elements_lab.blend"
    assert blend_path.is_file() and blend_path.stat().st_size > 1_000_000

    probe_code = """
import json, sys, bpy
from mathutils.bvhtree import BVHTree

sc = bpy.context.scene
missing_ext = []
for img in bpy.data.images:
    if img.source == 'FILE' and img.packed_file is None:
        missing_ext.append(img.name)

forbidden_out = []
for ng in bpy.data.node_groups:
    if ng.bl_idname == 'CompositorNodeTree':
        for n in ng.nodes:
            if n.bl_idname == 'CompositorNodeOutputFile':
                forbidden_out.append((ng.name, n.name))

def bvh_overlap(name_a, name_b):
    oa = bpy.data.objects[name_a]
    ob = bpy.data.objects[name_b]
    deps = bpy.context.evaluated_depsgraph_get()
    ba = BVHTree.FromObject(oa, deps)
    bb = BVHTree.FromObject(ob, deps)
    return len(ba.overlap(bb))

sc.frame_set(132)
f132_argon_visible = (not bpy.data.objects['Argon_Plasma_Core'].hide_viewport) and (not bpy.data.objects['Argon_Plasma_Core'].hide_render)
f132_neon_hidden = bpy.data.objects['Neon_Plasma_Core'].hide_viewport and bpy.data.objects['Neon_Plasma_Core'].hide_render

sc.frame_set(640)
f640_both_visible = (
    (not bpy.data.objects['Argon_Plasma_Core'].hide_viewport)
    and (not bpy.data.objects['Argon_Plasma_Core'].hide_render)
    and (not bpy.data.objects['Neon_Plasma_Core'].hide_viewport)
    and (not bpy.data.objects['Neon_Plasma_Core'].hide_render)
)
overlaps = {
    'argon_glass': bvh_overlap('Argon_Plasma_Core', 'Argon_Tube_Glass'),
    'argon_cathode': bvh_overlap('Argon_Plasma_Core', 'Argon_Cathode_Cup'),
    'argon_anode': bvh_overlap('Argon_Plasma_Core', 'Argon_Anode_Cup'),
    'neon_glass': bvh_overlap('Neon_Plasma_Core', 'Neon_Tube_Glass'),
    'neon_cathode': bvh_overlap('Neon_Plasma_Core', 'Neon_Cathode_Cup'),
    'neon_anode': bvh_overlap('Neon_Plasma_Core', 'Neon_Anode_Cup'),
}

info = {
    'fps': sc.render.fps,
    'frame_start': sc.frame_start,
    'frame_end': sc.frame_end,
    'compositor': sc.compositing_node_group.name if sc.compositing_node_group else None,
    'compositor_device': sc.render.compositor_device,
    'dither_intensity': sc.render.dither_intensity,
    'use_persistent_data': sc.render.use_persistent_data,
    'view_transform': sc.view_settings.view_transform,
    'look': sc.view_settings.look,
    'missing_ext': missing_ext,
    'forbidden_out': forbidden_out,
    'markers_count': len(sc.timeline_markers),
    'cameras_count': len([o for o in bpy.data.objects if o.type == 'CAMERA']),
    'packed_images': len([i for i in bpy.data.images if i.packed_file is not None]),
    'f132_argon_visible': f132_argon_visible,
    'f132_neon_hidden': f132_neon_hidden,
    'f640_both_visible': f640_both_visible,
    'overlaps': overlaps,
}
print('BLEND_AUDIT_JSON:' + json.dumps(info))
"""
    cmd = [
        _resolve_blender_bin(),
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
        str(blend_path),
        "--python-expr",
        probe_code,
    ]
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Scene.use_nodes" not in proc.stderr
    marker_line = next(
        (ln for ln in proc.stdout.splitlines() if ln.startswith("BLEND_AUDIT_JSON:")),
        None,
    )
    assert marker_line is not None, proc.stdout
    info = json.loads(marker_line.split("BLEND_AUDIT_JSON:", 1)[1])

    assert info["fps"] == 24
    assert info["frame_start"] == 0 and info["frame_end"] == 839
    assert info["compositor"] == "LabCompositor"
    assert info["compositor_device"] == "CPU"
    assert info["dither_intensity"] == 0.0
    assert info["use_persistent_data"] is True
    assert info["view_transform"] == "AgX"
    assert info["look"] == "AgX - Punchy"
    assert info["missing_ext"] == []
    assert info["forbidden_out"] == []
    assert info["markers_count"] == 19
    assert info["cameras_count"] == 26
    assert info["packed_images"] >= 26
    assert info["f132_argon_visible"] is True
    assert info["f132_neon_hidden"] is True
    assert info["f640_both_visible"] is True
    assert all(v == 0 for v in info["overlaps"].values()), f"BVH overlap: {info['overlaps']}"


def test_canonical_glb_export_integrity() -> None:
    """Verify artifacts/neon_elements_lab.glb structure, VFX materials, and PBR extensions."""
    glb_path = ARTIFACTS_DIR / "neon_elements_lab.glb"
    assert glb_path.is_file() and glb_path.stat().st_size > 1_000_000
    gltf = _parse_glb_json(glb_path)

    ext_used = set(gltf.get("extensionsUsed", []))
    assert "KHR_materials_emissive_strength" in ext_used
    assert "KHR_materials_transmission" in ext_used
    assert "KHR_materials_ior" in ext_used
    assert "KHR_lights_punctual" in ext_used

    node_names = {n.get("name", "") for n in gltf.get("nodes", [])}
    for req in (
        "Bench_Top",
        "Argon_Plasma_Core",
        "Carbon_Flame_Cone",
        "Carbon_Flame_Plume",
        "Hydrogen_Flame_Plume",
        "Neon_Plasma_Core",
        "PSU_Argon_G5000",
        "PSU_Neon_G5000",
    ):
        assert req in node_names, f"Missing node {req} in GLB"

    # Zero empty white fallback materials
    empty_fallbacks = [
        m.get("name")
        for m in gltf.get("materials", [])
        if "pbrMetallicRoughness" not in m and "extensions" not in m
    ]
    assert empty_fallbacks == [], f"Empty fallback materials in GLB: {empty_fallbacks}"


def test_canonical_9_hd_hero_stills() -> None:
    """Verify all 9 canonical 1920x1080 hero stills exist, are distinct, and visually populated."""
    seen_hashes: set[str] = set()
    for fname in CANONICAL_HERO_STILLS:
        p = RENDERS_DIR / fname
        assert p.is_file(), f"Missing canonical hero still: {p}"
        assert p.stat().st_size > 15_000, f"Hero still suspiciously small: {p}"
        with Image.open(p) as img:
            assert img.size == (1920, 1080), f"Expected 1920x1080 for {fname}, got {img.size}"
            arr = np.asarray(img.convert("RGB"))
            assert float(arr.mean()) > 4.0, f"Hero still too dark/black: {fname}"
            assert float(arr.std()) > 8.0, f"Hero still flat/uniform: {fname}"
        import hashlib

        h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert h not in seen_hashes, f"Duplicate hero still hash: {fname}"
        seen_hashes.add(h)


def test_canonical_35s_mp4_film_integrity() -> None:
    """Verify artifacts/gemini_elements_3d_reproduction.mp4 streams, faststart, audio & frames."""
    mp4_path = ARTIFACTS_DIR / "gemini_elements_3d_reproduction.mp4"
    assert mp4_path.is_file() and mp4_path.stat().st_size > 500_000

    # 1. Verify moov strictly precedes mdat (+faststart)
    atoms = _mp4_top_level_atoms(mp4_path)
    assert "moov" in atoms and "mdat" in atoms
    assert atoms.index("moov") < atoms.index("mdat"), f"MP4 missing faststart: {atoms}"

    # 2. Verify ffprobe streams & exact 35.0 s / 24 fps / 840 frames / 48 kHz stereo AAC
    ffprobe_bin = shutil.which("ffprobe")
    assert ffprobe_bin is not None
    proc = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(mp4_path),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
        check=True,
    )
    meta = json.loads(proc.stdout)
    fmt = meta["format"]
    assert abs(float(fmt["duration"]) - 35.0) <= 0.08

    v_streams = [s for s in meta["streams"] if s["codec_type"] == "video"]
    a_streams = [s for s in meta["streams"] if s["codec_type"] == "audio"]
    assert len(v_streams) == 1 and len(a_streams) == 1

    vs = v_streams[0]
    assert vs["codec_name"] == "h264"
    assert vs["pix_fmt"] == "yuv420p"
    assert vs["r_frame_rate"] == "24/1"
    assert int(vs["nb_frames"]) == 840
    assert int(vs["width"]) >= 640 and int(vs["height"]) >= 360

    aus = a_streams[0]
    assert aus["codec_name"] == "aac"
    assert int(aus["sample_rate"]) == 48_000
    assert int(aus["channels"]) == 2

    # 3. Verify non-silent decoded stereo audio & distinct visual scenes via PyAV
    import av

    with av.open(str(mp4_path)) as container:
        a_chunks = []
        for frame in container.decode(audio=0):
            a_chunks.append(frame.to_ndarray())
        audio_arr = np.concatenate(a_chunks, axis=1)
        assert audio_arr.shape[0] == 2
        rms = float(np.sqrt(np.mean(audio_arr.astype(np.float64) ** 2)))
        assert rms > 0.01, f"MP4 audio unexpectedly silent (rms={rms})"

    # 4. Sample frames across video (S04 ~5.5s, S19 ~26.7s, S20 ~32.5s) and verify distinct non-black frames
    with av.open(str(mp4_path)) as container:
        samples: dict[int, np.ndarray] = {}
        targets = {132, 444, 640, 714, 780, 839}
        for idx, frame in enumerate(container.decode(video=0)):
            if idx in targets:
                samples[idx] = frame.to_ndarray(format="rgb24")
        assert set(samples.keys()) == targets
        assert float(samples[132].mean()) > 5.0
        assert float(samples[444].mean()) > 5.0
        assert float(samples[640].mean()) > 5.0
        assert float(samples[714].mean()) < 1.5  # S19 fade-to-black
        assert float(samples[780][:, :, 2].mean()) > 150.0  # S20 royal-blue end card
        assert float(samples[839].mean()) < 1.5  # Terminal black
        # Ensure S04, S14, S19, S20 are visually distinct
        assert float(np.abs(samples[132].astype(np.float32) - samples[640].astype(np.float32)).mean()) > 5.0
        assert float(np.abs(samples[640].astype(np.float32) - samples[780].astype(np.float32)).mean()) > 20.0
