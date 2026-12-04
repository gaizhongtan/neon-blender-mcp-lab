"""Tier 2 opaque-box E2E tests: Cycles Rendering, Compositor, Exports, Audio & Film (F18-F19).

Module 2D covers boundary, edge, negative, bitstream-integrity, and audio-signal
invariants for:
  - F18: Cycles CPU + OIDN + AgX - Punchy + Blender 5.x CPU Compositor & Exports (6 tests)
  - F19: 48 kHz Stereo Physics-Synced Soundscape & End-to-End MCP Film Driver (6 tests)

Total: 12 `@pytest.mark.tier2` tests.

STRICT INVARIANTS:
  - Top-level imports strictly Python 3.12 stdlib + `pytest` + relative `.helpers`.
  - Zero internal SUT imports (`blender_addon`, `mcp_server`, `scene_builder`, `workbench_api`).
  - Zero mocks/stubs and zero vacuous test skips or expected-failure markers.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from .helpers import (
    AUDIO_CHANNELS,
    AUDIO_CUE_WINDOWS,
    AUDIO_SAMPLE_RATE,
    FILM_DURATION_SEC,
    FILM_FPS,
    FILM_FRAME_COUNT,
    SIGNATURE_HERO_SHOTS,
    STORYBOARD_SHOTS,
    BuiltLabSceneHandle,
    CanonicalArtifacts,
    McpStdioClient,
    TempArtifactManager,
    analyze_audio_rms_envelope,
    build_sut_env,
    compute_roi_stats,
    decode_image_rgb,
    extract_mcp_images,
    extract_mcp_tool_json,
    extract_mcp_tool_text,
    extract_video_frames_rgb,
    frame_mad,
    is_mcp_error_result,
    max_dbfs_in_window,
    mean_dbfs_in_window,
    parse_png_header,
    probe_media_container,
    run_subprocess_capture,
    sha256_file,
)

# =============================================================================
# Local Helper Functions
# =============================================================================


def _mcp_error_text(resp: Mapping[str, Any]) -> str:
    """Extract diagnostic error message from CallToolResult or JSON-RPC error."""
    txt = extract_mcp_tool_text(resp)
    if txt.strip():
        return txt.strip()
    err = resp.get("error")
    if isinstance(err, Mapping):
        parts = [str(err.get("message", "")), str(err.get("data", ""))]
        joined = " ".join(p for p in parts if p).strip()
        if joined:
            return joined
    return str(resp)


def _resolve_written_artifact(
    expected_path: Path,
    payload: Any,
    artifacts_dir: Path,
) -> Path:
    """Resolve an artifact path returned by MCP inside `artifacts_dir`."""
    resolved_root = artifacts_dir.resolve()
    if expected_path.is_file():
        return expected_path

    candidates: list[str] = []
    if isinstance(payload, Mapping):
        for container in (payload, payload.get("result")):
            if isinstance(container, Mapping):
                for key in ("path", "output_path", "file_path", "filepath", "output_file"):
                    val = container.get(key)
                    if isinstance(val, str) and val.strip():
                        candidates.append(val.strip())

    for raw in candidates:
        p = Path(raw)
        if not p.is_absolute():
            p = artifacts_dir / p
        if p.is_file():
            resolved = p.resolve()
            if resolved_root in resolved.parents or resolved == resolved_root:
                return p

    return expected_path


# =============================================================================
# Feature F18: Cycles CPU + OIDN + AgX - Punchy + Blender 5.x Compositor & Exports (6 Tests)
# =============================================================================


@pytest.mark.tier2
def test_t2_f18_render_preview_missing_camera_name_returns_is_error(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Feature: F18 — render_preview rejects an unknown camera name cleanly without writing an output image or crashing Blender."""
    _ = built_lab_scene
    out_name = temp_artifact_name("missing_cam.png")
    res = mcp_stdio_client.call_tool_raw(
        "render_preview",
        {
            "camera": "__e2e_nonexistent_camera_999__",
            "width": 160,
            "height": 90,
            "samples": 4,
            "output_name": out_name,
            "return_image": False,
        },
        timeout=60.0,
    )
    assert is_mcp_error_result(res), f"Unknown camera was accepted by render_preview: {res!r}"
    assert _mcp_error_text(res), "Expected non-empty error diagnostic for unknown camera"
    assert not temp_artifact_name.path_for(out_name).exists(), (
        "render_preview must not create an output image when camera is missing"
    )

    health = mcp_stdio_client.call_tool("blender_health", {}, timeout=30.0)
    assert not is_mcp_error_result(health)
    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier2
def test_t2_f18_render_preview_zero_negative_dimensions_and_samples_rejected(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Feature: F18 — render_preview rejects zero and negative width, height, and sample counts without creating files or crashing."""
    _ = built_lab_scene
    bad_cases: list[tuple[str, dict[str, Any]]] = [
        ("zero_width", {"width": 0, "height": 90, "samples": 4}),
        ("neg_width", {"width": -160, "height": 90, "samples": 4}),
        ("zero_height", {"width": 160, "height": 0, "samples": 4}),
        ("neg_height", {"width": 160, "height": -90, "samples": 4}),
        ("zero_samples", {"width": 160, "height": 90, "samples": 0}),
        ("neg_samples", {"width": 160, "height": 90, "samples": -8}),
    ]
    for label, params in bad_cases:
        out_name = temp_artifact_name(f"bad_{label}.png")
        res = mcp_stdio_client.call_tool_raw(
            "render_preview",
            {**params, "output_name": out_name, "return_image": False},
            timeout=60.0,
        )
        assert is_mcp_error_result(res), (
            f"render_preview accepted invalid boundary case {label} ({params!r}): {res!r}"
        )
        assert not temp_artifact_name.path_for(out_name).exists(), (
            f"render_preview wrote file for invalid case {label}"
        )

    health = mcp_stdio_client.call_tool("blender_health", {}, timeout=30.0)
    assert not is_mcp_error_result(health)
    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier2
def test_t2_f18_render_preview_invalid_engine_legacy_eevee_next_rejected(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Feature: F18 — render_preview rejects legacy Blender 4.x 'BLENDER_EEVEE_NEXT' and unknown render engine names on Blender 5.2 LTS."""
    _ = built_lab_scene
    for engine in ("BLENDER_EEVEE_NEXT", "INVALID_ENGINE_E2E_XYZ"):
        out_name = temp_artifact_name(f"bad_eng_{engine.lower()}.png")
        res = mcp_stdio_client.call_tool_raw(
            "render_preview",
            {
                "width": 160,
                "height": 90,
                "samples": 4,
                "engine": engine,
                "output_name": out_name,
                "return_image": False,
            },
            timeout=60.0,
        )
        assert is_mcp_error_result(res), (
            f"render_preview accepted invalid engine {engine!r}: {res!r}"
        )
        assert not temp_artifact_name.path_for(out_name).exists(), (
            f"render_preview wrote file for invalid engine {engine!r}"
        )

    scene_res = mcp_stdio_client.call_tool("get_scene_info", {"limit": 5}, timeout=30.0)
    assert not is_mcp_error_result(scene_res)
    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier2
def test_t2_f18_export_scene_unsupported_format_and_empty_filename_rejected(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Feature: F18 — export_scene rejects unsupported formats and empty/whitespace/dot filenames cleanly."""
    _ = built_lab_scene
    bad_cases: list[tuple[str, dict[str, Any], bool]] = [
        ("unsupported_fbx", {"format": "fbx", "output_name": temp_artifact_name("bad_fmt.fbx")}, True),
        ("unsupported_usdz", {"format": "usdz", "output_name": temp_artifact_name("bad_fmt.usdz")}, True),
        ("empty_format", {"format": "", "output_name": temp_artifact_name("empty_fmt.glb")}, True),
        ("empty_name", {"format": "glb", "output_name": ""}, False),
        ("whitespace_name", {"format": "glb", "output_name": "   "}, False),
        ("dot_name", {"format": "blend", "output_name": "."}, False),
    ]
    for label, args, check_absent in bad_cases:
        res = mcp_stdio_client.call_tool_raw("export_scene", args, timeout=60.0)
        assert is_mcp_error_result(res), (
            f"export_scene accepted invalid case {label} ({args!r}): {res!r}"
        )
        if check_absent:
            assert not temp_artifact_name.path_for(args["output_name"]).exists(), (
                f"export_scene unexpectedly wrote file for invalid case {label}"
            )

    health = mcp_stdio_client.call_tool("blender_health", {}, timeout=30.0)
    assert not is_mcp_error_result(health)
    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier2
def test_t2_f18_render_preview_return_image_false_omits_base64_blob(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
    artifacts_dir: Path,
) -> None:
    """Feature: F18 — render_preview(return_image=False) saves a valid Cycles CPU PNG to artifacts/ without embedding base64 ImageContent in the MCP response."""
    _ = mutable_lab_scene
    cam_res = mcp_stdio_client.call_tool("set_camera_view", {"preset": "hero_wide"}, timeout=30.0)
    assert not is_mcp_error_result(cam_res), f"set_camera_view(hero_wide) failed: {cam_res!r}"

    out_name = temp_artifact_name("no_b64_preview.png")
    res = mcp_stdio_client.call_tool(
        "render_preview",
        {
            "width": 160,
            "height": 90,
            "samples": 4,
            "engine": "CYCLES",
            "denoise": True,
            "glare": True,
            "output_name": out_name,
            "return_image": False,
        },
        timeout=120.0,
    )
    assert not is_mcp_error_result(res), f"render_preview(return_image=False) failed: {res!r}"

    images = extract_mcp_images(res)
    assert images == [], f"Expected zero ImageContent blocks when return_image=False, got {len(images)}"

    raw_text = extract_mcp_tool_text(res)
    assert "iVBORw0KGgo" not in raw_text, "Base64 PNG signature smuggled into TextContent"
    assert len(raw_text) < 16_384, f"TextContent unexpectedly huge ({len(raw_text)} chars) for return_image=False"

    try:
        payload = extract_mcp_tool_json(res)
    except (ValueError, TypeError):
        payload = None

    png_path = _resolve_written_artifact(temp_artifact_name.path_for(out_name), payload, artifacts_dir)
    assert png_path.is_file(), f"Expected written PNG at {png_path} (payload={payload!r})"
    assert artifacts_dir.resolve() in png_path.resolve().parents, (
        f"Written preview {png_path.resolve()} escaped artifacts_dir {artifacts_dir.resolve()}"
    )

    png = parse_png_header(png_path)
    assert png["valid"] is True and png["width"] == 160 and png["height"] == 90
    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier2
def test_t2_f18_render_glare_false_vs_glare_true_both_succeed_without_compositor_crash(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
    artifacts_dir: Path,
) -> None:
    """Feature: F18 — Cycles CPU preview rendering succeeds with both glare=False and glare=True on Blender 5.2 CPU Compositor without crashing or blanking the image."""
    _ = mutable_lab_scene
    cam_res = mcp_stdio_client.call_tool("set_camera_view", {"preset": "hero_wide"}, timeout=30.0)
    assert not is_mcp_error_result(cam_res), f"set_camera_view(hero_wide) failed: {cam_res!r}"

    off_name = temp_artifact_name("glare_off.png")
    on_name = temp_artifact_name("glare_on.png")

    res_off = mcp_stdio_client.call_tool(
        "render_preview",
        {
            "width": 240,
            "height": 135,
            "samples": 8,
            "engine": "CYCLES",
            "denoise": True,
            "glare": False,
            "output_name": off_name,
            "return_image": True,
        },
        timeout=120.0,
    )
    assert not is_mcp_error_result(res_off), f"render_preview(glare=False) failed: {res_off!r}"

    res_on = mcp_stdio_client.call_tool(
        "render_preview",
        {
            "width": 240,
            "height": 135,
            "samples": 8,
            "engine": "CYCLES",
            "denoise": True,
            "glare": True,
            "output_name": on_name,
            "return_image": True,
        },
        timeout=120.0,
    )
    assert not is_mcp_error_result(res_on), f"render_preview(glare=True) failed: {res_on!r}"

    def _get_png_bytes(res: Mapping[str, Any], name: str) -> bytes:
        imgs = extract_mcp_images(res)
        if imgs:
            return imgs[0][1]
        try:
            payload = extract_mcp_tool_json(res)
        except (ValueError, TypeError):
            payload = None
        path = _resolve_written_artifact(temp_artifact_name.path_for(name), payload, artifacts_dir)
        assert path.is_file(), f"Missing rendered PNG at {path}"
        return path.read_bytes()

    bytes_off = _get_png_bytes(res_off, off_name)
    bytes_on = _get_png_bytes(res_on, on_name)

    png_off = parse_png_header(bytes_off)
    png_on = parse_png_header(bytes_on)
    assert png_off["valid"] is True and png_off["width"] == 240 and png_off["height"] == 135
    assert png_on["valid"] is True and png_on["width"] == 240 and png_on["height"] == 135

    rgb_off = decode_image_rgb(bytes_off)
    rgb_on = decode_image_rgb(bytes_on)
    stats_off = compute_roi_stats(rgb_off)
    stats_on = compute_roi_stats(rgb_on)

    assert stats_off["max_luma"] >= 35.0 and stats_off["luma_std"] >= 2.0, (
        f"glare=False produced blank/flat image: {stats_off!r}"
    )
    assert stats_on["max_luma"] >= 35.0 and stats_on["luma_std"] >= 2.0, (
        f"glare=True produced blank/flat image: {stats_on!r}"
    )
    assert stats_on["mean_luma"] >= stats_off["mean_luma"] * 0.85, (
        f"Enabling glare darkened compositor output unexpectedly: "
        f"off={stats_off['mean_luma']:.2f}, on={stats_on['mean_luma']:.2f}"
    )
    assert frame_mad(rgb_off, rgb_on) > 0.0, "glare=False and glare=True produced byte-identical images"
    mcp_stdio_client.assert_clean_stdout()


# =============================================================================
# Feature F19: 48 kHz Stereo Physics-Synced Soundscape & MCP Film Driver (6 Tests)
# =============================================================================


@pytest.mark.tier2
def test_t2_f19_mp4_zero_corrupt_or_frozen_frames_across_all_20_shots(
    canonical_artifacts: CanonicalArtifacts,
    ffmpeg_bin: Path,
    ffprobe_bin: Path,
) -> None:
    """Feature: F19 — Canonical 35.0s MP4 decodes end-to-end with zero corrupt frames and shows real visual progression (zero frozen shots) across all 20 shots S01-S20."""
    try:
        mp4_path = canonical_artifacts.require_mp4()
    except FileNotFoundError as exc:
        pytest.fail(str(exc), pytrace=False)

    meta = probe_media_container(mp4_path, ffprobe_bin=ffprobe_bin)
    assert meta["has_video"] is True, f"Canonical MP4 missing video stream: {meta!r}"
    frame_count = int(meta["frame_count"])
    assert 838 <= frame_count <= 842, f"Expected 840 ± 2 frames, got {frame_count}"

    decode_proc = run_subprocess_capture(
        [str(ffmpeg_bin), "-v", "error", "-xerror", "-i", str(mp4_path), "-f", "null", "-"],
        timeout=90.0,
        text=True,
    )
    assert decode_proc.returncode == 0, (
        f"ffmpeg bitstream decode failed (rc={decode_proc.returncode}): {decode_proc.stderr}"
    )
    assert (decode_proc.stderr or "").strip() == "", (
        f"Corrupt packets/errors reported during full MP4 decode: {decode_proc.stderr}"
    )

    max_idx = frame_count - 1
    shot_ids = tuple(f"S{i:02d}" for i in range(1, 21))
    shot_triplets: dict[str, tuple[int, int, int]] = {}
    all_indices: list[int] = []
    for sid in shot_ids:
        shot = STORYBOARD_SHOTS[sid]
        s, e = int(shot["start_frame"]), int(shot["end_frame"])
        if sid == "S19":
            triplet = (min(max_idx, 615), min(max_idx, 645), min(max_idx, 680))
        elif sid == "S20":
            triplet = (min(max_idx, 720), min(max_idx, 770), min(max_idx, 832))
        else:
            triplet = (
                min(max_idx, s + 2),
                min(max_idx, (s + e) // 2),
                min(max_idx, max(s + 3, e - 3)),
            )
        shot_triplets[sid] = triplet
        all_indices.extend(triplet)

    frames = extract_video_frames_rgb(mp4_path, sorted(set(all_indices)), ffmpeg_bin=ffmpeg_bin)
    exp_shape = (int(meta["height"]), int(meta["width"]), 3)
    for idx, rgb in frames.items():
        assert rgb.shape == exp_shape, f"Frame {idx} shape {rgb.shape} != expected {exp_shape}"

    # Verify every shot midpoint is non-black and non-flat.
    mid_frames: list[Any] = []
    intra_mads: list[float] = []
    for sid in shot_ids:
        a, mid, b = shot_triplets[sid]
        mid_stats = compute_roi_stats(frames[mid])
        assert mid_stats["max_luma"] >= 18.0 and mid_stats["luma_std"] >= 1.5, (
            f"Shot {sid} midpoint f{mid} appears black or uniform flat: {mid_stats!r}"
        )
        mid_frames.append(frames[mid])
        intra = max(
            frame_mad(frames[a], frames[mid]),
            frame_mad(frames[mid], frames[b]),
            frame_mad(frames[a], frames[b]),
        )
        assert intra > 0.0, (
            f"Shot {sid} is completely frozen across triplet (f{a}, f{mid}, f{b})"
        )
        intra_mads.append(intra)

    # Cross-shot visual diversity across all 19 transitions.
    strong_transitions = 0
    for i in range(19):
        trans_mad = frame_mad(mid_frames[i], mid_frames[i + 1])
        assert trans_mad > 0.5, (
            f"Consecutive shots {shot_ids[i]} -> {shot_ids[i + 1]} are nearly identical (MAD={trans_mad:.3f})"
        )
        if trans_mad >= 1.5:
            strong_transitions += 1
    assert strong_transitions >= 17, (
        f"Expected >= 17/19 distinct shot transitions with MAD >= 1.5, got {strong_transitions}/19"
    )

    active_motion_shots = sum(1 for m in intra_mads if m >= 0.15)
    mean_intra_mad = sum(intra_mads) / len(intra_mads)
    assert active_motion_shots >= 16, (
        f"Too few shots exhibit continuous camera/VFX motion (MAD >= 0.15): {active_motion_shots}/20"
    )
    assert mean_intra_mad >= 0.25, (
        f"Mean intra-shot MAD across 20 shots too low: {mean_intra_mad:.4f}"
    )


@pytest.mark.tier2
def test_t2_f19_mp4_audio_no_dc_offset_and_no_hard_clipping(
    canonical_artifacts: CanonicalArtifacts,
    ffmpeg_bin: Path,
    ffprobe_bin: Path,
) -> None:
    """Feature: F19 — Canonical MP4 48 kHz stereo audio stream has negligible DC bias, no hard digital clipping, and active signal on both channels."""
    try:
        mp4_path = canonical_artifacts.require_mp4()
    except FileNotFoundError as exc:
        pytest.fail(str(exc), pytrace=False)

    env = analyze_audio_rms_envelope(
        mp4_path,
        window_sec=0.5,
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
    )
    assert env["sample_rate"] == AUDIO_SAMPLE_RATE
    assert env["channels"] == AUDIO_CHANNELS
    assert env["overall_rms"] > 0.001 and env["overall_dbfs"] > -55.0, (
        f"Canonical MP4 audio is effectively silent: rms={env['overall_rms']}, dbfs={env['overall_dbfs']}"
    )
    assert len(env["channel_overall_rms"]) == 2
    assert all(ch_rms > 0.001 for ch_rms in env["channel_overall_rms"]), (
        f"One stereo channel is silent: {env['channel_overall_rms']}"
    )
    assert env["max_abs_dc_offset"] < 0.015 and env["dc_offset"] < 0.015, (
        f"Excessive DC offset in MP4 audio: {env['max_abs_dc_offset']:.5f}"
    )
    assert all(abs(dc) < 0.015 for dc in env["channel_dc_offset"]), (
        f"Per-channel DC offset exceeded bound: {env['channel_dc_offset']}"
    )
    assert env["clipped_sample_ratio"] < 0.001, (
        f"Hard digital clipping detected: clipped_sample_ratio={env['clipped_sample_ratio']:.6f}"
    )
    assert 0.01 < env["peak_amplitude"] <= 1.05, (
        f"Peak amplitude out of valid unclipped range: {env['peak_amplitude']:.4f}"
    )


@pytest.mark.tier2
def test_t2_f19_mp4_audio_video_duration_drift_within_bounds(
    canonical_artifacts: CanonicalArtifacts,
    ffprobe_bin: Path,
) -> None:
    """Feature: F19 — Canonical MP4 video, audio, container, and frame-count durations agree within tight A/V sync tolerances around 35.0s."""
    try:
        mp4_path = canonical_artifacts.require_mp4()
    except FileNotFoundError as exc:
        pytest.fail(str(exc), pytrace=False)

    meta = probe_media_container(mp4_path, ffprobe_bin=ffprobe_bin)
    assert meta["has_video"] is True and meta["has_audio"] is True
    assert abs(float(meta["fps"]) - FILM_FPS) <= 0.05
    assert abs(int(meta["frame_count"]) - FILM_FRAME_COUNT) <= 2

    c_dur = float(meta["duration_sec"])
    v_dur = float(meta["video_duration_sec"])
    a_dur = float(meta["audio_duration_sec"])

    assert 34.8 <= c_dur <= 35.3, f"Container duration {c_dur:.3f}s outside [34.8, 35.3]"
    assert 34.8 <= v_dur <= 35.3, f"Video duration {v_dur:.3f}s outside [34.8, 35.3]"
    assert 34.8 <= a_dur <= 35.3, f"Audio duration {a_dur:.3f}s outside [34.8, 35.3]"
    assert abs(v_dur - a_dur) <= 0.25, f"A/V duration drift {abs(v_dur - a_dur):.3f}s > 0.25s"

    expected_v_dur = float(meta["frame_count"]) / float(meta["fps"])
    assert abs(v_dur - expected_v_dur) <= 0.15, (
        f"Video stream duration {v_dur:.3f}s disagrees with frame_count/fps ({expected_v_dur:.3f}s)"
    )
    assert abs(v_dur - FILM_DURATION_SEC) <= 0.30


@pytest.mark.tier2
def test_t2_f19_mp4_audio_ends_with_clean_silence_decay(
    canonical_artifacts: CanonicalArtifacts,
    ffmpeg_bin: Path,
    ffprobe_bin: Path,
) -> None:
    """Feature: F19 — Canonical MP4 audio track contains active S20 end-card swell followed by a clean decay to near-silence at 34.5-35.0s."""
    try:
        mp4_path = canonical_artifacts.require_mp4()
    except FileNotFoundError as exc:
        pytest.fail(str(exc), pytrace=False)

    env = analyze_audio_rms_envelope(
        mp4_path,
        window_sec=0.25,
        ffmpeg_bin=ffmpeg_bin,
        ffprobe_bin=ffprobe_bin,
    )
    finale_t0, finale_t1 = AUDIO_CUE_WINDOWS["finale_full_4_elements"]
    chord_t0, chord_t1 = AUDIO_CUE_WINDOWS["end_card_chord"]
    tail_t0, tail_t1 = AUDIO_CUE_WINDOWS["end_card_silence_tail"]

    dur = float(env["duration_sec"])
    clamped_tail_end = min(tail_t1, dur)
    final_q_start = max(tail_t0, dur - 0.25)

    finale_peak = max_dbfs_in_window(env, finale_t0, finale_t1)
    chord_peak = max_dbfs_in_window(env, chord_t0, chord_t1)
    tail_mean = mean_dbfs_in_window(env, tail_t0, clamped_tail_end)
    final_q_mean = mean_dbfs_in_window(env, final_q_start, dur)

    assert finale_peak > -42.0, f"Finale audio too quiet: {finale_peak:.2f} dBFS"
    assert chord_peak > -48.0, f"S20 end-card chord swell absent/silent: {chord_peak:.2f} dBFS"
    assert tail_mean <= chord_peak - 8.0, (
        f"Audio tail [34.5-35.0s] ({tail_mean:.2f} dBFS) did not decay >= 8 dB below end-card chord ({chord_peak:.2f} dBFS)"
    )
    assert final_q_mean <= chord_peak - 12.0, (
        f"Final 0.25s ({final_q_mean:.2f} dBFS) did not decay >= 12 dB below end-card chord ({chord_peak:.2f} dBFS)"
    )
    assert final_q_mean <= -38.0, (
        f"Final 0.25s audio is not near-silent: {final_q_mean:.2f} dBFS"
    )


@pytest.mark.tier2
def test_t2_f19_hero_stills_zero_corrupt_or_all_black_images(
    canonical_artifacts: CanonicalArtifacts,
) -> None:
    """Feature: F19 — All 9 canonical HD hero stills (S02..S20) pass full PNG CRC validation, 16:9 >=1280x720 geometry, uniqueness, and non-black/non-flat checks."""
    try:
        canonical_artifacts.require_renders_dir()
    except FileNotFoundError as exc:
        pytest.fail(str(exc), pytrace=False)

    found = canonical_artifacts.find_all_hero_renders(SIGNATURE_HERO_SHOTS)
    missing = [shot_id for shot_id, p in found.items() if p is None]
    assert not missing, f"Missing canonical hero still PNG(s) for shots: {missing}"

    resolved_paths: set[Path] = set()
    digests: set[str] = set()
    for shot_id in SIGNATURE_HERO_SHOTS:
        path = found[shot_id]
        assert path is not None
        resolved_paths.add(path.resolve())
        png = parse_png_header(path)
        assert png["valid"] is True
        assert png["width"] >= 1280 and png["height"] >= 720, (
            f"Hero still {shot_id} ({path.name}) below HD 1280x720: {png['width']}x{png['height']}"
        )
        assert abs((png["width"] / png["height"]) - (16.0 / 9.0)) < 0.03, (
            f"Hero still {shot_id} not 16:9: {png['width']}x{png['height']}"
        )

        rgb = decode_image_rgb(path)
        assert rgb.shape == (png["height"], png["width"], 3)
        stats = compute_roi_stats(rgb)
        assert stats["max_luma"] >= 35.0, f"Hero still {shot_id} appears all-black: {stats!r}"
        assert 1.5 <= stats["mean_luma"] <= 245.0, (
            f"Hero still {shot_id} mean_luma={stats['mean_luma']:.2f} out of valid range"
        )
        assert stats["luma_std"] >= 3.0, f"Hero still {shot_id} is flat/uniform: {stats!r}"
        digests.add(sha256_file(path))

    assert len(resolved_paths) == len(SIGNATURE_HERO_SHOTS), (
        "Two or more hero shot IDs resolved to the same PNG file"
    )
    assert len(digests) == len(SIGNATURE_HERO_SHOTS), (
        f"Duplicate/aliased hero still PNG content detected ({len(digests)} unique of {len(SIGNATURE_HERO_SHOTS)})"
    )


@pytest.mark.tier2
def test_t2_f19_build_and_render_script_rejects_unknown_cli_flag(
    project_root: Path,
    sut_python: Path,
) -> None:
    """Feature: F19 — scripts/build_and_render_via_mcp.py exits non-zero with a clean CLI usage diagnostic on unrecognized flags."""
    script = project_root / "scripts" / "build_and_render_via_mcp.py"
    assert script.is_file(), f"MCP reproduction driver missing (M3/F19): {script}"

    proc = run_subprocess_capture(
        [str(sut_python), str(script), "--e2e-unknown-invalid-flag-xyz"],
        cwd=project_root,
        env=build_sut_env(project_root),
        timeout=30.0,
        text=True,
    )
    assert proc.returncode != 0, "Driver script must exit non-zero on unknown CLI flag"
    combined = f"{proc.stderr or ''}\n{proc.stdout or ''}"
    assert combined.strip() != "", "Driver script emitted empty output on unknown CLI flag"
    lower = combined.lower()
    assert any(
        tok in lower
        for tok in (
            "unrecognized",
            "unknown",
            "invalid",
            "usage",
            "no such option",
            "--e2e-unknown-invalid-flag-xyz",
        )
    ), f"Unexpected CLI error output: {combined[:1000]!r}"
    assert "SyntaxError" not in combined
    assert "IndentationError" not in combined
    assert "ModuleNotFoundError" not in combined
