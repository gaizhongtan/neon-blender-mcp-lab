"""Tier 4 Module 4A: Real-world end-to-end acceptance workloads for Film & Scene Reproduction.

STRICT OPAQUE-BOX INVARIANTS:
- Top-level imports strictly Python 3.12 stdlib + `pytest` + relative `.helpers`.
- Zero internal SUT imports (`blender_addon`, `mcp_server`, `scene_builder`, `workbench_api`).
- Zero third-party top-level imports (`PIL`, `numpy`, `av`, `playwright` are strictly lazy inside helpers).
- Zero mocks/stubs/monkeypatches and ZERO vacuous test skips or expected-failure markers.
- ZERO 840-frame film re-render inside pytest (`TEST_INFRA.md` §7.2).
- All 7 workloads carry `@pytest.mark.tier4` and trace `TEST_INFRA.md` §5 Module 4A verbatim.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from .helpers import (
    AUDIO_CHANNELS,
    AUDIO_CUE_WINDOWS,
    AUDIO_SAMPLE_RATE,
    BENCH_BOUNDS,
    CANONICAL_ARTIFACT_NAMES,
    CANONICAL_COLLECTIONS,
    CANONICAL_OBJECTS,
    FILM_END_FRAME,
    FILM_FPS,
    FILM_FRAME_COUNT,
    FILM_START_FRAME,
    PSU_POSITIONS,
    SIGNATURE_HERO_SHOTS,
    STATION_ORDER,
    STATION_SPACING_M,
    STATION_X,
    SUPPORTED_MCP_VERSIONS,
    BlenderDaemonHandle,
    CanonicalArtifacts,
    McpStdioClient,
    TempArtifactManager,
    WebPreviewHandle,
    WorkbenchClient,
    analyze_audio_rms_envelope,
    build_sut_env,
    check_argon_spectral,
    check_carbon_spectral,
    check_hydrogen_spectral,
    check_hydrogen_vs_carbon,
    check_neon_lit_spectral,
    check_neon_unlit,
    check_neon_unlit_vs_lit,
    check_s19_wide_hero,
    check_s20_end_card,
    compute_roi_stats,
    decode_image_rgb,
    extract_mcp_images,
    extract_mcp_tool_json,
    extract_mcp_tool_text,
    extract_video_frames_rgb,
    frame_mad,
    inspect_blend_file,
    is_mcp_error_result,
    max_dbfs_in_window,
    mean_dbfs_in_window,
    parse_glb,
    parse_png_header,
    probe_media_container,
    run_blender_background,
    run_chrome_ui_probe,
    run_subprocess_capture,
    sha256_bytes,
    sha256_file,
    verify_blend_magic,
)


# =============================================================================
# Module-Private Opaque-Box Utilities
# =============================================================================


def _require_artifact(fn: Callable[[], Path]) -> Path:
    """Resolve a required canonical artifact or fail loudly via `pytest.fail`."""
    try:
        return fn()
    except FileNotFoundError as exc:
        pytest.fail(str(exc), pytrace=False)


def _resource_text(resp: dict[str, Any], uri: str) -> str:
    """Validate a full JSON-RPC `resources/read` envelope and return concatenated text."""
    assert isinstance(resp, dict), f"Invalid read_resource response for {uri!r}: {resp!r}"
    assert "error" not in resp, f"read_resource({uri!r}) returned JSON-RPC error: {resp!r}"
    result = resp.get("result")
    assert isinstance(result, dict), f"read_resource({uri!r}) missing result dict: {resp!r}"
    contents = result.get("contents")
    assert isinstance(contents, list) and len(contents) >= 1, (
        f"read_resource({uri!r}) returned empty contents: {resp!r}"
    )
    return "\n".join(
        str(item.get("text", ""))
        for item in contents
        if isinstance(item, dict) and isinstance(item.get("text"), str)
    )


def _bbox_center_x(obj_info: dict[str, Any]) -> float:
    """Return world bounding-box X center for an inspected Blender object."""
    return 0.5 * (float(obj_info["world_bbox_min"][0]) + float(obj_info["world_bbox_max"][0]))


def _bbox_center_y(obj_info: dict[str, Any]) -> float:
    """Return world bounding-box Y center for an inspected Blender object."""
    return 0.5 * (float(obj_info["world_bbox_min"][1]) + float(obj_info["world_bbox_max"][1]))


def _tool_ok_payload(res: dict[str, Any], label: str) -> Any:
    """Assert MCP tool result succeeded and return parsed JSON payload or raw text dict."""
    assert not is_mcp_error_result(res), (
        f"MCP tool {label!r} returned error: {extract_mcp_tool_text(res) or res!r}"
    )
    try:
        return extract_mcp_tool_json(res)
    except (ValueError, TypeError):
        return {"raw_text": extract_mcp_tool_text(res)}


# =============================================================================
# 7 Tier 4 Real-World Acceptance Workloads (Module 4A)
# =============================================================================


@pytest.mark.tier4
def test_t4_cold_start_mcp_full_lab_build_export_and_preview_workload(
    spawn_blender_daemon: Callable[..., BlenderDaemonHandle],
    spawn_mcp_stdio: Callable[..., McpStdioClient],
    temp_artifact_name: TempArtifactManager,
    artifacts_dir: Path,
) -> None:
    """Features: F01, F02, F04, F05, F07, F08, F09, F10, F11, F12, F13, F14, F15, F16, F18 — Cold-start ephemeral daemon + stdio MCP full lab build, 4-element spectral preview, Neon toggle diff, .blend/.glb export, and clean EOF shutdown."""
    daemon = spawn_blender_daemon()
    client = spawn_mcp_stdio(
        host=daemon.host,
        port=daemon.port,
        safe_mode="1",
        protocol_version="2026-07-28",
        auto_initialize=True,
    )
    assert client.negotiated_version in SUPPORTED_MCP_VERSIONS

    # 1. Health check
    health = _tool_ok_payload(client.call_tool("blender_health", {}), "blender_health")
    assert isinstance(health, dict)
    assert health.get("connected", True) is True
    assert "5.2" in str(health.get("blender_version", "")) or "5.2" in json.dumps(health)

    # 2. Build full_lit lab scene
    _tool_ok_payload(
        client.call_tool(
            "build_elements_lab",
            {"preset": "full_lit", "reset_scene": True},
            timeout=180.0,
        ),
        "build_elements_lab(full_lit)",
    )

    # 3. Verify 10 canonical collections & 27 canonical objects
    scene_info = _tool_ok_payload(
        client.call_tool("get_scene_info", {"limit": 500}, timeout=60.0),
        "get_scene_info",
    )
    assert scene_info is not None

    inv_payload = _tool_ok_payload(
        client.call_tool(
            "execute_blender_code",
            {
                "code": (
                    "import bpy\n"
                    "result = {\n"
                    "  'collections': [c.name for c in bpy.data.collections],\n"
                    "  'objects': [o.name for o in bpy.data.objects],\n"
                    "}\n"
                ),
                "timeout_sec": 30.0,
            },
            timeout=60.0,
        ),
        "execute_blender_code(inventory)",
    )
    inv = inv_payload["result"] if isinstance(inv_payload.get("result"), dict) else inv_payload
    missing_cols = set(CANONICAL_COLLECTIONS) - set(inv["collections"])
    missing_objs = set(CANONICAL_OBJECTS) - set(inv["objects"])
    assert not missing_cols, f"Missing canonical collections: {sorted(missing_cols)}"
    assert not missing_objs, f"Missing canonical objects: {sorted(missing_objs)}"

    # 4. Set hero_wide camera & render 640x360 16-sample Cycles CPU lit preview
    _tool_ok_payload(
        client.call_tool("set_camera_view", {"preset": "hero_wide"}, timeout=30.0),
        "set_camera_view(hero_wide)",
    )
    lit_rel = temp_artifact_name("t4_cold_lit.png")
    prev1 = client.call_tool(
        "render_preview",
        {
            "camera": "hero_wide",
            "width": 640,
            "height": 360,
            "samples": 16,
            "engine": "CYCLES",
            "denoise": True,
            "glare": True,
            "output_name": lit_rel,
            "return_image": True,
        },
        timeout=180.0,
    )
    assert not is_mcp_error_result(prev1), (
        f"render_preview (640x360 lit) failed: {extract_mcp_tool_text(prev1) or prev1!r}"
    )
    imgs1 = extract_mcp_images(prev1)
    assert len(imgs1) >= 1 and imgs1[0][0] == "image/png"
    hdr1 = parse_png_header(imgs1[0][1])
    assert hdr1["valid"] is True and hdr1["width"] == 640 and hdr1["height"] == 360
    rgb1 = decode_image_rgb(imgs1[0][1])
    s19_res = check_s19_wide_hero(rgb1)
    assert s19_res["passed"], f"Cold-start hero_wide render failed S19 spectral check: {s19_res['reason']}"
    ne_lit_crimson = float(s19_res["metrics"]["columns"]["neon"]["color_ratios"]["crimson"])

    # 5. Toggle Neon OFF and render fast 320x180 8-sample diff preview
    _tool_ok_payload(
        client.call_tool(
            "configure_element_station",
            {"element": "neon", "enabled": False},
            timeout=60.0,
        ),
        "configure_element_station(neon=OFF)",
    )
    off_rel = temp_artifact_name("t4_cold_neon_off.png")
    prev2 = client.call_tool(
        "render_preview",
        {
            "camera": "hero_wide",
            "width": 320,
            "height": 180,
            "samples": 8,
            "engine": "CYCLES",
            "denoise": True,
            "glare": True,
            "output_name": off_rel,
            "return_image": True,
        },
        timeout=120.0,
    )
    assert not is_mcp_error_result(prev2), (
        f"render_preview (320x180 neon off) failed: {extract_mcp_tool_text(prev2) or prev2!r}"
    )
    imgs2 = extract_mcp_images(prev2)
    assert len(imgs2) >= 1 and imgs2[0][0] == "image/png"
    hdr2 = parse_png_header(imgs2[0][1])
    assert hdr2["valid"] is True and hdr2["width"] == 320 and hdr2["height"] == 180
    rgb2 = decode_image_rgb(imgs2[0][1])
    unlit_ne = check_neon_unlit(rgb2, roi=(0.67, 0.08, 0.92, 0.72))
    assert unlit_ne["passed"], f"Neon failed unlit check after toggle OFF: {unlit_ne['reason']}"
    assert float(unlit_ne["metrics"]["color_ratios"]["crimson"]) < ne_lit_crimson * 0.4, (
        f"Neon crimson did not drop sharply: lit={ne_lit_crimson:.4f}, off={unlit_ne['metrics']['color_ratios']['crimson']:.4f}"
    )
    ar_still = check_argon_spectral(
        rgb2,
        roi=(0.08, 0.08, 0.33, 0.72),
        min_violet_blue_ratio=0.008,
        min_violet_ratio=0.002,
    )
    assert ar_still["passed"], f"Argon degraded after toggling Neon OFF: {ar_still['reason']}"

    # 6. Export .blend and .glb into jailed temp artifact names
    blend_rel = temp_artifact_name("t4_cold.blend")
    glb_rel = temp_artifact_name("t4_cold.glb")
    blend_exp = _tool_ok_payload(
        client.call_tool(
            "export_scene", {"format": "blend", "output_name": blend_rel}, timeout=120.0
        ),
        "export_scene(blend)",
    )
    glb_exp = _tool_ok_payload(
        client.call_tool(
            "export_scene", {"format": "glb", "output_name": glb_rel}, timeout=120.0
        ),
        "export_scene(glb)",
    )

    resolved_artifacts = artifacts_dir.resolve()
    blend_path = temp_artifact_name.path_for(blend_rel).resolve()
    glb_path = temp_artifact_name.path_for(glb_rel).resolve()
    assert resolved_artifacts in blend_path.parents and blend_path.is_file()
    assert resolved_artifacts in glb_path.parents and glb_path.is_file()
    assert verify_blend_magic(blend_path)["valid"] is True

    glb_meta = parse_glb(glb_path)
    assert glb_meta["version"] == 2 and glb_meta["has_bin_chunk"] is True
    assert glb_meta["mesh_count"] >= 10 and glb_meta["total_vertex_count"] >= 500
    assert len(glb_meta["emissive_materials"]) >= 1

    if isinstance(blend_exp, dict) and isinstance(blend_exp.get("sha256"), str):
        assert blend_exp["sha256"].lower() == sha256_file(blend_path)
    if isinstance(glb_exp, dict) and isinstance(glb_exp.get("sha256"), str):
        assert glb_exp["sha256"].lower() == sha256_file(glb_path)

    # 7. Verify blender://artifacts/list & clean EOF shutdown
    art_text = _resource_text(
        client.read_resource("blender://artifacts/list", timeout=30.0),
        "blender://artifacts/list",
    )
    assert Path(blend_rel).name in art_text
    assert Path(glb_rel).name in art_text

    client.assert_clean_stdout()
    rc = client.close(eof_timeout=10.0)
    assert rc == 0, f"MCP stdio server did not exit cleanly on EOF: rc={rc}"


@pytest.mark.tier4
def test_t4_visual_spectral_and_composition_fidelity_all_9_hero_stills(
    canonical_artifacts: CanonicalArtifacts,
) -> None:
    """Features: F07, F08, F09, F10, F11, F12, F13, F14, F15, F16, F17, F18, F19 — Full pixel, ROI, and spectral fidelity audit across all 9 canonical Cycles CPU HD hero stills (S02..S20)."""
    _require_artifact(canonical_artifacts.require_renders_dir)
    found = canonical_artifacts.find_all_hero_renders(SIGNATURE_HERO_SHOTS)
    missing = [sid for sid, p in found.items() if p is None]
    assert not missing, (
        f"Missing canonical Cycles hero still(s) under {canonical_artifacts.renders_dir}: {missing}"
    )

    images: dict[str, Any] = {}
    full_stats: dict[str, dict[str, Any]] = {}
    for sid in SIGNATURE_HERO_SHOTS:
        path = found[sid]
        assert path is not None
        hdr = parse_png_header(path)
        assert hdr["valid"] is True, f"{sid} PNG invalid: {hdr!r}"
        assert hdr["width"] >= 1280 and hdr["height"] >= 720, (
            f"{sid} resolution {hdr['width']}x{hdr['height']} below 1280x720 HD threshold"
        )
        assert abs((hdr["width"] / hdr["height"]) - (16.0 / 9.0)) < 0.03, (
            f"{sid} aspect ratio {hdr['width']}/{hdr['height']} not 16:9"
        )
        rgb = decode_image_rgb(path)
        assert tuple(rgb.shape) == (hdr["height"], hdr["width"], 3)
        st = compute_roi_stats(rgb)
        assert st["luma_std"] >= 3.0 and st["max_luma"] >= 50.0, (
            f"{sid} hero still appears blank/flat: {st!r}"
        )
        images[sid] = rgb
        full_stats[sid] = st

    # S02: Left PSU CH. 1 ARGON + red DANGER + amethyst jewel
    s02 = full_stats["S02"]
    cr02 = s02["color_ratios"]
    assert s02["mean_luma"] < 140.0 and s02["luma_std"] >= 8.0 and s02["max_luma"] >= 120.0
    assert s02["bright_pixel_ratio"] >= 0.005
    assert (cr02["crimson"] + cr02["violet"] + cr02["blue"] + cr02["white_bright"]) >= 0.003

    # S04: Argon blue-violet reveal + dark benchtop reflection
    res_s04 = check_argon_spectral(images["S04"])
    assert res_s04["passed"], f"S04 Argon spectral failure: {res_s04['reason']}"
    s04_bench = compute_roi_stats(images["S04"], 0.05, 0.68, 0.95, 0.97)
    assert s04_bench["mean_luma"] < 85.0 and s04_bench["max_rgb"][2] >= 35.0

    # S08: Carbon macro (electric cyan C2 Swan cone + golden-orange soot plume + stratification)
    res_s08 = check_carbon_spectral(images["S08"], check_stratification=True)
    assert res_s08["passed"], f"S08 Carbon spectral failure: {res_s08['reason']}"

    # S12: Hydrogen Tirrill burner portrait (pre-ignition metallic/studio contrast)
    s12 = full_stats["S12"]
    assert s12["mean_luma"] < 120.0 and s12["luma_std"] >= 6.0 and s12["max_luma"] >= 90.0
    assert s12["p95_luma"] >= 20.0 and s12["bright_pixel_ratio"] >= 0.005
    assert s12["color_ratios"]["orange"] < 0.25

    # S14: 3-station triptych (Carbon left, Hydrogen center, unlit clear Neon right)
    s14_c_roi = (0.03, 0.05, 0.38, 0.76)
    s14_h_roi = (0.34, 0.05, 0.66, 0.76)
    s14_ne_roi = (0.64, 0.06, 0.96, 0.78)
    res_s14_hvc = check_hydrogen_vs_carbon(
        images["S14"], carbon_roi=s14_c_roi, hydrogen_roi=s14_h_roi
    )
    assert res_s14_hvc["passed"], f"S14 Hydrogen vs Carbon failure: {res_s14_hvc['reason']}"
    res_s14_c = check_carbon_spectral(
        images["S14"],
        roi=s14_c_roi,
        min_orange_ratio=0.008,
        min_cyan_ratio=0.0008,
        check_stratification=True,
    )
    assert res_s14_c["passed"], f"S14 Carbon triptych failure: {res_s14_c['reason']}"
    res_s14_ne = check_neon_unlit(images["S14"], roi=s14_ne_roi)
    assert res_s14_ne["passed"], f"S14 unlit Neon glass failure: {res_s14_ne['reason']}"

    # S16: Right PSU CH. 4 NEON + red DANGER + ruby/amber jewel (distinct from S02)
    s16 = full_stats["S16"]
    cr16 = s16["color_ratios"]
    assert s16["mean_luma"] < 140.0 and s16["luma_std"] >= 8.0 and s16["max_luma"] >= 120.0
    assert s16["bright_pixel_ratio"] >= 0.005
    assert (cr16["crimson"] + cr16["orange"] + cr16["white_bright"]) >= 0.003
    if images["S02"].shape == images["S16"].shape:
        assert frame_mad(images["S02"], images["S16"]) >= 2.0, (
            "S02 (Left PSU) and S16 (Right PSU) hero stills appear duplicated"
        )

    # S18: Hydrogen pale blue left + lit fiery crimson Neon center-right
    s18_h_roi = (0.02, 0.06, 0.42, 0.78)
    s18_ne_roi = (0.32, 0.05, 0.92, 0.80)
    res_s18_ne = check_neon_lit_spectral(images["S18"], roi=s18_ne_roi)
    assert res_s18_ne["passed"], f"S18 lit Neon spectral failure: {res_s18_ne['reason']}"
    res_s18_diff = check_neon_unlit_vs_lit(
        images["S14"], images["S18"], unlit_roi=s14_ne_roi, lit_roi=s18_ne_roi
    )
    assert res_s18_diff["passed"], f"S14->S18 Neon unlit vs lit contrast failure: {res_s18_diff['reason']}"
    res_s18_h = check_hydrogen_spectral(
        images["S18"], roi=s18_h_roi, min_blue_ratio=0.0015
    )
    assert res_s18_h["passed"], f"S18 Hydrogen left-side flame failure: {res_s18_h['reason']}"

    # S19: Symmetrical 4-element wide hero + 4-color bench reflections
    res_s19 = check_s19_wide_hero(images["S19"])
    assert res_s19["passed"], f"S19 wide 4-element hero failure: {res_s19['reason']}"
    assert len(res_s19["metrics"]["global_x_centroids"]) == 4

    # S20: Royal-blue Gemini 4 Neon end card
    res_s20 = check_s20_end_card(images["S20"])
    assert res_s20["passed"], f"S20 end card failure: {res_s20['reason']}"

    # Cross-shot uniqueness guard
    for a, b in (("S04", "S08"), ("S08", "S18"), ("S14", "S19"), ("S19", "S20")):
        if images[a].shape == images[b].shape:
            assert frame_mad(images[a], images[b]) >= 5.0, (
                f"Hero stills {a} and {b} are unexpectedly similar"
            )


@pytest.mark.tier4
def test_t4_35s_24fps_840frame_mp4_container_and_act_choreography_workload(
    canonical_artifacts: CanonicalArtifacts,
    ffmpeg_bin: Path,
    ffprobe_bin: Path,
) -> None:
    """Features: F13, F14, F15, F16, F17, F19 — Forensic container and 5-act visual choreography audit of canonical 35.0s 24fps 840-frame MP4."""
    mp4_path = _require_artifact(canonical_artifacts.require_mp4)
    meta = probe_media_container(mp4_path, ffprobe_bin=ffprobe_bin)

    assert meta["has_video"] is True and meta["video_codec"] == "h264"
    assert meta["pix_fmt"] == "yuv420p"
    assert meta["width"] >= 640 and meta["height"] >= 360
    assert abs(meta["aspect_ratio"] - (16.0 / 9.0)) < 0.03
    assert abs(meta["fps"] - FILM_FPS) <= 0.05
    assert abs(meta["frame_count"] - FILM_FRAME_COUNT) <= 2
    assert 34.8 <= meta["duration_sec"] <= 35.3
    assert meta["has_audio"] is True and meta["audio_codec"] == "aac"
    assert meta["sample_rate"] == AUDIO_SAMPLE_RATE and meta["channels"] == AUDIO_CHANNELS

    last_frame = min(FILM_END_FRAME, int(meta["frame_count"]) - 1)
    target_frames = [
        10,
        30,
        80,
        120,
        140,
        244,
        258,
        280,
        300,
        405,
        435,
        455,
        540,
        580,
        598,
        620,
        665,
        714,
        768,
        last_frame,
    ]
    frames = extract_video_frames_rgb(mp4_path, target_frames, ffmpeg_bin=ffmpeg_bin)

    # Act 1 Argon: f080 breakdown -> f120 steady blue-violet
    s080 = compute_roi_stats(frames[80])
    assert s080["max_luma"] >= 60.0 and s080["luma_std"] >= 3.0, f"f080 breakdown flat: {s080!r}"
    ar_120 = check_argon_spectral(
        frames[120], min_violet_blue_ratio=0.008, min_violet_ratio=0.002
    )
    assert ar_120["passed"], f"MP4 f120 steady Argon failed: {ar_120['reason']}"

    # Act 2 Carbon: f244 unlit 5-frame pause -> f258 eruption
    s244 = compute_roi_stats(frames[244])
    s258 = compute_roi_stats(frames[258])
    assert s258["color_ratios"]["orange"] > s244["color_ratios"]["orange"] * 2.5 + 0.005, (
        f"Carbon did not erupt between f244 and f258: f244={s244['color_ratios']['orange']:.4f}, "
        f"f258={s258['color_ratios']['orange']:.4f}"
    )
    assert (s258["mean_luma"] > s244["mean_luma"] + 5.0) or (
        s258["p95_luma"] > s244["p95_luma"] + 25.0
    )
    c_258 = check_carbon_spectral(
        frames[258],
        min_orange_ratio=0.008,
        min_cyan_ratio=0.0008,
        check_stratification=True,
    )
    assert c_258["passed"], f"MP4 f258 Carbon eruption failed: {c_258['reason']}"

    # Act 3 Hydrogen: f405 vortex ignition -> f435 S14 3-station triptych (unlit Neon)
    s405 = compute_roi_stats(frames[405])
    assert s405["max_rgb"][2] >= 65.0 and s405["bright_pixel_ratio"] >= 0.001
    s14_c_roi = (0.03, 0.05, 0.38, 0.76)
    s14_h_roi = (0.34, 0.05, 0.66, 0.76)
    s14_ne_roi = (0.64, 0.06, 0.96, 0.78)
    hvc_435 = check_hydrogen_vs_carbon(
        frames[435], carbon_roi=s14_c_roi, hydrogen_roi=s14_h_roi
    )
    assert hvc_435["passed"], f"MP4 f435 S14 Hydrogen vs Carbon failed: {hvc_435['reason']}"
    ne_unlit_435 = check_neon_unlit(frames[435], roi=s14_ne_roi)
    assert ne_unlit_435["passed"], f"MP4 f435 S14 unlit Neon failed: {ne_unlit_435['reason']}"

    # Act 4 Neon: f540 breakdown arc -> f580 S18 fiery crimson
    s540 = compute_roi_stats(frames[540])
    assert s540["max_rgb"][0] >= 120.0 and s540["max_luma"] >= 80.0 and s540["luma_std"] >= 3.0
    s18_ne_roi = (0.32, 0.05, 0.92, 0.80)
    ne_lit_580 = check_neon_lit_spectral(
        frames[580], roi=s18_ne_roi, min_crimson_ratio=0.008
    )
    assert ne_lit_580["passed"], f"MP4 f580 S18 crimson Neon failed: {ne_lit_580['reason']}"
    ne_diff = check_neon_unlit_vs_lit(
        frames[435], frames[580], unlit_roi=s14_ne_roi, lit_roi=s18_ne_roi
    )
    assert ne_diff["passed"], f"MP4 f435->f580 Neon transition failed: {ne_diff['reason']}"

    # Act 5 Finale S19 & Fade-to-Black
    s19_chk = check_s19_wide_hero(frames[620], fade_black_rgb=frames[714])
    assert s19_chk["passed"], f"MP4 S19 wide finale/fade failed: {s19_chk['reason']}"
    assert compute_roi_stats(frames[665])["p95_luma"] > 20.0

    # End Card S20 & Final Fade-to-Black
    s20_chk = check_s20_end_card(frames[768], fade_black_rgb=frames[last_frame])
    assert s20_chk["passed"], f"MP4 S20 end card/fade failed: {s20_chk['reason']}"

    # Continuous intra-shot camera motion
    assert frame_mad(frames[10], frames[30]) > 0.3, "S01 appears frozen (f10 vs f30)"
    assert frame_mad(frames[120], frames[140]) > 0.3, "S04 appears frozen (f120 vs f140)"
    assert frame_mad(frames[280], frames[300]) > 0.3, "S09 appears frozen (f280 vs f300)"
    assert frame_mad(frames[435], frames[455]) > 0.3, "S14 appears frozen (f435 vs f455)"
    assert frame_mad(frames[580], frames[598]) > 0.3, "S18 appears frozen (f580 vs f598)"
    assert frame_mad(frames[620], frames[665]) > 0.5, "S19 dolly-out appears frozen (f620 vs f665)"

    # Inter-act cut contrast
    assert frame_mad(frames[120], frames[258]) > 5.0
    assert frame_mad(frames[435], frames[620]) > 5.0
    assert frame_mad(frames[620], frames[768]) > 20.0


@pytest.mark.tier4
def test_t4_48khz_stereo_audio_rms_cue_envelope_sync_workload(
    canonical_artifacts: CanonicalArtifacts,
    ffmpeg_bin: Path,
    ffprobe_bin: Path,
) -> None:
    """Features: F19 — 48 kHz stereo AAC audio track exhibits clean signal hygiene, A/V sync, physics-synced ignition cue energy peaks, end-card chord swell, and clean silence decay."""
    mp4_path = _require_artifact(canonical_artifacts.require_mp4)
    meta = probe_media_container(mp4_path, ffprobe_bin=ffprobe_bin)

    assert meta["has_audio"] is True and meta["audio_codec"] == "aac"
    assert meta["sample_rate"] == AUDIO_SAMPLE_RATE and meta["channels"] == AUDIO_CHANNELS
    assert abs(meta["audio_duration_sec"] - meta["video_duration_sec"]) <= 0.25, (
        f"A/V duration drift too large: audio={meta['audio_duration_sec']:.3f}s, "
        f"video={meta['video_duration_sec']:.3f}s"
    )
    assert 34.8 <= meta["audio_duration_sec"] <= 35.3

    env = analyze_audio_rms_envelope(
        mp4_path, window_sec=0.25, ffmpeg_bin=ffmpeg_bin, ffprobe_bin=ffprobe_bin
    )
    assert env["sample_rate"] == AUDIO_SAMPLE_RATE and env["channels"] == AUDIO_CHANNELS
    assert 34.7 <= env["duration_sec"] <= 35.4

    # Signal hygiene
    assert -45.0 < env["overall_dbfs"] < -3.0, f"Overall audio level out of range: {env['overall_dbfs']:.2f} dBFS"
    assert env["clipped_sample_ratio"] <= 0.001, f"Audio hard-clipping detected: {env['clipped_sample_ratio']:.5f}"
    assert env["peak_amplitude"] <= 1.0
    assert env["max_abs_dc_offset"] <= 0.02, f"Audio DC bias too high: {env['max_abs_dc_offset']:.5f}"
    ch_rms = env["channel_overall_rms"]
    assert len(ch_rms) == 2 and min(ch_rms) > 1e-4
    assert (min(ch_rms) / max(ch_rms)) >= 0.4, f"Severe stereo channel imbalance: {ch_rms!r}"
    assert env["dynamic_range_db"] >= 6.0, f"Audio dynamic range too flat: {env['dynamic_range_db']:.2f} dB"

    # Cue envelope synchronization
    intro_mean_db = mean_dbfs_in_window(env, *AUDIO_CUE_WINDOWS["ambient_intro"])
    assert -65.0 <= intro_mean_db <= -18.0, (
        f"Ambient intro level outside [-65, -18] dBFS: {intro_mean_db:.2f}"
    )

    ar_peak = max_dbfs_in_window(env, 3.0, 5.0)
    c_peak = max_dbfs_in_window(env, 9.8, 12.0)
    h_peak = max_dbfs_in_window(env, 16.4, 18.5)
    ne_peak = max_dbfs_in_window(env, 22.0, 24.2)

    assert ar_peak >= intro_mean_db + 3.0 and ar_peak > -32.0, f"Argon cue weak: {ar_peak:.2f} vs intro {intro_mean_db:.2f}"
    assert c_peak >= intro_mean_db + 3.0 and c_peak > -30.0, f"Carbon cue weak: {c_peak:.2f} vs intro {intro_mean_db:.2f}"
    assert h_peak >= intro_mean_db + 3.0 and h_peak > -32.0, f"Hydrogen cue weak: {h_peak:.2f} vs intro {intro_mean_db:.2f}"
    assert ne_peak >= intro_mean_db + 3.0 and ne_peak > -32.0, f"Neon cue weak: {ne_peak:.2f} vs intro {intro_mean_db:.2f}"

    fin_mean = mean_dbfs_in_window(env, 25.5, 28.8)
    fin_peak = max_dbfs_in_window(env, 25.5, 28.8)
    assert fin_mean >= intro_mean_db + 2.0 and fin_peak > -30.0, (
        f"Finale cue weak: mean={fin_mean:.2f}, peak={fin_peak:.2f}, intro={intro_mean_db:.2f}"
    )

    card_peak = max_dbfs_in_window(env, *AUDIO_CUE_WINDOWS["end_card_chord"])
    assert card_peak > -36.0, f"End-card chord swell missing: peak={card_peak:.2f} dBFS"

    tail_mean = mean_dbfs_in_window(env, *AUDIO_CUE_WINDOWS["end_card_silence_tail"])
    assert tail_mean <= card_peak - 6.0, (
        f"End-card silence tail did not decay: tail={tail_mean:.2f}, card_peak={card_peak:.2f}"
    )
    assert float(env["windows"][-1]["dbfs"]) <= -35.0, (
        f"Final audio window not silent: {env['windows'][-1]!r}"
    )

    peak_ref = max(c_peak, ne_peak)
    quiet_transitions = [
        mean_dbfs_in_window(env, *AUDIO_CUE_WINDOWS[key])
        for key in ("carbon_tape_quiet", "hydrogen_tape_quiet", "neon_tape_quiet")
    ]
    assert sum(1 for db in quiet_transitions if db < peak_ref - 2.0) >= 2, (
        f"Inter-act tape transitions lack dynamic contrast below peaks ({peak_ref:.2f}): {quiet_transitions!r}"
    )


@pytest.mark.tier4
def test_t4_archival_blend_reopen_and_physics_audit_workload(
    canonical_artifacts: CanonicalArtifacts,
    blender_bin: Path,
    project_root: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Features: F03, F07, F08, F09, F10, F11, F12, F13, F14, F15, F16, F17, F18 — Archival neon_elements_lab.blend reopens cleanly in headless Blender 5.2, passes full metric/shader/compositor/timeline audit, and renders a live Cycles CPU verification frame."""
    blend_path = _require_artifact(canonical_artifacts.require_blend)
    magic = verify_blend_magic(blend_path)
    assert magic["valid"] is True and magic["byte_length"] > 10_000

    sample_frames = [0, 68, 200, 244, 258, 358, 405, 520, 540, 620, 680]
    info = inspect_blend_file(
        blender_bin,
        blend_path,
        project_root=project_root,
        sample_frames=sample_frames,
        timeout=120.0,
    )
    assert info["blender_version"][:2] == [5, 2], f"Expected Blender 5.2, got {info['blender_version']}"

    missing_cols = set(CANONICAL_COLLECTIONS) - set(info["collections"])
    missing_objs = set(CANONICAL_OBJECTS) - set(info["objects"])
    assert not missing_cols, f"Archival .blend missing collections: {sorted(missing_cols)}"
    assert not missing_objs, f"Archival .blend missing objects: {sorted(missing_objs)}"

    objs = info["objects"]
    mats = info["materials"]

    # Benchtop metric bounds
    bench = objs["Bench_Top"]
    assert abs(float(bench["world_bbox_max"][2]) - BENCH_BOUNDS["z_top"]) <= 0.005
    b_width = float(bench["world_bbox_max"][0]) - float(bench["world_bbox_min"][0])
    b_depth = float(bench["world_bbox_max"][1]) - float(bench["world_bbox_min"][1])
    assert abs(b_width - BENCH_BOUNDS["width_m"]) <= 0.08
    assert abs(b_depth - BENCH_BOUNDS["depth_m"]) <= 0.08

    # 4-station grid spacing & monotonic X
    st_xs = {
        "argon": _bbox_center_x(objs["Argon_Tube_Glass"]),
        "carbon": _bbox_center_x(objs["Carbon_Burner_Base"]),
        "hydrogen": _bbox_center_x(objs["Hydrogen_Burner_Base"]),
        "neon": _bbox_center_x(objs["Neon_Tube_Glass"]),
    }
    ordered = [st_xs[s] for s in STATION_ORDER]
    assert ordered[0] < ordered[1] < ordered[2] < ordered[3]
    for st in STATION_ORDER:
        assert abs(st_xs[st] - STATION_X[st]) <= 0.03
    for i in range(3):
        assert abs((ordered[i + 1] - ordered[i]) - STATION_SPACING_M) <= 0.03

    # Mirrored HV PSUs + inward yaw + insulator mirroring
    psu_ar = objs["PSU_Argon_G5000"]
    psu_ne = objs["PSU_Neon_G5000"]
    assert abs(_bbox_center_x(psu_ar) - PSU_POSITIONS["argon"][0]) <= 0.05
    assert abs(_bbox_center_x(psu_ne) - PSU_POSITIONS["neon"][0]) <= 0.05
    rz_ar = float(psu_ar["rotation_euler_deg"][2])
    rz_ne = float(psu_ne["rotation_euler_deg"][2])
    assert rz_ar * rz_ne < 0.0, f"PSU inward yaws not opposing: argon={rz_ar:.1f}, neon={rz_ne:.1f}"
    assert 5.0 <= abs(rz_ar) <= 25.0 and 5.0 <= abs(rz_ne) <= 25.0

    ar_white = [
        _bbox_center_x(o)
        for name, o in objs.items()
        if "insulator" in name.lower() and "white" in name.lower() and _bbox_center_x(o) < 0.0
    ]
    ar_maroon = [
        _bbox_center_x(o)
        for name, o in objs.items()
        if "insulator" in name.lower() and "maroon" in name.lower() and _bbox_center_x(o) < 0.0
    ]
    ne_white = [
        _bbox_center_x(o)
        for name, o in objs.items()
        if "insulator" in name.lower() and "white" in name.lower() and _bbox_center_x(o) > 0.0
    ]
    ne_maroon = [
        _bbox_center_x(o)
        for name, o in objs.items()
        if "insulator" in name.lower() and "maroon" in name.lower() and _bbox_center_x(o) > 0.0
    ]
    if ar_white and ar_maroon:
        assert min(ar_maroon) > max(ar_white), (
            f"Left PSU maroon insulator should sit inward (+X) of white: white={ar_white}, maroon={ar_maroon}"
        )
    if ne_white and ne_maroon:
        assert max(ne_maroon) < min(ne_white), (
            f"Right PSU maroon insulator should sit inward (-X) of white: white={ne_white}, maroon={ne_maroon}"
        )

    # Borosilicate glass (IOR 1.42..1.55 + transmission)
    for glass_name in ("Argon_Tube_Glass", "Neon_Tube_Glass"):
        glass_mats = [mats[m] for m in objs[glass_name]["materials"] if m in mats]
        assert any(
            gm.get("has_transmission") is True
            and gm.get("ior") is not None
            and 1.42 <= float(gm["ior"]) <= 1.55
            for gm in glass_mats
        ), f"{glass_name} missing borosilicate glass shader (transmission + IOR ~1.47): {glass_mats!r}"

    # Plasma / flame emitters
    for em_name in (
        "Argon_Plasma_Core",
        "Carbon_Flame_Cone",
        "Carbon_Flame_Plume",
        "Hydrogen_Flame_Plume",
        "Neon_Plasma_Core",
    ):
        em_mats = [mats[m] for m in objs[em_name]["materials"] if m in mats]
        assert any(
            gm.get("has_emission") or gm.get("emission_linked") or gm.get("has_animation")
            for gm in em_mats
        ), f"{em_name} missing emissive/animated shader: {em_mats!r}"

    # Tape labels grounded & stacked (CH4) in front of Carbon
    for tname in ("Tape_Argon", "Tape_Carbon", "Tape_Carbon_CH4", "Tape_Hydrogen", "Tape_Neon"):
        assert float(objs[tname]["world_bbox_min"][2]) >= -0.005
    assert _bbox_center_y(objs["Tape_Carbon_CH4"]) < _bbox_center_y(objs["Tape_Carbon"]), (
        "Tape_Carbon_CH4 should sit in front (-Y) of Tape_Carbon"
    )

    # Cycles CPU + AgX - Punchy + Blender 5.x CPU Compositor Fog Glow
    r = info["render"]
    assert r["engine"] == "CYCLES" and r["cycles_device"] == "CPU"
    assert r["use_adaptive_sampling"] is True
    assert r["view_transform"] == "AgX" and r["look"] == "AgX - Punchy"
    assert r["compositor_device"] == "CPU"
    assert bool(r["compositor_node_group"])
    assert r["compositor_has_group_output"] is True
    assert r["compositor_has_image_output_socket"] is True
    assert any(
        "fog" in str(g.get("glare_type", "")).lower()
        and "glow" in str(g.get("glare_type", "")).lower()
        for g in r["compositor_glare_nodes"]
    ), f"Missing Fog Glow glare node in archival .blend compositor: {r['compositor_glare_nodes']!r}"

    # Timeline & animation actions + stringified frame_samples audit
    tl = info["timeline"]
    assert abs(float(tl["fps"]) - FILM_FPS) <= 0.05
    assert int(tl["frame_start"]) == FILM_START_FRAME
    assert int(tl["frame_end"]) == FILM_END_FRAME
    assert len(info["actions"]) >= 1
    assert sum(int(a["keyframe_count"]) for a in info["actions"]) >= 10
    for f in sample_frames:
        assert str(f) in info["frame_samples"], f"Missing frame_samples[{str(f)!r}]"
    assert info["frame_samples"]["620"]["active_camera"] is not None

    # Live Cycles CPU verification render directly from archival .blend into temp PNG
    out_path = temp_artifact_name.path_for(temp_artifact_name("t4_blend_verify.png"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    render_expr = f"""
import bpy
scene = bpy.context.scene
scene.frame_set(620)
bpy.context.view_layer.update()
cams = [o for o in bpy.data.objects if o.type == 'CAMERA']
for kw in ('s19', 'hero_wide', 'wide'):
    hit = next((c for c in cams if kw in c.name.lower()), None)
    if hit is not None:
        scene.camera = hit
        break
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.render.resolution_x = 320
scene.render.resolution_y = 180
scene.render.resolution_percentage = 100
scene.cycles.samples = 8
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = {str(out_path)!r}
bpy.ops.render.render(write_still=True)
"""
    proc = run_blender_background(
        blender_bin,
        ["--disable-autoexec", str(blend_path), "--python-expr", render_expr],
        project_root=project_root,
        timeout=120.0,
    )
    assert proc.returncode == 0, f"Archival .blend verify render failed: {(proc.stderr or '')[-2048:]}"
    assert out_path.is_file()
    hdr = parse_png_header(out_path)
    assert hdr["valid"] is True and hdr["width"] == 320 and hdr["height"] == 180
    stats = compute_roi_stats(decode_image_rgb(out_path))
    assert stats["luma_std"] >= 5.0 and stats["max_luma"] >= 80.0


@pytest.mark.tier4
def test_t4_webgl_glb_fidelity_and_threejs_render_parity_workload(
    canonical_artifacts: CanonicalArtifacts,
    web_preview_server: WebPreviewHandle,
    workbench_client: WorkbenchClient,
) -> None:
    """Features: F07, F08, F09, F10, F11, F12, F18, F21 — Canonical neon_elements_lab.glb binary glTF 2.0 fidelity, HTTP byte-exact serving, and headless Chrome SwiftShader Three.js viewport rendering parity."""
    glb_path = _require_artifact(canonical_artifacts.require_glb)
    meta = parse_glb(glb_path)

    assert meta["magic"] == "glTF" and meta["version"] == 2
    assert meta["has_bin_chunk"] is True and meta["bin_chunk_length"] > 10_000
    assert meta["mesh_count"] >= 10 and meta["node_count"] >= 20
    assert meta["material_count"] >= 8 and meta["total_vertex_count"] >= 1_000
    assert len(meta["emissive_materials"]) >= 3
    assert len(meta["transmissive_materials"]) >= 1 or len(meta["blend_materials"]) >= 1

    node_blob = " ".join(meta["node_names"]).lower()
    for kw in ("argon", "carbon", "hydrogen", "neon", "bench", "psu"):
        assert kw in node_blob, f"GLB node names missing {kw!r} representation: {meta['node_names'][:30]!r}"

    dl = workbench_client.get(f"/artifacts/{CANONICAL_ARTIFACT_NAMES['glb']}", timeout=60.0)
    assert dl.status == 200
    assert sha256_bytes(dl.body) == sha256_file(glb_path)

    try:
        probe = run_chrome_ui_probe(
            web_preview_server.url,
            viewport=(1280, 720),
            wait_after_load_ms=3000,
            timeout_ms=45000,
        )
    except RuntimeError as exc:
        pytest.fail(str(exc), pytrace=False)

    assert probe["status"] == 200
    assert probe["console_errors"] == [], f"Browser console errors: {probe['console_errors']!r}"
    assert probe["page_errors"] == [], f"Browser page errors: {probe['page_errors']!r}"
    assert probe["canvasCount"] >= 1
    assert any(
        int(c["width"]) >= 200 and int(c["height"]) >= 150 for c in probe["canvasSizes"]
    ), f"Canvas sizes too small: {probe['canvasSizes']!r}"

    glb_reqs = [r for r in probe["api_requests"] if ".glb" in r["url"].lower()]
    assert any(int(r["status"]) == 200 for r in glb_reqs), (
        f"Browser did not load .glb with HTTP 200: {probe['api_requests']!r}"
    )

    shot_hdr = parse_png_header(probe["screenshot_png"])
    assert shot_hdr["valid"] is True and shot_hdr["width"] == 1280 and shot_hdr["height"] == 720
    s_shot = compute_roi_stats(decode_image_rgb(probe["screenshot_png"]))
    assert s_shot["luma_std"] >= 5.0 and s_shot["max_luma"] >= 40.0
    assert probe["canvasNonBlank"] or (
        s_shot["luma_std"] >= 8.0 and s_shot["bright_pixel_ratio"] >= 0.005
    ), f"Three.js WebGL viewport appears blank: canvasNonBlank={probe['canvasNonBlank']}, stats={s_shot!r}"


@pytest.mark.tier4
def test_t4_mcp_driven_reproduction_script_end_to_end_verification(
    project_root: Path,
    sut_python: Path,
    canonical_artifacts: CanonicalArtifacts,
    mcp_stdio_client: McpStdioClient,
    ffprobe_bin: Path,
) -> None:
    """Features: F01, F04, F05, F18, F19 — MCP reproduction driver script compiles cleanly, exposes --profile CLI, and all canonical artifacts pass structural + SHA-256 verification via blender://artifacts/list."""
    script = project_root / "scripts" / "build_and_render_via_mcp.py"
    assert script.is_file(), f"Missing MCP reproduction script (M3/F19): {script}"

    comp = run_subprocess_capture(
        [str(sut_python), "-m", "py_compile", str(script)],
        cwd=project_root,
        timeout=30.0,
    )
    assert comp.returncode == 0, f"py_compile failed on {script}: {comp.stderr}"

    help_proc = run_subprocess_capture(
        [str(sut_python), str(script), "--help"],
        cwd=project_root,
        env=build_sut_env(project_root),
        timeout=30.0,
    )
    assert help_proc.returncode == 0, f"{script} --help failed: {help_proc.stderr}"
    help_out = (help_proc.stdout or "") + (help_proc.stderr or "")
    assert "--profile" in help_out, f"Expected --profile flag in {script} --help:\n{help_out}"

    # Verify canonical production artifacts & record SHA-256 digests
    blend_path = _require_artifact(canonical_artifacts.require_blend)
    glb_path = _require_artifact(canonical_artifacts.require_glb)
    mp4_path = _require_artifact(canonical_artifacts.require_mp4)
    _require_artifact(canonical_artifacts.require_renders_dir)

    assert verify_blend_magic(blend_path)["valid"] is True
    assert parse_glb(glb_path)["version"] == 2
    mp4_meta = probe_media_container(mp4_path, ffprobe_bin=ffprobe_bin)
    assert mp4_meta["has_video"] is True and mp4_meta["has_audio"] is True

    known_digests: dict[str, str] = {
        CANONICAL_ARTIFACT_NAMES["blend"]: sha256_file(blend_path),
        CANONICAL_ARTIFACT_NAMES["glb"]: sha256_file(glb_path),
        CANONICAL_ARTIFACT_NAMES["mp4"]: sha256_file(mp4_path),
    }

    hero_map = canonical_artifacts.find_all_hero_renders(SIGNATURE_HERO_SHOTS)
    missing_heroes = [sid for sid, p in hero_map.items() if p is None]
    assert not missing_heroes, f"Missing canonical hero still(s): {missing_heroes}"
    hero_filenames: list[str] = []
    for sid, hpath in hero_map.items():
        assert hpath is not None
        assert parse_png_header(hpath)["valid"] is True
        known_digests[hpath.name] = sha256_file(hpath)
        hero_filenames.append(hpath.name)

    # Cross-check live MCP blender://artifacts/list resource
    art_resp = mcp_stdio_client.read_resource("blender://artifacts/list", timeout=30.0)
    art_text = _resource_text(art_resp, "blender://artifacts/list")
    assert CANONICAL_ARTIFACT_NAMES["blend"] in art_text
    assert CANONICAL_ARTIFACT_NAMES["glb"] in art_text
    assert CANONICAL_ARTIFACT_NAMES["mp4"] in art_text
    assert any(fname in art_text for fname in hero_filenames), (
        f"No hero still filename listed in blender://artifacts/list: {art_text[:800]!r}"
    )

    try:
        parsed = json.loads(art_text)
    except json.JSONDecodeError:
        parsed = None

    def _walk_entries(node: Any) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if isinstance(node, dict):
            if isinstance(node.get("sha256"), str):
                out.append(node)
            for v in node.values():
                out.extend(_walk_entries(v))
        elif isinstance(node, list):
            for item in node:
                out.extend(_walk_entries(item))
        return out

    if parsed is not None:
        for entry in _walk_entries(parsed):
            raw_name = str(entry.get("name") or entry.get("path") or entry.get("filename") or "")
            base = Path(raw_name).name
            if base in known_digests and entry["sha256"]:
                assert str(entry["sha256"]).lower() == known_digests[base], (
                    f"SHA-256 mismatch for {base} in blender://artifacts/list: "
                    f"{entry['sha256']} != {known_digests[base]}"
                )

    mcp_stdio_client.assert_clean_stdout()
