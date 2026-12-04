"""Tier 1 opaque-box E2E tests for Features F18–F19 (Cycles/Compositor/Exports & Film/Audio).

Covers 12 isolated happy-path tests (`@pytest.mark.tier1`) derived strictly from
`PROJECT.md` and `TEST_INFRA.md §3.1`:
- F18 (6): Cycles CPU + OIDN + `AgX - Punchy` + Blender 5.x CPU Compositor & Exports
- F19 (6): 48 kHz Stereo Physics-Synced Soundscape & End-to-End MCP Film Pipeline

All embedded `execute_blender_code` probes strictly obey `BLENDER_MCP_SAFE_MODE=1`.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from .helpers import (
    AUDIO_CHANNELS,
    AUDIO_CUE_WINDOWS,
    AUDIO_SAMPLE_RATE,
    CANONICAL_COLLECTIONS,
    CANONICAL_OBJECTS,
    FILM_FPS,
    FILM_FRAME_COUNT,
    SIGNATURE_HERO_SHOTS,
    BuiltLabSceneHandle,
    CanonicalArtifacts,
    McpStdioClient,
    TempArtifactManager,
    analyze_audio_rms_envelope,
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
    run_subprocess_capture,
    sha256_file,
    verify_blend_magic,
)

pytestmark = pytest.mark.tier1


def _unwrap_exec_result(call_result: dict[str, Any]) -> dict[str, Any]:
    """Assert non-error MCP `execute_blender_code` result and unwrap its payload dict."""
    assert not is_mcp_error_result(call_result), (
        f"execute_blender_code returned MCP error: {extract_mcp_tool_text(call_result) or call_result!r}"
    )
    payload = extract_mcp_tool_json(call_result)
    if isinstance(payload, dict) and isinstance(payload.get("result"), dict):
        return payload["result"]
    assert isinstance(payload, dict), f"Expected dict result from execute_blender_code, got {payload!r}"
    return payload


def _resolve_jailed_artifact(
    payload: Any,
    artifacts_dir: Path,
    expected_rel: str,
    *,
    extra_subdirs: tuple[str, ...] = (),
) -> Path:
    """Resolve an exported/rendered file strictly inside `realpath(artifacts_dir)`."""
    real_root = artifacts_dir.resolve()
    candidates: list[Path] = []
    if isinstance(payload, dict):
        for key in (
            "path",
            "output_path",
            "filepath",
            "file_path",
            "saved_path",
            "blend_path",
            "glb_path",
            "image_path",
        ):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                p = Path(val.strip())
                if p.is_absolute():
                    candidates.append(p)
                else:
                    candidates.append(artifacts_dir / p)
                    candidates.append(artifacts_dir.parent / p)
    candidates.append(artifacts_dir / expected_rel)
    for sub in extra_subdirs:
        candidates.append(artifacts_dir / sub / expected_rel)

    for cand in candidates:
        if cand.is_file():
            resolved = cand.resolve()
            assert real_root in resolved.parents, (
                f"Artifact path {resolved} escaped artifacts jail {real_root}"
            )
            return resolved
    raise AssertionError(
        f"Expected artifact for {expected_rel!r} not found; checked {[str(c) for c in candidates]} "
        f"(payload={payload!r})"
    )


def _require_canonical_file(fn: Callable[[], Path], label: str) -> Path:
    """Require a canonical production artifact, failing explicitly (never skipping) if missing."""
    try:
        return fn()
    except FileNotFoundError as exc:
        pytest.fail(f"Missing canonical artifact ({label}): {exc}", pytrace=False)


# =============================================================================
# Feature F18 — Cycles CPU + OIDN + AgX - Punchy + Blender 5.x Compositor & Exports (6 tests)
# =============================================================================


@pytest.mark.tier1
def test_t1_f18_cycles_cpu_adaptive_oidn_and_agx_punchy_configured(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F18: Built lab configures Cycles CPU, adaptive sampling, OIDN denoiser, and `AgX - Punchy`."""
    _ = built_lab_scene
    health_res = mcp_stdio_client.call_tool("blender_health", {}, timeout=30.0)
    assert not is_mcp_error_result(health_res), extract_mcp_tool_text(health_res)
    health = extract_mcp_tool_json(health_res)
    assert health.get("oidn_available") is True, f"Expected OIDN available in Blender 5.2 LTS: {health!r}"

    code = (
        "import bpy\n"
        "s = bpy.context.scene\n"
        "result = {\n"
        "  'engine': str(s.render.engine),\n"
        "  'cycles_device': str(s.cycles.device),\n"
        "  'use_adaptive_sampling': bool(s.cycles.use_adaptive_sampling),\n"
        "  'adaptive_threshold': float(s.cycles.adaptive_threshold),\n"
        "  'samples': int(s.cycles.samples),\n"
        "  'use_denoising': bool(s.cycles.use_denoising),\n"
        "  'denoiser': str(s.cycles.denoiser),\n"
        "  'view_transform': str(s.view_settings.view_transform),\n"
        "  'look': str(s.view_settings.look),\n"
        "}\n"
    )
    cfg = _unwrap_exec_result(mcp_stdio_client.call_tool("execute_blender_code", {"code": code}, timeout=60.0))

    assert cfg["engine"] == "CYCLES"
    assert cfg["cycles_device"] == "CPU"
    assert cfg["use_adaptive_sampling"] is True
    assert 0.0 <= cfg["adaptive_threshold"] <= 0.1
    assert cfg["samples"] >= 16
    assert cfg["use_denoising"] is True
    assert cfg["denoiser"] == "OPENIMAGEDENOISE"
    assert cfg["view_transform"] == "AgX"
    assert cfg["look"] == "AgX - Punchy"


@pytest.mark.tier1
def test_t1_f18_blender_5x_cpu_compositor_node_group_with_fog_glow(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F18: Blender 5.x CPU `compositing_node_group` wires `RLayers -> Fog Glow Glare -> NodeGroupOutput`."""
    _ = built_lab_scene
    code = (
        "import bpy\n"
        "s = bpy.context.scene\n"
        "cng = None\n"
        "try:\n"
        "    cng = s.compositing_node_group\n"
        "except AttributeError:\n"
        "    cng = None\n"
        "comp_dev = None\n"
        "try:\n"
        "    comp_dev = str(s.render.compositor_device)\n"
        "except AttributeError:\n"
        "    comp_dev = None\n"
        "out = {\n"
        "  'use_compositing': bool(s.render.use_compositing),\n"
        "  'compositor_device': comp_dev,\n"
        "  'node_group_name': cng.name if cng is not None else '',\n"
        "  'node_group_type': str(cng.bl_idname) if cng is not None else '',\n"
        "  'output_sockets': [],\n"
        "  'node_types': [],\n"
        "  'glare_nodes': [],\n"
        "  'rlayers_reaches_glare': False,\n"
        "  'glare_reaches_output': False,\n"
        "}\n"
        "if cng is not None:\n"
        "    for item in cng.interface.items_tree:\n"
        "        try:\n"
        "            io = str(item.in_out)\n"
        "            st = str(item.socket_type)\n"
        "            out['output_sockets'].append({'name': str(item.name), 'in_out': io, 'socket_type': st})\n"
        "        except AttributeError:\n"
        "            pass\n"
        "    adj = {}\n"
        "    rlayers = []\n"
        "    glares = []\n"
        "    group_outs = []\n"
        "    for n in cng.nodes:\n"
        "        bid = str(n.bl_idname)\n"
        "        out['node_types'].append(bid)\n"
        "        adj[n.name] = []\n"
        "        if bid == 'CompositorNodeRLayers':\n"
        "            rlayers.append(n.name)\n"
        "        elif bid == 'CompositorNodeGlare':\n"
        "            glares.append(n.name)\n"
        "            gt = ''\n"
        "            if 'Type' in n.inputs:\n"
        "                gt = str(n.inputs['Type'].default_value)\n"
        "            else:\n"
        "                try:\n"
        "                    gt = str(n.glare_type)\n"
        "                except AttributeError:\n"
        "                    gt = ''\n"
        "            strength = None\n"
        "            if 'Strength' in n.inputs:\n"
        "                try:\n"
        "                    strength = float(n.inputs['Strength'].default_value)\n"
        "                except (TypeError, ValueError):\n"
        "                    strength = None\n"
        "            out['glare_nodes'].append({'name': n.name, 'glare_type': gt, 'strength': strength})\n"
        "        elif bid == 'NodeGroupOutput':\n"
        "            group_outs.append(n.name)\n"
        "    for lk in cng.links:\n"
        "        fn = lk.from_node.name\n"
        "        tn = lk.to_node.name\n"
        "        if fn in adj:\n"
        "            adj[fn].append(tn)\n"
        "    def _reaches(starts, targets):\n"
        "        tset = set(targets)\n"
        "        visited = set(starts)\n"
        "        queue = list(starts)\n"
        "        head = 0\n"
        "        while head < len(queue):\n"
        "            cur = queue[head]\n"
        "            head += 1\n"
        "            if cur in tset:\n"
        "                return True\n"
        "            for nxt in adj.get(cur, []):\n"
        "                if nxt not in visited:\n"
        "                    visited.add(nxt)\n"
        "                    queue.append(nxt)\n"
        "        return False\n"
        "    out['rlayers_reaches_glare'] = _reaches(rlayers, glares)\n"
        "    out['glare_reaches_output'] = _reaches(glares, group_outs)\n"
        "result = out\n"
    )
    cfg = _unwrap_exec_result(mcp_stdio_client.call_tool("execute_blender_code", {"code": code}, timeout=60.0))

    assert cfg["use_compositing"] is True
    assert cfg["compositor_device"] == "CPU"
    assert bool(cfg["node_group_name"]) and cfg["node_group_type"] == "CompositorNodeTree"
    assert any(
        s["in_out"] == "OUTPUT" and s["socket_type"] == "NodeSocketColor"
        for s in cfg["output_sockets"]
    ), f"Compositor node group missing OUTPUT NodeSocketColor interface socket: {cfg['output_sockets']!r}"

    ntypes = set(cfg["node_types"])
    assert {"CompositorNodeRLayers", "CompositorNodeGlare", "NodeGroupOutput"}.issubset(ntypes), (
        f"Missing required Blender 5.x compositor nodes: {sorted(ntypes)}"
    )
    assert "CompositorNodeComposite" not in ntypes, "Legacy CompositorNodeComposite must not be used in Blender 5.x"

    fog_glares = [
        g for g in cfg["glare_nodes"]
        if g["glare_type"].lower() in ("fog glow", "fog_glow")
        and (g["strength"] is None or g["strength"] > 0.0)
    ]
    assert len(fog_glares) >= 1, f"Expected Fog Glow CompositorNodeGlare: {cfg['glare_nodes']!r}"
    assert cfg["rlayers_reaches_glare"] is True, "CompositorNodeRLayers is not linked to CompositorNodeGlare"
    assert cfg["glare_reaches_output"] is True, "CompositorNodeGlare is not linked to NodeGroupOutput"


@pytest.mark.tier1
def test_t1_f18_export_blend_archive_valid_and_reloadable(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
    artifacts_dir: Path,
    blender_bin: Path,
    project_root: Path,
) -> None:
    """F18: MCP `export_scene(format='blend')` writes a jailed valid `.blend` reloadable in Blender 5.2."""
    _ = built_lab_scene
    out_name = temp_artifact_name("f18_archive.blend")
    res = mcp_stdio_client.call_tool(
        "export_scene",
        {"format": "blend", "output_name": out_name},
        timeout=120.0,
    )
    assert not is_mcp_error_result(res), extract_mcp_tool_text(res)
    payload = extract_mcp_tool_json(res)

    blend_path = _resolve_jailed_artifact(payload, artifacts_dir, out_name)
    assert blend_path.stat().st_size > 1024
    if isinstance(payload, dict) and isinstance(payload.get("sha256"), str):
        assert payload["sha256"].lower() == sha256_file(blend_path)
    if isinstance(payload, dict) and isinstance(payload.get("bytes"), int):
        assert payload["bytes"] == blend_path.stat().st_size

    magic = verify_blend_magic(blend_path)
    assert magic["valid"] is True and magic["format"] in ("uncompressed", "zstd", "gzip")

    info = inspect_blend_file(blender_bin, blend_path, project_root=project_root, timeout=120.0)
    assert info["blender_version"][:2] == [5, 2]
    assert set(CANONICAL_COLLECTIONS).issubset(set(info["collections"]))
    assert set(CANONICAL_OBJECTS).issubset(set(info["objects"].keys()))
    assert info["render"]["engine"] == "CYCLES"
    assert info["render"]["view_transform"] == "AgX"
    assert info["render"]["look"] == "AgX - Punchy"


@pytest.mark.tier1
def test_t1_f18_export_glb_valid_binary_gltf2_with_meshes_and_emissive(
    built_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
    artifacts_dir: Path,
) -> None:
    """F18: MCP `export_scene(format='glb')` produces valid glTF 2.0 binary with meshes, emissive, and glass."""
    _ = built_lab_scene
    out_name = temp_artifact_name("f18_lab.glb")
    res = mcp_stdio_client.call_tool(
        "export_scene",
        {"format": "glb", "output_name": out_name, "apply_modifiers": True, "draco": False},
        timeout=180.0,
    )
    assert not is_mcp_error_result(res), extract_mcp_tool_text(res)
    payload = extract_mcp_tool_json(res)

    glb_path = _resolve_jailed_artifact(payload, artifacts_dir, out_name)
    assert glb_path.stat().st_size > 4096
    if isinstance(payload, dict) and isinstance(payload.get("sha256"), str):
        assert payload["sha256"].lower() == sha256_file(glb_path)

    glb = parse_glb(glb_path)
    assert glb["magic"] == "glTF" and glb["version"] == 2
    assert str(glb["asset"].get("version", "")).startswith("2.")
    assert glb["has_bin_chunk"] is True and glb["bin_chunk_length"] > 0
    assert glb["mesh_count"] >= 10
    assert glb["node_count"] >= 20
    assert glb["total_vertex_count"] >= 500
    assert glb["material_count"] >= 5
    assert len(glb["emissive_materials"]) >= 2, f"Expected >= 2 emissive materials in GLB: {glb['emissive_materials']!r}"
    assert len(glb["transmissive_materials"]) >= 1 or len(glb["blend_materials"]) >= 1, (
        "Expected glass transmission or translucent BLEND materials preserved in GLB"
    )

    norm_nodes = {re.sub(r"[^a-z0-9]+", "_", n.lower()).strip("_") for n in glb["node_names"]}
    matched_canonical = sum(
        1 for obj in CANONICAL_OBJECTS
        if re.sub(r"[^a-z0-9]+", "_", obj.lower()).strip("_") in norm_nodes
    )
    assert matched_canonical >= 10, (
        f"Expected >= 10 canonical objects preserved in GLB node names, matched {matched_canonical}"
    )


@pytest.mark.tier1
def test_t1_f18_render_final_cycles_png_with_sha256_and_metadata(
    mutable_lab_scene: BuiltLabSceneHandle,
    mcp_stdio_client: McpStdioClient,
    temp_artifact_name: TempArtifactManager,
    artifacts_dir: Path,
) -> None:
    """F18: MCP `render_final` renders Cycles CPU PNG (`return_image=False`) with matching SHA-256 and metadata."""
    _ = mutable_lab_scene
    out_name = temp_artifact_name("f18_final.png")
    res = mcp_stdio_client.call_tool(
        "render_final",
        {
            "camera": "hero_wide",
            "width": 320,
            "height": 180,
            "samples": 16,
            "denoise": True,
            "glare": True,
            "output_name": out_name,
            "return_image": False,
        },
        timeout=180.0,
    )
    assert not is_mcp_error_result(res), extract_mcp_tool_text(res)
    assert extract_mcp_images(res) == [], "render_final(return_image=False) must omit base64 ImageContent"

    payload = extract_mcp_tool_json(res)
    assert isinstance(payload, dict)
    png_path = _resolve_jailed_artifact(payload, artifacts_dir, out_name, extra_subdirs=("renders",))

    hdr = parse_png_header(png_path)
    assert hdr["valid"] is True and hdr["width"] == 320 and hdr["height"] == 180
    assert hdr["has_idat"] is True and hdr["has_iend"] is True

    assert "sha256" in payload and isinstance(payload["sha256"], str)
    assert payload["sha256"].lower() == sha256_file(png_path)
    if "width" in payload:
        assert int(payload["width"]) == 320
    if "height" in payload:
        assert int(payload["height"]) == 180
    if "samples" in payload:
        assert int(payload["samples"]) == 16

    stats = compute_roi_stats(decode_image_rgb(png_path))
    assert stats["max_luma"] >= 30.0 and stats["luma_std"] >= 3.0 and stats["mean_luma"] > 0.5, (
        f"render_final PNG appears blank/flat: {stats!r}"
    )


@pytest.mark.tier1
def test_t1_f18_canonical_artifacts_blend_and_glb_exist_and_valid(
    canonical_artifacts: CanonicalArtifacts,
    blender_bin: Path,
    project_root: Path,
) -> None:
    """F18: Canonical `artifacts/neon_elements_lab.blend` and `.glb` exist and pass full structural audits."""
    blend_path = _require_canonical_file(canonical_artifacts.require_blend, "neon_elements_lab.blend")
    glb_path = _require_canonical_file(canonical_artifacts.require_glb, "neon_elements_lab.glb")

    assert blend_path.stat().st_size > 10_000
    assert glb_path.stat().st_size > 10_000

    magic = verify_blend_magic(blend_path)
    assert magic["valid"] is True and magic["format"] in ("uncompressed", "zstd", "gzip")

    info = inspect_blend_file(blender_bin, blend_path, project_root=project_root, timeout=120.0)
    assert set(CANONICAL_COLLECTIONS).issubset(set(info["collections"]))
    assert set(CANONICAL_OBJECTS).issubset(set(info["objects"].keys()))
    ren = info["render"]
    assert ren["engine"] == "CYCLES"
    assert ren["cycles_device"] == "CPU"
    assert ren["view_transform"] == "AgX"
    assert ren["look"] == "AgX - Punchy"
    assert ren["compositor_device"] == "CPU"
    assert bool(ren["compositor_node_group"])
    assert ren["compositor_has_group_output"] is True
    assert ren["compositor_has_image_output_socket"] is True
    assert len(ren["compositor_glare_nodes"]) >= 1

    glb = parse_glb(glb_path)
    assert glb["magic"] == "glTF" and glb["version"] == 2
    assert glb["has_bin_chunk"] is True and glb["bin_chunk_length"] > 0
    assert glb["mesh_count"] >= 10 and glb["node_count"] >= 20
    assert glb["total_vertex_count"] >= 500 and glb["material_count"] >= 5
    assert len(glb["emissive_materials"]) >= 2
    assert len(glb["transmissive_materials"]) >= 1 or len(glb["blend_materials"]) >= 1


# =============================================================================
# Feature F19 — 48 kHz Stereo Physics-Synced Soundscape & MCP Film Driver (6 tests)
# =============================================================================


@pytest.mark.tier1
def test_t1_f19_build_and_render_via_mcp_script_exists_and_cli_help(
    project_root: Path,
    sut_python: Path,
) -> None:
    """F19: `scripts/build_and_render_via_mcp.py` exists, compiles cleanly, and exposes `--help` + `--profile`."""
    script = project_root / "scripts" / "build_and_render_via_mcp.py"
    assert script.is_file(), f"Missing MCP pipeline driver script (M3/F19): {script}"
    assert script.stat().st_size > 200

    p_comp = run_subprocess_capture(
        [str(sut_python), "-m", "py_compile", str(script)],
        cwd=project_root,
        timeout=30.0,
    )
    assert p_comp.returncode == 0, f"py_compile failed on {script}:\n{p_comp.stderr}"

    p_help = run_subprocess_capture(
        [str(sut_python), str(script), "--help"],
        cwd=project_root,
        timeout=30.0,
    )
    assert p_help.returncode == 0, f"`build_and_render_via_mcp.py --help` failed:\n{p_help.stderr}"
    help_text = p_help.stdout + "\n" + p_help.stderr
    assert "usage" in help_text.lower()
    assert "--profile" in help_text, f"Expected `--profile` flag in CLI --help:\n{help_text}"


@pytest.mark.tier1
def test_t1_f19_canonical_hero_stills_exist_for_all_9_key_shots(
    canonical_artifacts: CanonicalArtifacts,
) -> None:
    """F19: All 9 canonical HD hero stills (`S02..S20`) exist under `artifacts/renders/` as unique non-black PNGs."""
    _require_canonical_file(canonical_artifacts.require_renders_dir, "artifacts/renders/")
    found = canonical_artifacts.find_all_hero_renders(SIGNATURE_HERO_SHOTS)

    missing = [shot for shot, path in found.items() if path is None]
    assert not missing, f"Missing canonical hero stills under {canonical_artifacts.renders_dir}: {missing}"

    resolved_paths = [p.resolve() for p in found.values() if p is not None]
    assert len(set(resolved_paths)) == len(SIGNATURE_HERO_SHOTS), (
        f"Hero shot lookup collided onto duplicate files: {found!r}"
    )

    digests: set[str] = set()
    for shot_id in SIGNATURE_HERO_SHOTS:
        p = found[shot_id]
        assert p is not None
        assert p.stat().st_size > 10_000, f"Hero still {shot_id} ({p.name}) suspiciously small"
        hdr = parse_png_header(p)
        assert hdr["valid"] is True
        assert hdr["width"] >= 1280 and hdr["height"] >= 720, (
            f"Hero still {shot_id} below 720p HD: {hdr['width']}x{hdr['height']}"
        )
        assert abs((hdr["width"] / hdr["height"]) - (16.0 / 9.0)) < 0.03

        rgb = decode_image_rgb(p)
        assert rgb.shape == (hdr["height"], hdr["width"], 3)
        stats = compute_roi_stats(rgb)
        assert stats["max_luma"] >= 25.0 and stats["luma_std"] >= 3.0, (
            f"Hero still {shot_id} appears blank/corrupt: {stats!r}"
        )
        digests.add(sha256_file(p))

    assert len(digests) == len(SIGNATURE_HERO_SHOTS), (
        "Duplicate SHA-256 digests detected among the 9 canonical hero stills"
    )


@pytest.mark.tier1
def test_t1_f19_canonical_mp4_video_stream_35s_24fps_840frames_h264(
    canonical_artifacts: CanonicalArtifacts,
    ffprobe_bin: Path,
) -> None:
    """F19: Canonical MP4 video stream is H.264 `yuv420p`, 16:9 (>= 640x360), 24 fps, 840 frames, 35.0s."""
    mp4_path = _require_canonical_file(canonical_artifacts.require_mp4, "gemini_elements_3d_reproduction.mp4")
    assert mp4_path.stat().st_size > 100_000

    meta = probe_media_container(mp4_path, ffprobe_bin=ffprobe_bin)
    assert meta["has_video"] is True
    assert "mp4" in str(meta["format_name"]).lower()
    assert meta["video_codec"] == "h264"
    assert meta["pix_fmt"] == "yuv420p"
    assert meta["width"] >= 640 and meta["height"] >= 360
    assert abs(meta["aspect_ratio"] - (16.0 / 9.0)) < 0.03
    assert abs(meta["fps"] - FILM_FPS) <= 0.05
    assert abs(meta["frame_count"] - FILM_FRAME_COUNT) <= 2
    assert 34.8 <= meta["duration_sec"] <= 35.3
    assert 34.8 <= meta["video_duration_sec"] <= 35.3


@pytest.mark.tier1
def test_t1_f19_canonical_mp4_audio_stream_48khz_stereo_aac(
    canonical_artifacts: CanonicalArtifacts,
    ffprobe_bin: Path,
) -> None:
    """F19: Canonical MP4 audio stream is 48 kHz 2-channel stereo AAC aligned with video duration."""
    mp4_path = _require_canonical_file(canonical_artifacts.require_mp4, "gemini_elements_3d_reproduction.mp4")
    meta = probe_media_container(mp4_path, ffprobe_bin=ffprobe_bin)

    assert meta["has_audio"] is True
    assert meta["audio_codec"] == "aac"
    assert meta["sample_rate"] == AUDIO_SAMPLE_RATE
    assert meta["channels"] == AUDIO_CHANNELS
    layout = meta.get("channel_layout")
    if layout not in (None, "", "None"):
        assert "stereo" in str(layout).lower(), f"Unexpected audio channel_layout: {layout!r}"
    assert 34.7 <= meta["audio_duration_sec"] <= 35.4
    assert abs(meta["audio_duration_sec"] - meta["video_duration_sec"]) <= 0.35


@pytest.mark.tier1
def test_t1_f19_mp4_audio_non_silent_and_unclipped_with_cue_dynamics(
    canonical_artifacts: CanonicalArtifacts,
    ffmpeg_bin: Path,
    ffprobe_bin: Path,
) -> None:
    """F19: Decoded 48 kHz stereo PCM audio is non-silent, unclipped, low-DC, and follows cue dynamics."""
    mp4_path = _require_canonical_file(canonical_artifacts.require_mp4, "gemini_elements_3d_reproduction.mp4")
    env = analyze_audio_rms_envelope(mp4_path, window_sec=0.5, ffmpeg_bin=ffmpeg_bin, ffprobe_bin=ffprobe_bin)

    assert env["sample_rate"] == AUDIO_SAMPLE_RATE
    assert env["channels"] == AUDIO_CHANNELS
    assert 34.7 <= env["duration_sec"] <= 35.4
    assert -50.0 < env["overall_dbfs"] < -3.0
    assert len(env["channel_overall_rms"]) == 2
    assert all(r > 1e-4 for r in env["channel_overall_rms"]), (
        f"One or both stereo channels are silent: {env['channel_overall_rms']!r}"
    )
    assert env["peak_amplitude"] <= 1.05
    assert env["clipped_sample_ratio"] < 0.001
    assert env["max_abs_dc_offset"] < 0.02
    assert env["dynamic_range_db"] >= 6.0

    intro_db = mean_dbfs_in_window(env, *AUDIO_CUE_WINDOWS["ambient_intro"])
    ign_peaks = [
        max_dbfs_in_window(env, *AUDIO_CUE_WINDOWS[k])
        for k in ("argon_zap_peak", "carbon_whoosh_peak", "hydrogen_whoosh_peak", "neon_zap_peak")
    ]
    finale_db = mean_dbfs_in_window(env, *AUDIO_CUE_WINDOWS["finale_full_4_elements"])
    chord_peak_db = max_dbfs_in_window(env, *AUDIO_CUE_WINDOWS["end_card_chord"])
    tail_db = mean_dbfs_in_window(env, *AUDIO_CUE_WINDOWS["end_card_silence_tail"])

    assert all(p > -38.0 for p in ign_peaks), f"Ignition windows too quiet: {ign_peaks!r}"
    assert max(ign_peaks) >= intro_db + 3.0, (
        f"Ignition peak ({max(ign_peaks):.2f} dBFS) does not rise above ambient intro ({intro_db:.2f} dBFS)"
    )
    assert finale_db > -38.0 and chord_peak_db > -40.0
    assert tail_db < chord_peak_db - 6.0, (
        f"Audio tail ({tail_db:.2f} dBFS) did not decay cleanly below end-card chord ({chord_peak_db:.2f} dBFS)"
    )


@pytest.mark.tier1
def test_t1_f19_mp4_frames_show_real_visual_progression_across_acts(
    canonical_artifacts: CanonicalArtifacts,
    ffmpeg_bin: Path,
) -> None:
    """F19: Decoded MP4 frames across Acts 1-5 prove genuine non-frozen progression and S20 end card."""
    mp4_path = _require_canonical_file(canonical_artifacts.require_mp4, "gemini_elements_3d_reproduction.mp4")
    sample_indices = (130, 285, 444, 588, 645, 780, 838)
    frames = extract_video_frames_rgb(mp4_path, sample_indices, ffmpeg_bin=ffmpeg_bin)

    assert set(frames.keys()) == set(sample_indices)
    shapes = {frames[idx].shape for idx in sample_indices}
    assert len(shapes) == 1
    h, w, ch = next(iter(shapes))
    assert ch == 3 and w >= 640 and h >= 360

    active_indices = (130, 285, 444, 588, 645, 780)
    for idx in active_indices:
        st = compute_roi_stats(frames[idx])
        assert st["max_luma"] >= 30.0 and st["luma_std"] >= 3.0, (
            f"MP4 frame {idx} appears black/blank: {st!r}"
        )

    for a, b in zip(active_indices, active_indices[1:]):
        mad = frame_mad(frames[a], frames[b])
        assert mad >= 3.0, f"MP4 frames {a} -> {b} appear static/frozen (MAD={mad:.3f})"

    s20 = check_s20_end_card(frames[780], fade_black_rgb=frames[838])
    assert s20["passed"], f"MP4 S20 end card failed check: {s20['reason']} (metrics={s20['metrics']})"
