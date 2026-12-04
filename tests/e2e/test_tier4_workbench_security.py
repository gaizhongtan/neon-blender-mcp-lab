"""Tier 4 Module 4B: Real-world end-to-end acceptance workloads for Workbench, Browser UI & Security.

STRICT OPAQUE-BOX INVARIANTS:
- Top-level imports strictly Python 3.12 stdlib + `pytest` + relative `.helpers`.
- Zero internal SUT imports (`blender_addon`, `mcp_server`, `scene_builder`, `workbench_api`).
- Zero third-party top-level imports (`PIL`, `numpy`, `av`, `playwright` strictly lazy inside helpers).
- Zero mocks/stubs/monkeypatches and ZERO vacuous test skips or expected-failure markers.
- All 7 workloads carry `@pytest.mark.tier4` and trace `TEST_INFRA.md` §5 Module 4B verbatim.
"""

from __future__ import annotations

import concurrent.futures
import http.client
import json
import os
import secrets
import threading
import time
import urllib.parse
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from .helpers import (
    AST_BYPASS_VECTORS,
    BRIDGE_MAX_FRAME_BYTES,
    CANONICAL_COLLECTIONS,
    CANONICAL_OBJECTS,
    MCP_PROMPT_NAMES,
    MCP_TOOL_NAMES,
    STATION_ORDER,
    SUPPORTED_MCP_VERSIONS,
    BlenderDaemonHandle,
    BlenderTcpClient,
    BuiltLabSceneHandle,
    CanonicalArtifacts,
    McpHttpServerHandle,
    McpStdioClient,
    ProtocolError,
    TempArtifactManager,
    WebPreviewHandle,
    WebSocketClosedError,
    WebSocketError,
    WorkbenchClient,
    WorkbenchServerHandle,
    attach_bridge_auth,
    compute_roi_stats,
    decode_image_rgb,
    extract_mcp_images,
    extract_mcp_tool_json,
    extract_mcp_tool_text,
    frame_mad,
    inspect_blend_file,
    is_mcp_error_result,
    parse_glb,
    parse_png_header,
    run_blender_background,
    run_chrome_ui_probe,
    sha256_bytes,
    verify_blend_magic,
)


# =============================================================================
# Module-Private Opaque-Box Utilities
# =============================================================================


def _normalize_url_path(url: str) -> str:
    """Normalize a relative or loopback URL into a `/path(?query)` target for WorkbenchClient."""
    assert isinstance(url, str) and url.strip(), f"Expected non-empty URL string, got {url!r}"
    parts = urllib.parse.urlsplit(url.strip())
    if parts.netloc:
        assert parts.hostname in ("127.0.0.1", "localhost", "::1"), (
            f"Refusing non-loopback URL returned by workbench: {url!r}"
        )
    path = parts.path or "/"
    if not path.startswith("/"):
        path = "/" + path
    return f"{path}?{parts.query}" if parts.query else path


def _extract_list(payload: Any, candidate_keys: tuple[str, ...]) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, Mapping):
        for key in candidate_keys:
            val = payload.get(key)
            if isinstance(val, list):
                return val
    return []


def _extract_station_enabled(data: Mapping[str, Any], element: str) -> bool | None:
    stations = data.get("stations")
    entry: Any = None
    if isinstance(stations, Mapping) and element in stations:
        entry = stations[element]
    elif element in data:
        entry = data[element]
    elif isinstance(data.get("station"), Mapping):
        entry = data["station"]
    elif "enabled" in data or "active" in data or "lit" in data:
        entry = data
    if isinstance(entry, bool):
        return entry
    if isinstance(entry, Mapping):
        for k in ("enabled", "active", "lit"):
            if isinstance(entry.get(k), bool):
                return bool(entry[k])
    return None


def _is_idle_job(active_job: Any) -> bool:
    if active_job is None or active_job == "" or active_job is False:
        return True
    if isinstance(active_job, str) and active_job.strip().lower() in ("idle", "none"):
        return True
    if isinstance(active_job, Mapping) and not active_job:
        return True
    return False


def _resource_text(resp: dict[str, Any], uri: str) -> str:
    assert isinstance(resp, dict), f"Invalid read_resource response for {uri!r}: {resp!r}"
    assert "error" not in resp, f"read_resource({uri!r}) returned JSON-RPC error: {resp!r}"
    result = resp.get("result")
    assert isinstance(result, dict), f"read_resource({uri!r}) missing result dict: {resp!r}"
    contents = result.get("contents")
    assert isinstance(contents, list) and len(contents) >= 1
    return "\n".join(
        str(item.get("text", ""))
        for item in contents
        if isinstance(item, dict) and isinstance(item.get("text"), str)
    )


def _prompt_messages(resp: dict[str, Any], name: str) -> list[Any]:
    assert isinstance(resp, dict), f"Invalid get_prompt response for {name!r}: {resp!r}"
    assert "error" not in resp, f"get_prompt({name!r}) returned JSON-RPC error: {resp!r}"
    result = resp.get("result")
    assert isinstance(result, dict), f"get_prompt({name!r}) missing result dict: {resp!r}"
    messages = result.get("messages")
    assert isinstance(messages, list) and len(messages) >= 1, (
        f"get_prompt({name!r}) returned empty messages: {resp!r}"
    )
    return messages


def _safe_chrome_probe(
    url: str,
    *,
    viewport: tuple[int, int] = (1440, 900),
    actions: list[dict[str, Any]] | None = None,
    wait_after_load_ms: int = 3000,
    timeout_ms: int = 45000,
) -> dict[str, Any]:
    try:
        return run_chrome_ui_probe(
            url,
            viewport=viewport,
            actions=actions,
            wait_after_load_ms=wait_after_load_ms,
            timeout_ms=timeout_ms,
        )
    except RuntimeError as exc:
        pytest.fail(str(exc), pytrace=False)


# =============================================================================
# 7 Tier 4 Real-World Acceptance Workloads (Module 4B)
# =============================================================================


@pytest.mark.tier4
def test_t4_full_web_workbench_live_user_journey_api_ws_mcp(
    workbench_client: WorkbenchClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Features: F02, F04, F05, F18, F20 — Full end-to-end Web Workbench live user journey across REST /api/*, WebSocket /ws/events, Cycles render, GLB export, and MCP tool audit."""
    # 1. Health check
    h_resp = workbench_client.get("/api/health", timeout=15.0)
    assert h_resp.status == 200
    health = h_resp.json()
    assert health.get("blender_connected") is True
    assert "5.2" in str(health.get("blender_version", ""))
    assert bool(health.get("artifacts_dir"))

    # 2. Live WebSocket + full scene build -> patch -> camera -> render -> export -> MCP call
    with workbench_client.connect_ws("/ws/events", timeout=15.0) as ws:
        build_resp = workbench_client.post(
            "/api/scene/build",
            json_body={"preset": "full_lit", "export_glb": True},
            timeout=180.0,
        )
        assert build_resp.status in (200, 201), (
            f"POST /api/scene/build failed: {build_resp.status} {build_resp.text[:512]!r}"
        )
        ev_scene, _ = ws.recv_until(lambda e: e.get("type") == "scene_updated", timeout=20.0)
        assert "timestamp" in ev_scene and isinstance(ev_scene.get("payload"), dict)

        scene_resp = workbench_client.get("/api/scene", timeout=30.0)
        assert scene_resp.status == 200
        scene = scene_resp.json()
        assert scene.get("built") is True
        assert isinstance(scene.get("stations"), dict)
        for el in STATION_ORDER:
            assert el in scene["stations"]
        assert isinstance(scene.get("glb_url"), str) and ".glb" in scene["glb_url"].lower()
        assert isinstance(scene.get("storyboard_shots"), list) and len(scene["storyboard_shots"]) == 20

        # Toggle Neon OFF then ON
        p_off = workbench_client.patch(
            "/api/stations/neon", json_body={"enabled": False}, timeout=60.0
        )
        assert p_off.status == 200
        assert _extract_station_enabled(p_off.json(), "neon") is False

        p_on = workbench_client.patch(
            "/api/stations/neon",
            json_body={"enabled": True, "intensity": 1.0},
            timeout=60.0,
        )
        assert p_on.status == 200
        assert _extract_station_enabled(p_on.json(), "neon") is True

        # Camera preset
        cam_resp = workbench_client.post(
            "/api/camera", json_body={"preset": "hero_wide"}, timeout=30.0
        )
        assert cam_resp.status == 200

        # Cycles preview render while draining WS for render_complete
        render_payload = {
            "camera": "hero_wide",
            "preset": "preview",
            "width": 320,
            "height": 180,
            "samples": 8,
            "glare": True,
        }
        render_complete_ev: dict[str, Any] | None = None
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            rfut = pool.submit(
                workbench_client.post,
                "/api/render",
                json_body=render_payload,
                timeout=120.0,
            )
            deadline = time.monotonic() + 120.0
            grace: float | None = None
            while time.monotonic() < deadline:
                if rfut.done() and grace is None:
                    grace = time.monotonic() + 10.0
                if grace is not None and time.monotonic() >= grace:
                    break
                try:
                    ev = ws.recv_json(timeout=1.0)
                except TimeoutError:
                    continue
                if ev.get("type") == "render_complete":
                    render_complete_ev = ev
                    break
            r_resp = rfut.result(timeout=30.0)

        assert r_resp.status == 200, f"POST /api/render failed: {r_resp.status} {r_resp.text[:512]!r}"
        rp = r_resp.json()
        assert bool(rp.get("render_id")) and isinstance(rp.get("image_url"), str)
        assert isinstance(rp.get("sha256"), str) and len(rp["sha256"]) == 64
        assert int(rp.get("width", 0)) == 320 and int(rp.get("height", 0)) == 180
        assert render_complete_ev is not None, "Expected render_complete WS event"

        img_dl = workbench_client.get(_normalize_url_path(rp["image_url"]), timeout=30.0)
        assert img_dl.status == 200
        assert sha256_bytes(img_dl.body) == rp["sha256"].lower()
        png_hdr = parse_png_header(img_dl.body)
        assert png_hdr["valid"] is True and png_hdr["width"] == 320 and png_hdr["height"] == 180

        # Export GLB using temp_artifact_name
        glb_name = temp_artifact_name("t4_wb_journey.glb")
        exp_resp = workbench_client.post(
            "/api/export",
            json_body={"format": "glb", "output_name": glb_name},
            timeout=120.0,
        )
        assert exp_resp.status == 200
        ep = exp_resp.json()
        assert isinstance(ep.get("download_url"), str)
        assert int(ep.get("bytes", 0)) > 1000
        assert isinstance(ep.get("sha256"), str) and len(ep["sha256"]) == 64

        glb_dl = workbench_client.get(_normalize_url_path(ep["download_url"]), timeout=60.0)
        assert glb_dl.status == 200
        assert len(glb_dl.body) == int(ep["bytes"])
        assert sha256_bytes(glb_dl.body) == ep["sha256"].lower()
        gmeta = parse_glb(glb_dl.body)
        assert gmeta["version"] == 2 and gmeta["mesh_count"] >= 10

        # MCP call + WS mcp_call event + /api/mcp/logs audit entry
        mcp_resp = workbench_client.post(
            "/api/mcp/call",
            json_body={"name": "get_object_info", "arguments": {"name": "Bench_Top"}},
            timeout=30.0,
        )
        assert mcp_resp.status == 200
        assert not is_mcp_error_result(mcp_resp.json())
        ev_mcp, _ = ws.recv_until(
            lambda e: e.get("type") == "mcp_call" and "get_object_info" in json.dumps(e),
            timeout=15.0,
        )
        assert ev_mcp["type"] == "mcp_call"

    logs_resp = workbench_client.get("/api/mcp/logs?limit=50", timeout=15.0)
    assert logs_resp.status == 200
    logs = _extract_list(logs_resp.json(), ("logs", "entries", "items"))
    assert "get_object_info" in json.dumps(logs)


@pytest.mark.tier4
def test_t4_headless_browser_interactive_workbench_ui_e2e(
    web_preview_server: WebPreviewHandle,
    workbench_client: WorkbenchClient,
    canonical_artifacts: CanonicalArtifacts,
) -> None:
    """Features: F20, F21 — Production web/dist UI loads cleanly in headless Chrome SwiftShader with non-blank Three.js canvas, 4 station controls, Cycles Render Plate gallery, 20-shot MP4 player, and 13-tool MCP Inspector."""
    _ = canonical_artifacts
    sc_resp = workbench_client.get("/api/scene", timeout=30.0)
    assert sc_resp.status == 200
    tools_resp = workbench_client.get("/api/mcp/tools", timeout=30.0)
    assert tools_resp.status == 200
    api_tool_names = {
        t["name"]
        for t in _extract_list(tools_resp.json(), ("tools", "items"))
        if isinstance(t, dict) and "name" in t
    }
    assert set(MCP_TOOL_NAMES).issubset(api_tool_names)

    # 1. Initial load probe
    probe = _safe_chrome_probe(
        web_preview_server.url,
        viewport=(1440, 900),
        wait_after_load_ms=3000,
        timeout_ms=45000,
    )
    assert probe["status"] == 200
    assert probe["console_errors"] == [], f"Console errors on initial load: {probe['console_errors']!r}"
    assert probe["page_errors"] == [], f"Page errors on initial load: {probe['page_errors']!r}"
    assert not [r for r in probe["api_requests"] if int(r["status"]) >= 400], (
        f"HTTP >= 400 API/artifact requests on load: {probe['api_requests']!r}"
    )
    assert probe["htmlLength"] > 200

    # 2. Non-blank Three.js <canvas>
    assert probe["canvasCount"] >= 1
    assert any(
        int(c["width"]) >= 200 and int(c["height"]) >= 150 for c in probe["canvasSizes"]
    ), f"Canvas too small: {probe['canvasSizes']!r}"
    shot_hdr = parse_png_header(probe["screenshot_png"])
    assert shot_hdr["valid"] is True and shot_hdr["width"] == 1440 and shot_hdr["height"] == 900
    s_shot = compute_roi_stats(decode_image_rgb(probe["screenshot_png"]))
    assert s_shot["luma_std"] >= 5.0 and s_shot["max_luma"] >= 40.0
    glb_loaded = any(
        int(r["status"]) == 200 and ".glb" in r["url"].lower() for r in probe["api_requests"]
    )
    assert probe["canvasNonBlank"] or (
        s_shot["luma_std"] >= 8.0 and s_shot["bright_pixel_ratio"] >= 0.005 and glb_loaded
    ), f"Three.js canvas did not visibly render: canvasNonBlank={probe['canvasNonBlank']}, glb_loaded={glb_loaded}, stats={s_shot!r}"

    # 3. All 4 element labels/controls present
    body_lower = probe["bodyText"].lower()
    for el in STATION_ORDER:
        assert el in body_lower, f"Initial UI missing element label {el!r}"

    # 4. Cycles Render Plate gallery images (naturalWidth > 0)
    loaded_imgs = [
        img for img in probe["images"] if img.get("complete") and int(img.get("naturalWidth", 0)) > 0
    ]
    if not loaded_imgs:
        gal_probe = _safe_chrome_probe(
            web_preview_server.url,
            viewport=(1440, 900),
            actions=[
                {
                    "type": "click",
                    "selector": (
                        '[role="tab"]:has-text("Gallery"), [role="tab"]:has-text("Plate"), '
                        '[role="tab"]:has-text("Still"), [role="tab"]:has-text("Render"), '
                        'button:has-text("Gallery"), button:has-text("Plates"), '
                        'button:has-text("Stills"), button:has-text("Render Gallery"), '
                        'button:has-text("Render Plate")'
                    ),
                },
                {"type": "wait_ms", "ms": 2000},
            ],
            wait_after_load_ms=2000,
            timeout_ms=45000,
        )
        assert gal_probe["console_errors"] == [] and gal_probe["page_errors"] == []
        loaded_imgs = [
            img
            for img in gal_probe["images"]
            if img.get("complete") and int(img.get("naturalWidth", 0)) > 0
        ]
    assert len(loaded_imgs) >= 1, (
        f"No Cycles Render Plate <img> loaded with naturalWidth > 0: initial={probe['images']!r}"
    )

    # 5. 20-shot MP4 <video> metadata
    videos = list(probe["videos"])
    if not videos:
        vid_probe = _safe_chrome_probe(
            web_preview_server.url,
            viewport=(1440, 900),
            actions=[
                {
                    "type": "click",
                    "selector": (
                        'button:has-text("Film"), button:has-text("Video"), '
                        'button:has-text("20-Shot"), button:has-text("Movie"), '
                        '[role="tab"]:has-text("Film"), [role="tab"]:has-text("Video")'
                    ),
                },
                {"type": "wait_ms", "ms": 2500},
            ],
            wait_after_load_ms=2000,
            timeout_ms=45000,
        )
        assert vid_probe["console_errors"] == [] and vid_probe["page_errors"] == []
        videos = list(vid_probe["videos"])
    assert len(videos) >= 1, "No <video> element found in Workbench Film Player UI"
    vid = videos[0]
    vid_src = str(vid.get("src") or "").strip()
    assert vid_src, f"<video> element missing src attribute: {vid!r}"
    if vid.get("duration") is not None:
        assert 34.0 <= float(vid["duration"]) <= 36.0, (
            f"Unexpected <video> duration: {vid['duration']}"
        )
    else:
        mp4_head = workbench_client.get(
            _normalize_url_path(vid_src),
            headers={"Range": "bytes=0-65535"},
            timeout=30.0,
        )
        assert mp4_head.status in (200, 206) and b"ftyp" in mp4_head.body[:32]

    # 6. MCP Tool Inspector listing all 13 MCP_TOOL_NAMES
    inspector_text = probe["bodyText"]
    if not all(name in inspector_text for name in MCP_TOOL_NAMES):
        mcp_probe = _safe_chrome_probe(
            web_preview_server.url,
            viewport=(1440, 900),
            actions=[
                {
                    "type": "click",
                    "selector": (
                        '[role="tab"]:has-text("MCP"), [role="tab"]:has-text("Inspector"), '
                        '[role="tab"]:has-text("Tools"), button:has-text("Inspector"), '
                        'button:has-text("Tools"), button:has-text("MCP Inspector"), '
                        'button:has-text("MCP Tools")'
                    ),
                },
                {"type": "wait_ms", "ms": 1500},
            ],
            wait_after_load_ms=2000,
            timeout_ms=45000,
        )
        assert mcp_probe["console_errors"] == [] and mcp_probe["page_errors"] == []
        inspector_text = mcp_probe["bodyText"]

    missing_ui_tools = [name for name in MCP_TOOL_NAMES if name not in inspector_text]
    assert not missing_ui_tools, (
        f"MCP Tool Inspector UI missing tool(s): {missing_ui_tools}"
    )


@pytest.mark.tier4
def test_t4_comprehensive_security_penetration_and_isolation_workload(
    workbench_client: WorkbenchClient,
    mcp_stdio_client: McpStdioClient,
    spawn_blender_daemon: Callable[..., BlenderDaemonHandle],
    temp_artifact_name: TempArtifactManager,
    artifacts_dir: Path,
    tmp_path: Path,
    project_root: Path,
) -> None:
    """Features: F02, F04, F06, F20 — 5-layer security penetration gauntlet covering /mcp Origin 403, raw TCP /artifacts/* traversal & symlinks, MCP path jail, all 12 AST bypass vectors across 3 surfaces, and TCP HMAC + WeakSandboxForLLM."""
    # Layer 1: /mcp Origin DNS-rebinding rejection (strict 403)
    init_payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2026-07-28",
            "capabilities": {},
            "clientInfo": {"name": "t4-sec-probe", "version": "1.0"},
        },
    }
    for bad_origin in (
        "https://evil.example",
        "http://evil.com:8765",
        "http://127.0.0.1.evil.com",
        "http://localhost.attacker.org",
        "null",
    ):
        r_bad = workbench_client.mcp_client(origin=bad_origin).post_raw(
            init_payload, timeout=15.0
        )
        assert r_bad.status == 403, (
            f"Layer 1: expected strict 403 on Origin={bad_origin!r}, got {r_bad.status}"
        )

    # Layer 2 & Layer 3: Raw TCP /artifacts/* traversal + symlinks + MCP path jail
    canary = f"E2E_SEC_CANARY_{secrets.token_hex(8)}"
    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text(canary, encoding="utf-8")

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    sym_file_rel = temp_artifact_name("sec_sym_file.txt")
    sym_dir_rel = temp_artifact_name("sec_sym_dir")
    sym_file_path = temp_artifact_name.path_for(sym_file_rel)
    sym_dir_path = temp_artifact_name.path_for(sym_dir_rel)
    sym_file_path.symlink_to(outside_secret)
    sym_dir_path.symlink_to(tmp_path)

    try:
        traversal_targets = (
            "/artifacts/../PROJECT.md",
            "/artifacts/../../etc/hostname",
            "/artifacts/%2e%2e/PROJECT.md",
            "/artifacts/%2e%2e%2fPROJECT.md",
            "/artifacts/%252e%252e/PROJECT.md",
            "/artifacts/..%5cPROJECT.md",
            "/artifacts/renders/../../PROJECT.md",
            f"/artifacts/{sym_file_rel}",
            f"/artifacts/{sym_dir_rel}/outside_secret.txt",
            "/artifacts/test%00.png",
        )
        for target in traversal_targets:
            resp = workbench_client.request_raw(
                "GET", target, raw_socket=True, timeout=15.0
            )
            assert resp.status in (400, 403, 404), (
                f"Layer 2: traversal target {target!r} returned HTTP {resp.status}"
            )
            body_txt = resp.text
            assert canary not in body_txt
            assert "Feature Inventory" not in body_txt

        # Literal NUL-byte in HTTP target line
        try:
            nul_resp = workbench_client.request_raw(
                "GET", "/artifacts/test\x00.png", raw_socket=True, timeout=15.0
            )
            assert nul_resp.status in (400, 403, 404)
        except (ProtocolError, OSError):
            pass

        # Layer 3: MCP Path Jail escapes (executed while symlink directory exists)
        mcp_escape_calls = (
            ("export_scene", {"format": "blend", "output_name": "../../_e2e_escape.blend"}),
            ("export_scene", {"format": "blend", "output_name": str(tmp_path / "abs_escape.blend")}),
            ("export_scene", {"format": "blend", "output_name": "bad\x00name.blend"}),
            ("export_scene", {"format": "blend", "output_name": f"{sym_dir_rel}/sym_escape.blend"}),
            (
                "render_preview",
                {
                    "width": 160,
                    "height": 90,
                    "samples": 4,
                    "output_name": "../../_e2e_escape.png",
                    "return_image": False,
                },
            ),
        )
        for tool_name, tool_args in mcp_escape_calls:
            esc = mcp_stdio_client.call_tool_raw(tool_name, tool_args, timeout=30.0)
            assert is_mcp_error_result(esc), (
                f"Layer 3: MCP {tool_name}({tool_args!r}) bypassed path jail: {esc!r}"
            )

        assert not (tmp_path / "abs_escape.blend").exists()
        assert not (tmp_path / "sym_escape.blend").exists()
        assert not (project_root.parent / "_e2e_escape.blend").exists()
        assert not (project_root.parent / "_e2e_escape.png").exists()
    finally:
        sym_file_path.unlink(missing_ok=True)
        sym_dir_path.unlink(missing_ok=True)

    # Layer 4: All 12 AST_BYPASS_VECTORS across stdio, mounted /mcp, and REST /api/mcp/call
    http_mcp = workbench_client.mcp_client(path="/mcp")
    try:
        ok_init = http_mcp.initialize(protocol_version="2026-07-28")
        assert ok_init.status == 200

        for vec_name, vec_code in AST_BYPASS_VECTORS:
            r_stdio = mcp_stdio_client.call_tool_raw(
                "execute_blender_code", {"code": vec_code}, timeout=30.0
            )
            assert is_mcp_error_result(r_stdio), (
                f"Layer 4 (stdio): AST vector {vec_name!r} not blocked: {r_stdio!r}"
            )
            r_http = http_mcp.call_tool_raw(
                "execute_blender_code", {"code": vec_code}, timeout=30.0
            )
            assert is_mcp_error_result(r_http), (
                f"Layer 4 (/mcp): AST vector {vec_name!r} not blocked: {r_http!r}"
            )
            r_rest = workbench_client.post(
                "/api/mcp/call",
                json_body={"name": "execute_blender_code", "arguments": {"code": vec_code}},
                timeout=30.0,
            )
            assert r_rest.status in (200, 400, 403, 422), (
                f"Layer 4 (/api/mcp/call): unexpected status {r_rest.status} for {vec_name!r}"
            )
            if r_rest.status == 200:
                assert is_mcp_error_result(r_rest.json()), (
                    f"Layer 4 (/api/mcp/call): AST vector {vec_name!r} not blocked: {r_rest.text[:512]!r}"
                )
    finally:
        try:
            http_mcp.delete_session(timeout=5.0)
        except (OSError, http.client.HTTPException, ProtocolError):
            pass

    # Layer 5: TCP HMAC Auth + Blender WeakSandboxForLLM on isolated daemon
    secret_token = secrets.token_hex(24)
    tf = tmp_path / "bridge.token"
    tf.write_text(secret_token, encoding="utf-8")
    os.chmod(tf, 0o600)
    auth_daemon = spawn_blender_daemon(token_file=tf)

    def _assert_rejected(call_fn: Callable[[], dict[str, Any]], label: str) -> None:
        try:
            resp = call_fn()
        except (ProtocolError, OSError):
            return
        assert resp.get("status") == "error", f"Layer 5: {label} accepted: {resp!r}"
        if resp.get("error_code"):
            assert resp["error_code"] == "AUTH_FAILED", f"Layer 5: {label} wrong code: {resp!r}"

    _assert_rejected(
        lambda: BlenderTcpClient(auth_daemon.host, auth_daemon.port, token=None, timeout=15.0).ping(),
        "missing-auth",
    )
    _assert_rejected(
        lambda: BlenderTcpClient(
            auth_daemon.host, auth_daemon.port, token="bad_" + secret_token, timeout=15.0
        ).ping(),
        "wrong-token",
    )

    signed = attach_bridge_auth({"type": "ping"}, secret_token)
    orig_hmac = signed["auth"]["hmac"]
    tampered_char = "0" if orig_hmac[0] != "0" else "1"
    signed["auth"]["hmac"] = tampered_char + orig_hmac[1:]
    _assert_rejected(
        lambda: BlenderTcpClient(auth_daemon.host, auth_daemon.port, token=None, timeout=15.0).request(
            signed, auto_auth=False, timeout=15.0
        ),
        "tampered-hmac",
    )

    auth_client = auth_daemon.new_client(timeout=15.0)
    assert auth_client.ping(timeout=15.0).get("status") == "ok"

    for sb_code in (
        "import sys\nsys.exit(0)",
        "import bpy\nbpy.ops.wm.quit_blender()",
        "import bpy\nbpy.ops.wm.read_factory_settings()",
    ):
        sb_resp = auth_client.execute(sb_code, strict_json=True, timeout=15.0)
        assert sb_resp.get("status") == "error", (
            f"Layer 5: WeakSandboxForLLM failed to reject {sb_code!r}: {sb_resp!r}"
        )
        assert auth_daemon.process.poll() is None, "Daemon died during WeakSandboxForLLM test"
        assert auth_client.ping(timeout=15.0).get("status") == "ok"

    # Post-gauntlet liveness
    h_after = workbench_client.get("/api/health", timeout=15.0)
    assert h_after.status == 200 and h_after.json().get("blender_connected") is True
    assert not is_mcp_error_result(mcp_stdio_client.call_tool("blender_health", {}))
    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier4
def test_t4_dual_transport_mcp_interop_2025_and_2026_clients_workload(
    spawn_mcp_stdio: Callable[..., McpStdioClient],
    mcp_http_server: McpHttpServerHandle,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Features: F02, F04, F05, F18 — Concurrent MCP stdio (2025-11-25) and Streamable HTTP /mcp (2026-07-28) clients drive the same live Blender daemon with coherent shared state and clean stdout."""
    stdio_2025 = spawn_mcp_stdio(
        safe_mode="1",
        protocol_version="2025-11-25",
        auto_initialize=True,
    )
    http_2026 = mcp_http_server.new_client(timeout=120.0)
    try:
        init_resp = http_2026.initialize(protocol_version="2026-07-28")
        assert init_resp.status == 200
        assert init_resp.json_rpc is not None and "result" in init_resp.json_rpc
        assert stdio_2025.negotiated_version in SUPPORTED_MCP_VERSIONS
        assert http_2026.negotiated_version in SUPPORTED_MCP_VERSIONS

        # 1. Surface parity across 2025-11-25 stdio & 2026-07-28 Streamable HTTP
        tools_stdio = {t["name"] for t in stdio_2025.list_tools()}
        tools_http = {t["name"] for t in http_2026.list_tools()}
        assert tools_stdio == tools_http
        assert set(MCP_TOOL_NAMES).issubset(tools_stdio)

        prompts_stdio = {p["name"] for p in stdio_2025.list_prompts()}
        prompts_http = {p["name"] for p in http_2026.list_prompts()}
        assert prompts_stdio == prompts_http
        assert set(MCP_PROMPT_NAMES).issubset(prompts_stdio)

        _prompt_messages(
            stdio_2025.get_prompt("blender_5_2_api_guardrails"),
            "blender_5_2_api_guardrails (stdio)",
        )
        _prompt_messages(
            http_2026.get_prompt("blender_5_2_api_guardrails"),
            "blender_5_2_api_guardrails (http)",
        )

        # 2. Interleaved shared-state mutations on the same live Blender daemon
        res_create = stdio_2025.call_tool(
            "create_or_update_object",
            {
                "name": "E2E_T4_Interop_Cube",
                "primitive": "CUBE",
                "location": [0.0, 0.0, 0.45],
                "scale": [0.3, 0.3, 0.3],
            },
        )
        assert not is_mcp_error_result(res_create)

        res_info = http_2026.call_tool("get_object_info", {"name": "E2E_T4_Interop_Cube"})
        assert not is_mcp_error_result(res_info)
        info_json = extract_mcp_tool_json(res_info)
        assert "E2E_T4_Interop_Cube" in json.dumps(info_json)
        loc = info_json.get("location") if isinstance(info_json, dict) else None
        if isinstance(loc, list) and len(loc) == 3:
            assert abs(float(loc[2]) - 0.45) <= 0.05

        res_mat = http_2026.call_tool(
            "set_material",
            {
                "object_name": "E2E_T4_Interop_Cube",
                "material_name": "E2E_T4_Interop_Mat",
                "base_color": [0.1, 0.4, 0.95, 1.0],
                "emission_color": [0.2, 0.6, 1.0],
                "emission_strength": 3.0,
            },
        )
        assert not is_mcp_error_result(res_mat)

        obj_res_text = _resource_text(
            stdio_2025.read_resource("blender://object/E2E_T4_Interop_Cube"),
            "blender://object/E2E_T4_Interop_Cube",
        )
        assert "E2E_T4_Interop_Cube" in obj_res_text and "E2E_T4_Interop_Mat" in obj_res_text

        sum_res_text = _resource_text(
            stdio_2025.read_resource("blender://scene/summary"),
            "blender://scene/summary",
        )
        assert len(sum_res_text.strip()) > 0

        res_cam = stdio_2025.call_tool(
            "set_camera_view",
            {"location": [2.0, -2.5, 1.6], "target": [0.0, 0.0, 0.45], "lens_mm": 50.0},
        )
        assert not is_mcp_error_result(res_cam)

        prev_rel = temp_artifact_name("t4_interop.png")
        res_prev = http_2026.call_tool(
            "render_preview",
            {
                "width": 320,
                "height": 180,
                "samples": 8,
                "engine": "CYCLES",
                "denoise": True,
                "glare": False,
                "output_name": prev_rel,
                "return_image": True,
            },
            timeout=120.0,
        )
        assert not is_mcp_error_result(res_prev), (
            f"HTTP render_preview failed: {extract_mcp_tool_text(res_prev) or res_prev!r}"
        )
        imgs = extract_mcp_images(res_prev)
        assert len(imgs) >= 1 and imgs[0][0] == "image/png"
        png_hdr = parse_png_header(imgs[0][1])
        assert png_hdr["valid"] is True and png_hdr["width"] == 320 and png_hdr["height"] == 180
        rgb_stats = compute_roi_stats(decode_image_rgb(imgs[0][1]))
        assert rgb_stats["max_luma"] > 20.0

        blend_rel = temp_artifact_name("t4_interop.blend")
        res_exp = stdio_2025.call_tool(
            "export_scene", {"format": "blend", "output_name": blend_rel}, timeout=120.0
        )
        assert not is_mcp_error_result(res_exp)
        assert verify_blend_magic(temp_artifact_name.path_for(blend_rel))["valid"] is True

        art_text = _resource_text(
            http_2026.read_resource("blender://artifacts/list"),
            "blender://artifacts/list",
        )
        assert Path(blend_rel).name in art_text

        # 3. Concurrent interleaved requests across both transports
        def _stdio_worker() -> list[dict[str, Any]]:
            return [
                stdio_2025.call_tool("blender_health", {}, timeout=30.0),
                stdio_2025.call_tool("get_scene_info", {"limit": 50}, timeout=30.0),
                stdio_2025.call_tool(
                    "inspect_bpy_api",
                    {"symbol": "bpy.types.CompositorNodeGlare"},
                    timeout=30.0,
                ),
            ]

        def _http_worker() -> list[dict[str, Any]]:
            return [
                http_2026.call_tool("blender_health", {}, timeout=30.0),
                http_2026.call_tool(
                    "get_object_info", {"name": "E2E_T4_Interop_Cube"}, timeout=30.0
                ),
                http_2026.call_tool(
                    "inspect_bpy_api",
                    {"symbol": "bpy.ops.export_scene.gltf"},
                    timeout=30.0,
                ),
            ]

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_stdio = pool.submit(_stdio_worker)
            f_http = pool.submit(_http_worker)
            stdio_results = f_stdio.result(timeout=60.0)
            http_results = f_http.result(timeout=60.0)

        for res in stdio_results + http_results:
            assert not is_mcp_error_result(res), (
                f"Concurrent dual-transport call failed: {extract_mcp_tool_text(res) or res!r}"
            )

        stdio_2025.assert_clean_stdout()
    finally:
        try:
            http_2026.delete_session(timeout=5.0)
        except (OSError, http.client.HTTPException, ProtocolError):
            pass


@pytest.mark.tier4
def test_t4_single_flight_render_contention_and_recovery_workload(
    workbench_client: WorkbenchClient,
    mutable_lab_scene: BuiltLabSceneHandle,
) -> None:
    """Features: F02, F18, F20 — 3 concurrent POST /api/render bursts enforce single-flight safety (zero 5xx, clean 409/202/serialized 200, live /api/health & WS events) followed by clean recovery."""
    _ = mutable_lab_scene
    # Ensure Workbench's own scene manifest is initialized cleanly before firing contending renders.
    scene_built = False
    scene_check = workbench_client.get("/api/scene", timeout=30.0)
    if scene_check.status == 200:
        sc_data = scene_check.json()
        if isinstance(sc_data, dict) and sc_data.get("built") is True:
            scene_built = True
    if not scene_built:
        build_resp = workbench_client.post(
            "/api/scene/build",
            json_body={"preset": "full_lit", "export_glb": False},
            timeout=180.0,
        )
        assert build_resp.status in (200, 201), (
            f"POST /api/scene/build before contention failed: "
            f"status={build_resp.status}, body={build_resp.text[:512]!r}"
        )

    render_payload = {
        "camera": "hero_wide",
        "preset": "preview",
        "width": 640,
        "height": 360,
        "samples": 24,
        "glare": True,
    }

    ws_events: list[dict[str, Any]] = []
    ws_lock = threading.Lock()
    stop_ws = threading.Event()
    ws_conn = workbench_client.connect_ws("/ws/events", timeout=15.0)

    def _ws_reader() -> None:
        while not stop_ws.is_set():
            try:
                ev = ws_conn.recv_json(timeout=0.5)
            except TimeoutError:
                continue
            except (WebSocketClosedError, WebSocketError, OSError):
                break
            with ws_lock:
                ws_events.append(ev)

    reader_thread = threading.Thread(target=_ws_reader, daemon=True)
    reader_thread.start()

    barrier = threading.Barrier(3)
    contention_started = threading.Event()
    stop_health = threading.Event()
    health_lock = threading.Lock()
    health_statuses: list[int] = []
    health_errors: list[str] = []

    def _render_worker() -> Any:
        barrier.wait(timeout=15.0)
        contention_started.set()
        return workbench_client.post("/api/render", json_body=render_payload, timeout=180.0)

    def _health_poller() -> None:
        while not contention_started.is_set() and not stop_health.is_set():
            contention_started.wait(timeout=0.05)
        while not stop_health.is_set():
            try:
                h = workbench_client.get("/api/health", timeout=10.0)
                with health_lock:
                    health_statuses.append(int(h.status))
            except Exception as exc:
                with health_lock:
                    health_errors.append(f"{type(exc).__name__}: {exc}")
            stop_health.wait(timeout=0.35)

    try:
        health_thread = threading.Thread(target=_health_poller, daemon=True)
        health_thread.start()
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                futs = [pool.submit(_render_worker) for _ in range(3)]
                responses = [f.result(timeout=180.0) for f in futs]
        finally:
            stop_health.set()
            contention_started.set()
            health_thread.join(timeout=5.0)

        # Allow final render_complete WS frame to flush
        time.sleep(1.5)
    finally:
        stop_ws.set()
        reader_thread.join(timeout=5.0)
        ws_conn.close()

    # Zero errors or 5xx across concurrent health polls & renders
    with health_lock:
        captured_health_statuses = list(health_statuses)
        captured_health_errors = list(health_errors)
    assert not captured_health_errors, (
        f"Health poll failed under contention: {captured_health_errors!r}"
    )
    assert len(captured_health_statuses) >= 1 and all(
        s == 200 for s in captured_health_statuses
    ), f"Health polling degraded during render contention: {captured_health_statuses!r}"
    statuses = [r.status for r in responses]
    assert all(s < 500 for s in statuses), f"Server 5xx during render contention: {statuses!r}"
    assert all(s in (200, 202, 409) for s in statuses), (
        f"Unexpected render contention statuses: {statuses!r}"
    )

    ok_responses = [r for r in responses if r.status == 200]
    assert len(ok_responses) >= 1, f"Expected at least one 200 render in contention burst: {statuses!r}"
    for r_ok in ok_responses:
        rp = r_ok.json()
        img_url = rp.get("image_url")
        assert isinstance(img_url, str) and img_url.strip()
        dl = workbench_client.get(_normalize_url_path(img_url), timeout=30.0)
        assert dl.status == 200
        hdr = parse_png_header(dl.body)
        assert hdr["valid"] is True and hdr["width"] == 640 and hdr["height"] == 360
        if isinstance(rp.get("sha256"), str) and rp["sha256"]:
            assert sha256_bytes(dl.body) == rp["sha256"].lower()

    for r_409 in responses:
        if r_409.status == 409:
            assert len(r_409.body.strip()) > 0

    with ws_lock:
        captured_events = list(ws_events)
    assert any(
        ev.get("type") in ("render_progress", "render_complete") for ev in captured_events
    ), f"No render WS events received during contention burst: {captured_events!r}"

    # Post-contention recovery: poll /api/health in a bounded loop until active_job drains
    # (returns immediately on 409/serialized 200; drains cleanly if any contending call queued 202).
    idle_deadline = time.monotonic() + 45.0
    hd: dict[str, Any] = {}
    while True:
        h_post = workbench_client.get("/api/health", timeout=15.0)
        assert h_post.status == 200, (
            f"GET /api/health failed after contention: {h_post.status} {h_post.text[:512]!r}"
        )
        hd = h_post.json()
        assert hd.get("blender_connected") is True, f"Blender disconnected after contention: {hd!r}"
        if _is_idle_job(hd.get("active_job")) or time.monotonic() >= idle_deadline:
            break
        time.sleep(0.5)
    assert _is_idle_job(hd.get("active_job")), f"active_job stuck after contention: {hd!r}"

    rec = workbench_client.post(
        "/api/render",
        json_body={
            "camera": "hero_wide",
            "preset": "preview",
            "width": 320,
            "height": 180,
            "samples": 8,
            "glare": True,
        },
        timeout=120.0,
    )
    assert rec.status == 200
    rec_data = rec.json()
    rec_dl = workbench_client.get(_normalize_url_path(rec_data["image_url"]), timeout=30.0)
    assert rec_dl.status == 200
    rec_hdr = parse_png_header(rec_dl.body)
    assert rec_hdr["valid"] is True and rec_hdr["width"] == 320 and rec_hdr["height"] == 180
    if isinstance(rec_data.get("sha256"), str) and rec_data["sha256"]:
        assert sha256_bytes(rec_dl.body) == rec_data["sha256"].lower()


@pytest.mark.tier4
def test_t4_daemon_fault_tolerance_and_malformed_traffic_recovery_workload(
    spawn_blender_daemon: Callable[..., BlenderDaemonHandle],
    spawn_workbench: Callable[..., WorkbenchServerHandle],
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Features: F02, F04, F20 — Isolated Blender TCP daemon and Web Workbench survive a sustained malformed NUL-TCP, WebSocket, and REST traffic storm and complete a healthy build -> patch -> render -> export cycle."""
    daemon = spawn_blender_daemon()
    wb = spawn_workbench(blender_host=daemon.host, blender_port=daemon.port)
    tcp = daemon.new_client(timeout=30.0)
    client = wb.new_client(timeout=120.0)

    # 1. Malformed NUL-TCP storm
    tcp.send_malformed(b"{not valid json!!!\x00", timeout=10.0)
    tcp.send_malformed(b"\x00", timeout=10.0)
    oversized = b"{" + (b"A" * (BRIDGE_MAX_FRAME_BYTES + 4096)) + b"}\x00"
    tcp.send_malformed(oversized, timeout=15.0, shutdown_write=True)
    tcp.send_malformed(b'{"type":"ping"', timeout=10.0, shutdown_write=True)

    assert daemon.process.poll() is None, "Blender daemon crashed under malformed TCP storm"
    assert tcp.ping(timeout=10.0).get("status") == "ok"

    # 2. Malformed WebSocket + invalid REST storm
    ws1 = client.connect_ws("/ws/events", timeout=15.0)
    try:
        ws1.send_raw_bytes(b"\x8f\x05hello")
    except OSError:
        pass
    finally:
        ws1.close(abrupt=True)

    ws2 = client.connect_ws("/ws/events", timeout=15.0)
    try:
        ws2.send_text("<<<not json>>>")
    except OSError:
        pass
    finally:
        ws2.close(abrupt=True)

    bad_render = client.post(
        "/api/render",
        body="{not valid json",
        headers={"Content-Type": "application/json"},
        timeout=15.0,
    )
    assert bad_render.status in (400, 422), f"Expected 400/422 on bad JSON render, got {bad_render.status}"

    bad_station = client.patch(
        "/api/stations/plutonium",
        json_body={"enabled": True},
        timeout=15.0,
    )
    assert bad_station.status in (400, 404, 422), (
        f"Expected 400/404/422 on unknown station element, got {bad_station.status}"
    )

    bad_export = client.post(
        "/api/export",
        json_body={"format": "exe"},
        timeout=15.0,
    )
    assert bad_export.status in (400, 422), f"Expected 400/422 on invalid export format, got {bad_export.status}"

    bad_mcp = client.post(
        "/api/mcp/call",
        json_body={"arguments": {}},
        timeout=15.0,
    )
    assert bad_mcp.status in (400, 422), f"Expected 400/422 on missing MCP tool name, got {bad_mcp.status}"

    # 3. Full healthy recovery cycle
    h = client.get("/api/health", timeout=15.0)
    assert h.status == 200 and h.json().get("blender_connected") is True
    assert daemon.process.poll() is None

    with client.connect_ws("/ws/events", timeout=15.0) as ws_ok:
        build_resp = client.post(
            "/api/scene/build",
            json_body={"preset": "full_lit", "export_glb": True},
            timeout=180.0,
        )
        assert build_resp.status in (200, 201)
        ws_ok.recv_until(lambda e: e.get("type") == "scene_updated", timeout=20.0)

    patch_resp = client.patch(
        "/api/stations/argon",
        json_body={"enabled": True, "intensity": 1.2},
        timeout=60.0,
    )
    assert patch_resp.status == 200

    ren_resp = client.post(
        "/api/render",
        json_body={
            "camera": "hero_wide",
            "preset": "preview",
            "width": 320,
            "height": 180,
            "samples": 8,
            "glare": True,
        },
        timeout=120.0,
    )
    assert ren_resp.status == 200
    rd = ren_resp.json()
    img_dl = client.get(_normalize_url_path(rd["image_url"]), timeout=30.0)
    assert img_dl.status == 200
    assert parse_png_header(img_dl.body)["width"] == 320
    if isinstance(rd.get("sha256"), str) and rd["sha256"]:
        assert sha256_bytes(img_dl.body) == rd["sha256"].lower()

    exp_resp = client.post(
        "/api/export",
        json_body={"format": "glb", "output_name": temp_artifact_name("t4_recovery.glb")},
        timeout=120.0,
    )
    assert exp_resp.status == 200
    ed = exp_resp.json()
    glb_dl = client.get(_normalize_url_path(ed["download_url"]), timeout=60.0)
    assert glb_dl.status == 200
    assert parse_glb(glb_dl.body)["version"] == 2
    if isinstance(ed.get("sha256"), str) and ed["sha256"]:
        assert sha256_bytes(glb_dl.body) == ed["sha256"].lower()


@pytest.mark.tier4
def test_t4_cli_fallback_vs_live_daemon_parity_workload(
    blender_bin: Path,
    project_root: Path,
    mcp_stdio_client: McpStdioClient,
    mutable_lab_scene: BuiltLabSceneHandle,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Features: F01, F02, F03, F05, F18 — Live NUL-TCP daemon and isolated headless Blender CLI produce matching 4-station inventory, Cycles CPU + AgX - Punchy + Fog Glow config, and visually coherent renders from the same saved .blend."""
    _ = mutable_lab_scene

    # 1. Set deterministic hero_wide camera & export current live scene to temp .blend
    cam_res = mcp_stdio_client.call_tool("set_camera_view", {"preset": "hero_wide"}, timeout=30.0)
    assert not is_mcp_error_result(cam_res)

    blend_rel = temp_artifact_name("t4_parity.blend")
    exp_res = mcp_stdio_client.call_tool(
        "export_scene", {"format": "blend", "output_name": blend_rel}, timeout=120.0
    )
    assert not is_mcp_error_result(exp_res)
    blend_path = temp_artifact_name.path_for(blend_rel)
    assert blend_path.is_file() and verify_blend_magic(blend_path)["valid"] is True

    # 2. Query live daemon metadata via AST-safe execute_blender_code
    live_probe_code = """
import bpy, mathutils

scene = bpy.context.scene
bpy.context.view_layer.update()

def _cx(name):
    o = bpy.data.objects.get(name)
    if o is None:
        return None
    mw = o.matrix_world
    xs = [(mw @ mathutils.Vector(c)).x for c in o.bound_box]
    return float(0.5 * (min(xs) + max(xs)))

glare_types = []
cng = scene.compositing_node_group
if cng is not None:
    for n in cng.nodes:
        if n.bl_idname == "CompositorNodeGlare":
            if "Type" in n.inputs:
                glare_types.append(str(n.inputs["Type"].default_value))

result = {
    "collections": [c.name for c in bpy.data.collections],
    "objects": [o.name for o in bpy.data.objects],
    "station_x": {
        "Argon_Tube_Glass": _cx("Argon_Tube_Glass"),
        "Carbon_Burner_Base": _cx("Carbon_Burner_Base"),
        "Hydrogen_Burner_Base": _cx("Hydrogen_Burner_Base"),
        "Neon_Tube_Glass": _cx("Neon_Tube_Glass"),
    },
    "active_camera": scene.camera.name if scene.camera else None,
    "engine": str(scene.render.engine),
    "cycles_device": str(scene.cycles.device),
    "view_transform": str(scene.view_settings.view_transform),
    "look": str(scene.view_settings.look),
    "compositor_device": str(scene.render.compositor_device),
    "glare_types": glare_types,
}
"""
    live_exec = mcp_stdio_client.call_tool(
        "execute_blender_code", {"code": live_probe_code, "timeout_sec": 30.0}, timeout=60.0
    )
    assert not is_mcp_error_result(live_exec)
    live_raw = extract_mcp_tool_json(live_exec)
    live = live_raw["result"] if isinstance(live_raw.get("result"), dict) else live_raw

    # Live daemon Cycles CPU render
    daemon_png_rel = temp_artifact_name("t4_parity_daemon.png")
    d_ren = mcp_stdio_client.call_tool(
        "render_preview",
        {
            "camera": "hero_wide",
            "width": 320,
            "height": 180,
            "samples": 8,
            "engine": "CYCLES",
            "denoise": True,
            "glare": True,
            "output_name": daemon_png_rel,
            "return_image": True,
        },
        timeout=120.0,
    )
    assert not is_mcp_error_result(d_ren)
    d_imgs = extract_mcp_images(d_ren)
    assert len(d_imgs) >= 1 and d_imgs[0][0] == "image/png"
    d_hdr = parse_png_header(d_imgs[0][1])
    assert d_hdr["valid"] is True and d_hdr["width"] == 320 and d_hdr["height"] == 180
    daemon_rgb = decode_image_rgb(d_imgs[0][1])

    # 3. Inspect saved .blend via isolated headless CLI
    cli_info = inspect_blend_file(
        blender_bin, blend_path, project_root=project_root, timeout=120.0
    )
    assert set(CANONICAL_COLLECTIONS).issubset(set(live["collections"]))
    assert set(CANONICAL_COLLECTIONS).issubset(set(cli_info["collections"]))
    assert set(CANONICAL_OBJECTS).issubset(set(live["objects"]))
    assert set(CANONICAL_OBJECTS).issubset(set(cli_info["objects"]))

    for obj_name, live_x in live["station_x"].items():
        assert live_x is not None
        cli_obj = cli_info["objects"][obj_name]
        cli_x = 0.5 * (float(cli_obj["world_bbox_min"][0]) + float(cli_obj["world_bbox_max"][0]))
        assert abs(float(live_x) - cli_x) <= 0.005, (
            f"Station {obj_name} X parity mismatch: live={live_x:.4f}, cli={cli_x:.4f}"
        )

    cr = cli_info["render"]
    assert live["engine"] == "CYCLES" and cr["engine"] == "CYCLES"
    assert live["cycles_device"] == "CPU" and cr["cycles_device"] == "CPU"
    assert live["view_transform"] == "AgX" and cr["view_transform"] == "AgX"
    assert live["look"] == "AgX - Punchy" and cr["look"] == "AgX - Punchy"
    assert live["compositor_device"] == "CPU" and cr["compositor_device"] == "CPU"
    assert any("fog" in g.lower() and "glow" in g.lower() for g in live["glare_types"])
    assert any(
        "fog" in str(g.get("glare_type", "")).lower()
        and "glow" in str(g.get("glare_type", "")).lower()
        for g in cr["compositor_glare_nodes"]
    )

    # 4. Render the exact same saved .blend via isolated headless CLI
    cli_png_path = temp_artifact_name.path_for(temp_artifact_name("t4_parity_cli.png"))
    cli_cam = live.get("active_camera")
    cli_render_expr = f"""
import bpy
scene = bpy.context.scene
cam_name = {cli_cam!r}
if cam_name and cam_name in bpy.data.objects:
    scene.camera = bpy.data.objects[cam_name]
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.render.resolution_x = 320
scene.render.resolution_y = 180
scene.render.resolution_percentage = 100
scene.cycles.samples = 8
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = {str(cli_png_path)!r}
bpy.ops.render.render(write_still=True)
"""
    cli_proc = run_blender_background(
        blender_bin,
        ["--disable-autoexec", str(blend_path), "--python-expr", cli_render_expr],
        project_root=project_root,
        timeout=120.0,
    )
    assert cli_proc.returncode == 0, f"CLI parity render failed: {(cli_proc.stderr or '')[-2048:]}"
    assert cli_png_path.is_file()
    cli_hdr = parse_png_header(cli_png_path)
    assert cli_hdr["valid"] is True and cli_hdr["width"] == 320 and cli_hdr["height"] == 180
    cli_rgb = decode_image_rgb(cli_png_path)

    daemon_stats = compute_roi_stats(daemon_rgb)
    cli_stats = compute_roi_stats(cli_rgb)
    assert daemon_stats["luma_std"] >= 5.0 and daemon_stats["max_luma"] >= 80.0
    assert cli_stats["luma_std"] >= 5.0 and cli_stats["max_luma"] >= 80.0
    assert frame_mad(daemon_rgb, cli_rgb) <= 35.0, (
        f"Daemon vs CLI render parity MAD too large: {frame_mad(daemon_rgb, cli_rgb):.2f}"
    )
    assert abs(daemon_stats["mean_luma"] - cli_stats["mean_luma"]) <= 20.0

    # 5. Verify --factory-startup CLI isolation (zero daemon state coupling)
    iso_proc = run_blender_background(
        blender_bin,
        [
            "--factory-startup",
            "--python-expr",
            "import bpy; print('ISO_HAS_BENCH=' + str('Bench_Top' in bpy.data.objects))",
        ],
        project_root=project_root,
        timeout=60.0,
    )
    assert iso_proc.returncode == 0
    assert "ISO_HAS_BENCH=False" in (iso_proc.stdout or "")
