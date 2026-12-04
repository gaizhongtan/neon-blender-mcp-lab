"""Tier 1 opaque-box E2E tests for Features F20–F21 (Web Workbench Backend, 3D UI & Docs).

Covers 12 isolated happy-path tests (`@pytest.mark.tier1`) derived strictly from
`PROJECT.md` and `TEST_INFRA.md §3.1`:
- F20 (6): Web Workbench Backend REST `/api/*`, WS `/ws/events`, `/mcp`, `/artifacts/*`
- F21 (6): Interactive 3D Web Workbench UI (Vite/React/TS/Three.js, Chrome WebGL) & `README.md`
"""

from __future__ import annotations

import http.client
import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

from .helpers import (
    MCP_TOOL_NAMES,
    STATION_ORDER,
    SUPPORTED_MCP_VERSIONS,
    ProtocolError,
    TempArtifactManager,
    WebPreviewHandle,
    WorkbenchClient,
    compute_roi_stats,
    decode_image_rgb,
    extract_mcp_tool_json,
    is_mcp_error_result,
    parse_glb,
    parse_png_header,
    run_chrome_ui_probe,
    run_subprocess_capture,
    sha256_bytes,
    verify_blend_magic,
)

pytestmark = pytest.mark.tier1


def _ensure_workbench_scene_built(
    client: WorkbenchClient, *, export_glb: bool = False
) -> dict[str, Any]:
    """Ensure the Workbench has a built lab scene without triggering unnecessary rebuilds."""
    scene_resp = client.get("/api/scene", timeout=30.0)
    if scene_resp.status == 200:
        data = scene_resp.json()
        if isinstance(data, dict) and data.get("built") is True:
            return data

    build_resp = client.post(
        "/api/scene/build",
        json_body={"preset": "full_lit", "export_glb": export_glb},
        timeout=180.0,
    )
    assert build_resp.status in (200, 201, 202), (
        f"POST /api/scene/build failed: status={build_resp.status}, body={build_resp.text[:500]!r}"
    )
    scene_resp = client.get("/api/scene", timeout=30.0)
    assert scene_resp.status == 200, f"GET /api/scene failed: status={scene_resp.status}"
    data = scene_resp.json()
    assert isinstance(data, dict) and data.get("built") is True
    return data


def _is_hex_sha256(val: Any) -> bool:
    return isinstance(val, str) and bool(re.fullmatch(r"[0-9a-fA-F]{64}", val))


# =============================================================================
# Feature F20 — Web Workbench Backend & Single-Flight Blender Supervisor (6 tests)
# =============================================================================


@pytest.mark.tier1
def test_t1_f20_api_health_reports_connected_blender_and_artifacts_dir(
    workbench_client: WorkbenchClient,
    artifacts_dir: Path,
) -> None:
    """F20: `GET /api/health` returns JSON reporting connected Blender 5.2, OIDN, and jailed `artifacts_dir`."""
    resp = workbench_client.get("/api/health", timeout=15.0)
    assert resp.status == 200, f"GET /api/health failed: {resp.status} {resp.text[:400]!r}"
    assert "application/json" in resp.headers.get("content-type", "").lower()

    data = resp.json()
    assert isinstance(data, dict)
    assert str(data.get("status", "")).lower() in ("ok", "healthy", "ready")
    assert data.get("blender_connected") is True
    assert isinstance(data.get("blender_version"), str) and "5.2" in data["blender_version"]
    assert isinstance(data.get("oidn_available"), bool)
    assert "daemon_pid" in data and (data["daemon_pid"] is None or isinstance(data["daemon_pid"], int))
    assert "active_job" in data and (
        data["active_job"] is None or isinstance(data["active_job"], (str, dict))
    )
    assert "artifacts_dir" in data and isinstance(data["artifacts_dir"], str)
    assert Path(data["artifacts_dir"]).resolve() == artifacts_dir.resolve()


@pytest.mark.tier1
def test_t1_f20_api_scene_and_build_endpoint(
    workbench_client: WorkbenchClient,
) -> None:
    """F20: `POST /api/scene/build` builds lab + exports GLB and `GET /api/scene` returns full manifest."""
    build_resp = workbench_client.post(
        "/api/scene/build",
        json_body={"preset": "full_lit", "export_glb": True},
        timeout=180.0,
    )
    assert build_resp.status in (200, 201, 202), (
        f"POST /api/scene/build failed: status={build_resp.status}, body={build_resp.text[:500]!r}"
    )
    assert isinstance(build_resp.json(), dict)

    scene_resp = workbench_client.get("/api/scene", timeout=30.0)
    assert scene_resp.status == 200
    scene = scene_resp.json()
    assert isinstance(scene, dict)
    assert scene.get("built") is True

    stations = scene.get("stations")
    assert isinstance(stations, dict) and set(STATION_ORDER).issubset(stations.keys())
    for el in STATION_ORDER:
        assert isinstance(stations[el], dict) and stations[el].get("enabled") is True

    assert "active_camera" in scene
    assert isinstance(scene.get("cameras"), list) and len(scene["cameras"]) >= 4

    glb_url = scene.get("glb_url")
    assert isinstance(glb_url, str) and glb_url.startswith("/artifacts/") and glb_url.endswith(".glb")
    glb_resp = workbench_client.get(glb_url, timeout=30.0)
    assert glb_resp.status == 200
    glb = parse_glb(glb_resp.body)
    assert glb["mesh_count"] >= 10

    assert isinstance(scene.get("renders"), list)
    assert isinstance(scene.get("storyboard_shots"), list) and len(scene["storyboard_shots"]) == 20


@pytest.mark.tier1
def test_t1_f20_api_station_patch_and_camera_post(
    workbench_client: WorkbenchClient,
) -> None:
    """F20: `PATCH /api/stations/{element}` updates live station state and `POST /api/camera` switches viewpoint."""
    _ensure_workbench_scene_built(workbench_client, export_glb=False)

    off_resp = workbench_client.patch(
        "/api/stations/neon",
        json_body={"enabled": False, "intensity": 0.0, "refresh_glb": False},
        timeout=60.0,
    )
    assert off_resp.status == 200, f"PATCH /api/stations/neon (OFF) failed: {off_resp.status} {off_resp.text[:400]!r}"
    scene_off = workbench_client.get("/api/scene", timeout=30.0).json()
    assert scene_off["stations"]["neon"]["enabled"] is False

    on_resp = workbench_client.patch(
        "/api/stations/neon",
        json_body={"enabled": True, "intensity": 1.25, "voltage_kv": 5.0, "refresh_glb": False},
        timeout=60.0,
    )
    assert on_resp.status == 200, f"PATCH /api/stations/neon (ON) failed: {on_resp.status} {on_resp.text[:400]!r}"
    scene_on = workbench_client.get("/api/scene", timeout=30.0).json()
    assert scene_on["stations"]["neon"]["enabled"] is True

    cam_preset_resp = workbench_client.post(
        "/api/camera",
        json_body={"preset": "neon_closeup"},
        timeout=60.0,
    )
    assert cam_preset_resp.status == 200 and isinstance(cam_preset_resp.json(), dict)
    scene_cam = workbench_client.get("/api/scene", timeout=30.0).json()
    assert bool(scene_cam.get("active_camera"))

    cam_custom_resp = workbench_client.post(
        "/api/camera",
        json_body={"location": [0.0, -1.6, 0.45], "target": [0.0, 0.0, 0.22], "lens_mm": 50.0},
        timeout=60.0,
    )
    assert cam_custom_resp.status == 200 and isinstance(cam_custom_resp.json(), dict)


@pytest.mark.tier1
def test_t1_f20_api_render_export_and_jailed_artifacts_serving(
    workbench_client: WorkbenchClient,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F20: `POST /api/render`, `POST /api/export` (GLB & blend), and jailed `GET /artifacts/*` match SHA-256."""
    _ensure_workbench_scene_built(workbench_client, export_glb=False)

    r_resp = workbench_client.post(
        "/api/render",
        json_body={
            "camera": "hero_wide",
            "preset": "preview",
            "width": 320,
            "height": 180,
            "samples": 8,
            "glare": True,
        },
        timeout=180.0,
    )
    assert r_resp.status == 200, f"POST /api/render failed: {r_resp.status} {r_resp.text[:500]!r}"
    rdata = r_resp.json()
    assert isinstance(rdata.get("render_id"), str) and rdata["render_id"].strip()
    assert isinstance(rdata.get("image_url"), str) and rdata["image_url"].startswith("/artifacts/")
    assert int(rdata["width"]) == 320 and int(rdata["height"]) == 180
    assert int(rdata["duration_ms"]) >= 0
    assert _is_hex_sha256(rdata.get("sha256"))

    img_resp = workbench_client.get(rdata["image_url"], timeout=30.0)
    assert img_resp.status == 200
    assert "image/png" in img_resp.headers.get("content-type", "").lower()
    assert sha256_bytes(img_resp.body) == rdata["sha256"].lower()
    hdr = parse_png_header(img_resp.body)
    assert hdr["valid"] is True and hdr["width"] == 320 and hdr["height"] == 180
    stats = compute_roi_stats(decode_image_rgb(img_resp.body))
    assert stats["max_luma"] >= 20.0 and stats["luma_std"] >= 2.0

    glb_name = temp_artifact_name("f20_export.glb")
    eg_resp = workbench_client.post(
        "/api/export",
        json_body={"format": "glb", "output_name": glb_name},
        timeout=180.0,
    )
    assert eg_resp.status == 200, f"POST /api/export (glb) failed: {eg_resp.status} {eg_resp.text[:400]!r}"
    eg = eg_resp.json()
    assert isinstance(eg.get("download_url"), str) and eg["download_url"].startswith("/artifacts/")
    assert int(eg["bytes"]) > 1024 and _is_hex_sha256(eg.get("sha256"))
    glb_dl = workbench_client.get(eg["download_url"], timeout=30.0)
    assert glb_dl.status == 200
    assert len(glb_dl.body) == int(eg["bytes"])
    assert sha256_bytes(glb_dl.body) == eg["sha256"].lower()
    assert parse_glb(glb_dl.body)["mesh_count"] >= 10

    blend_name = temp_artifact_name("f20_export.blend")
    eb_resp = workbench_client.post(
        "/api/export",
        json_body={"format": "blend", "output_name": blend_name},
        timeout=120.0,
    )
    assert eb_resp.status == 200, f"POST /api/export (blend) failed: {eb_resp.status} {eb_resp.text[:400]!r}"
    eb = eb_resp.json()
    assert isinstance(eb.get("download_url"), str) and eb["download_url"].startswith("/artifacts/")
    assert int(eb["bytes"]) > 1024 and _is_hex_sha256(eb.get("sha256"))
    blend_dl = workbench_client.get(eb["download_url"], timeout=30.0)
    assert blend_dl.status == 200
    assert len(blend_dl.body) == int(eb["bytes"])
    assert sha256_bytes(blend_dl.body) == eb["sha256"].lower()
    assert verify_blend_magic(blend_dl.body)["valid"] is True


@pytest.mark.tier1
def test_t1_f20_api_mcp_tools_call_logs_and_mounted_mcp_endpoint(
    workbench_client: WorkbenchClient,
) -> None:
    """F20: `/api/mcp/tools`, `/api/mcp/call`, `/api/mcp/logs`, and mounted Streamable HTTP `/mcp` work end-to-end."""
    tools_resp = workbench_client.get("/api/mcp/tools", timeout=30.0)
    assert tools_resp.status == 200
    raw_tools = tools_resp.json()
    tools_list = raw_tools.get("tools", []) if isinstance(raw_tools, dict) else raw_tools
    assert isinstance(tools_list, list)
    by_name = {t["name"]: t for t in tools_list if isinstance(t, dict) and "name" in t}
    for name in MCP_TOOL_NAMES:
        assert name in by_name, f"Tool {name!r} missing from GET /api/mcp/tools"
        assert ("inputSchema" in by_name[name]) or ("input_schema" in by_name[name])

    call_resp = workbench_client.post(
        "/api/mcp/call",
        json_body={"name": "blender_health", "arguments": {}},
        timeout=60.0,
    )
    assert call_resp.status == 200
    cdata = call_resp.json()
    assert isinstance(cdata, dict)
    assert not is_mcp_error_result(cdata), f"POST /api/mcp/call returned error: {cdata!r}"
    assert isinstance(cdata.get("content"), list) and len(cdata["content"]) >= 1
    assert (
        "duration_ms" in cdata
        and isinstance(cdata["duration_ms"], (int, float))
        and not isinstance(cdata["duration_ms"], bool)
        and cdata["duration_ms"] >= 0
    )
    health_payload = extract_mcp_tool_json(cdata)
    assert isinstance(health_payload, dict)

    logs_resp = workbench_client.get("/api/mcp/logs?limit=100", timeout=30.0)
    assert logs_resp.status == 200
    raw_logs = logs_resp.json()
    if isinstance(raw_logs, dict):
        logs_list = raw_logs.get("logs", raw_logs.get("entries", []))
    else:
        logs_list = raw_logs
    assert isinstance(logs_list, list) and len(logs_list) >= 1
    assert any("blender_health" in json.dumps(entry) for entry in logs_list), (
        f"Audit log missing blender_health call: {logs_list[-5:]!r}"
    )

    mcp_cli = workbench_client.mcp_client(path="/mcp")
    try:
        init_resp = mcp_cli.initialize(protocol_version="2026-07-28", timeout=20.0)
        assert init_resp.status == 200
        assert init_resp.json_rpc is not None and "result" in init_resp.json_rpc
        assert mcp_cli.negotiated_version in SUPPORTED_MCP_VERSIONS

        mounted_tools = mcp_cli.list_tools(timeout=30.0)
        assert set(MCP_TOOL_NAMES).issubset({t["name"] for t in mounted_tools})

        health_call = mcp_cli.call_tool("blender_health", {}, timeout=30.0)
        assert not is_mcp_error_result(health_call)
    finally:
        try:
            mcp_cli.delete_session(timeout=5.0)
        except (OSError, http.client.HTTPException, ProtocolError):
            pass


@pytest.mark.tier1
def test_t1_f20_websocket_events_streams_live_mcp_and_scene_updates(
    workbench_client: WorkbenchClient,
) -> None:
    """F20: `WS /ws/events` streams live `{type, timestamp, payload}` events for `mcp_call` and `scene_updated`."""
    with workbench_client.connect_ws(
        "/ws/events",
        origin=workbench_client.base_url,
        timeout=15.0,
    ) as ws:
        call_resp = workbench_client.post(
            "/api/mcp/call",
            json_body={"name": "blender_health", "arguments": {}},
            timeout=60.0,
        )
        assert call_resp.status == 200

        ev_mcp, _ = ws.recv_until(lambda ev: ev.get("type") == "mcp_call", timeout=15.0)
        assert ev_mcp["type"] == "mcp_call"
        assert "timestamp" in ev_mcp and "payload" in ev_mcp
        assert "blender_health" in json.dumps(ev_mcp["payload"])

        build_resp = workbench_client.post(
            "/api/scene/build",
            json_body={"preset": "full_lit", "export_glb": False},
            timeout=180.0,
        )
        assert build_resp.status in (200, 201, 202)

        ev_scene, _ = ws.recv_until(lambda ev: ev.get("type") == "scene_updated", timeout=15.0)
        assert ev_scene["type"] == "scene_updated"
        assert "timestamp" in ev_scene and "payload" in ev_scene


# =============================================================================
# Feature F21 — Interactive 3D Web Workbench UI & Documentation (6 tests)
# =============================================================================


@pytest.mark.tier1
def test_t1_f21_web_package_manifest_declares_react_vite_ts_three(
    project_root: Path,
) -> None:
    """F21: `web/package.json` and Vite/TS configs declare React, Vite, TypeScript, and Three.js."""
    web_dir = project_root / "web"
    pkg_path = web_dir / "package.json"
    assert pkg_path.is_file(), f"Missing web/package.json (M5/F21): {pkg_path}"
    assert (web_dir / "tsconfig.json").is_file(), "Missing web/tsconfig.json"
    assert (web_dir / "index.html").is_file(), "Missing web/index.html"
    assert (web_dir / "vite.config.ts").is_file() or (web_dir / "vite.config.js").is_file(), (
        "Missing web/vite.config.ts or web/vite.config.js"
    )

    pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
    assert isinstance(pkg, dict)
    deps: dict[str, Any] = {}
    if isinstance(pkg.get("dependencies"), dict):
        deps.update(pkg["dependencies"])
    if isinstance(pkg.get("devDependencies"), dict):
        deps.update(pkg["devDependencies"])

    for required in ("react", "react-dom", "three", "vite", "typescript"):
        assert required in deps, f"Required package {required!r} missing from web/package.json"

    scripts = pkg.get("scripts", {})
    assert isinstance(scripts, dict)
    assert isinstance(scripts.get("build"), str) and "vite" in scripts["build"].lower()
    assert isinstance(scripts.get("dev"), str) and bool(scripts["dev"].strip())


@pytest.mark.tier1
def test_t1_f21_typescript_typecheck_passes_zero_errors(
    project_root: Path,
) -> None:
    """F21: `tsc --noEmit` inside `web/` exits 0 with zero TypeScript errors."""
    web_dir = project_root / "web"
    assert (web_dir / "node_modules").is_dir(), (
        f"web/node_modules missing (M5/F21); run `npm install` inside {web_dir}"
    )

    local_tsc = web_dir / "node_modules" / ".bin" / "tsc"
    if local_tsc.is_file():
        cmd = [str(local_tsc), "--noEmit", "-p", "tsconfig.json"]
    else:
        npx_bin = shutil.which("npx")
        assert npx_bin is not None, "Neither web/node_modules/.bin/tsc nor npx found"
        cmd = [npx_bin, "--no-install", "tsc", "--noEmit", "-p", "tsconfig.json"]

    proc = run_subprocess_capture(cmd, cwd=web_dir, timeout=120.0)
    assert proc.returncode == 0, (
        f"TypeScript typecheck failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
    )


@pytest.mark.tier1
def test_t1_f21_vite_production_build_succeeds_and_emits_dist_assets(
    project_root: Path,
) -> None:
    """F21: `npm run build` in `web/` succeeds and emits `web/dist/index.html` + bundled JS/CSS."""
    web_dir = project_root / "web"
    assert (web_dir / "node_modules").is_dir(), f"web/node_modules missing (M5/F21): {web_dir}"
    npm_bin = shutil.which("npm")
    assert npm_bin is not None, "`npm` executable not found on PATH"

    proc = run_subprocess_capture([npm_bin, "run", "build"], cwd=web_dir, timeout=180.0)
    assert proc.returncode == 0, (
        f"`npm run build` failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
    )

    dist_dir = web_dir / "dist"
    index_html = dist_dir / "index.html"
    assert index_html.is_file() and index_html.stat().st_size > 100
    html_text = index_html.read_text(encoding="utf-8")
    assert "<script" in html_text.lower()

    js_files = list(dist_dir.rglob("*.js"))
    assert len(js_files) >= 1, f"No bundled JS files emitted under {dist_dir}"
    total_js_bytes = sum(f.stat().st_size for f in js_files)
    assert total_js_bytes > 50_000, f"Bundled JS size too small ({total_js_bytes} bytes) for React+Three.js app"

    css_files = list(dist_dir.rglob("*.css"))
    assert len(css_files) >= 1 or "<style" in html_text.lower(), (
        f"No bundled CSS assets or inline styles found in {dist_dir}"
    )


@pytest.mark.tier1
def test_t1_f21_headless_chrome_loads_ui_zero_console_errors_with_canvas(
    web_preview_server: WebPreviewHandle,
) -> None:
    """F21: Headless Chrome SwiftShader loads Workbench UI with zero console/page errors and non-blank canvas."""
    probe = run_chrome_ui_probe(
        web_preview_server.url,
        viewport=(1440, 900),
        wait_after_load_ms=3000,
        timeout_ms=45000,
    )
    assert probe["status"] == 200
    assert probe["page_errors"] == [], f"Uncaught page errors in Workbench UI: {probe['page_errors']!r}"
    assert probe["console_errors"] == [], f"Console errors in Workbench UI: {probe['console_errors']!r}"
    server_errors = [r for r in probe["api_requests"] if int(r.get("status", 0)) >= 500]
    assert server_errors == [], f"5xx API responses during UI load: {server_errors!r}"

    assert probe["htmlLength"] > 500 and len(probe["bodyText"].strip()) > 40
    assert probe["canvasCount"] >= 1, f"Expected Three.js <canvas> in Workbench UI: {probe['canvasSizes']!r}"
    assert any(
        int(c.get("width", 0)) >= 100 and int(c.get("height", 0)) >= 100
        for c in probe["canvasSizes"]
    ), f"Canvas layout dimensions too small: {probe['canvasSizes']!r}"

    shot_bytes = probe["screenshot_png"]
    png_hdr = parse_png_header(shot_bytes)
    assert png_hdr["valid"] is True and png_hdr["width"] == 1440 and png_hdr["height"] == 900
    shot_stats = compute_roi_stats(decode_image_rgb(shot_bytes))
    assert shot_stats["luma_std"] >= 3.0 and shot_stats["max_luma"] >= 25.0, (
        f"Composited UI screenshot appears blank: {shot_stats!r}"
    )

    assert any(
        "/api/" in str(r.get("url", "")) and int(r.get("status", 0)) == 200
        for r in probe["api_requests"]
    ), f"UI did not make any successful /api/* requests: {probe['api_requests']!r}"


@pytest.mark.tier1
def test_t1_f21_ui_displays_four_elements_controls_gallery_film_and_mcp_inspector(
    web_preview_server: WebPreviewHandle,
) -> None:
    """F21: Live UI displays all 4 elements, controls, Cycles gallery, 20-shot film player, and MCP inspector."""
    probe = run_chrome_ui_probe(
        web_preview_server.url,
        viewport=(1440, 900),
        wait_after_load_ms=3000,
        timeout_ms=45000,
    )
    assert probe["status"] == 200
    assert probe["page_errors"] == [] and probe["console_errors"] == []
    assert probe["canvasCount"] >= 1
    assert any(
        int(c.get("width", 0)) >= 100 and int(c.get("height", 0)) >= 100
        for c in probe["canvasSizes"]
    )

    body_lower = probe["bodyText"].lower()
    for elem in STATION_ORDER:
        assert elem in body_lower, f"Element {elem!r} not displayed in Workbench UI text"

    assert any(k in body_lower for k in ("camera", "preset", "intensity", "station", "hero", "render")), (
        "UI missing station/camera control labels"
    )
    assert any(k in body_lower for k in ("cycles", "gallery", "plate", "render", "still", "compare")), (
        "UI missing Cycles Render Plate gallery controls/labels"
    )
    assert any(k in body_lower for k in ("film", "video", "shot", "storyboard", "player", "s01", "s19")), (
        "UI missing 20-shot MP4 film player controls/labels"
    )
    assert any(k in body_lower for k in ("mcp", "inspector", "tool", "json-rpc", "trace", "log")), (
        "UI missing MCP Tool Inspector controls/labels"
    )

    for img in probe["images"]:
        assert img.get("complete") is True and int(img.get("naturalWidth", 0)) > 0, (
            f"Broken <img> detected in Workbench UI: {img!r}"
        )
    for vid in probe["videos"]:
        assert bool(str(vid.get("src", "")).strip()), f"<video> missing src attribute: {vid!r}"

    ok_api = [
        r for r in probe["api_requests"]
        if "/api/" in str(r.get("url", "")) and int(r.get("status", 0)) == 200
    ]
    assert len(ok_api) >= 2, f"Expected >= 2 successful /api/* fetches from Workbench UI, got {ok_api!r}"


@pytest.mark.tier1
def test_t1_f21_readme_documents_setup_mcp_workbench_and_reproduction(
    project_root: Path,
) -> None:
    """F21: `README.md` documents Blender 5.2 setup, MCP transports, Web Workbench, and film reproduction."""
    readme = project_root / "README.md"
    assert readme.is_file(), f"Missing README.md (M5/F21): {readme}"
    assert readme.stat().st_size >= 1000, f"README.md unexpectedly short ({readme.stat().st_size} bytes)"

    text = readme.read_text(encoding="utf-8")
    lower = text.lower()

    for token in ("argon", "carbon", "hydrogen", "neon", "gemini"):
        assert token in lower, f"README.md missing key project topic {token!r}"

    assert "blender" in lower and ("5.2" in text or "install_blender.sh" in text)
    assert "mcp" in lower and ("stdio" in lower or "mcp_server" in lower) and (
        "/mcp" in text or "streamable" in lower
    )
    assert "workbench" in lower and (
        "8765" in text or "workbench_api" in lower or "vite" in lower
    )
    assert "build_and_render_via_mcp.py" in text or (
        "artifacts" in lower and (".mp4" in lower or "35" in text)
    )

    headings = re.findall(r"^#{1,3}\s+\S", text, re.MULTILINE)
    assert len(headings) >= 3, f"README.md should contain structured Markdown headings (found {len(headings)})"
    assert "```" in text, "README.md should include runnable fenced code examples"
