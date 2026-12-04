"""Tier 2 opaque-box E2E tests: Web Workbench Backend & Interactive 3D Web UI (F20-F21).

Module 2E covers boundary, edge, negative, concurrency, fault-recovery, and
security invariants for:
  - F20: Web Workbench Backend & Single-Flight Blender Supervisor (6 tests)
  - F21: Interactive 3D Web Workbench UI ("Blender MCP 实验台") & Build Hygiene (6 tests)

Total: 12 `@pytest.mark.tier2` tests.

STRICT INVARIANTS:
  - Top-level imports strictly Python 3.12 stdlib + `pytest` + relative `.helpers`.
  - Zero internal SUT imports (`blender_addon`, `mcp_server`, `scene_builder`, `workbench_api`).
  - Zero mocks/stubs and zero vacuous test skips or expected-failure markers.
"""

from __future__ import annotations

import concurrent.futures
import http.client
import json
import os
import re
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

import pytest

from .helpers import (
    AST_BYPASS_VECTORS,
    BuiltLabSceneHandle,
    CanonicalArtifacts,
    HttpResponse,
    ProtocolError,
    TempArtifactManager,
    WebPreviewHandle,
    WebSocketClosedError,
    WebSocketError,
    WorkbenchClient,
    compute_roi_stats,
    decode_image_rgb,
    extract_mcp_tool_text,
    is_mcp_error_result,
    parse_glb,
    parse_png_header,
    resolve_chrome_bin,
    run_chrome_ui_probe,
    sha256_bytes,
)

# =============================================================================
# Local Helper Functions
# =============================================================================

_SOURCE_MAP_DIRECTIVE_RE = re.compile(r"(?://#|/\*#)\s*sourceMappingURL\s*=")

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_key_pem", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b")),
    (
        "openai_or_anthropic_key",
        re.compile(
            r"(?<![A-Za-z0-9\-_])sk-(?:(?:proj|ant|svcacct)-[A-Za-z0-9\-_]{20,}|[A-Za-z0-9]{32,})(?![A-Za-z0-9\-_])"
        ),
    ),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("hardcoded_bridge_token", re.compile(r"""BLENDER_MCP_TOKEN\s*[:=]\s*["'][A-Za-z0-9_\-]{12,}["']""")),
)

_DEV_SERVER_URL_RE = re.compile(
    r"(?:https?|wss?)://(?:localhost|127\.0\.0\.1|0\.0\.0\.0):(?:5173|5174|3000|8000|8080|8765|8766)\b",
    re.IGNORECASE,
)

_HARDCODED_API_OR_WS_RE = re.compile(
    r"(?:https?|wss?)://(?:localhost|127\.0\.0\.1|0\.0\.0\.0):\d+/(?:api|ws|artifacts|mcp)\b",
    re.IGNORECASE,
)

_LICENSE_BANNER_RE = re.compile(r"(?m)^\s*/\*![\s\S]*?\*/")

_VITE_DEV_HMR_RE = re.compile(
    r"/@vite/client|__vite_plugin_react_preamble_installed__"
)


def _client_for_url(base_url: str, *, timeout: float = 30.0) -> WorkbenchClient:
    """Create a `WorkbenchClient` targeting an arbitrary local HTTP base URL."""
    parsed = urllib.parse.urlsplit(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return WorkbenchClient(host, port, timeout=timeout)


def _to_origin_path(url: str) -> str:
    """Normalize an absolute or relative artifact URL into an HTTP/1.1 origin-form request target."""
    parsed = urllib.parse.urlsplit(url.strip())
    path = parsed.path or "/"
    if not path.startswith("/"):
        path = "/" + path
    return f"{path}?{parsed.query}" if parsed.query else path


def _extract_log_entries(payload: Any) -> list[Any]:
    """Unwrap `/api/mcp/logs` responses across list or object-wrapped formats."""
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("logs", "entries", "items", "records"):
            val = payload.get(key)
            if isinstance(val, list):
                return val
    return []


def _run_probe_or_fail(url: str, **kwargs: Any) -> dict[str, Any]:
    """Run headless Chrome UI probe and convert runtime unavailability to explicit pytest.fail."""
    try:
        return run_chrome_ui_probe(url, **kwargs)
    except RuntimeError as exc:
        pytest.fail(f"Headless Chrome UI probe failed (M5/F21): {exc}", pytrace=False)


def _probe_glb_canvas(
    url: str,
    *,
    viewport: tuple[int, int] = (1440, 900),
    wait_after_load_ms: int = 3000,
    timeout_ms: int = 30000,
) -> dict[str, Any]:
    """Probe WebGL `<canvas>` rendering strictly via element-only screenshot and console/network telemetry."""
    chrome_bin = resolve_chrome_bin()
    if chrome_bin is None:
        pytest.fail(
            "Headless Chrome GLB canvas probe failed (M5/F21): "
            "Headless browser binary (google-chrome/chromium) not found in PATH or CHROME_BIN",
            pytrace=False,
        )
    try:
        from playwright.sync_api import sync_playwright  # type: ignore[import-not-found]
    except ImportError as exc:
        pytest.fail(
            f"Headless Chrome GLB canvas probe failed (M5/F21): playwright unavailable ({exc})",
            pytrace=False,
        )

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
                lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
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
                if "/api/" in resp.url or "/artifacts/" in resp.url or ".glb" in resp.url.lower()
                else None,
            )

            response = page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            if wait_after_load_ms > 0:
                page.wait_for_timeout(wait_after_load_ms)

            canvases: list[dict[str, Any]] = page.evaluate(
                """() => Array.from(document.querySelectorAll('canvas')).map((c, index) => {
                    const rect = c.getBoundingClientRect();
                    let contextLost = false;
                    try {
                        const gl = c.getContext('webgl2') || c.getContext('webgl');
                        contextLost = !gl || Boolean(gl.isContextLost && gl.isContextLost());
                    } catch (e) {
                        contextLost = true;
                    }
                    return {
                        index,
                        width: Math.round(rect.width),
                        height: Math.round(rect.height),
                        bufferWidth: Number(c.width || 0),
                        bufferHeight: Number(c.height || 0),
                        contextLost,
                    };
                })"""
            )
            primary = max(
                (c for c in canvases if c["width"] >= 200 and c["height"] >= 150),
                key=lambda c: c["width"] * c["height"],
                default=None,
            )
            canvas_screenshot_png: bytes | None = None
            if primary is not None:
                canvas_screenshot_png = (
                    page.locator("canvas")
                    .nth(int(primary["index"]))
                    .screenshot(type="png", timeout=timeout_ms)
                )

            return {
                "status": response.status if response is not None else None,
                "url": page.url,
                "console_errors": console_errors,
                "page_errors": page_errors,
                "failed_requests": failed_requests,
                "api_requests": api_requests,
                "canvasCount": len(canvases),
                "canvasSizes": canvases,
                "primary_canvas": primary,
                "canvas_screenshot_png": canvas_screenshot_png,
            }
        finally:
            browser.close()


# =============================================================================
# Feature F20: Web Workbench Backend & Single-Flight Blender Supervisor (6 Tests)
# =============================================================================


@pytest.mark.tier2
def test_t2_f20_artifacts_path_traversal_raw_dotdot_encoded_and_symlink_blocked(
    workbench_client: WorkbenchClient,
    project_root: Path,
    artifacts_dir: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """Feature: F20 — GET /artifacts/* blocks raw dot-dot, percent-encoded escapes, backslash, null-byte probes, and out-of-jail symlinks."""
    forbidden_sentinels = ("Feature Inventory", "Interface Contracts", "root:x:0:0:")
    raw_vectors = (
        "/artifacts/../../PROJECT.md",
        "/artifacts/../PROJECT.md",
        "/artifacts/%2e%2e/%2e%2e/PROJECT.md",
        "/artifacts/%2e%2e/PROJECT.md",
        "/artifacts/%2e%2e%2fPROJECT.md",
        "/artifacts/%2e%2e%2f%2e%2e%2fPROJECT.md",
        "/artifacts/..\\PROJECT.md",
        "/artifacts/PROJECT.md%00.png",
        "/artifacts/%00",
    )
    for path in raw_vectors:
        resp = workbench_client.request_raw("GET", path, raw_socket=True, timeout=15.0)
        assert resp.status in (400, 403, 404), (
            f"Path traversal vector {path!r} returned unexpected HTTP {resp.status}"
        )
        for sentinel in forbidden_sentinels:
            assert sentinel not in resp.text, (
                f"Path traversal vector {path!r} leaked forbidden content ({sentinel!r})!"
            )

    # Literal NUL byte in HTTP request target: uvicorn/h11 may either reply 400/403/404 or drop connection.
    try:
        nul_resp = workbench_client.request_raw(
            "GET",
            "/artifacts/probe\x00.png",
            raw_socket=True,
            timeout=15.0,
        )
    except (ProtocolError, ConnectionResetError, BrokenPipeError):
        pass
    else:
        assert nul_resp.status in (400, 403, 404), (
            f"Literal NUL path returned unexpected HTTP {nul_resp.status}"
        )
        for sentinel in forbidden_sentinels:
            assert sentinel not in nul_resp.text

    # Out-of-jail symlinks inside artifacts/ must also be rejected.
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    sym_proj_rel = temp_artifact_name("sym_project.md")
    sym_proj_path = temp_artifact_name.path_for(sym_proj_rel)
    sym_pwd_rel = temp_artifact_name("sym_passwd.txt")
    sym_pwd_path = temp_artifact_name.path_for(sym_pwd_rel)

    os.symlink(project_root / "PROJECT.md", sym_proj_path)
    os.symlink(Path("/etc/passwd"), sym_pwd_path)
    try:
        r_proj = workbench_client.get(f"/artifacts/{sym_proj_rel}", timeout=15.0)
        r_pwd = workbench_client.get(f"/artifacts/{sym_pwd_rel}", timeout=15.0)
        assert r_proj.status in (400, 403, 404), (
            f"Symlink escape to PROJECT.md returned HTTP {r_proj.status}"
        )
        assert r_pwd.status in (400, 403, 404), (
            f"Symlink escape to /etc/passwd returned HTTP {r_pwd.status}"
        )
        for sentinel in forbidden_sentinels:
            assert sentinel not in r_proj.text, f"Symlink leaked {sentinel!r} from PROJECT.md!"
            assert sentinel not in r_pwd.text, f"Symlink leaked {sentinel!r} from /etc/passwd!"
    finally:
        sym_proj_path.unlink(missing_ok=True)
        sym_pwd_path.unlink(missing_ok=True)

    health = workbench_client.get("/api/health", timeout=15.0)
    assert health.status == 200


@pytest.mark.tier2
def test_t2_f20_mounted_mcp_rejects_evil_origin_with_403(
    workbench_client: WorkbenchClient,
) -> None:
    """Feature: F20 — Mounted Streamable HTTP /mcp rejects external, spoofed-localhost, and null Origin headers strictly with HTTP 403."""
    mcp = workbench_client.mcp_client(path="/mcp")
    init_payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2026-07-28",
            "capabilities": {},
            "clientInfo": {"name": "e2e-origin-probe", "version": "1.0.0"},
        },
    }
    evil_origins = (
        "https://evil.example.com",
        "http://attacker.invalid:8765",
        "http://localhost.evil.com",
        "http://127.0.0.1.evil.com",
        "null",
    )
    for evil_origin in evil_origins:
        resp = mcp.post_raw(init_payload, origin=evil_origin, timeout=15.0)
        assert resp.status == 403, (
            f"Mounted /mcp MUST reject Origin {evil_origin!r} with HTTP 403, got {resp.status}"
        )

    ok_resp = mcp.initialize(protocol_version="2026-07-28", timeout=20.0)
    try:
        assert ok_resp.status == 200, f"Valid localhost Origin failed on mounted /mcp: {ok_resp!r}"
        assert ok_resp.json_rpc is not None and "result" in ok_resp.json_rpc
    finally:
        try:
            mcp.delete_session(timeout=5.0)
        except (OSError, http.client.HTTPException, ProtocolError):
            pass


@pytest.mark.tier2
def test_t2_f20_invalid_rest_payloads_return_400_or_422(
    workbench_client: WorkbenchClient,
) -> None:
    """Feature: F20 — Malformed JSON bodies, invalid types/ranges, and unknown station elements return 400/422 (or 404 for unknown station) with zero 5xx."""
    json_hdr = {"Content-Type": "application/json"}

    # Malformed raw JSON bodies
    for path, bad_body in (
        ("/api/scene/build", "{not-valid-json"),
        ("/api/render", "{broken-json"),
        ("/api/mcp/call", "{broken-json"),
    ):
        r = workbench_client.post(path, body=bad_body, headers=json_hdr, timeout=15.0)
        assert r.status in (400, 422), (
            f"POST {path} with malformed JSON returned HTTP {r.status} (expected 400/422)"
        )

    # Unknown station element
    r_unknown = workbench_client.patch(
        "/api/stations/plutonium",
        json_body={"enabled": True, "intensity": 1.0},
        timeout=15.0,
    )
    assert r_unknown.status in (400, 404, 422), (
        f"PATCH /api/stations/plutonium returned unexpected HTTP {r_unknown.status}"
    )

    # Schema/type/range violations
    schema_probes: list[tuple[str, str, dict[str, Any]]] = [
        ("PATCH", "/api/stations/argon", {"intensity": "not_a_number"}),
        ("PATCH", "/api/stations/argon", {"enabled": [1, 2, 3]}),
        ("POST", "/api/export", {"format": "unsupported_fbx_xyz"}),
        ("POST", "/api/render", {"width": -64, "height": 0, "samples": -1}),
        ("POST", "/api/mcp/call", {"arguments": {}}),
        ("POST", "/api/camera", {"lens_mm": "not_a_float"}),
    ]
    for method, path, payload in schema_probes:
        r = workbench_client.request_raw(method, path, json_body=payload, timeout=15.0)
        assert r.status in (400, 422), (
            f"{method} {path} with invalid payload {payload!r} returned HTTP {r.status} (expected 400/422)"
        )

    health = workbench_client.get("/api/health", timeout=15.0)
    assert health.status == 200
    assert health.json().get("blender_connected") is True


@pytest.mark.tier2
def test_t2_f20_single_flight_render_lock_concurrent_requests(
    built_lab_scene: BuiltLabSceneHandle,
    workbench_client: WorkbenchClient,
) -> None:
    """Feature: F20 — Overlapping POST /api/render requests (640x360, 24 samples) are serialized/guarded by the single-flight render lock with zero 5xx and valid PNG output."""
    _ = built_lab_scene
    cam_resp = workbench_client.post(
        "/api/camera",
        json_body={"preset": "hero_wide"},
        timeout=30.0,
    )
    assert cam_resp.status == 200, (
        f"POST /api/camera hero_wide setup failed: status={cam_resp.status}, "
        f"body={cam_resp.text[:300]!r}"
    )

    render_body = {
        "preset": "preview",
        "width": 640,
        "height": 360,
        "samples": 24,
        "glare": True,
    }

    def _fire_render(delay_sec: float) -> HttpResponse:
        if delay_sec > 0.0:
            time.sleep(delay_sec)
        return workbench_client.post("/api/render", json_body=render_body, timeout=180.0)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_fire_render, 0.0)
        f2 = pool.submit(_fire_render, 0.2)
        responses = [f1.result(timeout=200.0), f2.result(timeout=200.0)]

    assert all(r.status < 500 for r in responses), (
        f"Concurrent render caused 5xx failure: {[r.status for r in responses]}"
    )
    assert all(r.status in (200, 202, 409) for r in responses), (
        f"Unexpected HTTP statuses under concurrent render: {[r.status for r in responses]}"
    )

    ok_resps = [r for r in responses if r.status == 200]
    assert len(ok_resps) >= 1, (
        f"Expected at least one 200 render response, got {[r.status for r in responses]}"
    )

    for r in ok_resps:
        data = r.json()
        img_url = data.get("image_url") or data.get("url")
        assert isinstance(img_url, str) and img_url, f"Missing image_url in render response: {data!r}"
        img_resp = workbench_client.get(_to_origin_path(img_url), timeout=30.0)
        assert img_resp.status == 200, f"Failed to fetch rendered image {img_url}: HTTP {img_resp.status}"
        png = parse_png_header(img_resp.body)
        assert png["valid"] is True and png["width"] == 640 and png["height"] == 360
        if data.get("sha256"):
            assert sha256_bytes(img_resp.body) == data["sha256"]

    for r in responses:
        if r.status in (202, 409):
            assert isinstance(r.json(), dict), f"Expected JSON dict body for HTTP {r.status}"

    health = workbench_client.get("/api/health", timeout=15.0)
    assert health.status == 200 and health.json().get("blender_connected") is True

    # Verify render lock released cleanly (no deadlock) with a quick follow-up render.
    quick_body = {
        "preset": "preview",
        "width": 160,
        "height": 90,
        "samples": 4,
        "glare": True,
    }
    followup: HttpResponse | None = None
    for _attempt in range(4):
        followup = workbench_client.post("/api/render", json_body=quick_body, timeout=120.0)
        if followup.status == 200:
            break
        if followup.status in (202, 409):
            time.sleep(2.0)
            continue
        break
    assert followup is not None and followup.status == 200, (
        f"Single-flight render lock remained stuck after contention: status={followup.status if followup else None}"
    )
    f_data = followup.json()
    f_url = f_data.get("image_url") or f_data.get("url")
    assert isinstance(f_url, str) and f_url.strip(), (
        f"Missing image_url in follow-up render response: {f_data!r}"
    )
    f_img = workbench_client.get(_to_origin_path(f_url), timeout=30.0)
    assert f_img.status == 200, (
        f"Failed to fetch follow-up rendered image {f_url}: HTTP {f_img.status}"
    )
    f_png = parse_png_header(f_img.body)
    assert f_png["valid"] is True and f_png["width"] == 160 and f_png["height"] == 90


@pytest.mark.tier2
def test_t2_f20_websocket_malformed_frames_and_abrupt_disconnect_handled(
    workbench_client: WorkbenchClient,
) -> None:
    """Feature: F20 — WS /ws/events survives malformed text/binary/raw RFC 6455 frames and abrupt TCP drops without disrupting other subscribers or backend health."""
    ws_good = workbench_client.connect_ws("/ws/events", timeout=15.0)
    try:
        # Case A1: Ping + malformed JSON text (compliant server may ignore or close offending socket)
        ws_a1 = workbench_client.connect_ws("/ws/events", timeout=15.0)
        try:
            try:
                ws_a1.send_ping(b"e2e-ping")
                ws_a1.send_text("{not-valid-json!!!")
            except (OSError, WebSocketError):
                pass
        finally:
            ws_a1.close()

        # Case A2: Unexpected binary payload on a separate connection so it always reaches server
        ws_a2 = workbench_client.connect_ws("/ws/events", timeout=15.0)
        try:
            try:
                ws_a2.send_bytes(b"\x00\xff\xfe\x80\x01")
            except (OSError, WebSocketError):
                pass
        finally:
            ws_a2.close()

        # Case B: Corrupted raw RFC 6455 bytes
        ws_b = workbench_client.connect_ws("/ws/events", timeout=15.0)
        try:
            try:
                ws_b.send_raw_bytes(b"\xff\xff\xde\xad\xbe\xef\x00\x01")
                ws_b.recv(timeout=1.5)
            except (WebSocketClosedError, WebSocketError, TimeoutError, OSError):
                pass
        finally:
            ws_b.close(abrupt=True)

        # Case C: Abrupt TCP drop without Close frame
        ws_c = workbench_client.connect_ws("/ws/events", timeout=15.0)
        ws_c.close(abrupt=True)

        # Verify backend health and active subscriber delivery
        health = workbench_client.get("/api/health", timeout=15.0)
        assert health.status == 200 and health.json().get("blender_connected") is True

        call_resp = workbench_client.post(
            "/api/mcp/call",
            json_body={"name": "blender_health", "arguments": {}},
            timeout=30.0,
        )
        assert call_resp.status == 200

        matched, _seen = ws_good.recv_until(
            lambda ev: ev.get("type") == "mcp_call",
            timeout=10.0,
        )
        assert "timestamp" in matched
        assert isinstance(matched.get("payload"), dict)

        ws_fresh = workbench_client.connect_ws("/ws/events", timeout=10.0)
        ws_fresh.close()
    finally:
        ws_good.close()


@pytest.mark.tier2
def test_t2_f20_api_mcp_call_blocks_ast_safe_mode_and_logs_error_in_audit(
    workbench_client: WorkbenchClient,
) -> None:
    """Feature: F20 — POST /api/mcp/call enforces AST safe mode across all AST_BYPASS_VECTORS and records blocked calls in GET /api/mcp/logs."""
    for vec_name, code in AST_BYPASS_VECTORS:
        resp = workbench_client.post(
            "/api/mcp/call",
            json_body={"name": "execute_blender_code", "arguments": {"code": code}},
            timeout=30.0,
        )
        assert resp.status in (200, 400, 403, 422), (
            f"AST bypass vector {vec_name!r} caused unexpected HTTP {resp.status}"
        )
        if resp.status == 200:
            body = resp.json()
            assert is_mcp_error_result(body), (
                f"AST bypass vector {vec_name!r} was NOT blocked via /api/mcp/call: {body!r}"
            )
            err_txt = extract_mcp_tool_text(body) or json.dumps(body)
            assert err_txt.strip() != ""

    logs_resp = workbench_client.get("/api/mcp/logs?limit=100", timeout=15.0)
    assert logs_resp.status == 200
    entries = _extract_log_entries(logs_resp.json())
    exec_entries = [
        e for e in entries if isinstance(e, dict) and "execute_blender_code" in json.dumps(e)
    ]
    assert len(exec_entries) >= 1, (
        f"Blocked execute_blender_code calls missing from /api/mcp/logs: {entries[:5]!r}"
    )
    assert any(
        e.get("isError") is True
        or e.get("is_error") is True
        or str(e.get("status", "")).lower() in ("error", "failed", "blocked")
        or "error" in json.dumps(e).lower()
        for e in exec_entries
    ), f"Logged blocked AST entries lack error marker: {exec_entries[:5]!r}"

    health = workbench_client.get("/api/health", timeout=15.0)
    assert health.status == 200 and health.json().get("blender_connected") is True


# =============================================================================
# Feature F21: Interactive 3D Web Workbench UI & Documentation (6 Tests)
# =============================================================================


@pytest.mark.tier2
def test_t2_f21_nonexistent_frontend_asset_returns_404_not_500(
    web_preview_server: WebPreviewHandle,
) -> None:
    """Feature: F21 — Missing frontend static assets and missing artifact URLs return 404 (never 500 or misrouted HTML), while root '/' serves HTML."""
    preview_client = _client_for_url(web_preview_server.base_url, timeout=15.0)
    missing_paths = (
        "/assets/e2e_nonexistent_bundle_98765.js",
        "/assets/e2e_nonexistent_style_98765.css",
        "/e2e_nonexistent_image_98765.png",
        "/artifacts/e2e_nonexistent_artifact_98765.png",
    )
    for path in missing_paths:
        resp = preview_client.get(path)
        assert resp.status == 404, f"Missing asset {path!r} returned HTTP {resp.status} (expected 404)"
        assert "<!doctype html>" not in resp.text.lower(), (
            f"Missing static asset {path!r} wrongly returned SPA HTML fallback"
        )

    trav = preview_client.request_raw("GET", "/../../PROJECT.md", raw_socket=True)
    assert trav.status in (400, 403, 404), (
        f"Static preview traversal returned HTTP {trav.status}"
    )
    assert "Feature Inventory" not in trav.text

    root = preview_client.get("/")
    assert root.status == 200
    assert "text/html" in root.headers.get("content-type", "").lower()


@pytest.mark.tier2
def test_t2_f21_ui_handles_backend_unavailable_gracefully_no_blank_crash(
    web_preview_server: WebPreviewHandle,
) -> None:
    """Feature: F21 — Headless Chrome UI degrades gracefully with zero uncaught page errors and non-blank UI when /api/** is aborted."""
    probe = _run_probe_or_fail(
        web_preview_server.url,
        viewport=(1440, 900),
        block_api=True,
        wait_after_load_ms=2000,
        timeout_ms=30000,
    )
    assert probe["status"] == 200
    assert probe["page_errors"] == [], (
        f"UI threw uncaught page errors when /api/** was unavailable: {probe['page_errors']!r}"
    )
    assert any("/api/" in req.get("url", "") for req in probe["failed_requests"]), (
        f"Expected UI to issue /api/ calls that were aborted: {probe['failed_requests']!r}"
    )
    assert probe["htmlLength"] > 200
    assert len(probe["bodyText"].strip()) >= 20, "UI crashed to a blank white screen when API unavailable"

    png = parse_png_header(probe["screenshot_png"])
    assert png["valid"] is True and png["width"] == 1440 and png["height"] == 900
    stats = compute_roi_stats(decode_image_rgb(probe["screenshot_png"]))
    assert stats["luma_std"] >= 1.5, f"UI screenshot appears blank/flat: {stats!r}"


@pytest.mark.tier2
def test_t2_f21_ui_handles_mcp_tool_error_banner_gracefully(
    web_preview_server: WebPreviewHandle,
    workbench_client: WorkbenchClient,
) -> None:
    """Feature: F21 — Headless Chrome UI gracefully handles structured MCP tool errors from both /api/mcp/logs and live WS mcp_call broadcasts without uncaught exceptions."""
    r1 = workbench_client.post(
        "/api/mcp/call",
        json_body={
            "name": "get_object_info",
            "arguments": {"name": "__e2e_missing_obj_for_ui_banner__"},
        },
        timeout=30.0,
    )
    assert r1.status in (200, 400, 422)
    if r1.status == 200:
        assert is_mcp_error_result(r1.json())

    r2 = workbench_client.post(
        "/api/mcp/call",
        json_body={
            "name": "execute_blender_code",
            "arguments": {"code": "import os\nresult = os.getcwd()"},
        },
        timeout=30.0,
    )
    assert r2.status in (200, 400, 403, 422)
    if r2.status == 200:
        assert is_mcp_error_result(r2.json())

    bg_result: list[HttpResponse] = []
    bg_errors: list[BaseException] = []
    stop_event = threading.Event()

    def _trigger_live_ws_error() -> None:
        try:
            for idx, delay_sec in enumerate((1.5, 1.2, 1.2, 1.2), start=1):
                if stop_event.wait(delay_sec):
                    break
                bg_result.append(
                    workbench_client.post(
                        "/api/mcp/call",
                        json_body={
                            "name": "get_object_info",
                            "arguments": {"name": f"__e2e_live_ws_err_obj_{idx}__"},
                        },
                        timeout=20.0,
                    )
                )
        except BaseException as exc:  # pragma: no cover - surfaced below
            bg_errors.append(exc)

    bg_thread = threading.Thread(target=_trigger_live_ws_error, daemon=True)
    bg_thread.start()
    try:
        probe = _run_probe_or_fail(
            web_preview_server.url,
            viewport=(1440, 900),
            wait_after_load_ms=4000,
            timeout_ms=35000,
        )
    finally:
        stop_event.set()
        bg_thread.join(timeout=20.0)

    assert not bg_errors, f"Background live MCP error call failed: {bg_errors!r}"
    assert len(bg_result) >= 1, "Expected at least one background live WS MCP error trigger"
    for r in bg_result:
        assert r.status in (200, 400, 422), (
            f"Background live MCP error call returned unexpected HTTP {r.status}"
        )
        if r.status == 200:
            assert is_mcp_error_result(r.json()), (
                f"Background live MCP error call did not return MCP error: {r.json()!r}"
            )

    assert probe["status"] == 200
    assert probe["page_errors"] == [], (
        f"UI threw uncaught JS errors on MCP error logs/WS events: {probe['page_errors']!r}"
    )
    assert probe["console_errors"] == [], (
        f"UI logged console errors on MCP error logs/WS events: {probe['console_errors']!r}"
    )
    assert not [r for r in probe["api_requests"] if r["status"] >= 500], (
        f"Backend returned 5xx during UI load: {probe['api_requests']!r}"
    )
    logs_browser_reqs = [
        r for r in probe["api_requests"] if "/api/mcp/logs" in r.get("url", "")
    ]
    assert all(r["status"] == 200 for r in logs_browser_reqs), (
        f"Browser received non-200 from /api/mcp/logs: {logs_browser_reqs!r}"
    )
    assert any("/api/" in r["url"] and r["status"] == 200 for r in probe["api_requests"])
    assert probe["htmlLength"] > 200 and len(probe["bodyText"].strip()) >= 20

    png = parse_png_header(probe["screenshot_png"])
    assert png["valid"] is True
    assert compute_roi_stats(decode_image_rgb(probe["screenshot_png"]))["luma_std"] >= 1.5

    logs_resp = workbench_client.get("/api/mcp/logs?limit=50", timeout=15.0)
    assert logs_resp.status == 200
    log_entries = _extract_log_entries(logs_resp.json())
    assert len(log_entries) >= 1
    err_entries = [
        e
        for e in log_entries
        if isinstance(e, dict)
        and (
            "get_object_info" in json.dumps(e)
            or "execute_blender_code" in json.dumps(e)
        )
    ]
    assert len(err_entries) >= 1, (
        f"Injected MCP error calls missing from /api/mcp/logs: {log_entries[:5]!r}"
    )
    assert any(
        e.get("isError") is True
        or e.get("is_error") is True
        or str(e.get("status", "")).lower() in ("error", "failed", "blocked")
        or "error" in json.dumps(e).lower()
        for e in err_entries
    ), f"Logged MCP error entries lack error marker: {err_entries[:5]!r}"


@pytest.mark.tier2
def test_t2_f21_mobile_and_narrow_viewport_no_horizontal_overflow_crash(
    web_preview_server: WebPreviewHandle,
) -> None:
    """Feature: F21 — UI renders cleanly at mobile (390x844) and narrow tablet (768x1024) viewports with zero JS crashes and no horizontal overflow."""
    for vw, vh in ((390, 844), (768, 1024)):
        probe = _run_probe_or_fail(
            web_preview_server.url,
            viewport=(vw, vh),
            wait_after_load_ms=1500,
            timeout_ms=30000,
        )
        assert probe["status"] == 200
        assert probe["page_errors"] == [], (
            f"Viewport {vw}x{vh} produced uncaught JS errors: {probe['page_errors']!r}"
        )
        assert not [r for r in probe["api_requests"] if r["status"] >= 500]
        assert probe["htmlLength"] > 200 and len(probe["bodyText"].strip()) >= 20
        assert probe["clientWidth"] > 0
        assert probe["scrollWidth"] <= probe["clientWidth"] + 16, (
            f"Horizontal overflow at {vw}x{vh}: scrollWidth={probe['scrollWidth']} > "
            f"clientWidth={probe['clientWidth']} + 16"
        )
        png = parse_png_header(probe["screenshot_png"])
        assert png["valid"] is True and png["width"] == vw and png["height"] == vh
        assert compute_roi_stats(decode_image_rgb(probe["screenshot_png"]))["luma_std"] >= 1.5
        if probe["canvasCount"] > 0:
            assert all(cs["width"] <= vw + 16 for cs in probe["canvasSizes"]), (
                f"Canvas overflows viewport {vw}x{vh}: {probe['canvasSizes']!r}"
            )


@pytest.mark.tier2
def test_t2_f21_glb_served_to_browser_has_valid_binary_content_type_and_loads(
    web_preview_server: WebPreviewHandle,
    workbench_client: WorkbenchClient,
    canonical_artifacts: CanonicalArtifacts,
) -> None:
    """Feature: F21 — Served GLB model has binary glTF/octet-stream Content-Type, passes parse_glb validation, and loads into the browser Three.js canvas without errors."""
    try:
        canonical_artifacts.require_glb()
    except FileNotFoundError as exc:
        pytest.fail(str(exc), pytrace=False)

    scene_resp = workbench_client.get("/api/scene", timeout=20.0)
    assert scene_resp.status == 200
    glb_url = scene_resp.json().get("glb_url")
    assert isinstance(glb_url, str) and glb_url.strip(), (
        f"GET /api/scene missing glb_url: {scene_resp.json()!r}"
    )

    preview_client = _client_for_url(web_preview_server.base_url, timeout=30.0)
    glb_resp = preview_client.get(_to_origin_path(glb_url), timeout=30.0)
    assert glb_resp.status == 200, f"GET {glb_url} failed with HTTP {glb_resp.status}"
    ctype = glb_resp.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    assert ctype in ("model/gltf-binary", "application/octet-stream"), (
        f"GLB served with invalid Content-Type {ctype!r} (expected model/gltf-binary or application/octet-stream)"
    )

    parsed = parse_glb(glb_resp.body)
    assert parsed["magic"] == "glTF" and parsed["version"] == 2
    assert parsed["mesh_count"] > 0 and parsed["node_count"] > 0 and parsed["total_vertex_count"] > 0
    assert parsed["has_bin_chunk"] is True and parsed["bin_chunk_length"] > 0

    probe = _probe_glb_canvas(
        web_preview_server.url,
        viewport=(1440, 900),
        wait_after_load_ms=3000,
        timeout_ms=30000,
    )
    assert probe["status"] == 200
    assert probe["page_errors"] == [], (
        f"Browser threw JS error loading GLB: {probe['page_errors']!r}"
    )
    assert probe["console_errors"] == [], (
        f"Browser logged console/WebGL/GLTFLoader errors loading GLB: {probe['console_errors']!r}"
    )
    assert not [r for r in probe["failed_requests"] if ".glb" in r.get("url", "").lower()], (
        f"Browser failed to fetch GLB: {probe['failed_requests']!r}"
    )
    assert any(".glb" in r["url"].lower() and r["status"] == 200 for r in probe["api_requests"]), (
        f"Browser never fetched GLB with HTTP 200: {probe['api_requests']!r}"
    )
    assert probe["canvasCount"] >= 1, "Expected Three.js WebGL <canvas> element"
    primary = probe["primary_canvas"]
    assert primary is not None and primary["width"] >= 200 and primary["height"] >= 150, (
        f"WebGL canvas too small/collapsed: {probe['canvasSizes']!r}"
    )
    assert primary["bufferWidth"] >= 200 and primary["bufferHeight"] >= 150, (
        f"WebGL drawing buffer collapsed: {primary!r}"
    )
    assert primary["contextLost"] is False, (
        f"WebGL context lost or unavailable on primary <canvas>: {primary!r}"
    )

    canvas_png = probe["canvas_screenshot_png"]
    assert isinstance(canvas_png, bytes) and len(canvas_png) > 0, (
        "Failed to capture WebGL <canvas> element screenshot"
    )
    canvas_hdr = parse_png_header(canvas_png)
    assert canvas_hdr["valid"] is True and canvas_hdr["width"] >= 200 and canvas_hdr["height"] >= 150
    canvas_rgb = decode_image_rgb(canvas_png)
    canvas_stats = compute_roi_stats(canvas_rgb)
    # Inspect strictly the inner 70%x70% ROI of the <canvas> ONLY so neither surrounding HTML
    # chrome nor corner HUD overlays nor 1px inline canvas margins can mask a blank WebGL canvas.
    center_stats = compute_roi_stats(canvas_rgb, 0.15, 0.15, 0.85, 0.85)
    assert canvas_stats["luma_std"] >= 2.0 and canvas_stats["max_luma"] >= 20.0, (
        f"WebGL <canvas> screenshot appears blank/flat: {canvas_stats!r}"
    )
    assert center_stats["luma_std"] >= 1.5 and center_stats["max_luma"] >= 15.0, (
        f"WebGL <canvas> interior ROI (15%..85%) appears blank/flat: {center_stats!r}"
    )


@pytest.mark.tier2
def test_t2_f21_web_build_produces_no_source_map_secret_leak_or_dev_localhost_hardcode(
    project_root: Path,
) -> None:
    """Feature: F21 — Production web/dist build contains zero .map source maps, zero leaked secrets/tokens, zero Vite dev HMR shims, and zero hardcoded dev-server localhost URLs."""
    dist_dir = project_root / "web" / "dist"
    index_html = dist_dir / "index.html"
    if not index_html.is_file():
        pytest.fail(
            f"Production web build missing (M5/F21): {index_html}\n"
            "Run `npm run build` inside `web/` to produce `web/dist/`.",
            pytrace=False,
        )

    all_files = [p for p in dist_dir.rglob("*") if p.is_file()]
    js_files = [p for p in all_files if p.suffix.lower() in (".js", ".mjs")]
    assert len(js_files) >= 1, f"No built JS bundles found inside {dist_dir}"

    index_text = index_html.read_text(encoding="utf-8", errors="replace")
    assert "/src/main.tsx" not in index_text, "web/dist/index.html still points to Vite dev entry /src/main.tsx"
    assert "assets/" in index_text, "web/dist/index.html does not reference built assets/"

    map_files = [str(p.relative_to(dist_dir)) for p in all_files if p.suffix.lower() == ".map"]
    assert map_files == [], f"Production web/dist must not ship .map source maps: {map_files}"

    text_exts = {".js", ".mjs", ".css", ".html", ".json"}
    code_exts = {".js", ".mjs", ".html"}
    map_directive_exts = {".js", ".mjs", ".css"}

    for path in all_files:
        ext = path.suffix.lower()
        if ext not in text_exts:
            continue
        rel = str(path.relative_to(dist_dir))
        raw = path.read_text(encoding="utf-8", errors="replace")

        if ext in map_directive_exts:
            assert not _SOURCE_MAP_DIRECTIVE_RE.search(raw), (
                f"Built asset {rel} contains sourceMappingURL directive"
            )

        for label, pattern in _SECRET_PATTERNS:
            assert not pattern.search(raw), (
                f"Built asset {rel} matched secret pattern {label!r}!"
            )

        if ext in code_exts:
            uncommented = _LICENSE_BANNER_RE.sub("", raw)
            m_dev = _DEV_SERVER_URL_RE.search(uncommented)
            assert m_dev is None, (
                f"Built asset {rel} hardcodes dev-server localhost URL: {m_dev.group(0)!r}"
            )
            m_api = _HARDCODED_API_OR_WS_RE.search(uncommented)
            assert m_api is None, (
                f"Built asset {rel} hardcodes localhost API/WS/artifacts/MCP URL: {m_api.group(0)!r}"
            )
            m_hmr = _VITE_DEV_HMR_RE.search(uncommented)
            assert m_hmr is None, (
                f"Built asset {rel} contains Vite dev HMR shim: {m_hmr.group(0)!r}"
            )
