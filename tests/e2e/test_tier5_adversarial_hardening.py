"""Tier 5 Adversarial Security Hardening & Survey-3 Gap Verification Suite (`@pytest.mark.tier5`).

Verifies all 6 Survey-3 security & concurrency hardening guarantees end-to-end across:
  - Gap 1: `WeakSandboxForLLM` blocks `os._exit`, `os.kill`, `signal.raise_signal`, and
           ALL `bpy.ops.script.*` operators (unit mock + live headless Blender 5.2 execution),
           restoring every patched hook in `__exit__` even on exceptions.
  - Gap 2: `POST /api/scene/build` acquires the single-flight `supervisor._active_job` lock
           atomically (zero-await) so concurrent `/api/scene/build` or `/api/render` requests
           immediately receive HTTP 409 Conflict (`RENDER_IN_PROGRESS`), while `GET /api/health`
           remains non-blocking (< 1 s) and the lock always releases on success or failure.
  - Gap 3: MCP tool `configure_element_station` enforces `0.0 <= intensity <= 3.0` aligned
           with `scene_builder/vfx.py` and `workbench_api/models.py` (rejecting `3.5` / `5.0`).
  - Gap 4: `render_preview` and `render_final` validate `width`, `height`, `samples`, and
           `frame` BEFORE calling `path_jail.resolve(..., create_parents=True)` or `os.makedirs`,
           guaranteeing zero empty orphan directories are created on invalid parameters.
  - Gap 5: `MaxBodySizeMiddleware` enforces the 16 MiB HTTP request body limit (HTTP 413
           `REQUEST_TOO_LARGE`) on BOTH declared `Content-Length` headers AND chunked/streamed
           bodies without `Content-Length`.
  - Gap 6: `BridgeServer` caps concurrent TCP clients (`max_clients`, default 64), immediately
           closing excess connections while keeping accepted clients healthy and responsive.
"""

from __future__ import annotations

import asyncio
import http.client
import json
import os
import signal
import socket
import subprocess
import threading
import time
import types
from pathlib import Path
from typing import Any

import httpx
import pytest

from .helpers import (
    McpStdioClient,
    TempArtifactManager,
    WorkbenchClient,
    WorkbenchServerHandle,
    extract_mcp_tool_text,
    is_mcp_error_result,
)


# =============================================================================
# Gap 1 — WeakSandboxForLLM: os._exit, os.kill, signal.raise_signal & bpy.ops.script.*
# =============================================================================


@pytest.mark.tier5
def test_t5_gap1_weak_sandbox_blocks_process_kill_and_script_ops_and_restores() -> None:
    """Gap 1 (Runtime Sandbox): Blocks os._exit, os.kill, signal.raise_signal & bpy.ops.script.* and restores all hooks."""
    from blender_addon.weak_sandbox import SandboxViolationError, WeakSandboxForLLM

    orig_os_exit = os._exit
    orig_os_kill = os.kill
    orig_raise_sig = signal.raise_signal

    # Case A: Mock bpy with direct bpy.ops.script namespace
    mock_script = types.SimpleNamespace(
        python_file_run=lambda *a, **kw: "ran",
        custom_script_exec=lambda *a, **kw: "custom",
    )
    mock_wm = types.SimpleNamespace(
        quit_blender=lambda *a, **kw: "quit",
        open_mainfile=lambda *a, **kw: kw,
    )
    mock_bpy_direct = types.SimpleNamespace(
        ops=types.SimpleNamespace(wm=mock_wm, script=mock_script),
        context=types.SimpleNamespace(
            preferences=types.SimpleNamespace(
                filepaths=types.SimpleNamespace(use_scripts_auto_execute=True)
            )
        ),
    )

    with WeakSandboxForLLM(bpy_module=mock_bpy_direct):
        with pytest.raises(SandboxViolationError, match="os._exit"):
            os._exit(1)
        with pytest.raises(SandboxViolationError, match="os.kill"):
            os.kill(os.getpid(), signal.SIGKILL)
        with pytest.raises(SandboxViolationError, match="signal.raise_signal"):
            signal.raise_signal(signal.SIGTERM)
        with pytest.raises(SandboxViolationError, match="bpy.ops.script.python_file_run"):
            mock_bpy_direct.ops.script.python_file_run(filepath="/tmp/evil.py")
        with pytest.raises(SandboxViolationError, match="bpy.ops.script.custom_script_exec"):
            mock_bpy_direct.ops.script.custom_script_exec()
        with pytest.raises(SandboxViolationError, match="bpy.ops.script.reload"):
            mock_bpy_direct.ops.script.reload()

    # Every patched global & mock hook MUST be restored identically after __exit__
    assert os._exit is orig_os_exit
    assert os.kill is orig_os_kill
    assert signal.raise_signal is orig_raise_sig
    assert mock_bpy_direct.ops.script.python_file_run() == "ran"
    assert mock_bpy_direct.ops.script.custom_script_exec() == "custom"
    assert not hasattr(mock_bpy_direct.ops.script, "reload")
    assert mock_bpy_direct.context.preferences.filepaths.use_scripts_auto_execute is True

    # Case B: Blender 5.2 dynamic `_op_create_function` factory path + restoration after exception
    def _fake_factory(module: str, func: str) -> Any:
        return lambda *a, **kw: f"{module}.{func}"

    mock_bpy_factory = types.SimpleNamespace(
        ops=types.SimpleNamespace(_op_create_function=_fake_factory),
        context=types.SimpleNamespace(
            preferences=types.SimpleNamespace(
                filepaths=types.SimpleNamespace(use_scripts_auto_execute=True)
            )
        ),
    )

    with pytest.raises(RuntimeError, match="intentional boom"):
        with WeakSandboxForLLM(bpy_module=mock_bpy_factory):
            op_fn = mock_bpy_factory.ops._op_create_function("script", "python_file_run")
            with pytest.raises(SandboxViolationError, match="bpy.ops.script.python_file_run"):
                op_fn(filepath="/tmp/evil.py")
            # Benign operator still works
            ok_fn = mock_bpy_factory.ops._op_create_function("mesh", "primitive_cube_add")
            assert ok_fn() == "mesh.primitive_cube_add"
            raise RuntimeError("intentional boom")

    assert mock_bpy_factory.ops._op_create_function is _fake_factory
    assert os._exit is orig_os_exit
    assert os.kill is orig_os_kill
    assert signal.raise_signal is orig_raise_sig


@pytest.mark.tier5
def test_t5_gap1_live_blender_blocks_script_ops_and_os_exit_in_execute(
    blender_bin: Path,
    project_root: Path,
) -> None:
    """Gap 1 (Live Blender 5.2): Real headless Blender WeakSandboxForLLM blocks bpy.ops.script.* and os._exit/os.kill/signal."""
    probe = """
import json, os, signal, sys
sys.path.insert(0, %r)
import bpy
from blender_addon.weak_sandbox import WeakSandboxForLLM, SandboxViolationError

results = {}
with WeakSandboxForLLM():
    for label, fn in [
        ("os._exit", lambda: os._exit(99)),
        ("os.kill", lambda: os.kill(os.getpid(), signal.SIGKILL)),
        ("signal.raise_signal", lambda: signal.raise_signal(signal.SIGTERM)),
        ("bpy.ops.script.python_file_run", lambda: bpy.ops.script.python_file_run(filepath="/tmp/nope.py")),
        ("bpy.ops.script.reload", lambda: bpy.ops.script.reload()),
    ]:
        try:
            fn()
            results[label] = "NOT_BLOCKED"
        except SandboxViolationError as exc:
            results[label] = f"BLOCKED:{exc}"

print("T5_SANDBOX_JSON:" + json.dumps(results))
""" % (str(project_root),)

    proc = subprocess.run(
        [
            str(blender_bin),
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python-expr",
            probe,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=45,
        check=False,
    )
    assert proc.returncode == 0, f"Blender exited {proc.returncode}: {proc.stderr}"
    line = next((ln for ln in proc.stdout.splitlines() if ln.startswith("T5_SANDBOX_JSON:")), None)
    assert line is not None, proc.stdout
    results = json.loads(line.split("T5_SANDBOX_JSON:", 1)[1])
    for key in (
        "os._exit",
        "os.kill",
        "signal.raise_signal",
        "bpy.ops.script.python_file_run",
        "bpy.ops.script.reload",
    ):
        assert str(results.get(key, "")).startswith("BLOCKED:"), f"{key} was not blocked: {results}"


# =============================================================================
# Gap 2 — POST /api/scene/build Single-Flight Lock (HTTP 409 Conflict)
# =============================================================================


@pytest.mark.tier5
def test_t5_gap2_scene_build_single_flight_lock_rejects_concurrent_build_and_render(
    tmp_path: Path,
) -> None:
    """Gap 2 (Single-Flight Build Lock): Concurrent /api/scene/build & /api/render return 409; lock releases cleanly."""
    from workbench_api.app import create_app

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    app = create_app(
        artifacts_dir=artifacts,
        auto_spawn=False,
        blender_port=1,
    )

    build_entered = asyncio.Event()
    allow_build_finish = asyncio.Event()
    fail_next = {"value": False}

    async def _fake_call_tool_direct(tool_name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        if tool_name == "build_elements_lab":
            build_entered.set()
            await allow_build_finish.wait()
            if fail_next["value"]:
                return {
                    "isError": True,
                    "content": [{"type": "text", "text": json.dumps({"error_code": "EXECUTION_ERROR", "message": "boom"})}],
                }
            return {
                "isError": False,
                "structuredContent": {"preset": (args or {}).get("preset", "full_lit"), "object_count": 42},
                "content": [{"type": "text", "text": "{}"}],
            }
        return {"isError": False, "structuredContent": {}, "content": [{"type": "text", "text": "{}"}]}

    app.state.mcp_app.call_tool_direct = _fake_call_tool_direct  # type: ignore[method-assign]

    async def _exercise() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
            # Start first build in background
            t_build = asyncio.create_task(
                client.post("/api/scene/build", json={"preset": "full_lit", "export_glb": False})
            )
            await asyncio.wait_for(build_entered.wait(), timeout=3.0)

            # Health stays non-blocking and reports active_job.type == "build"
            r_health = await client.get("/api/health")
            assert r_health.status_code == 200
            h_body = r_health.json()
            assert h_body["active_job"] is not None
            assert h_body["active_job"]["type"] == "build"

            # Concurrent /api/scene/build MUST get HTTP 409 immediately
            r_dup_build = await client.post(
                "/api/scene/build", json={"preset": "argon_solo", "export_glb": False}
            )
            assert r_dup_build.status_code == 409, r_dup_build.text
            assert r_dup_build.json()["error_code"] == "RENDER_IN_PROGRESS"

            # Concurrent /api/render MUST also get HTTP 409 immediately
            r_conc_render = await client.post(
                "/api/render", json={"preset": "preview", "width": 320, "height": 180, "samples": 4}
            )
            assert r_conc_render.status_code == 409, r_conc_render.text
            assert r_conc_render.json()["error_code"] == "RENDER_IN_PROGRESS"

            # Unblock first build -> completes with 200 and releases active_job
            allow_build_finish.set()
            r_first = await t_build
            assert r_first.status_code == 200, r_first.text
            assert app.state.supervisor.active_job is None

            # Verify lock also releases cleanly when build fails
            build_entered.clear()
            allow_build_finish.clear()
            fail_next["value"] = True
            t_fail = asyncio.create_task(
                client.post("/api/scene/build", json={"preset": "full_lit", "export_glb": False})
            )
            await asyncio.wait_for(build_entered.wait(), timeout=3.0)
            allow_build_finish.set()
            r_fail = await t_fail
            assert r_fail.status_code == 500
            assert app.state.supervisor.active_job is None

    asyncio.run(_exercise())


# =============================================================================
# Gap 3 — MCP `configure_element_station` Intensity Bound Alignment (<= 3.0)
# =============================================================================


@pytest.mark.tier5
def test_t5_gap3_mcp_configure_element_station_enforces_intensity_max_3(
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Gap 3 (Intensity Parity): MCP configure_element_station rejects intensity > 3.0 (e.g. 3.5, 5.0)."""
    for bad_intensity in (3.01, 3.5, 5.0, -0.1):
        res = mcp_stdio_client.call_tool(
            "configure_element_station",
            {"element": "neon", "enabled": True, "intensity": bad_intensity, "voltage_kv": 5.0},
            timeout=30.0,
        )
        assert is_mcp_error_result(res), f"Expected error for intensity={bad_intensity}, got {res}"
        err_text = extract_mcp_tool_text(res)
        assert "INVALID_PARAMS" in err_text and "3.0" in err_text, (
            f"Unexpected error message for intensity={bad_intensity}: {err_text}"
        )


# =============================================================================
# Gap 4 — Pre-mkdir Validation on `render_preview` & `render_final`
# =============================================================================


@pytest.mark.tier5
def test_t5_gap4_invalid_render_params_create_zero_orphan_directories(
    mcp_stdio_client: McpStdioClient,
    artifacts_dir: Path,
) -> None:
    """Gap 4 (Pre-mkdir Validation): Invalid width/height/samples/frame must reject before creating parent dirs."""
    orphan_rel_dir = f"renders/_t5_orphan_guard_{os.getpid()}_{int(time.time() * 1000)}"
    orphan_abs_dir = artifacts_dir / orphan_rel_dir
    assert not orphan_abs_dir.exists()

    cases: list[tuple[str, dict[str, Any]]] = [
        ("render_preview", {"width": 0, "height": 180, "samples": 4, "output_name": f"{orphan_rel_dir}/a.png"}),
        ("render_preview", {"width": 320, "height": 8, "samples": 4, "output_name": f"{orphan_rel_dir}/b.png"}),
        ("render_preview", {"width": 320, "height": 180, "samples": 0, "output_name": f"{orphan_rel_dir}/c.png"}),
        ("render_preview", {"width": 320, "height": 180, "samples": 4, "frame": -5, "output_name": f"{orphan_rel_dir}/d.png"}),
        ("render_final", {"width": 99999, "height": 720, "samples": 16, "output_name": f"{orphan_rel_dir}/e.png"}),
        ("render_final", {"width": 640, "height": 360, "samples": 9999, "output_name": f"{orphan_rel_dir}/f.png"}),
        ("render_final", {"width": 640, "height": 360, "samples": 16, "frame": -1, "output_name": f"{orphan_rel_dir}/g.png"}),
    ]
    for tool_name, args in cases:
        res = mcp_stdio_client.call_tool(tool_name, args, timeout=30.0)
        assert is_mcp_error_result(res), f"Expected error for {tool_name}({args}), got {res}"
        err_text = extract_mcp_tool_text(res)
        assert "INVALID_PARAMS" in err_text, f"Expected INVALID_PARAMS, got {err_text}"
        assert not orphan_abs_dir.exists(), (
            f"Orphan directory {orphan_abs_dir} was created despite invalid params {args}!"
        )


# =============================================================================
# Gap 5 — MaxBodySizeMiddleware (16 MiB Content-Length & Streamed Chunk Limit)
# =============================================================================


@pytest.mark.tier5
def test_t5_gap5_max_body_size_middleware_enforces_413_content_length_and_streamed(
    workbench_server: WorkbenchServerHandle,
    tmp_path: Path,
) -> None:
    """Gap 5 (16 MiB Body Cap): Oversized Content-Length (live server) AND chunked stream return HTTP 413."""
    from workbench_api.app import MAX_HTTP_BODY_BYTES, MaxBodySizeMiddleware

    assert MAX_HTTP_BODY_BYTES == 16 * 1024 * 1024

    # 1. Live workbench server rejects Content-Length > 16 MiB immediately with HTTP 413
    conn = http.client.HTTPConnection(workbench_server.host, workbench_server.port, timeout=10.0)
    try:
        conn.putrequest("POST", "/api/camera")
        conn.putheader("Host", f"{workbench_server.host}:{workbench_server.port}")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(MAX_HTTP_BODY_BYTES + 1024))
        conn.endheaders()
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        assert resp.status == 413, f"Expected HTTP 413 for >16MiB Content-Length, got {resp.status}: {body}"
        parsed = json.loads(body)
        assert parsed.get("error_code") == "REQUEST_TOO_LARGE"
    finally:
        conn.close()

    # 2. Streamed / chunked body WITHOUT Content-Length exceeding max_bytes returns HTTP 413
    async def _echo_app(scope: Any, receive: Any, send: Any) -> None:
        chunks = []
        while True:
            msg = await receive()
            if msg["type"] == "http.request":
                chunks.append(msg.get("body", b""))
                if not msg.get("more_body", False):
                    break
        data = b"".join(chunks)
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": json.dumps({"bytes": len(data)}).encode("utf-8")})

    wrapped = MaxBodySizeMiddleware(_echo_app, max_bytes=1024)

    async def _run_chunked(chunks: list[bytes]) -> tuple[int, dict[str, Any]]:
        idx = 0

        async def _recv() -> dict[str, Any]:
            nonlocal idx
            if idx < len(chunks):
                chunk = chunks[idx]
                idx += 1
                return {"type": "http.request", "body": chunk, "more_body": idx < len(chunks)}
            return {"type": "http.request", "body": b"", "more_body": False}

        captured: list[dict[str, Any]] = []

        async def _send(msg: dict[str, Any]) -> None:
            captured.append(msg)

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/api/camera",
            "headers": [(b"transfer-encoding", b"chunked")],
        }
        await wrapped(scope, _recv, _send)
        start = next(m for m in captured if m["type"] == "http.response.start")
        body_bytes = b"".join(m.get("body", b"") for m in captured if m["type"] == "http.response.body")
        return int(start["status"]), json.loads(body_bytes.decode("utf-8"))

    # Under limit -> 200 OK
    st_ok, body_ok = asyncio.run(_run_chunked([b"a" * 512, b"b" * 512]))
    assert st_ok == 200 and body_ok["bytes"] == 1024

    # Over limit across chunks with NO Content-Length header -> 413 REQUEST_TOO_LARGE
    st_big, body_big = asyncio.run(_run_chunked([b"a" * 600, b"b" * 600]))
    assert st_big == 413 and body_big.get("error_code") == "REQUEST_TOO_LARGE"

    # Also verify live workbench server remains completely healthy after 413
    r_h = httpx.get(f"{workbench_server.base_url}/api/health", timeout=10.0)
    assert r_h.status_code == 200 and r_h.json()["status"] == "ok"


# =============================================================================
# Gap 6 — BridgeServer Concurrent TCP Client Cap (`max_clients`)
# =============================================================================


@pytest.mark.tier5
def test_t5_gap6_bridge_server_caps_concurrent_tcp_clients() -> None:
    """Gap 6 (TCP Connection Cap): BridgeServer enforces max_clients (default 64) and closes excess sockets immediately."""
    from blender_addon.execute_blocking import BridgeServer
    from blender_addon.protocol import ok_response

    def _disp(_req: dict[str, Any]) -> dict[str, Any]:
        return ok_response({"pong": True})

    # Verify default max_clients is 64
    default_srv = BridgeServer(_disp)
    assert default_srv._max_clients == 64

    # Exercise live loopback socket cap with max_clients=4
    srv = BridgeServer(_disp, max_clients=4, client_read_timeout=15.0)
    host, port = srv.start("127.0.0.1", 0)
    stop_evt = threading.Event()

    def _pump() -> None:
        while not stop_evt.is_set():
            srv.poll_once(timeout=0.01)

    pump_thread = threading.Thread(target=_pump, daemon=True)
    pump_thread.start()

    sockets: list[socket.socket] = []
    try:
        # Open 4 allowed connections
        for _ in range(4):
            s = socket.create_connection((host, port), timeout=2.0)
            s.settimeout(1.0)
            sockets.append(s)

        # Wait for poll loop to accept all 4
        deadline = time.monotonic() + 2.0
        while srv.client_count < 4 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert srv.client_count == 4

        # Open 3 excess connections -> server MUST reject/close them and keep client_count == 4
        excess: list[socket.socket] = []
        for _ in range(3):
            s = socket.create_connection((host, port), timeout=2.0)
            s.settimeout(1.0)
            excess.append(s)

        time.sleep(0.15)
        assert srv.client_count == 4, f"BridgeServer exceeded max_clients=4: {srv.client_count}"

        for es in excess:
            try:
                es.sendall(b'{"type":"ping"}\x00')
                data = es.recv(4096)
                assert data == b"", f"Excess client unexpectedly received response: {data!r}"
            except (ConnectionResetError, BrokenPipeError, OSError):
                pass
            finally:
                es.close()

        # Verify an already-accepted client still works cleanly!
        sockets[0].sendall(b'{"type":"ping"}\x00')
        buf = b""
        while b"\x00" not in buf:
            chunk = sockets[0].recv(4096)
            if not chunk:
                break
            buf += chunk
        reply = json.loads(buf.split(b"\x00", 1)[0].decode("utf-8"))
        assert reply["status"] == "ok" and reply["result"]["pong"] is True
    finally:
        for s in sockets:
            try:
                s.close()
            except OSError:
                pass
        stop_evt.set()
        pump_thread.join(timeout=2.0)
        srv.stop()
