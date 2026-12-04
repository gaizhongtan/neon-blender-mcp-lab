"""Comprehensive live integration tests for M4 Web Workbench API & Single-Flight Blender Supervisor."""

from __future__ import annotations

import asyncio
import collections
import contextlib
import hashlib
import io
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
import websockets
from mcp import Client
from PIL import Image
from starlette.datastructures import Headers
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect, WebSocketState

from mcp_server.bridge_client import BlenderBridgeClient, BridgeTimeoutError
from mcp_server.config import ServerConfig
from workbench_api.__main__ import build_parser
from workbench_api.app import create_app
from workbench_api.models import WS_EVENT_TYPES, RenderRequest
from workbench_api.supervisor import (
    _IN_SUPERVISED_RENDER,
    _IN_SUPERVISED_REST,
    SupervisorStartupError,
)
from workbench_api.ws_hub import EventHub

REPO_ROOT = Path(__file__).resolve().parents[2]
DAEMON_SCRIPT = REPO_ROOT / "blender_addon" / "headless_daemon.py"


def _blender_bin() -> str:
    env_bin = os.environ.get("BLENDER_BIN")
    if env_bin and os.path.isfile(env_bin) and os.access(env_bin, os.X_OK):
        return env_bin
    found = shutil.which("blender") or "/usr/local/bin/blender"
    assert os.path.isfile(found) and os.access(found, os.X_OK), (
        f"Blender binary not found/executable at {found!r}"
    )
    return found


def _unused_ephemeral_port() -> int:
    """Return a closed ephemeral port on 127.0.0.1 for degraded-mode unreachable tests."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _drain_stream(stream: Any, buf: collections.deque[str]) -> None:
    if stream is None:
        return
    try:
        for line in iter(stream.readline, ""):
            buf.append(line.rstrip("\r\n"))
    except Exception:
        pass
    finally:
        with contextlib.suppress(Exception):
            stream.close()


def _spawn_external_blender_daemon(
    tmp_dir: Path,
    *,
    artifacts_dir: Path,
) -> tuple[subprocess.Popen[str], int, dict[str, Any], tuple[threading.Thread, threading.Thread]]:
    ready_file = tmp_dir / "ext_ready.json"
    env = os.environ.copy()
    env["BLENDER_MCP_REPO_ROOT"] = str(REPO_ROOT)
    env["BLENDER_MCP_ARTIFACTS_DIR"] = str(artifacts_dir)
    env.pop("BLENDER_MCP_TOKEN", None)
    env.pop("BLENDER_MCP_TOKEN_FILE", None)

    cmd = [
        _blender_bin(),
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
        "--python",
        str(DAEMON_SCRIPT),
        "--",
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--ready-file",
        str(ready_file),
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        cwd=str(REPO_ROOT),
        start_new_session=True,
    )
    stdout_tail: collections.deque[str] = collections.deque(maxlen=200)
    stderr_tail: collections.deque[str] = collections.deque(maxlen=200)
    t_out = threading.Thread(target=_drain_stream, args=(proc.stdout, stdout_tail), daemon=True)
    t_err = threading.Thread(target=_drain_stream, args=(proc.stderr, stderr_tail), daemon=True)
    t_out.start()
    t_err.start()

    deadline = time.monotonic() + 30.0
    ready_data: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            t_out.join(timeout=0.5)
            t_err.join(timeout=0.5)
            raise RuntimeError(
                f"External Blender daemon exited early (rc={rc})\n"
                f"STDERR:\n" + "\n".join(stderr_tail)
            )
        if ready_file.is_file():
            try:
                parsed = json.loads(ready_file.read_text(encoding="utf-8"))
                if isinstance(parsed, dict) and "port" in parsed:
                    ready_data = parsed
                    break
            except (OSError, json.JSONDecodeError):
                pass
        time.sleep(0.05)

    if ready_data is None:
        _stop_external_blender_daemon(proc, (t_out, t_err))
        raise TimeoutError("Timed out waiting for external Blender daemon ready-file")

    port = int(ready_data["port"])
    ping = BlenderBridgeClient("127.0.0.1", port, timeout_sec=10.0).ping()
    assert ping["pong"] is True
    return proc, port, ready_data, (t_out, t_err)


def _stop_external_blender_daemon(
    proc: subprocess.Popen[str],
    threads: tuple[threading.Thread, threading.Thread],
) -> None:
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=8.0)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5.0)
    for t in threads:
        t.join(timeout=2.0)
    for stream in (proc.stdout, proc.stderr):
        if stream is not None and not stream.closed:
            with contextlib.suppress(Exception):
                stream.close()
    assert proc.poll() is not None


class _ThreadedUvicorn:
    """Zero-TOCTOU ephemeral-port threaded Uvicorn harness using pre-bound `sockets=[sock]`."""

    def __init__(self, app: Any, host: str = "127.0.0.1") -> None:
        self.app = app
        self.host = host
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, 0))
        self._sock.listen(128)
        self.port = int(self._sock.getsockname()[1])

        self.config = uvicorn.Config(
            app=app,
            host=host,
            port=self.port,
            log_level="warning",
            lifespan="on",
        )
        self.server = uvicorn.Server(self.config)
        self.server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._exc: BaseException | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        try:
            self.server.run(sockets=[self._sock])
        except BaseException as exc:  # pragma: no cover
            self._exc = exc

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def ws_url(self) -> str:
        return f"ws://{self.host}:{self.port}/ws/events"

    def start(self, timeout_sec: float = 35.0) -> None:
        self._thread.start()
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if self.server.started:
                return
            if not self._thread.is_alive():
                raise RuntimeError(f"Uvicorn server thread exited early: {self._exc!r}")
            time.sleep(0.05)
        self.stop()
        raise TimeoutError(f"Timed out after {timeout_sec}s starting Uvicorn server")

    def stop(self) -> None:
        self.server.should_exit = True
        self._thread.join(timeout=15.0)
        with contextlib.suppress(Exception):
            self._sock.close()


def _raw_http_status_and_body(host: str, port: int, raw_request: bytes) -> tuple[int, bytes]:
    """Send raw unnormalized HTTP/1.1 bytes over loopback TCP and return `(status_code, raw_resp)`."""
    with socket.create_connection((host, port), timeout=5.0) as s:
        s.settimeout(5.0)
        s.sendall(raw_request)
        chunks: list[bytes] = []
        while True:
            try:
                data = s.recv(4096)
            except socket.timeout:
                break
            if not data:
                break
            chunks.append(data)
    raw_resp = b"".join(chunks)
    first_line = raw_resp.split(b"\r\n", 1)[0].decode("latin-1")
    parts = first_line.split(" ", 2)
    return int(parts[1]), raw_resp


# ---------------------------------------------------------------------------
# Module-Scoped Fixtures (1 Shared External Blender Daemon + Attached Workbench)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def external_blender(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    tmp_dir = tmp_path_factory.mktemp("m4_ext_blender")
    artifacts_dir = tmp_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    proc, port, ready, threads = _spawn_external_blender_daemon(
        tmp_dir,
        artifacts_dir=artifacts_dir,
    )
    try:
        yield {
            "proc": proc,
            "host": "127.0.0.1",
            "port": port,
            "ready": ready,
            "artifacts_dir": artifacts_dir,
            "tmp_dir": tmp_dir,
        }
    finally:
        _stop_external_blender_daemon(proc, threads)


@pytest.fixture(scope="module")
def attached_workbench(
    external_blender: dict[str, Any],
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[dict[str, Any]]:
    absent_dist = tmp_path_factory.mktemp("m4_no_dist") / "dist_absent"
    app = create_app(
        blender_host=external_blender["host"],
        blender_port=external_blender["port"],
        artifacts_dir=external_blender["artifacts_dir"],
        safe_mode=True,
        auto_spawn=True,  # Proves attach takes precedence over auto-spawn!
        web_dist_dir=absent_dist,
    )
    srv = _ThreadedUvicorn(app)
    srv.start()
    try:
        yield {
            "app": app,
            "srv": srv,
            "base_url": srv.base_url,
            "ws_url": srv.ws_url,
            "host": srv.host,
            "port": srv.port,
            "artifacts_dir": external_blender["artifacts_dir"],
            "external_blender": external_blender,
        }
    finally:
        srv.stop()


# ---------------------------------------------------------------------------
# Suite 1 — External Attach, Health, Scene, 20-Shot Storyboard & Pre-M3 501
# ---------------------------------------------------------------------------


async def test_external_attach_health_scene_and_20_shot_storyboard(
    attached_workbench: dict[str, Any],
) -> None:
    base_url = attached_workbench["base_url"]
    app = attached_workbench["app"]
    artifacts_dir = attached_workbench["artifacts_dir"]

    assert app.state.supervisor.managed is False
    assert app.state.supervisor.connected is True

    async with httpx.AsyncClient(timeout=10.0) as http:
        h = await http.get(f"{base_url}/api/health")
        assert h.status_code == 200
        h_json = h.json()
        assert h_json["status"] == "ok"
        assert h_json["blender_connected"] is True
        assert h_json["blender_version"].startswith("5.2.")
        assert h_json["oidn_available"] is True
        assert h_json["daemon_pid"] is None
        assert h_json["active_job"] is None
        assert h_json["artifacts_dir"] == str(artifacts_dir.resolve())

        s = await http.get(f"{base_url}/api/scene")
        assert s.status_code == 200
        s_json = s.json()
        assert s_json["built"] is False
        assert set(s_json["stations"].keys()) == {"argon", "carbon", "hydrogen", "neon"}
        assert s_json["stations"]["argon"]["voltage_kv"] == 5.0
        assert s_json["stations"]["carbon"]["flame_turbulence"] == 1.0
        assert s_json["stations"]["hydrogen"]["flame_turbulence"] == 1.0
        assert s_json["stations"]["neon"]["voltage_kv"] == 5.0
        assert "hero_wide" in s_json["cameras"]
        assert "S19" in s_json["cameras"]
        assert s_json["glb_url"] is None
        assert s_json["blend_url"] is None
        assert s_json["film_url"] is None
        assert s_json["renders"] == []

        shots = s_json["storyboard_shots"]
        assert len(shots) == 20
        assert [shot["id"] for shot in shots] == [f"S{i:02d}" for i in range(1, 21)]
        assert shots[0]["frame_start"] == 0
        assert shots[-1]["frame_end"] == 839
        assert shots[-1]["end_sec"] == pytest.approx(35.0, abs=0.01)
        total_frames = 0
        for idx, shot in enumerate(shots):
            if idx > 0:
                assert shot["frame_start"] == shots[idx - 1]["frame_end"] + 1
            total_frames += shot["frame_end"] - shot["frame_start"] + 1
        assert total_frames == 840


async def test_pre_m3_build_and_station_patch_structured_501(
    attached_workbench: dict[str, Any],
) -> None:
    base_url = attached_workbench["base_url"]
    artifacts_dir = attached_workbench["artifacts_dir"]
    m3_installed = (REPO_ROOT / "scene_builder" / "assemble.py").is_file()

    async with httpx.AsyncClient(timeout=15.0) as http:
        # Empty body AND `{}` are both valid on POST /api/scene/build
        build_empty = await http.post(f"{base_url}/api/scene/build")
        build_json = await http.post(f"{base_url}/api/scene/build", json={})
        patch_argon = await http.patch(
            f"{base_url}/api/stations/argon",
            json={"enabled": True, "intensity": 1.25, "voltage_kv": 5.5, "refresh_glb": True},
        )

        if not m3_installed:
            for resp in (build_empty, build_json, patch_argon):
                assert resp.status_code == 501, resp.text
                body = resp.json()
                assert body["error_code"] == "SCENE_BUILDER_NOT_INSTALLED"
                assert body["detail"]
                assert body["message"]
            # Must NOT have exported a stray GLB when build failed with 501
            assert not (artifacts_dir / "neon_elements_lab.glb").exists()
        else:  # pragma: no cover - post-M3 path
            assert build_json.status_code == 200
            assert patch_argon.status_code == 200


# ---------------------------------------------------------------------------
# Suite 2 — Strict Pydantic v2 Validation (NaN/Inf -> 422, NEVER 500) & 405
# ---------------------------------------------------------------------------


async def test_strict_pydantic_validation_nan_inf_and_405(
    attached_workbench: dict[str, Any],
) -> None:
    base_url = attached_workbench["base_url"]

    async with httpx.AsyncClient(timeout=10.0) as http:
        # 1. NaN / Infinity / -Infinity raw JSON MUST return 422, NEVER 500!
        raw_non_finite_cases = [
            ("PATCH", "/api/stations/argon", b'{"intensity": NaN}'),
            ("PATCH", "/api/stations/argon", b'{"voltage_kv": Infinity}'),
            ("PATCH", "/api/stations/carbon", b'{"flame_turbulence": -Infinity}'),
            ("POST", "/api/camera", b'{"location": [0, NaN, 1]}'),
            ("POST", "/api/camera", b'{"lens_mm": Infinity}'),
            ("POST", "/api/mcp/call", b'{"name": "blender_health", "arguments": {"x": NaN}}'),
            ("POST", "/api/mcp/call", b'{"name": "blender_health", "arguments": {"a": [1, Infinity]}}'),
        ]
        for method, path, body in raw_non_finite_cases:
            r = await http.request(
                method,
                f"{base_url}{path}",
                content=body,
                headers={"Content-Type": "application/json"},
            )
            assert r.status_code == 422, f"{method} {path} {body!r} -> {r.status_code} {r.text}"
            assert "detail" in r.json()

        # 2. Malformed JSON -> 422
        r_bad_json = await http.post(
            f"{base_url}/api/render",
            content=b"{broken json",
            headers={"Content-Type": "application/json"},
        )
        assert r_bad_json.status_code == 422

        # 3. Bool-as-number, out-of-range bounds, extra keys, invalid enums -> 422
        invalid_json_cases: list[tuple[str, str, dict[str, Any]]] = [
            ("PATCH", "/api/stations/plutonium", {"enabled": True}),
            ("PATCH", "/api/stations/argon", {"intensity": True}),
            ("PATCH", "/api/stations/argon", {"intensity": "1.0"}),
            ("PATCH", "/api/stations/argon", {"intensity": 3.5}),
            ("PATCH", "/api/stations/argon", {"intensity": -0.1}),
            ("PATCH", "/api/stations/argon", {"voltage_kv": 25.0}),
            ("PATCH", "/api/stations/carbon", {"flame_turbulence": 6.0}),
            ("PATCH", "/api/stations/argon", {"enabled": "yes"}),
            ("PATCH", "/api/stations/argon", {"enabled": True, "extra_field": 1}),
            ("POST", "/api/scene/build", {"preset": "unknown_preset"}),
            ("POST", "/api/scene/build", {"export_glb": "true"}),
            ("POST", "/api/scene/build", {"bogus": 42}),
            ("POST", "/api/camera", {}),
            ("POST", "/api/camera", {"location": [1.0, 2.0, 3.0], "target": [1.0, 2.0, 3.0]}),
            ("POST", "/api/camera", {"lens_mm": True}),
            ("POST", "/api/camera", {"lens_mm": -10.0}),
            ("POST", "/api/camera", {"preset": "hero_wide", "unknown": 1}),
            ("POST", "/api/render", {"width": True}),
            ("POST", "/api/render", {"samples": False}),
            ("POST", "/api/render", {"width": 32}),
            ("POST", "/api/render", {"height": 5000}),
            ("POST", "/api/render", {"samples": 0}),
            ("POST", "/api/render", {"samples": 999}),
            ("POST", "/api/render", {"frame": -1}),
            ("POST", "/api/render", {"preset": "ultra"}),
            ("POST", "/api/render", {"camera": "../evil"}),
            ("POST", "/api/render", {"camera": ".."}),
            ("POST", "/api/render", {"camera": "."}),
            ("POST", "/api/render", {"unknown_key": 1}),
            ("POST", "/api/export", {"format": "obj"}),
            ("POST", "/api/export", {"format": "glb", "output_name": "../escape.glb"}),
            ("POST", "/api/export", {"format": "glb", "output_name": "wrong.blend"}),
            ("POST", "/api/export", {"format": "blend", "output_name": "/abs/out.blend"}),
            ("POST", "/api/mcp/call", {"name": "   ", "arguments": {}}),
            ("POST", "/api/mcp/call", {"name": "blender_health", "extra": 1}),
        ]
        for method, path, payload in invalid_json_cases:
            r = await http.request(method, f"{base_url}{path}", json=payload)
            assert r.status_code == 422, f"{method} {path} {payload!r} -> {r.status_code} {r.text}"

        # 4. Invalid query bounds on GET /api/mcp/logs -> 422
        for qs in ("limit=0", "limit=-5", "limit=501", "limit=abc"):
            r = await http.get(f"{base_url}/api/mcp/logs?{qs}")
            assert r.status_code == 422, f"{qs} -> {r.status_code}"

        # 5. Method Not Allowed (proves JailedStaticRoute never shadows API routes)
        r_405_render = await http.get(f"{base_url}/api/render")
        assert r_405_render.status_code == 405
        r_405_root = await http.post(f"{base_url}/")
        assert r_405_root.status_code == 405
        r_404_api = await http.get(f"{base_url}/api/does_not_exist")
        assert r_404_api.status_code == 404


# ---------------------------------------------------------------------------
# Suite 3 — Live Camera, MCP Calls (safe_mode/path_jail), Cycles Render, Export & Scene Scan
# ---------------------------------------------------------------------------


async def test_live_camera_mcp_call_cycles_render_export_and_scene_discovery(
    attached_workbench: dict[str, Any],
) -> None:
    base_url = attached_workbench["base_url"]
    artifacts_dir: Path = attached_workbench["artifacts_dir"]

    async with httpx.AsyncClient(timeout=60.0) as http:
        # 1. GET /api/mcp/tools -> 13 real tools
        tools_r = await http.get(f"{base_url}/api/mcp/tools")
        assert tools_r.status_code == 200
        tools = tools_r.json()
        assert isinstance(tools, list)
        assert len(tools) == 13
        tool_names = {t["name"] for t in tools}
        assert {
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
        } == tool_names
        for tool in tools:
            assert "description" in tool
            assert "inputSchema" in tool
            assert "annotations" in tool

        # 2. Live MCP calls: create object & emissive material
        obj_r = await http.post(
            f"{base_url}/api/mcp/call",
            json={
                "name": "create_or_update_object",
                "arguments": {
                    "name": "M4TestTube",
                    "primitive": "CYLINDER",
                    "location": [0.0, 0.0, 0.25],
                    "scale": [0.08, 0.08, 0.25],
                },
            },
        )
        assert obj_r.status_code == 200
        assert obj_r.json()["isError"] is False

        mat_r = await http.post(
            f"{base_url}/api/mcp/call",
            json={
                "name": "set_material",
                "arguments": {
                    "object_name": "M4TestTube",
                    "material_name": "M4NeonGlow",
                    "base_color": [1.0, 0.16, 0.09, 1.0],
                    "emission_color": [1.0, 0.18, 0.1, 1.0],
                    "emission_strength": 6.0,
                },
            },
        )
        assert mat_r.status_code == 200
        assert mat_r.json()["isError"] is False

        # 3. Security guardrails preserved via POST /api/mcp/call:
        #    safe_mode blocks `import os`, path_jail blocks `../escape.glb`
        safe_r = await http.post(
            f"{base_url}/api/mcp/call",
            json={
                "name": "execute_blender_code",
                "arguments": {"code": "import os\nresult = os.listdir('.')"},
            },
        )
        assert safe_r.status_code == 200
        safe_body = safe_r.json()
        assert safe_body["isError"] is True
        assert safe_body["structuredContent"] is None
        assert "SANDBOX_VIOLATION" in safe_body["content"][0]["text"]

        jail_r = await http.post(
            f"{base_url}/api/mcp/call",
            json={
                "name": "export_scene",
                "arguments": {"format": "glb", "output_name": "../escape.glb"},
            },
        )
        assert jail_r.status_code == 200
        jail_body = jail_r.json()
        assert jail_body["isError"] is True
        assert "PATH_VIOLATION" in jail_body["content"][0]["text"]

        # 4. POST /api/camera
        cam_r = await http.post(f"{base_url}/api/camera", json={"preset": "hero_wide"})
        assert cam_r.status_code == 200
        cam_body = cam_r.json()
        assert cam_body["lens_mm"] == pytest.approx(42.0)
        assert cam_body["active_camera"]

        # 5. Live Cycles CPU render (tiny 160x90, 4 samples)
        rnd_r = await http.post(
            f"{base_url}/api/render",
            json={
                "preset": "preview",
                "width": 160,
                "height": 90,
                "samples": 4,
                "glare": True,
                "denoise": True,
            },
        )
        assert rnd_r.status_code == 200, rnd_r.text
        rnd = rnd_r.json()
        assert rnd["render_id"].startswith("rnd_")
        assert rnd["image_url"].startswith("/artifacts/renders/")
        assert rnd["width"] == 160
        assert rnd["height"] == 90
        assert rnd["samples"] == 4
        assert len(rnd["sha256"]) == 64

        img_r = await http.get(f"{base_url}{rnd['image_url']}")
        assert img_r.status_code == 200
        assert img_r.headers["content-type"].startswith("image/png")
        assert hashlib.sha256(img_r.content).hexdigest() == rnd["sha256"]
        with Image.open(io.BytesIO(img_r.content)) as im:
            assert im.size == (160, 90)

        # 6. Live GLB & BLEND exports + magic bytes + SHA-256 verification
        glb_r = await http.post(f"{base_url}/api/export", json={"format": "glb"})
        assert glb_r.status_code == 200, glb_r.text
        glb = glb_r.json()
        assert glb["download_url"] == "/artifacts/neon_elements_lab.glb"
        assert glb["bytes"] > 100
        glb_dl = await http.get(f"{base_url}{glb['download_url']}")
        assert glb_dl.status_code == 200
        assert glb_dl.headers["content-type"] == "model/gltf-binary"
        assert glb_dl.content[:4] == b"glTF"
        assert hashlib.sha256(glb_dl.content).hexdigest() == glb["sha256"]

        blend_r = await http.post(f"{base_url}/api/export", json={"format": "blend"})
        assert blend_r.status_code == 200, blend_r.text
        bld = blend_r.json()
        assert bld["download_url"] == "/artifacts/neon_elements_lab.blend"
        assert bld["bytes"] > 100
        bld_dl = await http.get(f"{base_url}{bld['download_url']}")
        assert bld_dl.status_code == 200
        assert bld_dl.headers["content-type"] == "application/octet-stream"
        assert bld_dl.content[:7] == b"BLENDER" or bld_dl.content[:4] == b"\x28\xb5\x2f\xfd"
        assert hashlib.sha256(bld_dl.content).hexdigest() == bld["sha256"]

        # 7. Dynamic GET /api/scene artifact discovery (and skipping symlinks!)
        symlink_png = artifacts_dir / "renders" / "evil_symlink.png"
        symlink_png.symlink_to("/etc/passwd")
        try:
            scene_r = await http.get(f"{base_url}/api/scene")
            assert scene_r.status_code == 200
            sc = scene_r.json()
            assert sc["glb_url"] == "/artifacts/neon_elements_lab.glb"
            assert sc["blend_url"] == "/artifacts/neon_elements_lab.blend"
            render_urls = [p["url"] for p in sc["renders"]]
            assert rnd["image_url"] in render_urls
            assert all("evil_symlink.png" not in u for u in render_urls)
            matched = next(p for p in sc["renders"] if p["url"] == rnd["image_url"])
            assert matched["width"] == 160
            assert matched["height"] == 90
            assert matched["sha256"] == rnd["sha256"]
            assert matched["created_at"].endswith("Z")
        finally:
            symlink_png.unlink(missing_ok=True)

        # 8. Audit logs captured direct calls including SANDBOX_VIOLATION
        logs_r = await http.get(f"{base_url}/api/mcp/logs?limit=50")
        assert logs_r.status_code == 200
        logs = logs_r.json()
        assert any(
            e["source"] == "direct_api"
            and e["tool_name"] == "execute_blender_code"
            and e["is_error"] is True
            for e in logs
        )


# ---------------------------------------------------------------------------
# Suite 4 — Mounted `/mcp` Dual Protocol, Shared State, Audit & Strict Origin 403
# ---------------------------------------------------------------------------


async def test_mounted_mcp_dual_protocol_shared_state_audit_and_origin_403(
    attached_workbench: dict[str, Any],
) -> None:
    base_url = attached_workbench["base_url"]
    host = attached_workbench["host"]
    port = attached_workbench["port"]
    mcp_url = f"{base_url}/mcp"

    async with httpx.AsyncClient(timeout=15.0, follow_redirects=False) as http:
        # 1. Strict Origin rejection matrix on /mcp (ALL MUST be 403, NEVER 307 or 400!)
        bad_origins = [
            "https://evil.com",
            "http://localhost.evil.com",
            "http://localhost:80.evil.com",
            "http://localhost:80@evil.com",
            "http://localhost:",
            "http://localhost/path",
            "null",
        ]
        for origin in bad_origins:
            r = await http.post(
                mcp_url,
                headers={"Origin": origin, "Content-Type": "application/json"},
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
            assert r.status_code == 403, f"POST /mcp Origin={origin!r} -> {r.status_code}"

        # Trailing slash POST /mcp/ with evil Origin -> 403 (NOT 307!)
        r_slash = await http.post(
            f"{base_url}/mcp/",
            headers={"Origin": "https://evil.com", "Content-Type": "application/json"},
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        assert r_slash.status_code == 403

        # Preflight OPTIONS /mcp with evil Origin -> 403 (NOT 400!)
        r_opt_bad = await http.options(
            mcp_url,
            headers={
                "Origin": "https://evil.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert r_opt_bad.status_code == 403

        # Preflight OPTIONS /mcp with valid loopback Origin -> 200 + ACAO!
        r_opt_ok = await http.options(
            mcp_url,
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert r_opt_ok.status_code == 200
        assert r_opt_ok.headers.get("access-control-allow-origin") == "http://localhost:5173"

        # GET /mcp and DELETE /mcp with evil Origin -> 403
        assert (await http.get(mcp_url, headers={"Origin": "https://evil.com"})).status_code == 403
        assert (
            await http.delete(mcp_url, headers={"Origin": "https://evil.com"})
        ).status_code == 403

    # Duplicate Origin headers (raw TCP HTTP/1.1 to bypass client header merging) -> 403
    dup_req = (
        f"POST /mcp HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Origin: http://localhost:5173\r\n"
        f"Origin: http://localhost:5173\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: 2\r\n"
        f"Connection: close\r\n\r\n"
        f"{{}}"
    ).encode("ascii")
    dup_status, _ = _raw_http_status_and_body(host, port, dup_req)
    assert dup_status == 403

    # 2. Modern MCP 2026-07-28 client (`mode="auto"`) modifying shared live Blender state
    async with Client(mcp_url, mode="auto") as client:
        assert client.protocol_version == "2026-07-28"
        listed = await client.list_tools()
        assert len(listed.tools) == 13
        create_res = await client.call_tool(
            "create_or_update_object",
            {
                "name": "McpWireSharedCube",
                "primitive": "CUBE",
                "location": [0.2, 0.1, 0.3],
            },
        )
        assert create_res.is_error is False

    # 3. Verify REST `/api/mcp/call` sees the EXACT SAME Blender object immediately
    async with httpx.AsyncClient(timeout=15.0) as http:
        inspect_r = await http.post(
            f"{base_url}/api/mcp/call",
            json={"name": "get_object_info", "arguments": {"name": "McpWireSharedCube"}},
        )
        assert inspect_r.status_code == 200
        info = inspect_r.json()
        assert info["isError"] is False
        assert info["structuredContent"]["name"] == "McpWireSharedCube"

    # 4. Legacy MCP 2025-11-25 client (`mode="legacy"`)
    async with Client(mcp_url, mode="legacy") as client:
        assert client.protocol_version == "2025-11-25"
        health_res = await client.call_tool("blender_health", {})
        assert health_res.is_error is False
        assert health_res.structured_content["connected"] is True

    # 5. Unified audit log contains BOTH `mcp_wire` and `direct_api` entries
    async with httpx.AsyncClient(timeout=10.0) as http:
        logs = (await http.get(f"{base_url}/api/mcp/logs?limit=100")).json()
        assert any(
            e["source"] == "mcp_wire" and e["tool_name"] == "create_or_update_object"
            for e in logs
        )
        assert any(
            e["source"] == "mcp_wire" and e["tool_name"] == "blender_health"
            for e in logs
        )
        assert any(
            e["source"] == "direct_api" and e["tool_name"] == "get_object_info"
            for e in logs
        )


# ---------------------------------------------------------------------------
# Suite 5 — Jailed `/artifacts/*` Security, HTTP 206 Byte-Range & Exact MIME Map
# ---------------------------------------------------------------------------


async def test_artifacts_path_jail_traversal_symlinks_http_206_and_mimes(
    attached_workbench: dict[str, Any],
) -> None:
    base_url = attached_workbench["base_url"]
    host = attached_workbench["host"]
    port = attached_workbench["port"]
    artifacts_dir: Path = attached_workbench["artifacts_dir"]

    # Create a deterministic 4096-byte test MP4 plus escaping file & dir symlinks
    sample_mp4 = artifacts_dir / "sample_clip.mp4"
    mp4_bytes = bytes((i * 37 + 13) % 256 for i in range(4096))
    sample_mp4.write_bytes(mp4_bytes)

    escape_file = artifacts_dir / "escape_file.png"
    escape_dir = artifacts_dir / "escape_dir"
    escape_file.symlink_to("/etc/passwd")
    escape_dir.symlink_to("/etc")

    try:
        # 1. Raw unnormalized HTTP/1.1 traversal vectors -> ALL MUST be 403!
        raw_attack_paths = [
            "/artifacts/../../etc/passwd",
            "/artifacts/%2e%2e/%2e%2e/etc/passwd",
            "/artifacts/%252e%252e/%252e%252e/etc/passwd",
            "/artifacts/..%2fpyproject.toml",
            "/artifacts/..%5cpyproject.toml",
            "/artifacts/..\\pyproject.toml",
            "/artifacts/sample_clip.mp4%00.png",
            "/artifacts//etc/passwd",
            f"/artifacts//{sample_mp4.resolve()}",
        ]
        for raw_p in raw_attack_paths:
            req = (
                f"GET {raw_p} HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("latin-1")
            status, _ = _raw_http_status_and_body(host, port, req)
            assert status == 403, f"Raw path {raw_p!r} returned {status}, expected 403"

        async with httpx.AsyncClient(timeout=10.0) as http:
            # 2. Symlink escapes -> 403
            r_sym_file = await http.get(f"{base_url}/artifacts/escape_file.png")
            assert r_sym_file.status_code == 403
            r_sym_dir = await http.get(f"{base_url}/artifacts/escape_dir/passwd")
            assert r_sym_dir.status_code == 403

            # 3. Root /artifacts & /artifacts/ & missing files -> 404 (never directory listing or 500)
            assert (await http.get(f"{base_url}/artifacts")).status_code == 404
            assert (await http.get(f"{base_url}/artifacts/")).status_code == 404
            assert (await http.head(f"{base_url}/artifacts")).status_code == 404
            assert (await http.get(f"{base_url}/artifacts/missing_file.png")).status_code == 404

            # 4. Full HTTP 206 Byte-Range & HEAD verification on video/mp4
            r_full = await http.get(f"{base_url}/artifacts/sample_clip.mp4")
            assert r_full.status_code == 200
            assert r_full.headers["content-type"] == "video/mp4"
            assert r_full.headers.get("accept-ranges") == "bytes"
            assert r_full.content == mp4_bytes

            r_head = await http.head(f"{base_url}/artifacts/sample_clip.mp4")
            assert r_head.status_code == 200
            assert r_head.headers["content-type"] == "video/mp4"
            assert r_head.headers.get("accept-ranges") == "bytes"
            assert int(r_head.headers["content-length"]) == 4096
            assert r_head.content == b""

            r_part1 = await http.get(
                f"{base_url}/artifacts/sample_clip.mp4",
                headers={"Range": "bytes=0-15"},
            )
            assert r_part1.status_code == 206
            assert r_part1.headers["content-range"] == "bytes 0-15/4096"
            assert r_part1.content == mp4_bytes[0:16]

            r_part2 = await http.get(
                f"{base_url}/artifacts/sample_clip.mp4",
                headers={"Range": "bytes=100-199"},
            )
            assert r_part2.status_code == 206
            assert r_part2.headers["content-range"] == "bytes 100-199/4096"
            assert r_part2.content == mp4_bytes[100:200]

            r_suffix = await http.get(
                f"{base_url}/artifacts/sample_clip.mp4",
                headers={"Range": "bytes=-16"},
            )
            assert r_suffix.status_code == 206
            assert r_suffix.content == mp4_bytes[-16:]

            r_head_206 = await http.head(
                f"{base_url}/artifacts/sample_clip.mp4",
                headers={"Range": "bytes=0-15"},
            )
            assert r_head_206.status_code == 206
            assert r_head_206.headers["content-range"] == "bytes 0-15/4096"
            assert r_head_206.content == b""

            r_416 = await http.get(
                f"{base_url}/artifacts/sample_clip.mp4",
                headers={"Range": "bytes=99999-100000"},
            )
            assert r_416.status_code == 416
            assert r_416.headers["content-range"] == "bytes */4096"

            r_400 = await http.get(
                f"{base_url}/artifacts/sample_clip.mp4",
                headers={"Range": "bytes=not-a-valid-range"},
            )
            assert r_400.status_code == 400

            # Fallback film_url discovery when canonical mp4 absent
            sc = (await http.get(f"{base_url}/api/scene")).json()
            assert sc["film_url"] == "/artifacts/sample_clip.mp4"
    finally:
        sample_mp4.unlink(missing_ok=True)
        escape_file.unlink(missing_ok=True)
        escape_dir.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Suite 6 — Deterministic Live Single-Flight 409 Conflict, Responsive Health & WS Events
# ---------------------------------------------------------------------------


async def test_live_single_flight_409_responsive_health_and_ws_events(
    attached_workbench: dict[str, Any],
) -> None:
    base_url = attached_workbench["base_url"]
    ws_url = attached_workbench["ws_url"]

    seen_types: set[str] = set()

    async with websockets.connect(ws_url, open_timeout=10.0) as ws:
        # 1. Initial bridge_status snapshot sent immediately upon connect
        init_msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
        assert init_msg["type"] == "bridge_status"
        assert init_msg["timestamp"].endswith("Z")
        assert init_msg["payload"]["connected"] is True
        seen_types.add(init_msg["type"])

        async with httpx.AsyncClient(timeout=60.0) as http:
            # 2. Launch a real 320x180 16-sample Cycles render (~1.9s window on 2 vCPUs)
            render1_task = asyncio.create_task(
                http.post(
                    f"{base_url}/api/render",
                    json={
                        "preset": "preview",
                        "width": 320,
                        "height": 180,
                        "samples": 16,
                        "glare": True,
                        "denoise": True,
                    },
                )
            )

            # 3. Deterministic zero-sleep sync barrier: wait for render_progress phase=started
            started_render_id: str | None = None
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                raw = await asyncio.wait_for(ws.recv(), timeout=10.0)
                msg = json.loads(raw)
                assert msg["type"] in WS_EVENT_TYPES
                seen_types.add(msg["type"])
                if (
                    msg["type"] == "render_progress"
                    and msg["payload"].get("phase") == "started"
                ):
                    started_render_id = msg["payload"]["render_id"]
                    break
            assert started_render_id is not None

            # 4. Event loop & health check MUST respond immediately (< 0.5s) while rendering!
            t_h0 = time.monotonic()
            h_busy = await http.get(f"{base_url}/api/health")
            health_elapsed = time.monotonic() - t_h0
            assert h_busy.status_code == 200
            assert health_elapsed < 0.5, f"Health blocked for {health_elapsed:.2f}s during render!"
            hb = h_busy.json()
            assert hb["blender_connected"] is True
            assert isinstance(hb["active_job"], dict)
            assert hb["active_job"]["render_id"] == started_render_id

            # 5. Concurrent POST /api/render MUST immediately fail with 409 Conflict!
            r2 = await http.post(
                f"{base_url}/api/render",
                json={"preset": "preview", "width": 160, "height": 90, "samples": 4},
            )
            assert r2.status_code == 409, r2.text
            r2_json = r2.json()
            assert r2_json["error_code"] == "RENDER_IN_PROGRESS"
            assert r2_json["active_job"]["render_id"] == started_render_id

            # 6. Unified lock: concurrent POST /api/mcp/call render_preview also rejected cleanly
            r_mcp_busy = await http.post(
                f"{base_url}/api/mcp/call",
                json={
                    "name": "render_preview",
                    "arguments": {"width": 160, "height": 90, "samples": 4, "return_image": False},
                },
            )
            assert r_mcp_busy.status_code == 200
            assert r_mcp_busy.json()["isError"] is True
            assert "RENDER_IN_PROGRESS" in r_mcp_busy.json()["content"][0]["text"]

            # 7. Await Task 1 -> succeeds with genuine 320x180 PNG + SHA-256
            r1 = await render1_task
            assert r1.status_code == 200, r1.text
            r1_json = r1.json()
            assert r1_json["render_id"] == started_render_id
            assert r1_json["width"] == 320
            assert r1_json["height"] == 180
            assert len(r1_json["sha256"]) == 64

            # 8. Drain WS until render_complete arrives (also expecting mcp_call!)
            complete_msg: dict[str, Any] | None = None
            deadline2 = time.monotonic() + 10.0
            while time.monotonic() < deadline2:
                raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                msg = json.loads(raw)
                assert msg["type"] in WS_EVENT_TYPES
                seen_types.add(msg["type"])
                if (
                    msg["type"] == "render_complete"
                    and msg["payload"].get("render_id") == started_render_id
                ):
                    complete_msg = msg
                    break
            assert complete_msg is not None
            assert complete_msg["payload"]["status"] == "ok"
            assert complete_msg["payload"]["sha256"] == r1_json["sha256"]
            assert {"bridge_status", "render_progress", "render_complete", "mcp_call"} <= seen_types

            # 9. Lock released BEFORE render_complete -> immediate health idle & follow-up render 200
            h_after = (await http.get(f"{base_url}/api/health")).json()
            assert h_after["active_job"] is None

            r3 = await http.post(
                f"{base_url}/api/render",
                json={
                    "preset": "preview",
                    "width": 160,
                    "height": 90,
                    "samples": 4,
                    "glare": False,
                    "denoise": False,
                },
            )
            assert r3.status_code == 200, r3.text


# ---------------------------------------------------------------------------
# Suite 7 — WebSocket Origin 1008, Malformed/Binary/Oversized 1009 & Zero Leaks
# ---------------------------------------------------------------------------


async def test_ws_hub_origin_rejection_malformed_frames_oversized_and_zero_leaks(
    attached_workbench: dict[str, Any],
    tmp_path: Path,
) -> None:
    base_url = attached_workbench["base_url"]
    ws_url = attached_workbench["ws_url"]
    ws_hub = attached_workbench["app"].state.ws_hub

    # 1. Pre-accept Origin validation via TestClient (exact WS close code 1008)
    tc_app = create_app(
        blender_port=_unused_ephemeral_port(),
        artifacts_dir=tmp_path / "ws_tc_art",
        auto_spawn=False,
    )
    with TestClient(tc_app) as client:
        with pytest.raises(WebSocketDisconnect) as exc_bad:
            with client.websocket_connect("/ws/events", headers={"origin": "https://evil.com"}):
                pass
        assert exc_bad.value.code == 1008

        with pytest.raises(WebSocketDisconnect) as exc_null:
            with client.websocket_connect("/ws/events", headers={"origin": "null"}):
                pass
        assert exc_null.value.code == 1008

    # 2. Live Uvicorn rejects evil Origin during WS handshake
    with pytest.raises(websockets.exceptions.InvalidStatus) as exc_ws:
        async with websockets.connect(ws_url, origin="https://evil.com", open_timeout=5.0):
            pass
    assert exc_ws.value.response.status_code == 403

    # 3. Malformed JSON text & binary frames absorbed cleanly without breaking broadcasts
    async with websockets.connect(ws_url, origin="http://localhost:5173", open_timeout=5.0) as ws:
        init = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
        assert init["type"] == "bridge_status"

        await ws.send("{malformed json!!!")
        await ws.send("plain non-json text")
        await ws.send(b"\x00\xff\xfe\x01binary-garbage")

        # Trigger a real camera update -> MUST still receive valid scene_updated & mcp_call!
        async with httpx.AsyncClient(timeout=10.0) as http:
            cam_r = await http.post(f"{base_url}/api/camera", json={"preset": "overhead"})
            assert cam_r.status_code == 200

        received_types: set[str] = set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not ({"mcp_call", "scene_updated"} <= received_types):
            msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
            assert set(msg.keys()) == {"type", "timestamp", "payload"}
            assert msg["type"] in WS_EVENT_TYPES
            received_types.add(msg["type"])
        assert {"mcp_call", "scene_updated"} <= received_types

    # 4. Oversized frame (> 64 KiB) cleanly closed with code 1009 (Message Too Big)
    async with websockets.connect(ws_url, open_timeout=5.0) as ws:
        _ = await asyncio.wait_for(ws.recv(), timeout=5.0)
        await ws.send("X" * 70_000)
        with pytest.raises(websockets.exceptions.ConnectionClosed) as exc_big:
            await asyncio.wait_for(ws.recv(), timeout=5.0)
        assert exc_big.value.rcvd is not None
        assert exc_big.value.rcvd.code == 1009

    # 5. Zero leaked subscribers after disconnect
    deadline_clean = time.monotonic() + 3.0
    while time.monotonic() < deadline_clean and ws_hub.active_count != 0:
        await asyncio.sleep(0.05)
    assert ws_hub.active_count == 0


# ---------------------------------------------------------------------------
# Suite 8 — Fast Deterministic 10-Way Concurrency Storm & Error-Recovery Lock Release
# ---------------------------------------------------------------------------


async def test_single_flight_10_way_storm_and_error_recovery_lock_release(
    tmp_path: Path,
) -> None:
    artifacts_dir = tmp_path / "storm_artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(
        blender_port=_unused_ephemeral_port(),
        artifacts_dir=artifacts_dir,
        auto_spawn=False,
    )

    entered = asyncio.Event()
    release = asyncio.Event()
    fail_mode = {"should_fail": False}
    call_count = {"n": 0}

    async def _gated_call_tool_direct(
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        assert name in ("render_preview", "render_final")
        call_count["n"] += 1
        entered.set()
        await release.wait()
        if fail_mode["should_fail"]:
            return {
                "isError": True,
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {"error_code": "EXECUTION_ERROR", "message": "synthetic boom"}
                        ),
                    }
                ],
                "structuredContent": None,
                "duration_ms": 5,
            }
        return {
            "isError": False,
            "content": [{"type": "text", "text": "{}"}],
            "structuredContent": {
                "relative_path": "renders/storm_ok.png",
                "camera": "hero_wide",
                "width": 160,
                "height": 90,
                "samples": 4,
                "sha256": "a" * 64,
                "duration_ms": 7,
                "engine": "CYCLES",
                "bytes": 123,
            },
            "duration_ms": 7,
        }

    # Replace only call_tool_direct on this isolated in-process app to deterministically
    # synchronize 10 simultaneous HTTP coroutines on an asyncio.Event barrier.
    app.state.mcp_app.call_tool_direct = _gated_call_tool_direct  # type: ignore[method-assign]

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
            # 1. Fire 10 simultaneous POST /api/render calls
            tasks = [
                asyncio.create_task(
                    http.post(
                        "/api/render",
                        json={"preset": "preview", "width": 160, "height": 90, "samples": 4},
                    )
                )
                for _ in range(10)
            ]
            await asyncio.wait_for(entered.wait(), timeout=2.0)
            # Yield briefly so the other 9 coroutines hit the atomic lock and return 409
            await asyncio.sleep(0.05)
            release.set()

            responses = await asyncio.gather(*tasks)
            statuses = [r.status_code for r in responses]
            assert statuses.count(200) == 1
            assert statuses.count(409) == 9
            assert call_count["n"] == 1
            assert app.state.supervisor.active_job is None

            # 2. Error-recovery lock release: failing render MUST return 500 and free lock!
            entered.clear()
            release.clear()
            fail_mode["should_fail"] = True
            t_fail = asyncio.create_task(
                http.post(
                    "/api/render",
                    json={"preset": "preview", "width": 160, "height": 90, "samples": 4},
                )
            )
            await asyncio.wait_for(entered.wait(), timeout=2.0)
            release.set()
            r_fail = await t_fail
            assert r_fail.status_code == 500
            assert r_fail.json()["error_code"] == "EXECUTION_ERROR"
            assert app.state.supervisor.active_job is None

            # 3. Very next render immediately succeeds!
            fail_mode["should_fail"] = False
            r_next = await http.post(
                "/api/render",
                json={"preset": "preview", "width": 160, "height": 90, "samples": 4},
            )
            assert r_next.status_code == 200
            assert app.state.supervisor.active_job is None


# ---------------------------------------------------------------------------
# Suite 9 — External Daemon Survives Workbench Shutdown
# ---------------------------------------------------------------------------


async def test_external_daemon_survives_workbench_shutdown(
    external_blender: dict[str, Any],
    tmp_path: Path,
) -> None:
    app = create_app(
        blender_host=external_blender["host"],
        blender_port=external_blender["port"],
        artifacts_dir=tmp_path / "attach_survive_art",
        auto_spawn=True,
    )
    srv = _ThreadedUvicorn(app)
    srv.start()
    try:
        async with httpx.AsyncClient(timeout=10.0) as http:
            h = (await http.get(f"{srv.base_url}/api/health")).json()
            assert h["blender_connected"] is True
            assert h["daemon_pid"] is None
            assert app.state.supervisor.managed is False
    finally:
        srv.stop()

    # External Blender daemon MUST still be running and answering pings!
    ext_proc: subprocess.Popen[str] = external_blender["proc"]
    assert ext_proc.poll() is None
    ping = BlenderBridgeClient("127.0.0.1", external_blender["port"], timeout_sec=5.0).ping()
    assert ping["pong"] is True


# ---------------------------------------------------------------------------
# Suite 10 — Managed Auto-Spawn (`blender_port=0`) & Zero-Orphan Teardown
# ---------------------------------------------------------------------------


async def test_managed_auto_spawn_and_zero_orphan_teardown(tmp_path: Path) -> None:
    managed_art = tmp_path / "managed_artifacts"
    managed_art.mkdir(parents=True, exist_ok=True)
    app = create_app(
        blender_host="127.0.0.1",
        blender_port=0,  # OS-assigned ephemeral bridge port!
        artifacts_dir=managed_art,
        auto_spawn=True,
        startup_timeout_sec=35.0,
    )
    srv = _ThreadedUvicorn(app)
    srv.start(timeout_sec=40.0)
    daemon_pid: int | None = None
    try:
        async with httpx.AsyncClient(timeout=30.0) as http:
            h_r = await http.get(f"{srv.base_url}/api/health")
            assert h_r.status_code == 200
            h = h_r.json()
            assert h["blender_connected"] is True
            assert h["blender_version"].startswith("5.2.")
            assert h["oidn_available"] is True
            assert isinstance(h["daemon_pid"], int) and h["daemon_pid"] > 0
            assert app.state.supervisor.managed is True
            daemon_pid = h["daemon_pid"]

            # Confirm OS process exists right now
            os.kill(daemon_pid, 0)

            # Perform real live camera + GLB export against managed daemon
            cam_r = await http.post(f"{srv.base_url}/api/camera", json={"preset": "hero_wide"})
            assert cam_r.status_code == 200
            exp_r = await http.post(f"{srv.base_url}/api/export", json={"format": "glb"})
            assert exp_r.status_code == 200
            assert (managed_art / "neon_elements_lab.glb").is_file()
    finally:
        srv.stop()

    assert daemon_pid is not None
    # Verify spawned Blender process completely exited AND was reaped (zero orphan/zombie!)
    deadline = time.monotonic() + 3.0
    exited = False
    while time.monotonic() < deadline:
        try:
            os.kill(daemon_pid, 0)
        except ProcessLookupError:
            exited = True
            break
        time.sleep(0.05)
    assert exited, f"Managed Blender daemon PID {daemon_pid} lingered after workbench shutdown!"


# ---------------------------------------------------------------------------
# Suite 11 — Auto-Spawn Disabled (`auto_spawn=False`) Degraded Mode
# ---------------------------------------------------------------------------


async def test_auto_spawn_disabled_degraded_mode(tmp_path: Path) -> None:
    closed_port = _unused_ephemeral_port()
    app = create_app(
        blender_host="127.0.0.1",
        blender_port=closed_port,
        artifacts_dir=tmp_path / "degraded_art",
        auto_spawn=False,
    )
    srv = _ThreadedUvicorn(app)
    srv.start()
    try:
        async with httpx.AsyncClient(timeout=10.0) as http:
            h_r = await http.get(f"{srv.base_url}/api/health")
            assert h_r.status_code == 200
            h = h_r.json()
            assert h["status"] == "ok"
            assert h["blender_connected"] is False
            assert h["daemon_pid"] is None
            assert h["active_job"] is None

            tools_r = await http.get(f"{srv.base_url}/api/mcp/tools")
            assert tools_r.status_code == 200
            assert len(tools_r.json()) == 13

            rnd_r = await http.post(
                f"{srv.base_url}/api/render",
                json={"preset": "preview", "width": 160, "height": 90, "samples": 4},
            )
            assert rnd_r.status_code == 503
            assert rnd_r.json()["error_code"] == "BRIDGE_UNAVAILABLE"
    finally:
        srv.stop()


# ---------------------------------------------------------------------------
# Suite 12 — Static UI (`web/dist/`) Absent (404, Never 500) & Present (Jailed)
# ---------------------------------------------------------------------------


async def test_static_ui_absent_and_present_with_path_jail(
    attached_workbench: dict[str, Any],
    tmp_path: Path,
) -> None:
    # Part A: Absent `web/dist/` returns clean 404 (never 500)
    absent_url = attached_workbench["base_url"]
    async with httpx.AsyncClient(timeout=10.0) as http:
        assert (await http.get(f"{absent_url}/")).status_code == 404
        assert (await http.get(f"{absent_url}/assets/app.js")).status_code == 404
        assert (await http.head(f"{absent_url}/")).status_code == 404

    # Part B: Temporary built `web/dist/` serves index.html & JS with strict jail + no shadowing
    dist_dir = tmp_path / "fake_dist"
    assets_dir = dist_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    (dist_dir / "index.html").write_text("<!doctype html><title>Lab</title>", encoding="utf-8")
    (assets_dir / "app.js").write_text("console.log('neon');", encoding="utf-8")
    (assets_dir / "leak.txt").symlink_to("/etc/passwd")

    app = create_app(
        blender_port=_unused_ephemeral_port(),
        artifacts_dir=tmp_path / "static_art",
        auto_spawn=False,
        web_dist_dir=dist_dir,
    )
    srv = _ThreadedUvicorn(app)
    srv.start()
    try:
        async with httpx.AsyncClient(timeout=10.0) as http:
            r_idx = await http.get(f"{srv.base_url}/")
            assert r_idx.status_code == 200
            assert "text/html" in r_idx.headers["content-type"]
            assert "<title>Lab</title>" in r_idx.text

            r_head = await http.head(f"{srv.base_url}/")
            assert r_head.status_code == 200
            assert r_head.content == b""

            r_js = await http.get(f"{srv.base_url}/assets/app.js")
            assert r_js.status_code == 200
            assert "text/javascript" in r_js.headers["content-type"]
            assert "console.log('neon');" in r_js.text

            r_missing = await http.get(f"{srv.base_url}/assets/nonexistent.js")
            assert r_missing.status_code == 404

            r_symlink = await http.get(f"{srv.base_url}/assets/leak.txt")
            assert r_symlink.status_code == 403

            # Reserved API namespaces MUST NOT be shadowed!
            assert (await http.get(f"{srv.base_url}/api/render")).status_code == 405
            assert (await http.get(f"{srv.base_url}/api/health")).status_code == 200

        # Traversal on static route via raw unnormalized HTTP/1.1 -> 403
        raw_req = (
            f"GET /assets/%2e%2e/%2e%2e/etc/passwd HTTP/1.1\r\n"
            f"Host: {srv.host}:{srv.port}\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        st, _ = _raw_http_status_and_body(srv.host, srv.port, raw_req)
        assert st == 403
    finally:
        srv.stop()


# ---------------------------------------------------------------------------
# Suite 13 — WS Slow-Consumer Eviction, Oversized Binary (1009) & Duplicate WS Origin
# ---------------------------------------------------------------------------


async def test_ws_hub_slow_consumer_eviction_oversized_binary_and_duplicate_origin(
    attached_workbench: dict[str, Any],
) -> None:
    ws_url = attached_workbench["ws_url"]
    host = attached_workbench["host"]
    port = attached_workbench["port"]
    ws_hub_live = attached_workbench["app"].state.ws_hub

    # 1. Oversized BINARY frame (> 64 KiB) cleanly closed with code 1009
    async with websockets.connect(ws_url, open_timeout=5.0) as ws:
        _ = await asyncio.wait_for(ws.recv(), timeout=5.0)
        await ws.send(b"B" * 70_000)
        with pytest.raises(websockets.exceptions.ConnectionClosed) as exc_bin:
            await asyncio.wait_for(ws.recv(), timeout=5.0)
        assert exc_bin.value.rcvd is not None
        assert exc_bin.value.rcvd.code == 1009

    # 2. Duplicate Origin headers on WS handshake -> rejected at transport/ASGI (400 or 403, never 101!)
    dup_ws_req = (
        f"GET /ws/events HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Upgrade: websocket\r\n"
        f"Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
        f"Sec-WebSocket-Version: 13\r\n"
        f"Origin: http://localhost:5173\r\n"
        f"Origin: http://localhost:5173\r\n\r\n"
    ).encode("ascii")
    dup_ws_status, _ = _raw_http_status_and_body(host, port, dup_ws_req)
    assert dup_ws_status in (400, 403)

    # Ensure live hub has zero leaked subscribers
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and ws_hub_live.active_count != 0:
        await asyncio.sleep(0.05)
    assert ws_hub_live.active_count == 0

    # 3. Deterministic duplicate-Origin 1008 & slow-consumer eviction on isolated EventHub
    class _FakeWS:
        def __init__(
            self,
            *,
            stall: bool = False,
            raw_headers: list[tuple[bytes, bytes]] | None = None,
        ) -> None:
            self.headers = Headers(raw=raw_headers or [])
            self.client_state = WebSocketState.CONNECTING
            self.application_state = WebSocketState.CONNECTING
            self.sent: list[str] = []
            self.closed_code: int | None = None
            self._stall = stall
            self._gate = asyncio.Event()
            self.first_send_entered = asyncio.Event()

        async def accept(self) -> None:
            self.client_state = WebSocketState.CONNECTED
            self.application_state = WebSocketState.CONNECTED

        async def send_text(self, data: str) -> None:
            if self._stall:
                self.first_send_entered.set()
                await self._gate.wait()
            self.sent.append(data)

        async def close(self, code: int = 1000, reason: str = "") -> None:
            self.closed_code = code
            self.client_state = WebSocketState.DISCONNECTED
            self.application_state = WebSocketState.DISCONNECTED
            self._gate.set()

    hub = EventHub(queue_size=2, max_consecutive_drops=3, send_timeout_sec=2.0)

    # Explicit EventHub duplicate Origin rejection -> WS close code 1008
    dup_origin_ws = _FakeWS(
        raw_headers=[
            (b"origin", b"http://localhost:5173"),
            (b"origin", b"http://localhost:5173"),
        ]
    )
    assert await hub.connect(dup_origin_ws) is None  # type: ignore[arg-type]
    assert dup_origin_ws.closed_code == 1008
    assert hub.active_count == 0

    slow_ws = _FakeWS(stall=True)
    fast_ws = _FakeWS(stall=False)

    sub_slow = await hub.connect(slow_ws)  # type: ignore[arg-type]
    sub_fast = await hub.connect(fast_ws)  # type: ignore[arg-type]
    assert sub_slow is not None and sub_fast is not None
    assert hub.active_count == 2

    # Trigger initial send so slow_ws's writer task stalls mid-send
    await hub.broadcast("bridge_status", {"seq": 0})
    await asyncio.wait_for(slow_ws.first_send_entered.wait(), timeout=2.0)

    # Burst 8 broadcasts across ticks: broadcast() MUST NOT block, slow_ws MUST be evicted, fast_ws gets all!
    t0 = time.monotonic()
    for i in range(1, 9):
        await hub.broadcast("scene_updated", {"seq": i})
        await asyncio.sleep(0)
    assert time.monotonic() - t0 < 0.25

    await asyncio.sleep(0.05)
    assert slow_ws.closed_code == 1008
    assert fast_ws.closed_code is None
    assert hub.active_count == 1
    assert len(fast_ws.sent) == 9
    await hub.close_all()
    assert hub.active_count == 0


# ---------------------------------------------------------------------------
# Suite 14 — Post-M3 Build & Station Patch State Propagation & Partial PATCH Defaults
# ---------------------------------------------------------------------------


async def test_post_m3_scene_build_and_station_patch_state_propagation(
    tmp_path: Path,
) -> None:
    artifacts_dir = tmp_path / "post_m3_art"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(
        blender_port=_unused_ephemeral_port(),
        artifacts_dir=artifacts_dir,
        auto_spawn=False,
    )

    recorded_calls: list[tuple[str, dict[str, Any]]] = []

    async def _sim_m3_call_tool_direct(
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        args = dict(arguments or {})
        recorded_calls.append((name, args))
        if name == "build_elements_lab":
            return {
                "isError": False,
                "content": [{"type": "text", "text": "{}"}],
                "structuredContent": {"preset": args.get("preset"), "object_count": 42},
                "duration_ms": 12,
            }
        if name == "configure_element_station":
            return {
                "isError": False,
                "content": [{"type": "text", "text": "{}"}],
                "structuredContent": dict(args),
                "duration_ms": 4,
            }
        if name == "export_scene":
            out_file = artifacts_dir / str(args.get("output_name", "neon_elements_lab.glb"))
            out_file.write_bytes(b"glTF" + b"\x00" * 64)
            return {
                "isError": False,
                "content": [{"type": "text", "text": "{}"}],
                "structuredContent": {
                    "format": "glb",
                    "relative_path": out_file.name,
                    "bytes": 68,
                    "sha256": hashlib.sha256(out_file.read_bytes()).hexdigest(),
                    "object_count": 42,
                },
                "duration_ms": 8,
            }
        raise AssertionError(f"Unexpected tool call: {name}")

    app.state.mcp_app.call_tool_direct = _sim_m3_call_tool_direct  # type: ignore[method-assign]

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
            # 1. Build with triptych_unlit_neon preset + export_glb=True
            r_build = await http.post(
                "/api/scene/build",
                json={"preset": "triptych_unlit_neon", "export_glb": True},
            )
            assert r_build.status_code == 200, r_build.text
            b = r_build.json()
            assert b["built"] is True
            assert b["glb_url"] == "/artifacts/neon_elements_lab.glb"
            assert b["stations"]["neon"]["enabled"] is False
            assert b["stations"]["argon"]["enabled"] is True

            # 2. PATCH neon enabled=True, intensity=1.8, voltage_kv=6.0, refresh_glb=True
            r_p1 = await http.patch(
                "/api/stations/neon",
                json={"enabled": True, "intensity": 1.8, "voltage_kv": 6.0, "refresh_glb": True},
            )
            assert r_p1.status_code == 200, r_p1.text
            p1 = r_p1.json()
            assert p1["station"]["enabled"] is True
            assert p1["station"]["intensity"] == pytest.approx(1.8)
            assert p1["station"]["voltage_kv"] == pytest.approx(6.0)
            assert p1["glb_url"] == "/artifacts/neon_elements_lab.glb"

            # 3. Partial PATCH omitting `enabled` preserves tracked `enabled=True` & `voltage_kv=6.0`
            r_p2 = await http.patch("/api/stations/neon", json={"intensity": 2.2})
            assert r_p2.status_code == 200, r_p2.text
            last_name, last_args = recorded_calls[-1]
            assert last_name == "configure_element_station"
            assert last_args["enabled"] is True
            assert last_args["intensity"] == pytest.approx(2.2)
            assert last_args["voltage_kv"] == pytest.approx(6.0)

            # 4. GET /api/scene reflects built=True, glb_url, and updated neon state
            sc = (await http.get("/api/scene")).json()
            assert sc["built"] is True
            assert sc["glb_url"] == "/artifacts/neon_elements_lab.glb"
            assert sc["stations"]["neon"]["enabled"] is True
            assert sc["stations"]["neon"]["intensity"] == pytest.approx(2.2)


# ---------------------------------------------------------------------------
# Suite 15 — Security Fail-Closed on Loose Token File Permissions
# ---------------------------------------------------------------------------


def test_token_file_bad_permissions_fails_closed(tmp_path: Path) -> None:
    bad_tok = tmp_path / "loose_token.txt"
    bad_tok.write_text("super-secret-token\n", encoding="utf-8")
    bad_tok.chmod(0o644)  # Group/world readable -> MUST fail closed!

    with pytest.raises(PermissionError):
        create_app(
            blender_port=_unused_ephemeral_port(),
            artifacts_dir=tmp_path / "tok_art",
            auto_spawn=False,
            auth_token_file=bad_tok,
        )


# ---------------------------------------------------------------------------
# Suite 16 — Iteration 2 Concurrency, Cancellation & Lifecycle Regression Tests
# ---------------------------------------------------------------------------


async def test_managed_spawn_cancellation_reaps_child_and_cleans_lifespan(
    tmp_path: Path,
) -> None:
    pid_file = tmp_path / "dummy_child.pid"
    ready_path_file = tmp_path / "dummy_ready_path.txt"
    fake_blender = tmp_path / "fake_blender.py"
    fake_blender.write_text(
        f"#!{sys.executable}\n"
        "import os, pathlib, sys, time\n"
        "args = sys.argv[1:]\n"
        "ready_path = ''\n"
        "for i, a in enumerate(args):\n"
        "    if a == '--ready-file' and i + 1 < len(args):\n"
        "        ready_path = args[i + 1]\n"
        f"p_tmp = pathlib.Path({str(pid_file)!r} + '.tmp')\n"
        "p_tmp.write_text(str(os.getpid()), encoding='utf-8')\n"
        f"p_tmp.replace({str(pid_file)!r})\n"
        f"r_tmp = pathlib.Path({str(ready_path_file)!r} + '.tmp')\n"
        "r_tmp.write_text(ready_path, encoding='utf-8')\n"
        f"r_tmp.replace({str(ready_path_file)!r})\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    fake_blender.chmod(0o755)

    cfg = ServerConfig.from_env(
        blender_host="127.0.0.1",
        blender_port=0,
        blender_bin=str(fake_blender),
        artifacts_dir=tmp_path / "cancel_spawn_art",
        cli_fallback=False,
        auth_token=None,
        auth_token_file=None,
    )
    app = create_app(config=cfg, auto_spawn=True, startup_timeout_sec=15.0)
    assert len(app.state.mcp_app.audit._listeners) == 1

    lifespan_cm = app.router.lifespan_context(app)
    enter_task = asyncio.create_task(lifespan_cm.__aenter__())

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if pid_file.is_file() and ready_path_file.is_file():
            break
        await asyncio.sleep(0.02)
    assert pid_file.is_file() and ready_path_file.is_file(), "Dummy child did not start in time"

    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    ready_dir = Path(ready_path_file.read_text(encoding="utf-8").strip()).parent
    assert ready_dir.is_dir()
    # Child is confirmed live before cancellation
    os.kill(child_pid, 0)

    enter_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await enter_task

    # Child MUST be completely dead & reaped, tmpdir cleaned, and audit listener unsubscribed!
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)
    assert not ready_dir.exists()
    assert app.state.supervisor.managed is False
    assert app.state.supervisor._proc is None
    assert len(app.state.mcp_app.audit._listeners) == 0

    # Non-cancellation startup failure MUST also invoke lifespan cleanup (unsub_audit)
    bad_cfg = ServerConfig.from_env(
        blender_host="127.0.0.1",
        blender_port=0,
        blender_bin=str(tmp_path / "nonexistent_blender_bin"),
        artifacts_dir=tmp_path / "fail_spawn_art",
        cli_fallback=False,
        auth_token=None,
        auth_token_file=None,
    )
    bad_app = create_app(config=bad_cfg, auto_spawn=True, startup_timeout_sec=5.0)
    assert len(bad_app.state.mcp_app.audit._listeners) == 1
    with pytest.raises(SupervisorStartupError):
        async with bad_app.router.lifespan_context(bad_app):
            pass
    assert len(bad_app.state.mcp_app.audit._listeners) == 0


async def test_render_cancellation_before_bridge_does_not_wedge_single_flight_lock(
    tmp_path: Path,
) -> None:
    app = create_app(
        blender_port=_unused_ephemeral_port(),
        artifacts_dir=tmp_path / "cancel_render_art",
        auto_spawn=False,
    )
    sup = app.state.supervisor
    ws_hub = app.state.ws_hub

    async with app.router.lifespan_context(app):
        orig_broadcast = ws_hub.broadcast
        completed_events: list[dict[str, Any]] = []
        cancel_on_progress = {"enabled": True}

        async def _intercept_broadcast(event_type: str, payload: dict[str, Any]) -> int:
            if event_type == "render_progress" and cancel_on_progress["enabled"]:
                raise asyncio.CancelledError()
            if event_type == "render_complete":
                completed_events.append(dict(payload))
            return await orig_broadcast(event_type, payload)  # type: ignore[arg-type]

        ws_hub.broadcast = _intercept_broadcast  # type: ignore[method-assign]

        # Part A: Cancel execute_render() during initial render_progress broadcast
        with pytest.raises(asyncio.CancelledError):
            await sup.execute_render(
                RenderRequest(preset="preview", width=160, height=90, samples=4)
            )
        assert sup.active_job is None
        assert _IN_SUPERVISED_RENDER.get() is False
        assert _IN_SUPERVISED_REST.get() is False
        assert not [t for t in asyncio.all_tasks() if t.get_name().startswith("render-hb-")]
        assert completed_events and completed_events[-1]["error_code"] == "CANCELLED"
        assert completed_events[-1]["status"] == "error"

        # Part B: Cancel _run_unwrapped_render_command() during initial render_progress broadcast
        with pytest.raises(asyncio.CancelledError):
            await sup._bridge.async_call_command(
                "render_preview",
                {"width": 160, "height": 90, "samples": 4},
            )
        assert sup.active_job is None
        assert not [t for t in asyncio.all_tasks() if t.get_name().startswith("render-hb-")]
        assert len(completed_events) == 2
        assert completed_events[-1]["error_code"] == "CANCELLED"

        # Part C: Cancel mid-render AFTER heartbeat task is spawned -> heartbeat cleaned & lock freed
        cancel_on_progress["enabled"] = False
        in_bridge = asyncio.Event()
        never_finish = asyncio.Event()

        async def _blocking_tool(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
            in_bridge.set()
            await never_finish.wait()
            return {"isError": False, "content": [], "structuredContent": {}, "duration_ms": 1}

        app.state.mcp_app.call_tool_direct = _blocking_tool  # type: ignore[method-assign]
        t_mid = asyncio.create_task(
            sup.execute_render(RenderRequest(preset="preview", width=160, height=90, samples=4))
        )
        await asyncio.wait_for(in_bridge.wait(), timeout=2.0)
        assert sup.active_job is not None
        t_mid.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_mid
        assert sup.active_job is None
        assert not [t for t in asyncio.all_tasks() if t.get_name().startswith("render-hb-")]
        assert completed_events[-1]["error_code"] == "CANCELLED"

        # Part D: Subsequent render immediately succeeds (lock NOT wedged!)
        async def _ok_tool(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
            return {
                "isError": False,
                "content": [{"type": "text", "text": "{}"}],
                "structuredContent": {
                    "relative_path": "renders/recovered.png",
                    "camera": "hero_wide",
                    "width": 160,
                    "height": 90,
                    "samples": 4,
                    "sha256": "b" * 64,
                    "duration_ms": 3,
                },
                "duration_ms": 3,
            }

        app.state.mcp_app.call_tool_direct = _ok_tool  # type: ignore[method-assign]
        rid, res = await sup.execute_render(
            RenderRequest(preset="preview", width=160, height=90, samples=4)
        )
        assert rid.startswith("rnd_")
        assert res["isError"] is False
        assert sup.active_job is None


async def test_health_ping_timeout_race_during_render_and_busy_crash_event(
    tmp_path: Path,
) -> None:
    app = create_app(
        blender_port=_unused_ephemeral_port(),
        artifacts_dir=tmp_path / "health_race_art",
        auto_spawn=False,
    )
    sup = app.state.supervisor
    ws_hub = app.state.ws_hub

    async with app.router.lifespan_context(app):
        bridge_events: list[dict[str, Any]] = []
        orig_broadcast = ws_hub.broadcast

        async def _capture_broadcast(event_type: str, payload: dict[str, Any]) -> int:
            if event_type == "bridge_status":
                bridge_events.append(dict(payload))
            return await orig_broadcast(event_type, payload)  # type: ignore[arg-type]

        ws_hub.broadcast = _capture_broadcast  # type: ignore[method-assign]

        # Part A: Idle-to-busy ping timeout race MUST NOT clobber connected=False or emit disconnected
        sup._connected = True
        sup._managed = False
        sup._bound_port = 9876
        sup._cached_health = {"blender_version": "5.2.5", "oidn_available": True}

        ping_entered = asyncio.Event()
        release_ping = asyncio.Event()

        async def _timeout_ping(*, timeout_sec: float = 2.0) -> dict[str, Any]:
            ping_entered.set()
            await release_ping.wait()
            raise BridgeTimeoutError("Timed out while Blender main thread started rendering")

        sup._bridge.async_raw_ping = _timeout_ping  # type: ignore[method-assign]

        health_task = asyncio.create_task(sup.get_health())
        await asyncio.wait_for(ping_entered.wait(), timeout=2.0)

        # Render starts while idle ping is in flight
        sup._active_job = {"render_id": "rnd_inflight"}
        sup._bridge_busy = True
        release_ping.set()

        h_race = await health_task
        assert h_race["blender_connected"] is True
        assert sup.connected is True
        assert bridge_events == []

        # Subsequent busy poll still reports connected=True
        h_busy = await sup.get_health()
        assert h_busy["blender_connected"] is True

        # Bool PID in pong must NOT be accepted as daemon_pid
        sup._active_job = None
        sup._bridge_busy = False

        async def _bool_pid_pong(*, timeout_sec: float = 2.0) -> dict[str, Any]:
            return {"pong": True, "blender_version": "5.2.5", "pid": True}

        sup._bridge.async_raw_ping = _bool_pid_pong  # type: ignore[method-assign]
        h_bool = await sup.get_health()
        assert h_bool["blender_connected"] is True
        assert h_bool["daemon_pid"] is None

        # Part B: Managed crash detected on busy get_health() emits bridge_status("crashed") ONCE
        exited_proc = subprocess.Popen(
            [sys.executable, "-c", "import sys; sys.exit(1)"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        exited_proc.wait(timeout=5.0)
        assert exited_proc.poll() == 1

        bridge_events.clear()
        sup._managed = True
        sup._proc = exited_proc
        sup._connected = True
        sup._fault_error = None
        sup._active_job = {"render_id": "rnd_crash"}
        sup._bridge_busy = True

        h_crash1 = await sup.get_health()
        assert h_crash1["status"] == "degraded"
        assert h_crash1["blender_connected"] is False
        assert [e["mode"] for e in bridge_events] == ["crashed"]

        # Subsequent busy poll, connection-lost hook, and idle poll MUST NOT duplicate or overwrite
        h_crash2 = await sup.get_health()
        assert h_crash2["status"] == "degraded"
        assert h_crash2["blender_connected"] is False
        await sup._handle_connection_lost("EOF after crash")
        sup._active_job = None
        sup._bridge_busy = False
        h_crash3 = await sup.get_health()
        assert h_crash3["status"] == "degraded"
        assert h_crash3["blender_connected"] is False
        assert [e["mode"] for e in bridge_events] == ["crashed"]

        # Clear synthetic _proc before lifespan stop() so stop() doesn't re-signal exited_proc
        sup._proc = None
        sup._managed = False

        # Part C: Late pong returning after stop() MUST NOT flip connected=True
        ping2_entered = asyncio.Event()
        release_ping2 = asyncio.Event()

        async def _late_pong(*, timeout_sec: float = 2.0) -> dict[str, Any]:
            ping2_entered.set()
            await release_ping2.wait()
            return {"pong": True, "blender_version": "5.2.5"}

        sup._bridge.async_raw_ping = _late_pong  # type: ignore[method-assign]
        t_late = asyncio.create_task(sup.get_health())
        await asyncio.wait_for(ping2_entered.wait(), timeout=2.0)
        await sup.stop()
        release_ping2.set()
        h_late = await t_late
        assert h_late["blender_connected"] is False
        assert sup.connected is False


async def test_ws_hub_concurrent_connect_respects_max_subscribers_and_bounded_close() -> None:
    class _SlowAcceptWS:
        def __init__(
            self,
            *,
            accept_gate: asyncio.Event | None = None,
            hang_close: bool = False,
            stall_send: bool = False,
            fail_accept: bool = False,
        ) -> None:
            self.headers = Headers(raw=[])
            self.client_state = WebSocketState.CONNECTING
            self.application_state = WebSocketState.CONNECTING
            self.closed_code: int | None = None
            self._accept_gate = accept_gate
            self._hang_close = hang_close
            self._stall_send = stall_send
            self._fail_accept = fail_accept
            self._send_gate = asyncio.Event()
            self.send_entered = asyncio.Event()
            self.in_send = False
            self.close_raced_with_send = False

        async def accept(self) -> None:
            if self._accept_gate is not None:
                await self._accept_gate.wait()
            if self._fail_accept:
                raise RuntimeError("accept failed")
            self.client_state = WebSocketState.CONNECTED
            self.application_state = WebSocketState.CONNECTED

        async def send_text(self, data: str) -> None:
            self.in_send = True
            try:
                if self._stall_send:
                    self.send_entered.set()
                    await self._send_gate.wait()
            finally:
                self.in_send = False

        async def close(self, code: int = 1000, reason: str = "") -> None:
            if self.in_send:
                self.close_raced_with_send = True
            if self._hang_close:
                await asyncio.Event().wait()
            self.closed_code = code
            self.client_state = WebSocketState.DISCONNECTED
            self.application_state = WebSocketState.DISCONNECTED

    # 1. Concurrent handshakes MUST strictly obey max_subscribers=2 (zero TOCTOU bypass)
    hub = EventHub(max_subscribers=2, close_timeout_sec=0.15)
    gate = asyncio.Event()
    sockets = [_SlowAcceptWS(accept_gate=gate) for _ in range(5)]

    connect_tasks = [asyncio.create_task(hub.connect(ws)) for ws in sockets]  # type: ignore[arg-type]
    await asyncio.sleep(0.02)
    assert hub._pending_connects == 2
    gate.set()

    subs = await asyncio.gather(*connect_tasks)
    accepted = [s for s in subs if s is not None]
    rejected_ws = [ws for ws, s in zip(sockets, subs, strict=True) if s is None]
    assert len(accepted) == 2
    assert len(rejected_ws) == 3
    assert all(ws.closed_code == 1013 for ws in rejected_ws)
    assert hub.active_count == 2
    assert hub._pending_connects == 0
    await hub.close_all()
    assert hub.active_count == 0

    # Failed accept() must release its pending slot cleanly
    fail_ws = _SlowAcceptWS(fail_accept=True)
    with pytest.raises(RuntimeError, match="accept failed"):
        await hub.connect(fail_ws)  # type: ignore[arg-type]
    assert hub._pending_connects == 0
    assert hub.active_count == 0

    # 2. Stalled websocket.close() MUST NOT hang close_all() (bounded timeout)
    hung_ws = _SlowAcceptWS(hang_close=True)
    sub_hung = await hub.connect(hung_ws)  # type: ignore[arg-type]
    assert sub_hung is not None
    t0 = time.monotonic()
    await hub.close_all()
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0, f"close_all() hung for {elapsed:.2f}s on stalled close()"
    assert hub.active_count == 0

    # 3. Slow-consumer eviction cancels & awaits writer_task BEFORE calling close() (zero race)
    hub2 = EventHub(queue_size=2, max_consecutive_drops=2, close_timeout_sec=0.5)
    slow_ws = _SlowAcceptWS(stall_send=True)
    sub_slow = await hub2.connect(slow_ws)  # type: ignore[arg-type]
    assert sub_slow is not None
    await hub2.broadcast("bridge_status", {"seq": 0})
    await asyncio.wait_for(slow_ws.send_entered.wait(), timeout=2.0)

    for seq in range(1, 6):
        await hub2.broadcast("scene_updated", {"seq": seq})
        await asyncio.sleep(0)

    await hub2.close_all()
    assert slow_ws.closed_code == 1008
    assert slow_ws.close_raced_with_send is False
    assert hub2.active_count == 0
    assert len(hub2._bg_tasks) == 0


def test_explicit_auth_token_file_overrides_ambient_env_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_tok = tmp_path / "loose_override_token.txt"
    bad_tok.write_text("file-secret-token\n", encoding="utf-8")
    bad_tok.chmod(0o644)

    # Ambient BLENDER_MCP_TOKEN MUST NOT shadow explicit auth_token_file -> fail closed!
    monkeypatch.setenv("BLENDER_MCP_TOKEN", "ambient-env-token")
    monkeypatch.delenv("BLENDER_MCP_TOKEN_FILE", raising=False)
    with pytest.raises(PermissionError):
        create_app(
            blender_port=_unused_ephemeral_port(),
            artifacts_dir=tmp_path / "tok_override_art1",
            auto_spawn=False,
            auth_token_file=bad_tok,
        )

    # Reverse: explicit auth_token MUST override ambient BLENDER_MCP_TOKEN_FILE!
    monkeypatch.delenv("BLENDER_MCP_TOKEN", raising=False)
    monkeypatch.setenv("BLENDER_MCP_TOKEN_FILE", str(bad_tok))
    app = create_app(
        blender_port=_unused_ephemeral_port(),
        artifacts_dir=tmp_path / "tok_override_art2",
        auto_spawn=False,
        auth_token="explicit-inline-token",
    )
    assert app.state.config.auth_token == "explicit-inline-token"
    assert app.state.config.auth_token_file is None

    # CLI polish: empty WORKBENCH_PORT & --no-daemon-log override WORKBENCH_DAEMON_LOG=1
    monkeypatch.setenv("WORKBENCH_PORT", "")
    monkeypatch.setenv("BLENDER_MCP_PORT", "")
    monkeypatch.setenv("WORKBENCH_DAEMON_LOG", "1")
    args = build_parser().parse_args(["--no-daemon-log"])
    assert args.port == 8765
    assert args.blender_port == 9876
    assert args.daemon_log is False


# ---------------------------------------------------------------------------
# Suite 17 — Iteration 3 Targeted Regression Tests (4 Live/Deterministic Fixes)
# ---------------------------------------------------------------------------


async def test_managed_crash_emits_crashed_even_after_tcp_disconnect_race(
    tmp_path: Path,
) -> None:
    app = create_app(
        blender_port=_unused_ephemeral_port(),
        artifacts_dir=tmp_path / "sigkill_race_art",
        auto_spawn=False,
    )
    sup = app.state.supervisor
    ws_hub = app.state.ws_hub

    spawned_procs: list[subprocess.Popen[str]] = []

    def _spawn_sleeper() -> subprocess.Popen[str]:
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
            start_new_session=True,
        )
        spawned_procs.append(proc)
        return proc

    try:
        async with app.router.lifespan_context(app):
            bridge_events: list[dict[str, Any]] = []
            orig_broadcast = ws_hub.broadcast

            async def _capture_broadcast(event_type: str, payload: dict[str, Any]) -> int:
                if event_type == "bridge_status":
                    bridge_events.append(dict(payload))
                return await orig_broadcast(event_type, payload)  # type: ignore[arg-type]

            ws_hub.broadcast = _capture_broadcast  # type: ignore[method-assign]

            # Part A: TCP EOF (_handle_connection_lost) wins the kernel race BEFORE proc.poll() == -9
            proc1 = _spawn_sleeper()
            sup._managed = True
            sup._proc = proc1
            sup._daemon_pid = proc1.pid
            sup._connected = True
            sup._fault_error = None
            sup._last_error = None
            sup._crash_emitted = False
            sup._active_job = {"render_id": "rnd_sigkill_race"}
            sup._bridge_busy = True

            # 1. TCP socket closes while proc1.poll() is STILL None
            assert proc1.poll() is None
            await sup._handle_connection_lost("Blender bridge closed connection before replying")
            assert sup.connected is False
            assert sup._crash_emitted is False
            assert [e["mode"] for e in bridge_events] == ["disconnected"]

            # 2. Busy get_health() while proc1.poll() is still briefly None MUST report
            #    blender_connected=False, status="degraded" (never stale ok/True!)
            h_mid = await sup.get_health()
            assert h_mid["blender_connected"] is False
            assert h_mid["status"] == "degraded"
            assert [e["mode"] for e in bridge_events] == ["disconnected"]

            # 3. Kernel finishes exit_notify() -> proc1.poll() turns -9
            os.kill(proc1.pid, signal.SIGKILL)
            proc1.wait(timeout=5.0)
            assert proc1.poll() == -signal.SIGKILL

            # 4. Concurrent get_health() polls MUST emit bridge_status(mode="crashed") EXACTLY ONCE
            h_c1, h_c2 = await asyncio.gather(sup.get_health(), sup.get_health())
            for h_c in (h_c1, h_c2):
                assert h_c["blender_connected"] is False
                assert h_c["status"] == "degraded"
            assert [e["mode"] for e in bridge_events] == ["disconnected", "crashed"]

            # 5. Follow-up busy/idle polls and late connection-lost hook MUST NOT duplicate "crashed"
            h_c3 = await sup.get_health()
            assert h_c3["status"] == "degraded"
            assert h_c3["blender_connected"] is False
            sup._active_job = None
            sup._bridge_busy = False
            h_idle = await sup.get_health()
            assert h_idle["status"] == "degraded"
            assert h_idle["blender_connected"] is False
            await sup._handle_connection_lost("late bridge EOF")
            assert [e["mode"] for e in bridge_events] == ["disconnected", "crashed"]

            # Part B: proc.poll() == -9 already visible when _handle_connection_lost() runs ->
            # emits "crashed" directly (not "disconnected")
            proc2 = _spawn_sleeper()
            os.kill(proc2.pid, signal.SIGKILL)
            proc2.wait(timeout=5.0)
            assert proc2.poll() == -signal.SIGKILL

            bridge_events.clear()
            sup._managed = True
            sup._proc = proc2
            sup._connected = True
            sup._fault_error = None
            sup._crash_emitted = False
            await sup._handle_connection_lost("Bridge EOF after immediate SIGKILL")
            assert [e["mode"] for e in bridge_events] == ["crashed"]

            # Part C: Intentional supervisor.stop() teardown MUST NEVER emit "crashed"
            proc3 = _spawn_sleeper()
            bridge_events.clear()
            sup._managed = True
            sup._proc = proc3
            sup._daemon_pid = proc3.pid
            sup._connected = True
            sup._fault_error = None
            sup._crash_emitted = False
            await sup.stop()
            assert bridge_events == []
            assert proc3.poll() is not None
    finally:
        for p in spawned_procs:
            if p.poll() is None:
                with contextlib.suppress(ProcessLookupError, OSError):
                    os.killpg(p.pid, signal.SIGKILL)
                with contextlib.suppress(Exception):
                    p.wait(timeout=2.0)


async def test_terminate_process_group_kills_sigterm_ignoring_grandchild_without_deadlock(
    tmp_path: Path,
) -> None:
    child_pid_file = tmp_path / "gc_child.pid"
    gc_pid_file = tmp_path / "gc_grandchild.pid"
    ready_path_file = tmp_path / "gc_ready_path.txt"

    gc_code = (
        "import os, pathlib, signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"p = pathlib.Path({str(gc_pid_file)!r} + '.tmp'); "
        "p.write_text(str(os.getpid()), encoding='utf-8'); "
        f"p.replace({str(gc_pid_file)!r}); "
        "time.sleep(300)"
    )

    fake_blender_gc = tmp_path / "fake_blender_gc.py"
    fake_blender_gc.write_text(
        f"#!{sys.executable}\n"
        "import os, pathlib, subprocess, sys, time\n"
        "args = sys.argv[1:]\n"
        "ready_path = ''\n"
        "for i, a in enumerate(args):\n"
        "    if a == '--ready-file' and i + 1 < len(args):\n"
        "        ready_path = args[i + 1]\n"
        # Grandchild stays in SAME PGID and inherits stdout/stderr pipes!
        f"subprocess.Popen([sys.executable, '-c', {gc_code!r}])\n"
        f"c_tmp = pathlib.Path({str(child_pid_file)!r} + '.tmp')\n"
        "c_tmp.write_text(str(os.getpid()), encoding='utf-8')\n"
        f"c_tmp.replace({str(child_pid_file)!r})\n"
        f"r_tmp = pathlib.Path({str(ready_path_file)!r} + '.tmp')\n"
        "r_tmp.write_text(ready_path, encoding='utf-8')\n"
        f"r_tmp.replace({str(ready_path_file)!r})\n"
        # Direct child keeps default SIGTERM handler and exits immediately on SIGTERM
        "time.sleep(300)\n",
        encoding="utf-8",
    )
    fake_blender_gc.chmod(0o755)

    tracked_pids: list[int] = []
    try:
        # Part A: Lifespan spawn cancellation while child obeys SIGTERM and grandchild ignores it
        cfg = ServerConfig.from_env(
            blender_host="127.0.0.1",
            blender_port=0,
            blender_bin=str(fake_blender_gc),
            artifacts_dir=tmp_path / "gc_cancel_art",
            cli_fallback=False,
            auth_token=None,
            auth_token_file=None,
        )
        app = create_app(config=cfg, auto_spawn=True, startup_timeout_sec=15.0)
        lifespan_cm = app.router.lifespan_context(app)
        enter_task = asyncio.create_task(lifespan_cm.__aenter__())

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if child_pid_file.is_file() and gc_pid_file.is_file() and ready_path_file.is_file():
                break
            await asyncio.sleep(0.02)
        assert child_pid_file.is_file() and gc_pid_file.is_file() and ready_path_file.is_file()

        child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
        gc_pid = int(gc_pid_file.read_text(encoding="utf-8").strip())
        tracked_pids.extend([child_pid, gc_pid])
        ready_dir = Path(ready_path_file.read_text(encoding="utf-8").strip()).parent
        assert ready_dir.is_dir()

        # Both direct child and SIGTERM-ignoring grandchild are live before teardown
        os.kill(child_pid, 0)
        os.kill(gc_pid, 0)

        t0 = time.monotonic()
        enter_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(enter_task, timeout=8.0)
        elapsed = time.monotonic() - t0
        assert elapsed < 8.0, f"Teardown deadlocked/slow: {elapsed:.2f}s"

        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
        with pytest.raises(ProcessLookupError):
            os.kill(gc_pid, 0)
        assert not ready_dir.exists()
        assert len(app.state.mcp_app.audit._listeners) == 0

        # Part B: Direct child ALREADY exited before _terminate_process_group(), leaving
        # a SIGTERM-ignoring same-PGID grandchild holding stdout/stderr pipes open
        gc2_pid_file = tmp_path / "gc2_grandchild.pid"
        gc2_code = (
            "import os, pathlib, signal, time; "
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            f"p = pathlib.Path({str(gc2_pid_file)!r} + '.tmp'); "
            "p.write_text(str(os.getpid()), encoding='utf-8'); "
            f"p.replace({str(gc2_pid_file)!r}); "
            "time.sleep(300)"
        )
        proc2 = subprocess.Popen(
            [
                sys.executable,
                "-c",
                f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {gc2_code!r}])",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        tracked_pids.append(proc2.pid)
        out_q: collections.deque[str] = collections.deque(maxlen=20)
        err_q: collections.deque[str] = collections.deque(maxlen=20)
        t_out = threading.Thread(
            target=app.state.supervisor._drain_pipe,
            args=(proc2.stdout, out_q),
            daemon=True,
        )
        t_err = threading.Thread(
            target=app.state.supervisor._drain_pipe,
            args=(proc2.stderr, err_q),
            daemon=True,
        )
        t_out.start()
        t_err.start()

        # Direct child exits immediately while grandchild stays alive with inherited pipes
        proc2.wait(timeout=5.0)
        assert proc2.poll() == 0
        deadline2 = time.monotonic() + 5.0
        while time.monotonic() < deadline2 and not gc2_pid_file.is_file():
            await asyncio.sleep(0.02)
        assert gc2_pid_file.is_file()
        gc2_pid = int(gc2_pid_file.read_text(encoding="utf-8").strip())
        tracked_pids.append(gc2_pid)
        os.kill(gc2_pid, 0)

        t1 = time.monotonic()
        await asyncio.to_thread(
            app.state.supervisor._terminate_process_group,
            proc2,
            2.0,
            (t_out, t_err),
        )
        assert time.monotonic() - t1 < 6.0
        with pytest.raises(ProcessLookupError):
            os.kill(gc2_pid, 0)
        assert not t_out.is_alive()
        assert not t_err.is_alive()
    finally:
        for pid in tracked_pids:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.kill(pid, signal.SIGKILL)


async def test_empty_blender_mcp_port_env_sanitized_in_create_app_and_managed_spawn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BLENDER_MCP_PORT", "")
    monkeypatch.setenv("BLENDER_MCP_HOST", "")
    monkeypatch.setenv("BLENDER_MCP_TIMEOUT_SEC", "")
    monkeypatch.setenv("WORKBENCH_BLENDER_STARTUP_TIMEOUT_SEC", "")
    monkeypatch.delenv("BLENDER_MCP_TOKEN", raising=False)
    monkeypatch.delenv("BLENDER_MCP_TOKEN_FILE", raising=False)

    # Part A: create_app() without explicit blender_host/blender_port tolerates empty env vars
    app = create_app(
        artifacts_dir=tmp_path / "empty_env_art",
        auto_spawn=False,
    )
    assert app.state.config.blender_host == "127.0.0.1"
    assert app.state.config.blender_port == 9876
    assert app.state.config.bridge_timeout_sec == pytest.approx(300.0)

    # Whitespace-only env vars also fall back cleanly to defaults
    monkeypatch.setenv("BLENDER_MCP_PORT", "   ")
    monkeypatch.setenv("BLENDER_MCP_HOST", "   ")
    app_ws = create_app(
        artifacts_dir=tmp_path / "ws_env_art",
        auto_spawn=False,
    )
    assert app_ws.state.config.blender_host == "127.0.0.1"
    assert app_ws.state.config.blender_port == 9876

    # Part B: Live managed Blender 5.2.5 spawn succeeds even when BLENDER_MCP_PORT="" and
    # BLENDER_MCP_HOST="" are in os.environ (headless_daemon.py MUST NOT crash on int(''))
    monkeypatch.setenv("BLENDER_MCP_PORT", "")
    monkeypatch.setenv("BLENDER_MCP_HOST", "")
    managed_art = tmp_path / "empty_env_managed_art"
    managed_art.mkdir(parents=True, exist_ok=True)
    managed_app = create_app(
        blender_port=0,
        artifacts_dir=managed_art,
        auto_spawn=True,
        startup_timeout_sec=35.0,
    )
    daemon_pid: int | None = None
    async with managed_app.router.lifespan_context(managed_app):
        sup = managed_app.state.supervisor
        assert sup.managed is True
        assert sup.connected is True
        assert sup.bound_host == "127.0.0.1"
        assert sup.bound_port > 0
        daemon_pid = sup.daemon_pid
        assert isinstance(daemon_pid, int) and daemon_pid > 0
        os.kill(daemon_pid, 0)

    assert daemon_pid is not None
    deadline = time.monotonic() + 3.0
    exited = False
    while time.monotonic() < deadline:
        try:
            os.kill(daemon_pid, 0)
        except ProcessLookupError:
            exited = True
            break
        await asyncio.sleep(0.05)
    assert exited, f"Managed Blender daemon PID {daemon_pid} lingered after empty-env spawn test"


async def test_ws_hub_oversized_frame_close_1009_serialized_with_writer_task() -> None:
    class _OverlapTrackingWS:
        def __init__(
            self,
            *,
            inbound_msg: dict[str, Any],
            stall_forever: bool = False,
        ) -> None:
            self.headers = Headers(raw=[])
            self.client_state = WebSocketState.CONNECTING
            self.application_state = WebSocketState.CONNECTING
            self._inbound_msg = inbound_msg
            self._stall_forever = stall_forever
            self._received_once = False
            self.send_entered = asyncio.Event()
            self.in_send = 0
            self.overlaps = 0
            self.close_calls = 0
            self.closed_code: int | None = None
            self.closed_reason: str | None = None

        async def accept(self) -> None:
            self.client_state = WebSocketState.CONNECTED
            self.application_state = WebSocketState.CONNECTED

        async def send_text(self, data: str) -> None:
            self.in_send += 1
            try:
                self.send_entered.set()
                if self._stall_forever:
                    await asyncio.Event().wait()
                else:
                    await asyncio.sleep(0.08)
            finally:
                self.in_send -= 1

        async def receive(self) -> dict[str, Any]:
            await self.send_entered.wait()
            if not self._received_once:
                self._received_once = True
                return self._inbound_msg
            return {"type": "websocket.disconnect", "code": 1009}

        async def close(self, code: int = 1000, reason: str = "") -> None:
            self.close_calls += 1
            if self.in_send > 0:
                self.overlaps += 1
            self.closed_code = code
            self.closed_reason = reason
            self.client_state = WebSocketState.DISCONNECTED
            self.application_state = WebSocketState.DISCONNECTED

    hub = EventHub(close_timeout_sec=1.0)

    # 1. Oversized text frame arriving while writer_task is mid-send_text()
    ws_text = _OverlapTrackingWS(
        inbound_msg={"type": "websocket.receive", "text": "X" * 70_000},
        stall_forever=False,
    )
    await hub.serve_client(
        ws_text,  # type: ignore[arg-type]
        initial_bridge_status={"connected": True, "mode": "attached"},
    )
    assert ws_text.overlaps == 0
    assert ws_text.close_calls == 1
    assert ws_text.closed_code == 1009
    assert ws_text.closed_reason == "Frame too large"
    assert hub.active_count == 0

    # 2. Oversized binary frame arriving while writer_task is mid-send_text()
    ws_bin = _OverlapTrackingWS(
        inbound_msg={"type": "websocket.receive", "bytes": b"B" * 70_000},
        stall_forever=False,
    )
    await hub.serve_client(
        ws_bin,  # type: ignore[arg-type]
        initial_bridge_status={"connected": True, "mode": "attached"},
    )
    assert ws_bin.overlaps == 0
    assert ws_bin.close_calls == 1
    assert ws_bin.closed_code == 1009
    assert ws_bin.closed_reason == "Frame too large"
    assert hub.active_count == 0

    # 3. Oversized text frame while writer_task is permanently stalled -> cancelled BEFORE close(1009)
    ws_stalled = _OverlapTrackingWS(
        inbound_msg={"type": "websocket.receive", "text": "Y" * 70_000},
        stall_forever=True,
    )
    await hub.serve_client(
        ws_stalled,  # type: ignore[arg-type]
        initial_bridge_status={"connected": True, "mode": "attached"},
    )
    assert ws_stalled.overlaps == 0
    assert ws_stalled.close_calls == 1
    assert ws_stalled.closed_code == 1009
    assert ws_stalled.closed_reason == "Frame too large"
    assert hub.active_count == 0


# ---------------------------------------------------------------------------
# Suite 18 — Iteration 4 Targeted Regression Test (Env Sanitization & CORS Ports)
# ---------------------------------------------------------------------------


async def test_whitespace_env_vars_sanitized_in_cli_parser_create_app_and_cors_ports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Part 1: CLI build_parser() + live `python -m workbench_api --help` under whitespace-only env vars
    ws_cli_env = {
        "WORKBENCH_HOST": "   ",
        "WORKBENCH_PORT": " \t ",
        "BLENDER_MCP_HOST": "   ",
        "BLENDER_MCP_PORT": "   ",
        "BLENDER_MCP_ARTIFACTS_DIR": "   ",
        "WORKBENCH_LOG_LEVEL": "   ",
        "WORKBENCH_AUTO_SPAWN_BLENDER": "   ",
        "BLENDER_MCP_SAFE_MODE": "\t ",
        "WORKBENCH_DAEMON_LOG": " \n ",
    }
    for k, v in ws_cli_env.items():
        monkeypatch.setenv(k, v)

    parsed_ws = build_parser().parse_args([])
    assert parsed_ws.host == "127.0.0.1"
    assert parsed_ws.port == 8765
    assert parsed_ws.blender_host == "127.0.0.1"
    assert parsed_ws.blender_port == 9876
    assert parsed_ws.artifacts_dir is None
    assert parsed_ws.log_level == "INFO"
    assert parsed_ws.auto_spawn is True
    assert parsed_ws.safe_mode is True
    assert parsed_ws.daemon_log is False

    sub_env = os.environ.copy()
    sub_env.update(ws_cli_env)
    proc = subprocess.run(
        [sys.executable, "-m", "workbench_api", "--help"],
        cwd=str(REPO_ROOT),
        env=sub_env,
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r}"
    assert "usage: python -m workbench_api" in proc.stdout

    # Padded valid CLI env values strip cleanly (including port "0")
    padded_cli_art = tmp_path / "cli_padded_art"
    monkeypatch.setenv("WORKBENCH_HOST", "  127.0.0.1  ")
    monkeypatch.setenv("WORKBENCH_PORT", " 9123 ")
    monkeypatch.setenv("BLENDER_MCP_HOST", "  127.0.0.1  ")
    monkeypatch.setenv("BLENDER_MCP_PORT", " 0 ")
    monkeypatch.setenv("BLENDER_MCP_ARTIFACTS_DIR", f"  {padded_cli_art}  ")
    monkeypatch.setenv("WORKBENCH_LOG_LEVEL", "  debug  ")

    parsed_padded = build_parser().parse_args([])
    assert parsed_padded.host == "127.0.0.1"
    assert parsed_padded.port == 9123
    assert parsed_padded.blender_host == "127.0.0.1"
    assert parsed_padded.blender_port == 0
    assert parsed_padded.artifacts_dir == str(padded_cli_art)
    assert parsed_padded.log_level == "debug"

    # Part 2A: create_app() under all whitespace-only env vars falls back to canonical defaults
    monkeypatch.setenv("BLENDER_MCP_ARTIFACTS_DIR", "   ")
    monkeypatch.setenv("BLENDER_MCP_TOKEN_FILE", " \t\n ")
    monkeypatch.setenv("BLENDER_MCP_TOKEN", "  \t ")
    monkeypatch.setenv("BLENDER_MCP_REPO_ROOT", "   ")
    monkeypatch.setenv("BLENDER_MCP_HOST", "   ")
    monkeypatch.setenv("BLENDER_MCP_PORT", " \t ")
    monkeypatch.setenv("BLENDER_MCP_TIMEOUT_SEC", "  \n ")
    monkeypatch.setenv("BLENDER_MCP_LOG_LEVEL", "   ")
    monkeypatch.setenv("WORKBENCH_BLENDER_STARTUP_TIMEOUT_SEC", "   ")

    fake_repo = tmp_path / "fake_repo_ws"
    fake_repo.mkdir(parents=True, exist_ok=True)
    app_ws = create_app(repo_root=fake_repo, auto_spawn=False)
    assert app_ws.state.config.repo_root == fake_repo.resolve()
    assert app_ws.state.config.artifacts_dir == (fake_repo / "artifacts").resolve()
    assert app_ws.state.path_jail.root == (fake_repo / "artifacts").resolve()
    assert app_ws.state.config.auth_token is None
    assert app_ws.state.config.auth_token_file is None
    assert app_ws.state.config.blender_host == "127.0.0.1"
    assert app_ws.state.config.blender_port == 9876
    assert app_ws.state.config.bridge_timeout_sec == pytest.approx(300.0)
    assert app_ws.state.config.log_level == "WARNING"
    assert app_ws.state.supervisor.startup_timeout_sec == pytest.approx(30.0)

    # Whitespace BLENDER_MCP_REPO_ROOT with no explicit repo_root falls back to canonical REPO_ROOT
    app_default_repo = create_app(
        artifacts_dir=tmp_path / "repo_fallback_art",
        auto_spawn=False,
    )
    assert app_default_repo.state.config.repo_root == REPO_ROOT.resolve()

    # Part 2B: Mixed whitespace-only paths + padded valid values in create_app()
    monkeypatch.setenv("BLENDER_MCP_ARTIFACTS_DIR", "   ")
    monkeypatch.setenv("BLENDER_MCP_TOKEN_FILE", " \t\n ")
    monkeypatch.setenv("BLENDER_MCP_REPO_ROOT", "   ")
    monkeypatch.setenv("BLENDER_MCP_LOG_LEVEL", "  info  ")
    monkeypatch.setenv("BLENDER_MCP_HOST", "  127.0.0.1  ")
    monkeypatch.setenv("BLENDER_MCP_PORT", " 9988 ")
    monkeypatch.setenv("BLENDER_MCP_TIMEOUT_SEC", " 45.5 ")
    monkeypatch.setenv("WORKBENCH_BLENDER_STARTUP_TIMEOUT_SEC", " 12.5 ")

    app_pad = create_app(repo_root=tmp_path, auto_spawn=False)
    assert app_pad.state.config.artifacts_dir == (tmp_path / "artifacts").resolve()
    assert app_pad.state.config.auth_token_file is None
    assert app_pad.state.config.log_level == "INFO"
    assert app_pad.state.config.blender_host == "127.0.0.1"
    assert app_pad.state.config.blender_port == 9988
    assert app_pad.state.config.bridge_timeout_sec == pytest.approx(45.5)
    assert app_pad.state.supervisor.startup_timeout_sec == pytest.approx(12.5)

    # Part 2C: Padded valid path env vars (artifacts_dir, repo_root, 0600 auth_token_file)
    padded_repo = tmp_path / "padded_env_repo"
    padded_repo.mkdir(parents=True, exist_ok=True)
    padded_art = tmp_path / "padded_env_art"
    padded_tok = tmp_path / "padded_0600_tok.txt"
    padded_tok.write_text("padded-secret-token\n", encoding="utf-8")
    padded_tok.chmod(0o600)
    monkeypatch.setenv("BLENDER_MCP_REPO_ROOT", f"  {padded_repo}  ")
    monkeypatch.setenv("BLENDER_MCP_ARTIFACTS_DIR", f"  {padded_art}  ")
    monkeypatch.setenv("BLENDER_MCP_TOKEN_FILE", f"  {padded_tok}  ")
    monkeypatch.delenv("BLENDER_MCP_TOKEN", raising=False)

    app_paths = create_app(auto_spawn=False)
    assert app_paths.state.config.repo_root == padded_repo.resolve()
    assert app_paths.state.config.artifacts_dir == padded_art.resolve()
    assert app_paths.state.config.auth_token_file == padded_tok.resolve()
    assert app_paths.state.config.resolve_auth_token() == "padded-secret-token"

    # Part 2D: Explicit kwargs ALWAYS take precedence over non-empty env vars (incl. blender_port=0)
    explicit_repo = tmp_path / "explicit_repo"
    explicit_repo.mkdir(parents=True, exist_ok=True)
    explicit_art = tmp_path / "explicit_art"
    app_explicit = create_app(
        blender_host="127.0.0.1",
        blender_port=0,
        repo_root=explicit_repo,
        artifacts_dir=explicit_art,
        auth_token="explicit-secret",
        startup_timeout_sec=7.5,
        auto_spawn=False,
    )
    assert app_explicit.state.config.blender_host == "127.0.0.1"
    assert app_explicit.state.config.blender_port == 0
    assert app_explicit.state.config.repo_root == explicit_repo.resolve()
    assert app_explicit.state.config.artifacts_dir == explicit_art.resolve()
    assert app_explicit.state.config.auth_token == "explicit-secret"
    assert app_explicit.state.config.auth_token_file is None
    assert app_explicit.state.supervisor.startup_timeout_sec == pytest.approx(7.5)

    # Part 3: CORS loopback origin regex enforces strict TCP port range 1..65535
    monkeypatch.delenv("BLENDER_MCP_TOKEN_FILE", raising=False)
    app_cors = create_app(
        blender_port=_unused_ephemeral_port(),
        artifacts_dir=tmp_path / "cors_ports_art",
        auto_spawn=False,
    )
    invalid_origins = (
        "http://localhost:0",
        "http://localhost:65536",
        "http://localhost:99999",
        "http://127.0.0.1:0",
        "http://[::1]:0",
        "http://[::1]:65536",
        "http://localhost:080",
    )
    valid_origins = (
        "http://localhost",
        "http://localhost:5173",
        "http://127.0.0.1:65535",
        "http://[::1]:1",
        "https://127.0.0.1:8443",
        "HTTP://LOCALHOST:5173",
    )
    async with app_cors.router.lifespan_context(app_cors):
        transport = httpx.ASGITransport(app=app_cors)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
            for bad_origin in invalid_origins:
                r_get = await http.get("/api/health", headers={"Origin": bad_origin})
                assert r_get.status_code == 200
                assert "access-control-allow-origin" not in r_get.headers, (
                    f"Invalid CORS origin {bad_origin!r} echoed on GET"
                )
                r_opt = await http.options(
                    "/api/health",
                    headers={
                        "Origin": bad_origin,
                        "Access-Control-Request-Method": "GET",
                    },
                )
                assert "access-control-allow-origin" not in r_opt.headers, (
                    f"Invalid CORS origin {bad_origin!r} echoed on OPTIONS"
                )

            for good_origin in valid_origins:
                r_get = await http.get("/api/health", headers={"Origin": good_origin})
                assert r_get.status_code == 200
                assert r_get.headers.get("access-control-allow-origin") == good_origin, (
                    f"Valid CORS origin {good_origin!r} missing on GET"
                )
                r_opt = await http.options(
                    "/api/health",
                    headers={
                        "Origin": good_origin,
                        "Access-Control-Request-Method": "GET",
                    },
                )
                assert r_opt.status_code == 200
                assert r_opt.headers.get("access-control-allow-origin") == good_origin, (
                    f"Valid CORS origin {good_origin!r} missing on OPTIONS"
                )
