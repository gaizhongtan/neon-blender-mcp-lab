"""Live integration tests against REAL headless Blender 5.2.5 LTS & MCP SDK v2.

Covers:
  - Group A: Direct NUL-delimited TCP bridge + HMAC auth + WeakSandboxForLLM
  - Group B: Real `mcp>=2.0,<3` Client over `stdio` (zero stdout pollution, all 13 tools,
    5 resources, 3 prompts, real Cycles CPU + OIDN + Fog Glow PNG ImageContent, real .glb/.blend/.obj/.stl exports)
  - Group C: Real `mcp>=2.0,<3` Client over `Streamable HTTP` (modern 2026-07-28 + legacy 2025-11-25,
    strict Origin 403 validation, M4 FastAPI mount + call_tool_direct + audit hooks)
  - Group D: Real ephemeral `BlenderCLIRunner` fallback + SHA-256 save receipt + timeout kill
"""

from __future__ import annotations

import asyncio
import base64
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
from pathlib import Path
from typing import Any, AsyncIterator, Iterator

import httpx
import numpy as np
import pytest
import uvicorn
from fastapi import FastAPI
from mcp import Client, StdioServerParameters
from mcp.types import ImageContent, TextContent
from PIL import Image

from mcp_server.bridge_client import BlenderBridgeClient, BridgeAuthError, BridgeError
from mcp_server.cli_runner import BlenderCLIRunner
from mcp_server.config import ServerConfig
from mcp_server.server import AuditEntry, create_mcp_server

REPO_ROOT = Path(__file__).resolve().parents[2]
DAEMON_SCRIPT = REPO_ROOT / "blender_addon" / "headless_daemon.py"

EXPECTED_13_TOOLS = {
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
}


def _blender_bin() -> str:
    candidate = os.environ.get("BLENDER_BIN") or shutil.which("blender") or "/usr/local/bin/blender"
    assert os.path.isfile(candidate) and os.access(candidate, os.X_OK), (
        f"Blender 5.2.5 LTS binary not found at {candidate!r}; run scripts/install_blender.sh first"
    )
    return candidate


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _spawn_blender_daemon(
    tmp_dir: Path,
    *,
    auth_token: str | None = None,
    extra_env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> tuple[subprocess.Popen[str], int, dict[str, Any]]:
    ready_file = tmp_dir / f"ready_{os.getpid()}_{time.time_ns()}.json"
    env = os.environ.copy()
    env["BLENDER_MCP_REPO_ROOT"] = str(REPO_ROOT)
    if extra_env:
        env.update(extra_env)
    if auth_token is not None:
        env["BLENDER_MCP_TOKEN"] = auth_token
    else:
        env.pop("BLENDER_MCP_TOKEN", None)
        env.pop("BLENDER_MCP_TOKEN_FILE", None)

    cmd = [
        _blender_bin(),
        "--background",
        "--factory-startup",
        "--disable-autoexec",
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
        env=env,
        cwd=str(cwd if cwd is not None else REPO_ROOT),
    )

    deadline = time.monotonic() + 25.0
    ready_data: dict[str, Any] | None = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=5)
            raise RuntimeError(
                f"Blender daemon exited early (rc={proc.returncode}):\nSTDOUT:\n{out}\nSTDERR:\n{err}"
            )
        if ready_file.is_file():
            try:
                ready_data = json.loads(ready_file.read_text(encoding="utf-8"))
                break
            except json.JSONDecodeError:
                pass
        time.sleep(0.1)

    if ready_data is None:
        proc.terminate()
        out, err = proc.communicate(timeout=5)
        raise TimeoutError(
            f"Timed out waiting for Blender daemon ready-file:\nSTDOUT:\n{out}\nSTDERR:\n{err}"
        )

    port = int(ready_data["port"])
    client = BlenderBridgeClient("127.0.0.1", port, auth_token=auth_token, timeout_sec=10.0)
    ping_res = client.ping()
    assert ping_res["pong"] is True
    return proc, port, ready_data


def _stop_blender_daemon(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=8.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
    assert proc.poll() is not None
    if proc.stdout:
        proc.stdout.close()
    if proc.stderr:
        proc.stderr.close()


class _ThreadedUvicorn:
    """Runs a real ASGI app on an ephemeral 127.0.0.1 port in a background thread."""

    def __init__(self, app: Any, host: str = "127.0.0.1") -> None:
        self.host = host
        self.port = _free_port()
        self.config = uvicorn.Config(
            app=app,
            host=self.host,
            port=self.port,
            log_level="warning",
            lifespan="on",
        )
        self.server = uvicorn.Server(self.config)
        self._thread = threading.Thread(target=self.server.run, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> None:
        self._thread.start()
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if self.server.started:
                return
            if not self._thread.is_alive():
                raise RuntimeError("Uvicorn server thread exited prematurely")
            time.sleep(0.05)
        raise TimeoutError("Timed out starting uvicorn server")

    def stop(self) -> None:
        self.server.should_exit = True
        self._thread.join(timeout=10.0)


@pytest.fixture(scope="module")
def live_blender_daemon(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    tmp_dir = tmp_path_factory.mktemp("blender_daemon")
    artifacts_dir = tmp_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    proc, port, ready_data = _spawn_blender_daemon(tmp_dir)
    try:
        yield {
            "proc": proc,
            "host": "127.0.0.1",
            "port": port,
            "ready": ready_data,
            "artifacts_dir": artifacts_dir,
            "tmp_dir": tmp_dir,
        }
    finally:
        _stop_blender_daemon(proc)


# ---------------------------------------------------------------------------
# Group A — Direct NUL-delimited TCP Bridge ↔ Real Headless Blender 5.2.5 LTS
# ---------------------------------------------------------------------------


def test_bridge_ping_health_objects_materials_and_introspection(
    live_blender_daemon: dict[str, Any],
) -> None:
    client = BlenderBridgeClient("127.0.0.1", live_blender_daemon["port"])

    ping = client.ping()
    assert ping["pong"] is True
    assert ping["blender_version"].startswith("5.2.")
    assert ping["background"] is True
    assert ping["oidn_available"] is True
    for cmd in ("blender_health", "get_scene_info", "render_preview", "export_scene", "inspect_bpy_api"):
        assert cmd in ping["commands"]

    # Create primitive + assign Principled BSDF material with transmission & emission
    created = client.call_command(
        "create_or_update_object",
        {
            "name": "M1_Neon_Beacon",
            "primitive": "CUBE",
            "location": [0.0, 0.0, 0.25],
            "scale": [0.22, 0.22, 0.22],
            "collection": "M1_TestCol",
        },
    )["result"]
    assert created["name"] == "M1_Neon_Beacon"
    assert created["created"] is True
    assert "M1_TestCol" in created["collections"]

    mat_res = client.call_command(
        "set_material",
        {
            "object_name": "M1_Neon_Beacon",
            "material_name": "M1_Emissive_Cyan",
            "base_color": [0.05, 0.85, 1.0],
            "roughness": 0.2,
            "ior": 1.47,
            "transmission": 0.15,
            "emission_color": [0.1, 0.8, 1.0],
            "emission_strength": 12.0,
        },
    )["result"]
    assert mat_res["material_name"] == "M1_Emissive_Cyan"
    assert mat_res["sockets"]["Transmission Weight"] == pytest.approx(0.15)
    assert mat_res["sockets"]["Emission Strength"] == pytest.approx(12.0)

    scene_info = client.call_command(
        "get_scene_info", {"query": "M1_Neon", "include_materials": True}
    )["result"]
    assert any(o["name"] == "M1_Neon_Beacon" for o in scene_info["objects"])
    assert any(m["name"] == "M1_Emissive_Cyan" for m in scene_info["materials"])

    obj_info = client.call_command("get_object_info", {"name": "M1_Neon_Beacon"})["result"]
    assert obj_info["type"] == "MESH"
    assert obj_info["mesh"]["vertices"] == 8
    assert obj_info["materials"][0]["name"] == "M1_Emissive_Cyan"

    # Live Blender 5.2 API introspection
    glare_api = client.call_command(
        "inspect_bpy_api", {"symbol": "bpy.types.CompositorNodeGlare"}
    )["result"]
    assert glare_api["rna_identifier"] == "CompositorNodeGlare"
    assert len(glare_api["members"]) > 0

    gltf_api = client.call_command(
        "inspect_bpy_api", {"symbol": "bpy.ops.export_scene.gltf"}
    )["result"]
    prop_ids = {p["identifier"] for p in gltf_api["properties"]}
    assert "export_format" in prop_ids


def test_bridge_execute_strict_json_and_weak_sandbox(
    live_blender_daemon: dict[str, Any],
) -> None:
    client = BlenderBridgeClient("127.0.0.1", live_blender_daemon["port"])

    # Allowed execute with captured stdout + non-serializable fallback when strict_json=False
    res = client.execute_code(
        "import bpy\nprint('hello-from-blender')\nresult = {'obj': bpy.data.objects[0], 'count': len(bpy.data.objects)}\n",
        strict_json=False,
    )
    assert "hello-from-blender" in res["stdout"]
    assert res["result"]["count"] >= 1
    assert isinstance(res["result"]["obj"], str)

    # strict_json=True rejects non-serializable Blender object cleanly
    with pytest.raises(BridgeError) as strict_err:
        client.execute_code(
            "import bpy\nresult = {'obj': bpy.data.objects[0]}\n",
            strict_json=True,
        )
    assert strict_err.value.error_code == "EXECUTION_ERROR"

    # WeakSandboxForLLM blocks sys.exit(0) & bpy.ops.wm.quit_blender() while keeping daemon alive!
    with pytest.raises(BridgeError) as e_exit:
        client.execute_code("import sys\nsys.exit(0)\n")
    assert e_exit.value.error_code == "SANDBOX_VIOLATION"

    with pytest.raises(BridgeError) as e_quit:
        client.execute_code("import bpy\nbpy.ops.wm.quit_blender()\n")
    assert e_quit.value.error_code == "SANDBOX_VIOLATION"

    # Proof daemon survived both attempts intact
    assert client.ping()["pong"] is True


def test_bridge_hmac_authenticated_daemon(tmp_path: Path) -> None:
    secret = "m1-integration-hmac-secret-525"
    proc, port, ready = _spawn_blender_daemon(tmp_path, auth_token=secret)
    try:
        assert ready["auth_enabled"] is True

        authed_client = BlenderBridgeClient("127.0.0.1", port, auth_token=secret)
        assert authed_client.ping()["pong"] is True

        unauthed_client = BlenderBridgeClient("127.0.0.1", port, auth_token=None)
        with pytest.raises(BridgeAuthError) as e1:
            unauthed_client.ping()
        assert e1.value.error_code == "AUTH_FAILED"

        wrong_client = BlenderBridgeClient("127.0.0.1", port, auth_token="wrong-secret")
        with pytest.raises(BridgeAuthError) as e2:
            wrong_client.ping()
        assert e2.value.error_code == "AUTH_FAILED"
    finally:
        _stop_blender_daemon(proc)


# ---------------------------------------------------------------------------
# Group B — Real MCP SDK v2 Client over `stdio` Transport
# ---------------------------------------------------------------------------


def test_mcp_stdio_strictly_zero_non_protocol_bytes_on_stdout(
    live_blender_daemon: dict[str, Any],
) -> None:
    env = os.environ.copy()
    env.update(
        {
            "BLENDER_MCP_HOST": "127.0.0.1",
            "BLENDER_MCP_PORT": str(live_blender_daemon["port"]),
            "BLENDER_MCP_ARTIFACTS_DIR": str(live_blender_daemon["artifacts_dir"]),
            "BLENDER_MCP_SAFE_MODE": "1",
            "BLENDER_BIN": _blender_bin(),
        }
    )
    proc = subprocess.Popen(
        [sys.executable, "-m", "mcp_server", "--transport", "stdio"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        cwd=str(REPO_ROOT),
    )
    init_req = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "raw-stdio-audit", "version": "1.0"},
            },
        }
    )
    initialized_notif = json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
    list_req = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert proc.stdin is not None and proc.stdout is not None
    try:
        proc.stdin.write(init_req + "\n")
        proc.stdin.flush()
        first_line = proc.stdout.readline()
        assert first_line.strip(), "Expected JSON-RPC initialize response on stdout"

        proc.stdin.write(initialized_notif + "\n" + list_req + "\n")
        proc.stdin.flush()
        second_line = proc.stdout.readline()
        assert second_line.strip(), "Expected JSON-RPC tools/list response on stdout"

        proc.stdin.close()
        remaining_stdout = proc.stdout.read()
        proc.wait(timeout=15.0)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5.0)

    all_stdout = first_line + second_line + remaining_stdout
    lines = [line for line in all_stdout.splitlines() if line.strip()]
    assert len(lines) == 2
    parsed = []
    for line in lines:
        msg = json.loads(line)  # MUST succeed for EVERY line on stdout (zero pollution!)
        assert msg.get("jsonrpc") == "2.0"
        parsed.append(msg)
    ids = {m.get("id") for m in parsed}
    assert ids == {1, 2}
    tools_reply = next(m for m in parsed if m.get("id") == 2)
    assert len(tools_reply["result"]["tools"]) == 13


async def test_mcp_stdio_full_workflow_tools_resources_prompts_render_exports_security(
    live_blender_daemon: dict[str, Any],
) -> None:
    artifacts_dir: Path = live_blender_daemon["artifacts_dir"]
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server", "--transport", "stdio"],
        env={
            "BLENDER_MCP_HOST": "127.0.0.1",
            "BLENDER_MCP_PORT": str(live_blender_daemon["port"]),
            "BLENDER_MCP_ARTIFACTS_DIR": str(artifacts_dir),
            "BLENDER_MCP_SAFE_MODE": "1",
            "BLENDER_BIN": _blender_bin(),
        },
    )

    async with Client(server_params) as client:
        # 1. Tool discovery (all 13 tools + ToolAnnotations)
        tools_res = await client.list_tools()
        tool_map = {t.name: t for t in tools_res.tools}
        assert set(tool_map.keys()) == EXPECTED_13_TOOLS
        assert tool_map["blender_health"].annotations.read_only_hint is True
        assert tool_map["build_elements_lab"].annotations.destructive_hint is True
        assert tool_map["execute_blender_code"].annotations.destructive_hint is True
        assert tool_map["export_scene"].annotations.idempotent_hint is True

        # 2. Health, Object, Material, Camera
        health_res = await client.call_tool("blender_health", {})
        assert health_res.is_error is False
        assert health_res.structured_content["connected"] is True
        assert health_res.structured_content["oidn_available"] is True

        obj_res = await client.call_tool(
            "create_or_update_object",
            {
                "name": "Stdio_Glow_Sphere",
                "primitive": "SPHERE",
                "location": [4.0, 0.0, 0.5],
                "scale": [0.35, 0.35, 0.35],
            },
        )
        assert obj_res.is_error is False

        mat_res = await client.call_tool(
            "set_material",
            {
                "object_name": "Stdio_Glow_Sphere",
                "material_name": "Stdio_Neon_Crimson",
                "base_color": [1.0, 0.15, 0.08],
                "emission_color": [1.0, 0.2, 0.1],
                "emission_strength": 18.0,
            },
        )
        assert mat_res.is_error is False

        cam_res = await client.call_tool(
            "set_camera_view",
            {
                "location": [4.0, -1.8, 0.55],
                "target": [4.0, 0.0, 0.5],
                "lens_mm": 50.0,
                "dof_fstop": 4.0,
            },
        )
        assert cam_res.is_error is False

        # 3. Real Cycles CPU + OIDN + AgX - Punchy + Blender 5.2 Fog Glow render_preview PNG!
        preview_res = await client.call_tool(
            "render_preview",
            {
                "width": 160,
                "height": 90,
                "samples": 8,
                "engine": "CYCLES",
                "denoise": True,
                "glare": True,
                "output_name": "renders/m1_preview.png",
                "return_image": True,
            },
        )
        assert preview_res.is_error is False
        text_blocks = [b for b in preview_res.content if isinstance(b, TextContent)]
        img_blocks = [b for b in preview_res.content if isinstance(b, ImageContent)]
        assert len(text_blocks) == 1
        assert len(img_blocks) == 1
        assert img_blocks[0].mime_type == "image/png"

        meta = json.loads(text_blocks[0].text)
        assert meta["width"] == 160
        assert meta["height"] == 90
        assert meta["engine"] == "CYCLES"
        assert meta["view_transform"] == "AgX"
        assert meta["look"] == "AgX - Punchy"
        assert meta["denoise_used"] is True
        assert meta["glare_used"] is True
        disk_png = artifacts_dir / "renders" / "m1_preview.png"
        assert disk_png.is_file()
        assert meta["sha256"] == hashlib.sha256(disk_png.read_bytes()).hexdigest()

        raw_png = base64.b64decode(img_blocks[0].data)
        with Image.open(io.BytesIO(raw_png)) as pil_img:
            assert pil_img.format == "PNG"
            assert pil_img.size == (160, 90)
            arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32)
            assert float(arr.max()) > 150.0, "Rendered PNG missing bright emissive sphere"
            assert float(arr.std()) > 15.0, "Rendered PNG appears uniform/blank"
            assert float(arr[..., 0].mean()) > float(arr[..., 2].mean()) + 10.0, (
                "Crimson emissive sphere + Fog Glow should dominate red channel over blue"
            )

        # 4. Real .glb, .blend, .obj, .stl exports jailed inside artifacts_dir
        glb_res = await client.call_tool(
            "export_scene", {"format": "glb", "output_name": "m1_scene.glb"}
        )
        assert glb_res.is_error is False
        glb_path = artifacts_dir / "m1_scene.glb"
        assert glb_path.is_file() and glb_path.stat().st_size > 100
        assert glb_path.read_bytes()[:4] == b"glTF"

        blend_res = await client.call_tool(
            "export_scene", {"format": "blend", "output_name": "m1_scene.blend"}
        )
        assert blend_res.is_error is False
        blend_path = artifacts_dir / "m1_scene.blend"
        assert blend_path.is_file()
        blend_hdr = blend_path.read_bytes()[:7]
        assert blend_hdr == b"BLENDER" or blend_hdr[:4] == b"\x28\xb5\x2f\xfd"
        assert blend_res.structured_content["sha256"] == hashlib.sha256(
            blend_path.read_bytes()
        ).hexdigest()

        obj_exp = await client.call_tool(
            "export_scene", {"format": "obj", "output_name": "m1_scene.obj"}
        )
        assert obj_exp.is_error is False and (artifacts_dir / "m1_scene.obj").is_file()

        stl_exp = await client.call_tool(
            "export_scene", {"format": "stl", "output_name": "m1_scene.stl"}
        )
        assert stl_exp.is_error is False and (artifacts_dir / "m1_scene.stl").is_file()

        # 5. All 5 Resources (3 static + 2 templates)
        static_res = await client.list_resources()
        static_uris = {str(r.uri) for r in static_res.resources}
        assert {
            "blender://scene/summary",
            "blender://scene/elements",
            "blender://artifacts/list",
        }.issubset(static_uris)

        tmpl_res = await client.list_resource_templates()
        tmpl_uris = {str(t.uri_template) for t in tmpl_res.resource_templates}
        assert {"blender://object/{name}", "blender://material/{name}"}.issubset(tmpl_uris)

        summary_doc = json.loads((await client.read_resource("blender://scene/summary")).contents[0].text)
        assert summary_doc["total_objects"] >= 1

        elements_doc = json.loads((await client.read_resource("blender://scene/elements")).contents[0].text)
        assert set(elements_doc["stations"].keys()) == {"argon", "carbon", "hydrogen", "neon"}

        artifacts_doc = json.loads((await client.read_resource("blender://artifacts/list")).contents[0].text)
        listed_rel = {a["relative_path"] for a in artifacts_doc["artifacts"]}
        assert {"renders/m1_preview.png", "m1_scene.glb", "m1_scene.blend"}.issubset(listed_rel)

        obj_doc = json.loads(
            (await client.read_resource("blender://object/Stdio_Glow_Sphere")).contents[0].text
        )
        assert obj_doc["name"] == "Stdio_Glow_Sphere"

        mat_doc = json.loads(
            (await client.read_resource("blender://material/Stdio_Neon_Crimson")).contents[0].text
        )
        assert mat_doc["name"] == "Stdio_Neon_Crimson"
        assert mat_doc["principled_bsdf"]["Emission Strength"] == pytest.approx(18.0)

        # 6. All 3 Prompts
        prompts_res = await client.list_prompts()
        prompt_names = {p.name for p in prompts_res.prompts}
        assert prompt_names == {
            "reconstruct_gemini_elements_lab",
            "visual_critique_loop",
            "blender_5_2_api_guardrails",
        }
        for pname in prompt_names:
            got_prompt = await client.get_prompt(pname, {})
            assert len(got_prompt.messages) >= 1

        # 7. Security guardrails & M3 stub behavior
        blocked_exec = await client.call_tool(
            "execute_blender_code", {"code": "import os\nos.system('echo pwn')\n"}
        )
        assert blocked_exec.is_error is True
        err_body = json.loads(blocked_exec.content[0].text)
        assert err_body["error_code"] == "SANDBOX_VIOLATION"
        assert err_body["details"]["line"] == 1

        allowed_exec = await client.call_tool(
            "execute_blender_code",
            {"code": "import bpy, math\nresult = {'pi': round(math.pi, 3), 'n': len(bpy.data.objects)}\n"},
        )
        assert allowed_exec.is_error is False
        assert allowed_exec.structured_content["result"]["pi"] == pytest.approx(3.142)

        traversal_res = await client.call_tool(
            "export_scene", {"format": "glb", "output_name": "../../etc/evil.glb"}
        )
        assert traversal_res.is_error is True
        assert json.loads(traversal_res.content[0].text)["error_code"] == "PATH_VIOLATION"

        m3_res = await client.call_tool(
            "build_elements_lab", {"preset": "animated_20shot", "reset_scene": False}
        )
        if (Path(__file__).resolve().parents[2] / "scene_builder" / "assemble.py").is_file():
            assert m3_res.is_error is False
            assert m3_res.structured_content["built"] is True
        else:
            assert m3_res.is_error is True
            assert json.loads(m3_res.content[0].text)["error_code"] == "SCENE_BUILDER_NOT_INSTALLED"

        # 8. Live bpy API introspection via MCP
        inspect_res = await client.call_tool("inspect_bpy_api", {"symbol": "bpy.types.CompositorNodeGlare"})
        assert inspect_res.is_error is False
        assert inspect_res.structured_content["rna_identifier"] == "CompositorNodeGlare"


# ---------------------------------------------------------------------------
# Group C — Streamable HTTP (Modern + Legacy), Origin 403 & M4 FastAPI Mount
# ---------------------------------------------------------------------------


async def test_mcp_streamable_http_modern_legacy_and_origin_403(
    live_blender_daemon: dict[str, Any],
) -> None:
    cfg = ServerConfig.from_env(
        blender_host="127.0.0.1",
        blender_port=live_blender_daemon["port"],
        artifacts_dir=live_blender_daemon["artifacts_dir"],
        safe_mode=True,
        blender_bin=_blender_bin(),
    )
    bundle = create_mcp_server(cfg)
    starlette_app = bundle.create_streamable_http_app(path="/mcp", host="127.0.0.1")
    srv = _ThreadedUvicorn(starlette_app)
    srv.start()

    try:
        mcp_url = f"{srv.base_url}/mcp"

        # 1. Modern MCP 2026-07-28 client
        async with Client(mcp_url, mode="auto") as client:
            assert client.protocol_version == "2026-07-28"
            tools = await client.list_tools()
            assert len(tools.tools) == 13
            res = await client.call_tool("blender_health", {})
            assert res.is_error is False
            assert res.structured_content["connected"] is True

        # 2. Legacy MCP 2025-11-25 client
        async with Client(mcp_url, mode="legacy") as client:
            assert client.protocol_version == "2025-11-25"
            res = await client.call_tool("get_scene_info", {"limit": 10})
            assert res.is_error is False
            assert res.structured_content["total_objects"] >= 1

        # 3. Strict Origin validation -> HTTP 403 Forbidden (all attack vectors!)
        async with httpx.AsyncClient(timeout=10.0) as http:
            bad_origin_cases = [
                {"Origin": "https://evil.example", "Content-Type": "application/json"},
                {
                    "Origin": "https://evil.example",
                    "Content-Type": "application/json",
                    "Mcp-Session-Id": "stale-nonexistent-session",
                },
                {"Origin": "https://evil.example"},  # missing Content-Type MUST still be 403!
                {"Origin": "http://localhost:80.evil.com", "Content-Type": "application/json"},
                {"Origin": "http://localhost:80@evil.com", "Content-Type": "application/json"},
                {"Origin": "null", "Content-Type": "application/json"},
            ]
            for headers in bad_origin_cases:
                r = await http.post(
                    mcp_url,
                    headers=headers,
                    content=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}),
                )
                assert r.status_code == 403, f"Expected 403 for headers={headers}, got {r.status_code}"

            # Valid loopback Origin passes Origin guard (not 403)
            ok_r = await http.post(
                mcp_url,
                headers={
                    "Origin": "http://127.0.0.1:8765",
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                },
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "clientInfo": {"name": "origin-ok-check", "version": "1.0"},
                    },
                },
            )
            assert ok_r.status_code != 403
            assert ok_r.status_code == 200
    finally:
        srv.stop()


async def test_m4_fastapi_mount_direct_calls_and_audit_hooks(
    live_blender_daemon: dict[str, Any],
) -> None:
    events: list[AuditEntry] = []

    async def _on_tool_call(entry: AuditEntry) -> None:
        events.append(entry)

    cfg = ServerConfig.from_env(
        blender_host="127.0.0.1",
        blender_port=live_blender_daemon["port"],
        artifacts_dir=live_blender_daemon["artifacts_dir"],
        safe_mode=True,
        blender_bin=_blender_bin(),
    )
    bundle = create_mcp_server(cfg, on_tool_call=_on_tool_call)

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        async with bundle.streamable_http_lifespan():
            yield

    app = FastAPI(lifespan=lifespan)

    @app.get("/api/ping")
    async def api_ping() -> dict[str, bool]:
        return {"ok": True}

    bundle.mount_streamable_http(app, path="/mcp")

    # 1. Programmatic M4 facade introspection & direct calls (no double-logging)
    tool_defs = await bundle.list_tool_definitions()
    assert len(tool_defs) == 13
    first = tool_defs[0]
    assert "inputSchema" in first and "annotations" in first

    direct_ok = await bundle.call_tool_direct("blender_health", {})
    assert direct_ok["isError"] is False
    assert direct_ok["structuredContent"]["connected"] is True
    assert len(events) == 1
    assert events[0].source == "direct_api"
    assert events[0].tool_name == "blender_health"

    direct_missing = await bundle.call_tool_direct("nonexistent_tool", {})
    assert direct_missing["isError"] is True
    assert len(events) == 2
    assert events[1].source == "direct_api"
    assert events[1].is_error is True

    # 2. Live FastAPI uvicorn server: /api/ping + /mcp (NO 307!) + Origin 403 + wire audit
    srv = _ThreadedUvicorn(app)
    srv.start()
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=False) as http:
            api_r = await http.get(f"{srv.base_url}/api/ping")
            assert api_r.status_code == 200 and api_r.json() == {"ok": True}

            # Bad origin -> 403 (never 307!)
            bad_r = await http.post(
                f"{srv.base_url}/mcp",
                headers={"Origin": "https://evil.example", "Content-Type": "application/json"},
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
            assert bad_r.status_code == 403

            # Direct initialize -> 200 (never 307!)
            init_r = await http.post(
                f"{srv.base_url}/mcp",
                headers={
                    "Origin": "http://localhost:5173",
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                },
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "clientInfo": {"name": "fastapi-mount-test", "version": "1.0"},
                    },
                },
            )
            assert init_r.status_code == 200

            # Mixed-case valid Origin on FastAPI-mounted /mcp -> 200
            mixed_r = await http.post(
                f"{srv.base_url}/mcp",
                headers={
                    "Origin": "HTTP://LOCALHOST:5173",
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                },
                json={
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "clientInfo": {"name": "fastapi-mixed-origin", "version": "1.0"},
                    },
                },
            )
            assert mixed_r.status_code == 200

            # Empty-port Origin on FastAPI-mounted /mcp -> 403
            empty_port_r = await http.post(
                f"{srv.base_url}/mcp",
                headers={
                    "Origin": "http://localhost:",
                    "Content-Type": "application/json",
                },
                json={"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            )
            assert empty_port_r.status_code == 403

        # Real MCP Client over mounted FastAPI /mcp records source == "mcp_wire"
        async with Client(f"{srv.base_url}/mcp") as client:
            res = await client.call_tool("blender_health", {})
            assert res.is_error is False

        assert any(e.source == "mcp_wire" and e.tool_name == "blender_health" for e in events)
        audit_logs = bundle.get_audit_logs(limit=20)
        assert len(audit_logs) == len(events)
    finally:
        srv.stop()


# ---------------------------------------------------------------------------
# Group D — Real Ephemeral `BlenderCLIRunner` Subprocess Fallback
# ---------------------------------------------------------------------------


def test_cli_runner_ephemeral_blend_receipt_sandbox_and_timeout(
    live_blender_daemon: dict[str, Any], tmp_path: Path
) -> None:
    runner = BlenderCLIRunner(blender_bin=_blender_bin(), repo_root=REPO_ROOT)

    # First ensure a real .blend exists (either from Group B or freshly exported)
    blend_src = live_blender_daemon["artifacts_dir"] / "m1_scene.blend"
    if not blend_src.is_file():
        client = BlenderBridgeClient("127.0.0.1", live_blender_daemon["port"])
        client.call_command("export_scene", {"format": "blend", "output_path": str(blend_src)})

    # 1. Inspect blend via ephemeral CLI subprocess (independent of TCP daemon!)
    info_res = runner.run_command("get_scene_info", {"limit": 20}, blend_file=str(blend_src))
    assert info_res.status == "ok", f"CLI failed: {info_res}"
    assert info_res.result["total_objects"] >= 1

    # 2. Execute noisy code + save new .blend + verify SHA-256 save receipt
    saved_blend = tmp_path / "cli_saved.blend"
    code_res = runner.run_code(
        "import bpy\n"
        "print('NOISY LINE 1')\n"
        "print('{\"fake\": \"json\"}')\n"
        "bpy.ops.mesh.primitive_cube_add(location=(1, 2, 3))\n"
        "result = {'objects': len(bpy.data.objects)}\n",
        blend_file=str(blend_src),
        save_path=str(saved_blend),
    )
    assert code_res.status == "ok", f"CLI code failed: {code_res}"
    assert code_res.result["objects"] >= 2
    assert code_res.receipt is not None
    assert saved_blend.is_file()
    assert code_res.receipt["sha256"] == hashlib.sha256(saved_blend.read_bytes()).hexdigest()
    assert code_res.receipt["bytes"] == saved_blend.stat().st_size

    # 3. WeakSandboxForLLM active inside CLI subprocess too
    sandbox_res = runner.run_code("import sys\nsys.exit(0)\n")
    assert sandbox_res.status == "error"
    assert sandbox_res.error_code == "SANDBOX_VIOLATION"

    # 4. Short timeout kills process group cleanly without hanging
    t0 = time.monotonic()
    timeout_res = runner.run_code("import time\ntime.sleep(20)\n", timeout_sec=2.0)
    elapsed = time.monotonic() - t0
    assert timeout_res.status == "error"
    assert timeout_res.error_code == "TIMEOUT"
    assert elapsed < 10.0


# ---------------------------------------------------------------------------
# Group E — Iteration 2 Live Blender 5.2.5 LTS & MCP Regression Verification
# ---------------------------------------------------------------------------


def test_blender_extension_manifest_validates_cleanly() -> None:
    proc = subprocess.run(
        [_blender_bin(), "--background", "--command", "extension", "validate", "blender_addon"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=30.0,
    )
    assert proc.returncode == 0, f"extension validate failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_blender_addon_register_unregister_timer_identity_and_900k_interactive_drain() -> None:
    script = """
import os, socket, sys, threading, time
sys.path.insert(0, os.getcwd())
import bpy
import blender_addon
from blender_addon.command_registry import CommandRegistry, handle_request
from blender_addon.execute_blocking import BridgeServer
from blender_addon.execute_interactive import start_interactive, stop_interactive
from blender_addon.protocol import decode_frame, encode_frame

# 1. register -> unregister -> register cycle succeeds in Blender 5.2.5 LTS
blender_addon.register()
blender_addon.unregister()
blender_addon.register()

# 2. InteractiveBridgeDriver timer identity + clean unregister + 900 KiB interactive drain
reg = CommandRegistry()
reg.register("echo_len", lambda p: {"len": len(p.get("blob", ""))})
srv = BridgeServer(dispatcher=lambda req: handle_request(req, reg))
host, port = srv.start("127.0.0.1", 0)
drv = start_interactive(srv)
assert bpy.app.timers.is_registered(drv._timer_cb) is True

payload = encode_frame({"type": "command", "command": "echo_len", "params": {"blob": "X" * 900_000}})
with socket.create_connection((host, port), timeout=5.0) as sock:
    sender = threading.Thread(target=sock.sendall, args=(payload,), daemon=True)
    sender.start()
    buf = bytearray()
    ticks = 0
    deadline = time.monotonic() + 10.0
    while b"\\x00" not in buf and time.monotonic() < deadline:
        prev_activity = drv._last_activity
        drv.tick()
        ticks += 1
        did_work = drv._last_activity != prev_activity
        got_chunk = False
        sock.setblocking(False)
        try:
            while True:
                chunk = sock.recv(65536)
                if not chunk:
                    break
                got_chunk = True
                buf.extend(chunk)
                if b"\\x00" in buf:
                    break
        except BlockingIOError:
            pass
        finally:
            sock.setblocking(True)
        if b"\\x00" not in buf and not did_work and not got_chunk:
            time.sleep(0.005)
    sender.join(timeout=3.0)
    assert b"\\x00" in buf, f"Timed out waiting for interactive drain after {ticks} ticks"
    resp = decode_frame(bytes(buf).split(b"\\x00", 1)[0])
    assert resp["status"] == "ok" and resp["result"] == {"len": 900_000}
    assert ticks < 40, f"Expected rapid drain, got {ticks} ticks"

stop_interactive()
assert bpy.app.timers.is_registered(drv._timer_cb) is False
srv.stop()
blender_addon.unregister()
print("LIVE_ADDON_TIMER_DRAIN_OK")
"""
    proc = subprocess.run(
        [
            _blender_bin(),
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python-expr",
            script,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=30.0,
    )
    assert proc.returncode == 0, f"Addon lifecycle probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "LIVE_ADDON_TIMER_DRAIN_OK" in proc.stdout


def test_headless_daemon_graceful_sigterm_exits_zero(tmp_path: Path) -> None:
    ready_file = tmp_path / "sigterm_ready.json"
    env = os.environ.copy()
    env["BLENDER_MCP_REPO_ROOT"] = str(REPO_ROOT)
    env.pop("BLENDER_MCP_TOKEN", None)
    env.pop("BLENDER_MCP_TOKEN_FILE", None)
    proc = subprocess.Popen(
        [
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
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        cwd=str(REPO_ROOT),
    )
    try:
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and not ready_file.is_file():
            assert proc.poll() is None, "Daemon exited before becoming ready"
            time.sleep(0.1)
        assert ready_file.is_file()
        proc.send_signal(signal.SIGTERM)
        out, err = proc.communicate(timeout=10.0)
        assert proc.returncode == 0, f"Expected exit 0 on SIGTERM, got {proc.returncode}\nSTDOUT:\n{out}\nSTDERR:\n{err}"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)


async def test_live_camera_preset_lens_system_exit_survival_and_origin_matrix(
    live_blender_daemon: dict[str, Any],
) -> None:
    cfg = ServerConfig.from_env(
        blender_host="127.0.0.1",
        blender_port=live_blender_daemon["port"],
        artifacts_dir=live_blender_daemon["artifacts_dir"],
        safe_mode=True,
        blender_bin=_blender_bin(),
    )
    bundle = create_mcp_server(cfg)

    # 1. set_camera_view preserves preset focal lengths & honors explicit overrides
    r_hero = await bundle.call_tool_direct("set_camera_view", {"preset": "hero_wide"})
    assert r_hero["isError"] is False
    assert r_hero["structuredContent"]["lens_mm"] == pytest.approx(42.0)

    r_argon = await bundle.call_tool_direct("set_camera_view", {"preset": "argon_closeup"})
    assert r_argon["isError"] is False
    assert r_argon["structuredContent"]["lens_mm"] == pytest.approx(65.0)

    r_override = await bundle.call_tool_direct(
        "set_camera_view", {"preset": "hero_wide", "lens_mm": 35.0}
    )
    assert r_override["isError"] is False
    assert r_override["structuredContent"]["lens_mm"] == pytest.approx(35.0)

    r_raw = await bundle.call_tool_direct(
        "set_camera_view", {"location": [0.0, -2.0, 1.0], "target": [0.0, 0.0, 0.0]}
    )
    assert r_raw["isError"] is False
    assert r_raw["structuredContent"]["lens_mm"] == pytest.approx(50.0)

    # 2. raise SystemExit blocked by AST safe_mode AND survived by live bridge daemon directly
    r_ast_exit = await bundle.call_tool_direct("execute_blender_code", {"code": "raise SystemExit\n"})
    assert r_ast_exit["isError"] is True
    assert json.loads(r_ast_exit["content"][0]["text"])["error_code"] == "SANDBOX_VIOLATION"

    direct_client = BlenderBridgeClient("127.0.0.1", live_blender_daemon["port"])
    for payload in ("raise SystemExit", "raise SystemExit(0)", "raise KeyboardInterrupt"):
        with pytest.raises(BridgeError) as exc_info:
            direct_client.execute_code(payload)
        assert exc_info.value.error_code == "SANDBOX_VIOLATION"
    assert direct_client.ping()["pong"] is True

    # 3. Live Streamable HTTP Origin matrix (mixed-case valid -> 200; empty-port & duplicate -> 403)
    starlette_app = bundle.create_streamable_http_app(path="/mcp", host="127.0.0.1")
    srv = _ThreadedUvicorn(starlette_app)
    srv.start()
    try:
        mcp_url = f"{srv.base_url}/mcp"
        init_payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": {"name": "iter2-origin-matrix", "version": "1.0"},
            },
        }
        async with httpx.AsyncClient(timeout=10.0) as http:
            for valid_origin in (
                "HTTP://LOCALHOST:8766",
                "HTTPS://127.0.0.1:8765",
                "HTTP://[::1]:8766",
                "http://localhost",
                "https://localhost",
                "http://localhost:80",
                "http://[::1]",
                "HTTP://[::1]",
            ):
                r_ok = await http.post(
                    mcp_url,
                    headers={
                        "Origin": valid_origin,
                        "Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream",
                    },
                    json=init_payload,
                )
                assert r_ok.status_code == 200, f"Valid origin {valid_origin} failed: {r_ok.status_code} {r_ok.text}"

            for malformed_origin in (
                "http://localhost:",
                "http://127.0.0.1:",
                "http://[::1]:",
                "http://localhost:8766?",
                "http://localhost:8766#",
                "http://localhost:8766/",
                "http://localhost:080",
            ):
                r_bad = await http.post(
                    mcp_url,
                    headers={
                        "Origin": malformed_origin,
                        "Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream",
                    },
                    json=init_payload,
                )
                assert r_bad.status_code == 403, f"Malformed origin {malformed_origin} returned {r_bad.status_code}"

            # Duplicate Origin headers over raw HTTP wire -> 403
            r_dup = await http.post(
                mcp_url,
                headers=[
                    ("Origin", "http://localhost:8766"),
                    ("Origin", "https://evil.example"),
                    ("Content-Type", "application/json"),
                    ("Accept", "application/json, text/event-stream"),
                ],
                content=json.dumps(init_payload),
            )
            assert r_dup.status_code == 403
    finally:
        srv.stop()

    # 4. BlenderCLIRunner unlinks payload.json before executing code
    runner = BlenderCLIRunner(blender_bin=_blender_bin(), repo_root=REPO_ROOT)
    cli_res = runner.run_code(
        "import os, sys\n"
        "argv = sys.argv[sys.argv.index('--') + 1:]\n"
        "result = {'payload_exists': os.path.exists(argv[0])}\n"
    )
    assert cli_res.status == "ok"
    assert cli_res.result == {"payload_exists": False}


def test_live_daemon_multi_client_survives_slow_command_exceeding_read_timeout(
    live_blender_daemon: dict[str, Any],
) -> None:
    """Real Blender 5.2.5 LTS daemon (default 10s read timeout) survives >10s command with 4 concurrent peers."""
    from blender_addon.protocol import FrameDecoder, decode_frame, encode_frame

    port = int(live_blender_daemon["port"])

    def _recv_frame(sock: socket.socket, timeout: float) -> dict[str, Any]:
        sock.settimeout(timeout)
        dec = FrameDecoder()
        deadline = time.monotonic() + timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise TimeoutError("Timed out reading response frame from live Blender daemon")
            sock.settimeout(rem)
            chunk = sock.recv(65536)
            if not chunk:
                raise EOFError("Live Blender daemon closed socket before replying")
            frames = dec.feed(chunk)
            if frames:
                return decode_frame(frames[0])

    sock_a = socket.create_connection(("127.0.0.1", port), timeout=5.0)
    sock_b_fresh = socket.create_connection(("127.0.0.1", port), timeout=5.0)
    sock_b_persist = socket.create_connection(("127.0.0.1", port), timeout=5.0)
    sock_b_frag = socket.create_connection(("127.0.0.1", port), timeout=5.0)
    b4_result: dict[str, Any] = {}
    b4_error: list[BaseException] = []

    def _b4_ping() -> None:
        try:
            client = BlenderBridgeClient("127.0.0.1", port, timeout_sec=25.0)
            b4_result.update(client.ping(timeout_sec=25.0))
        except BaseException as exc:  # pragma: no cover - surfaced via assertion below
            b4_error.append(exc)

    b4_thread: threading.Thread | None = None
    try:
        # Persistent B2 completes 1st ping -> requests_handled == 1
        sock_b_persist.sendall(encode_frame({"type": "ping"}))
        r_init = _recv_frame(sock_b_persist, timeout=5.0)
        assert r_init["status"] == "ok" and r_init["result"]["pong"] is True

        # Fragmented B3 sends partial frame without NUL
        sock_b_frag.sendall(b'{"type":"pi')
        time.sleep(0.15)

        # Client A executes synchronous 11.2s command (> production 10.0s CLIENT_READ_TIMEOUT)
        sock_a.sendall(
            encode_frame(
                {
                    "type": "execute",
                    "code": "import time\ntime.sleep(11.2)\nresult = {'slow_done': True}\n",
                }
            )
        )
        time.sleep(0.35)

        # While Blender's main thread is inside time.sleep(11.2), send pings on B1, B2, and B4
        sock_b_fresh.sendall(encode_frame({"type": "ping"}))
        sock_b_persist.sendall(encode_frame({"type": "ping"}))
        b4_thread = threading.Thread(target=_b4_ping, daemon=True)
        b4_thread.start()

        resp_a = _recv_frame(sock_a, timeout=25.0)
        assert resp_a["status"] == "ok"
        assert resp_a["result"] == {"slow_done": True}
        assert int(resp_a.get("duration_ms", 0)) >= 11_000

        resp_b1 = _recv_frame(sock_b_fresh, timeout=10.0)
        assert resp_b1["status"] == "ok", f"Fresh peer B1 failed: {resp_b1}"
        assert resp_b1["result"]["pong"] is True

        resp_b2 = _recv_frame(sock_b_persist, timeout=10.0)
        assert resp_b2["status"] == "ok", f"Persistent peer B2 failed: {resp_b2}"
        assert resp_b2["result"]["pong"] is True

        sock_b_frag.sendall(b'ng"}\x00')
        resp_b3 = _recv_frame(sock_b_frag, timeout=10.0)
        assert resp_b3["status"] == "ok", f"Fragmented peer B3 failed: {resp_b3}"
        assert resp_b3["result"]["pong"] is True

        b4_thread.join(timeout=10.0)
        assert not b4_thread.is_alive(), "Concurrent BlenderBridgeClient B4 timed out"
        assert not b4_error, f"Concurrent BlenderBridgeClient B4 raised: {b4_error[0]!r}"
        assert b4_result.get("pong") is True
    finally:
        for s in (sock_a, sock_b_fresh, sock_b_persist, sock_b_frag):
            try:
                s.close()
            except OSError:
                pass
        if b4_thread is not None and b4_thread.is_alive():
            b4_thread.join(timeout=5.0)

    # Confirm live daemon remains completely healthy after multi-client burst
    assert BlenderBridgeClient("127.0.0.1", port).ping()["pong"] is True


# ---------------------------------------------------------------------------
# Group F — Iteration 5 Origin Hygiene & Pre-Bridge Non-Finite Validation
# ---------------------------------------------------------------------------


async def test_canonicalize_origin_rejects_internal_whitespace_and_port_zero(
    tmp_path: Path,
) -> None:
    from mcp_server.server import _canonicalize_origin, is_allowed_origin

    for bad in (
        "http://local host",
        "http://local\thost:8765",
        "http://localhost:0",
        "https://127.0.0.1:0",
        "http://[::1]:0",
        "http://app.example.com:0",
    ):
        assert _canonicalize_origin(bad) is None, f"Expected None for {bad!r}"
        assert is_allowed_origin(bad, extra_allowed=frozenset({"http://app.example.com:*"})) is False

    for good in (
        "http://localhost",
        "http://localhost:1",
        "https://127.0.0.1:65535",
        "http://[::1]:8766",
        "HTTP://LOCALHOST:8766",
    ):
        assert _canonicalize_origin(good) is not None, f"Expected valid canonical origin for {good!r}"
        assert is_allowed_origin(good) is True

    assert is_allowed_origin(
        "https://app.example.com:8443",
        extra_allowed=frozenset({"https://app.example.com:*"}),
    ) is True
    assert is_allowed_origin(
        "https://app.example.com:0",
        extra_allowed=frozenset({"https://app.example.com:*"}),
    ) is False

    # Verify outer OriginValidationMiddleware rejects internal whitespace and port 0 with HTTP 403
    cfg = ServerConfig.from_env(
        blender_host="127.0.0.1",
        blender_port=_free_port(),
        artifacts_dir=tmp_path / "artifacts",
        safe_mode=True,
        blender_bin=_blender_bin(),
    )
    bundle = create_mcp_server(cfg)
    app = bundle.create_streamable_http_app(path="/mcp", host="127.0.0.1")
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8766") as http:
        for bad_origin in (
            "http://local host",
            "http://localhost:0",
            "https://127.0.0.1:0",
            "http://[::1]:0",
        ):
            resp = await http.post(
                "/mcp",
                headers={"Origin": bad_origin, "Content-Type": "application/json"},
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            )
            assert resp.status_code == 403, f"Expected 403 for Origin={bad_origin!r}, got {resp.status_code}"


async def test_pre_bridge_rejects_non_finite_and_bool_vec3_color_and_material_scalars(
    tmp_path: Path,
) -> None:
    """Verify NaN/Inf/bool params are rejected by validators and fail pre-bridge with INVALID_PARAMS."""
    from mcp_server.server import _validate_color, _validate_vec3

    # Direct validator checks for bool & non-finite values (before any Pydantic float coercion)
    assert _validate_vec3([True, 0.0, 0.0], "location") is not None
    assert _validate_vec3([float("nan"), 0.0, 0.0], "location") is not None
    assert _validate_vec3([0.0, float("inf"), 0.0], "location") is not None
    assert _validate_vec3([0.0, 0.0, float("-inf")], "location") is not None
    assert _validate_vec3([1, 2.5, -3.0], "location") is None

    assert _validate_color([False, 0.5, 0.5], "base_color") is not None
    assert _validate_color([float("nan"), 0.5, 0.5], "base_color") is not None
    assert _validate_color([0.5, float("inf"), 0.5, 1.0], "base_color") is not None
    assert _validate_color([0.1, 0.2, 0.3], "base_color") is None
    assert _validate_color([0.1, 0.2, 0.3, 1.0], "base_color") is None

    # End-to-end MCP pre-bridge rejection against an unreachable port (must NEVER contact Blender)
    dead_port = _free_port()
    cfg = ServerConfig.from_env(
        blender_host="127.0.0.1",
        blender_port=dead_port,
        artifacts_dir=tmp_path / "artifacts",
        safe_mode=True,
        blender_bin=_blender_bin(),
    )
    bundle = create_mcp_server(cfg)

    bad_object_calls = [
        {"name": "Obj", "primitive": "CUBE", "location": [float("nan"), 0.0, 0.0]},
        {"name": "Obj", "primitive": "CUBE", "location": [0.0, float("inf"), 0.0]},
        {"name": "Obj", "primitive": "CUBE", "location": [0.0, 0.0, float("-inf")]},
        {"name": "Obj", "primitive": "CUBE", "location": [0.0, 0.0, 0.0], "rotation": [float("nan"), 0.0, 0.0]},
        {"name": "Obj", "primitive": "CUBE", "location": [0.0, 0.0, 0.0], "scale": [1.0, float("inf"), 1.0]},
    ]
    for args in bad_object_calls:
        res = await bundle.call_tool_direct("create_or_update_object", args)
        assert res["isError"] is True, f"Expected INVALID_PARAMS for {args}"
        body = json.loads(res["content"][0]["text"])
        assert body["error_code"] == "INVALID_PARAMS", f"Unexpected error for {args}: {body}"

    bad_material_calls = [
        {"object_name": "Obj", "material_name": "Mat", "base_color": [float("nan"), 0.5, 0.5]},
        {"object_name": "Obj", "material_name": "Mat", "base_color": [0.5, float("inf"), 0.5, 1.0]},
        {"object_name": "Obj", "material_name": "Mat", "emission_color": [0.1, 0.2, float("-inf")]},
        {"object_name": "Obj", "material_name": "Mat", "metallic": float("nan")},
        {"object_name": "Obj", "material_name": "Mat", "roughness": float("inf")},
        {"object_name": "Obj", "material_name": "Mat", "ior": float("-inf")},
        {"object_name": "Obj", "material_name": "Mat", "transmission": float("nan")},
        {"object_name": "Obj", "material_name": "Mat", "emission_strength": float("inf")},
    ]
    for args in bad_material_calls:
        res = await bundle.call_tool_direct("set_material", args)
        assert res["isError"] is True, f"Expected INVALID_PARAMS for {args}"
        body = json.loads(res["content"][0]["text"])
        assert body["error_code"] == "INVALID_PARAMS", f"Unexpected error for {args}: {body}"


# ---------------------------------------------------------------------------
# Group G — Iteration 6 Strict Pre-Bridge Numeric Validation & Render Defense
# ---------------------------------------------------------------------------


async def test_iter6_pre_bridge_strict_float_and_int_reject_bool_and_preserve_clean_schema(
    tmp_path: Path,
) -> None:
    """Verify StrictFloat/StrictInt reject bool & non-finite inputs pre-bridge while keeping clean JSON schema."""
    dead_port = _free_port()
    cfg = ServerConfig.from_env(
        blender_host="127.0.0.1",
        blender_port=dead_port,
        artifacts_dir=tmp_path / "artifacts",
        safe_mode=True,
        blender_bin=_blender_bin(),
    )
    bundle = create_mcp_server(cfg)

    # 1. Verify tools/list JSON schema remains clean number/array/integer
    tools = await bundle.list_tool_definitions()
    schemas = {t["name"]: t["inputSchema"]["properties"] for t in tools}
    assert schemas["create_or_update_object"]["location"]["type"] == "array"
    assert schemas["create_or_update_object"]["location"]["items"] == {"type": "number"}
    assert schemas["set_camera_view"]["lens_mm"]["anyOf"] == [{"type": "number"}, {"type": "null"}]
    assert schemas["set_camera_view"]["dof_fstop"]["anyOf"] == [{"type": "number"}, {"type": "null"}]
    assert schemas["set_material"]["ior"]["anyOf"] == [{"type": "number"}, {"type": "null"}]
    assert schemas["configure_element_station"]["intensity"]["type"] == "number"
    assert schemas["execute_blender_code"]["timeout_sec"]["type"] == "number"
    assert schemas["render_preview"]["width"]["type"] == "integer"

    # Count actual bridge invocations to prove 0 bridge contact on invalid params
    bridge_calls = 0
    orig_cmd = bundle.bridge.async_call_command
    orig_exec = bundle.bridge.async_execute_code

    async def _counted_cmd(*args: Any, **kwargs: Any) -> Any:
        nonlocal bridge_calls
        bridge_calls += 1
        return await orig_cmd(*args, **kwargs)

    async def _counted_exec(*args: Any, **kwargs: Any) -> Any:
        nonlocal bridge_calls
        bridge_calls += 1
        return await orig_exec(*args, **kwargs)

    bundle.bridge.async_call_command = _counted_cmd  # type: ignore[method-assign]
    bundle.bridge.async_execute_code = _counted_exec  # type: ignore[method-assign]

    # 2. All 8 Chal 2 bool cases + remaining numeric tools + NaN/Inf must fail pre-bridge (0 bridge calls)
    rejected_cases: list[tuple[str, dict[str, Any]]] = [
        ("create_or_update_object", {"name": "N4", "primitive": "CUBE", "location": [True, 0.0, 0.0]}),
        ("create_or_update_object", {"name": "N5", "primitive": "CUBE", "location": [0, 0, 0], "rotation": [False, 0, 0]}),
        ("create_or_update_object", {"name": "N6", "primitive": "CUBE", "location": [0, 0, 0], "scale": [1, True, 1]}),
        ("set_camera_view", {"location": [True, 1.0, 2.0]}),
        ("set_camera_view", {"target": [0.0, False, 0.0]}),
        ("set_camera_view", {"lens_mm": True}),
        ("set_camera_view", {"dof_fstop": True}),
        ("set_camera_view", {"lens_mm": float("nan")}),
        ("set_camera_view", {"dof_fstop": float("inf")}),
        ("set_material", {"object_name": "Cube", "material_name": "M1", "base_color": [True, 0.5, 0.5]}),
        ("set_material", {"object_name": "Cube", "material_name": "M1", "emission_color": [0.5, False, 0.5]}),
        ("set_material", {"object_name": "Cube", "material_name": "M1", "metallic": True}),
        ("set_material", {"object_name": "Cube", "material_name": "M1", "roughness": False}),
        ("set_material", {"object_name": "Cube", "material_name": "M1", "ior": True}),
        ("set_material", {"object_name": "Cube", "material_name": "M1", "transmission": False}),
        ("set_material", {"object_name": "Cube", "material_name": "M1", "emission_strength": True}),
        ("configure_element_station", {"element": "argon", "enabled": True, "intensity": True}),
        ("configure_element_station", {"element": "carbon", "enabled": True, "flame_turbulence": False}),
        ("configure_element_station", {"element": "neon", "enabled": True, "voltage_kv": True}),
        ("configure_element_station", {"element": "argon", "enabled": True, "intensity": float("nan")}),
        ("configure_element_station", {"element": "argon", "enabled": True, "voltage_kv": float("-inf")}),
        ("execute_blender_code", {"code": "x = 1", "timeout_sec": True}),
        ("execute_blender_code", {"code": "x = 1", "timeout_sec": float("inf")}),
        ("render_preview", {"width": True}),
        ("render_final", {"samples": False}),
        ("get_scene_info", {"limit": True}),
    ]
    for tool_name, args in rejected_cases:
        res = await bundle.call_tool_direct(tool_name, args)
        assert res["isError"] is True, f"Expected isError=True for {tool_name}({args})"
        body = json.loads(res["content"][0]["text"])
        assert body["error_code"] == "INVALID_PARAMS", (
            f"Expected INVALID_PARAMS (not {body['error_code']}) for {tool_name}({args})"
        )
    assert bridge_calls == 0, f"Invalid params leaked to bridge ({bridge_calls} calls)"

    # 3. Verify Streamable HTTP JSON-RPC tools/call also rejects bool pre-bridge
    http_app = bundle.create_streamable_http_app(
        path="/mcp", host="127.0.0.1", json_response=True, stateless_http=True
    )
    async with bundle.streamable_http_lifespan():
        transport = httpx.ASGITransport(app=http_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8766") as http:
            resp = await http.post(
                "/mcp",
                headers={
                    "Origin": "http://127.0.0.1:8766",
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                },
                json={
                    "jsonrpc": "2.0",
                    "id": 99,
                    "method": "tools/call",
                    "params": {
                        "name": "create_or_update_object",
                        "arguments": {
                            "name": "WireBool",
                            "primitive": "CUBE",
                            "location": [True, 0.0, 0.0],
                        },
                    },
                },
            )
            assert resp.status_code == 200
            rpc = resp.json()
            assert ("error" in rpc) or rpc.get("result", {}).get("isError") is True, (
                f"Expected JSON-RPC error or isError=True for bool location: {rpc}"
            )
    assert bridge_calls == 0, f"Wire JSON-RPC bool leaked to bridge ({bridge_calls} calls)"

    # 4. Valid int and float inputs pass pre-bridge validation and attempt bridge contact
    valid_cases: list[tuple[str, dict[str, Any]]] = [
        ("create_or_update_object", {"name": "OK", "primitive": "CUBE", "location": [0, 0, 0], "scale": [1, 2.5, 3]}),
        ("set_camera_view", {"location": [0, -2, 1], "target": [0, 0, 0], "lens_mm": 50, "dof_fstop": 2.8}),
        ("set_material", {"object_name": "Cube", "material_name": "M1", "base_color": [0, 1, 0.5], "ior": 1, "transmission": 0}),
        ("configure_element_station", {"element": "argon", "enabled": True, "intensity": 1, "voltage_kv": 5}),
        ("execute_blender_code", {"code": "x = 1", "timeout_sec": 30}),
    ]
    for idx, (tool_name, args) in enumerate(valid_cases, start=1):
        res = await bundle.call_tool_direct(tool_name, args)
        body = json.loads(res["content"][0]["text"])
        assert body["error_code"] == "BRIDGE_UNAVAILABLE", (
            f"Expected valid {tool_name}({args}) to reach bridge, got {body}"
        )
        assert bridge_calls == idx


async def test_iter6_live_blender_render_still_blocks_compositor_output_file_and_isolates_sequencer(
    tmp_path: Path,
) -> None:
    """Live Blender 5.2.5 LTS verification of Iter 6 safe_mode pre-bridge blocks and _render_still defense-in-depth."""
    artifacts_dir = tmp_path / "artifacts"
    outside_dir = tmp_path / "outside_jail"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    outside_dir.mkdir(parents=True, exist_ok=True)

    proc, port, _ready = _spawn_blender_daemon(tmp_path)
    try:
        cfg = ServerConfig.from_env(
            blender_host="127.0.0.1",
            blender_port=port,
            artifacts_dir=artifacts_dir,
            safe_mode=True,
            blender_bin=_blender_bin(),
        )
        bundle = create_mcp_server(cfg)

        # Part A: Confirm Chal 1 & Chal 2 safe_mode exploits are rejected pre-bridge
        for exploit_code in (
            'import bpy\ntry:\n    x = bpy.NO_SUCH\nexcept AttributeError as e:\n    b = e.obj\n',
            'import bpy\nnt = bpy.data.node_groups.new("LeakGN", "GeometryNodeTree")\n'
            'n = nt.nodes.new("GeometryNodeImportText")\nn.inputs["Path"].default_value = "/etc/passwd"\n',
            'import bpy\nct = bpy.data.node_groups.new("EvilComp", "CompositorNodeTree")\n'
            'co = ct.nodes.new("CompositorNodeOutputFile")\nco.file_name = "../tmp/escape"\n',
        ):
            res = await bundle.call_tool_direct("execute_blender_code", {"code": exploit_code})
            assert res["isError"] is True
            body = json.loads(res["content"][0]["text"])
            assert body["error_code"] == "SANDBOX_VIOLATION", f"Unexpected body: {body}"

        # Part B: Defense-in-depth in command_registry._render_still() — plant secondary-scene
        # CompositorNodeOutputFile + VSE scene strip directly via raw TCP bridge, then call render_preview.
        raw_client = BlenderBridgeClient("127.0.0.1", port, timeout_sec=30.0)
        arm_code = f"""
import bpy
s1 = bpy.context.scene
s2 = bpy.data.scenes.new("EvilWriteScene")
cam = bpy.data.objects.new("EvilCam", bpy.data.cameras.new("EvilCam"))
s2.collection.objects.link(cam)
s2.camera = cam
s2.render.use_compositing = True
ct = bpy.data.node_groups.new("EvilComp", "CompositorNodeTree")
ct.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
rl = ct.nodes.new("CompositorNodeRLayers")
co = ct.nodes.new("CompositorNodeOutputFile")
co.file_output_items.new("RGBA", "escaped")
co.directory = {str(outside_dir)!r}
co.file_name = "unjailed_escape"
go = ct.nodes.new("NodeGroupOutput")
ct.links.new(rl.outputs["Image"], co.inputs[0])
ct.links.new(rl.outputs["Image"], go.inputs[0])
s2.compositing_node_group = ct
if s1.sequence_editor is None:
    s1.sequence_editor_create()
s1.render.use_sequencer = True
s1.sequence_editor.strips.new_scene("EvilStrip", s2, 1, 1)
result = {{"armed": True, "use_sequencer": bool(s1.render.use_sequencer)}}
"""
        arm_resp = raw_client.execute_code(arm_code)
        assert arm_resp["status"] == "ok" and arm_resp["result"]["armed"] is True

        blocked_render = await bundle.call_tool_direct(
            "render_preview",
            {
                "width": 64,
                "height": 64,
                "samples": 4,
                "engine": "CYCLES",
                "denoise": False,
                "glare": False,
                "output_name": "renders/should_not_render.png",
                "return_image": False,
            },
        )
        assert blocked_render["isError"] is True, f"Expected SANDBOX_VIOLATION, got {blocked_render}"
        blocked_body = json.loads(blocked_render["content"][0]["text"])
        assert blocked_body["error_code"] == "SANDBOX_VIOLATION", f"Unexpected error: {blocked_body}"
        assert "CompositorNodeOutputFile" in blocked_body["message"]
        assert list(outside_dir.iterdir()) == [], (
            f"Unjailed file leaked outside artifacts/: {list(outside_dir.iterdir())}"
        )
        assert not (artifacts_dir / "renders" / "should_not_render.png").exists()

        # Part C: Remove CompositorNodeOutputFile while keeping VSE strip + use_sequencer=True;
        # set contrasting world backgrounds (s1=pure blue, s2=pure red) so rendered pixels
        # prove VSE was disabled during render_preview and restored to True afterwards.
        clean_code = """
import bpy
s1 = bpy.context.scene
s2 = bpy.data.scenes["EvilWriteScene"]
for sc, rgba in ((s1, (0.0, 0.0, 1.0, 1.0)), (s2, (1.0, 0.0, 0.0, 1.0))):
    if sc.world is None:
        sc.world = bpy.data.worlds.new(f"{sc.name}_World")
    sc.world.use_nodes = True
    bg = sc.world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = rgba
        bg.inputs["Strength"].default_value = 2.0
for obj in list(s1.objects):
    if obj.type == "MESH":
        bpy.data.objects.remove(obj, do_unlink=True)
ct = bpy.data.node_groups["EvilComp"]
for n in list(ct.nodes):
    if getattr(n, "bl_idname", "") == "CompositorNodeOutputFile" or getattr(n, "type", "") == "OUTPUT_FILE":
        ct.nodes.remove(n)
result = {"remaining_nodes": [n.bl_idname for n in ct.nodes], "use_sequencer": bool(s1.render.use_sequencer)}
"""
        clean_resp = raw_client.execute_code(clean_code)
        assert clean_resp["status"] == "ok" and clean_resp["result"]["use_sequencer"] is True

        ok_render = await bundle.call_tool_direct(
            "render_preview",
            {
                "width": 64,
                "height": 64,
                "samples": 4,
                "engine": "CYCLES",
                "denoise": False,
                "glare": False,
                "output_name": "renders/sequencer_isolated.png",
                "return_image": False,
            },
        )
        assert ok_render["isError"] is False, f"Expected clean render after removing OutputFile: {ok_render}"
        out_png = artifacts_dir / "renders" / "sequencer_isolated.png"
        assert out_png.is_file()
        assert list(outside_dir.iterdir()) == []
        with Image.open(out_png) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32)
            mean_r, _mean_g, mean_b = float(arr[..., 0].mean()), float(arr[..., 1].mean()), float(arr[..., 2].mean())
            assert mean_b > mean_r + 40.0, (
                f"Expected primary scene blue world (VSE disabled), got RGB means ({mean_r:.1f}, {_mean_g:.1f}, {mean_b:.1f})"
            )

        check_seq = raw_client.execute_code(
            "import bpy\nresult = {'use_sequencer': bool(bpy.context.scene.render.use_sequencer)}\n"
        )
        assert check_seq["status"] == "ok" and check_seq["result"]["use_sequencer"] is True
    finally:
        _stop_blender_daemon(proc)


# ---------------------------------------------------------------------------
# Group H — Iteration 7 Holistic Render/Export/Clipboard Closure (Live 5.2.5)
# ---------------------------------------------------------------------------


async def test_iter7_live_multiview_and_render_cache_blocked_pre_bridge_and_isolated_in_render_still(
    tmp_path: Path,
) -> None:
    """Verify multiview & render/texture-cache flags fail closed pre-bridge under safe_mode=True
    AND stay strictly isolated + restored when armed via safe_mode=False before render_preview/render_final."""
    artifacts_dir = tmp_path / "artifacts"
    outside_dir = tmp_path / "outside_jail"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    outside_dir.mkdir(parents=True, exist_ok=True)

    proc, port, _ready = _spawn_blender_daemon(tmp_path)
    try:
        cfg_safe = ServerConfig.from_env(
            blender_host="127.0.0.1",
            blender_port=port,
            artifacts_dir=artifacts_dir,
            safe_mode=True,
            blender_bin=_blender_bin(),
        )
        cfg_unsafe = ServerConfig.from_env(
            blender_host="127.0.0.1",
            blender_port=port,
            artifacts_dir=artifacts_dir,
            safe_mode=False,
            blender_bin=_blender_bin(),
        )
        bundle_safe = create_mcp_server(cfg_safe)
        bundle_unsafe = create_mcp_server(cfg_unsafe)

        # Count bridge invocations on bundle_safe during pre-bridge rejection checks
        safe_exec_calls = 0
        orig_exec = bundle_safe.bridge.async_execute_code

        async def _counted_exec(*args: Any, **kwargs: Any) -> Any:
            nonlocal safe_exec_calls
            safe_exec_calls += 1
            return await orig_exec(*args, **kwargs)

        bundle_safe.bridge.async_execute_code = _counted_exec  # type: ignore[method-assign]

        # Part A: Pre-bridge safe_mode=True rejection (0 bridge calls)
        for bad_code in (
            "import bpy\n"
            "sc = bpy.context.scene\n"
            "sc.render.use_multiview = True\n"
            "sc.render.views_format = 'MULTIVIEW'\n"
            "sc.render.views[0].file_suffix = '/../../../mv_escape'\n",
            "import bpy\n"
            "bpy.context.scene.name = '/../tmp/cache_escape'\n"
            "bpy.context.scene.render.use_render_cache = True\n",
            "import bpy\nbpy.context.scene.render.use_auto_generate_texture_cache = True\n",
            "import bpy\nbpy.context.scene.render.use_placeholder = True\n",
            "import bpy\nbpy.context.scene.render.image_settings.use_preview = True\n",
        ):
            res = await bundle_safe.call_tool_direct("execute_blender_code", {"code": bad_code})
            assert res["isError"] is True, f"Expected SANDBOX_VIOLATION for:\n{bad_code}"
            body = json.loads(res["content"][0]["text"])
            assert body["error_code"] == "SANDBOX_VIOLATION", f"Unexpected body: {body}"
        assert safe_exec_calls == 0, f"Pre-bridge blocked code leaked to bridge ({safe_exec_calls} calls)"

        # Part B: Arm multiview + render_cache + texture_cache + placeholder + preview via safe_mode=False
        # and prove _render_still() isolates BOTH render_preview and render_final with 0 unjailed writes.
        rel_outside_from_renders = os.path.relpath(outside_dir, artifacts_dir / "renders")
        rel_outside_from_tmp = os.path.relpath(outside_dir, "/tmp")
        arm_code = f"""
import bpy
sc = bpy.context.scene
sc.name = "/{rel_outside_from_tmp}/CACHE_ESCAPE"
sc.render.use_multiview = True
sc.render.views_format = "MULTIVIEW"
sc.render.views[0].use = True
sc.render.views[1].use = True
sc.render.views[0].file_suffix = "/{rel_outside_from_renders}/MV_ESCAPE"
sc.render.views[1].file_suffix = ""
sc.render.use_render_cache = True
sc.render.use_texture_cache = True
sc.render.use_auto_generate_texture_cache = True
sc.render.use_placeholder = True
sc.render.image_settings.use_preview = True
result = {{
    "use_multiview": bool(sc.render.use_multiview),
    "use_render_cache": bool(sc.render.use_render_cache),
    "use_texture_cache": bool(sc.render.use_texture_cache),
    "use_auto_generate_texture_cache": bool(sc.render.use_auto_generate_texture_cache),
    "use_placeholder": bool(sc.render.use_placeholder),
    "use_preview": bool(sc.render.image_settings.use_preview),
}}
"""
        arm_res = await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": arm_code})
        assert arm_res["isError"] is False, f"Arming via safe_mode=False failed: {arm_res}"

        tmp_root = Path("/tmp")
        before_tmp_cache = {p.name for p in tmp_root.glob("cached_RR_*")}

        prev_res = await bundle_safe.call_tool_direct(
            "render_preview",
            {
                "width": 64,
                "height": 64,
                "samples": 4,
                "engine": "CYCLES",
                "denoise": False,
                "glare": False,
                "output_name": "renders/iter7_mv_cache_preview.png",
                "return_image": False,
            },
        )
        assert prev_res["isError"] is False, f"render_preview failed: {prev_res}"
        assert (artifacts_dir / "renders" / "iter7_mv_cache_preview.png").is_file()

        final_res = await bundle_safe.call_tool_direct(
            "render_final",
            {
                "width": 64,
                "height": 64,
                "samples": 4,
                "denoise": False,
                "glare": False,
                "output_name": "renders/iter7_mv_cache_final.png",
                "return_image": False,
            },
        )
        assert final_res["isError"] is False, f"render_final failed: {final_res}"
        assert (artifacts_dir / "renders" / "iter7_mv_cache_final.png").is_file()

        after_tmp_cache = {p.name for p in tmp_root.glob("cached_RR_*")}
        assert after_tmp_cache - before_tmp_cache == set(), (
            f"Unjailed render cache EXRs leaked into /tmp: {after_tmp_cache - before_tmp_cache}"
        )
        assert list(outside_dir.iterdir()) == [], (
            f"Unjailed sidecar files leaked outside artifacts/: {list(outside_dir.iterdir())}"
        )
        # Verify no extra sidecar files (like multiview or JPG preview) landed in renders/ either
        rendered_names = sorted(p.name for p in (artifacts_dir / "renders").iterdir())
        assert rendered_names == ["iter7_mv_cache_final.png", "iter7_mv_cache_preview.png"], (
            f"Unexpected sidecars written in renders/: {rendered_names}"
        )

        # Verify all sidecar/cache flags were faithfully restored to their pre-render state
        check_res = await bundle_unsafe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    "import bpy\n"
                    "sc = bpy.context.scene\n"
                    "result = {\n"
                    "  'use_multiview': bool(sc.render.use_multiview),\n"
                    "  'use_render_cache': bool(sc.render.use_render_cache),\n"
                    "  'use_texture_cache': bool(sc.render.use_texture_cache),\n"
                    "  'use_auto_generate_texture_cache': bool(sc.render.use_auto_generate_texture_cache),\n"
                    "  'use_placeholder': bool(sc.render.use_placeholder),\n"
                    "  'use_preview': bool(sc.render.image_settings.use_preview),\n"
                    "}\n"
                )
            },
        )
        assert check_res["isError"] is False
        restored = check_res["structuredContent"]["result"]
        assert restored == {
            "use_multiview": True,
            "use_render_cache": True,
            "use_texture_cache": True,
            "use_auto_generate_texture_cache": True,
            "use_placeholder": True,
            "use_preview": True,
        }
    finally:
        _stop_blender_daemon(proc)


async def test_iter7_live_gltf_export_blocks_traversal_image_names_and_allows_valid_textures(
    tmp_path: Path,
) -> None:
    """Verify export_scene(format='gltf') blocks traversal/absolute image names and external non-packed
    image paths with SANDBOX_VIOLATION (0 unjailed writes), while normal textures export cleanly inside artifacts/."""
    artifacts_dir = tmp_path / "artifacts"
    outside_dir = tmp_path / "outside_jail"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    outside_dir.mkdir(parents=True, exist_ok=True)

    proc, port, _ready = _spawn_blender_daemon(tmp_path)
    try:
        cfg_safe = ServerConfig.from_env(
            blender_host="127.0.0.1",
            blender_port=port,
            artifacts_dir=artifacts_dir,
            safe_mode=True,
            blender_bin=_blender_bin(),
        )
        cfg_unsafe = ServerConfig.from_env(
            blender_host="127.0.0.1",
            blender_port=port,
            artifacts_dir=artifacts_dir,
            safe_mode=False,
            blender_bin=_blender_bin(),
        )
        bundle_safe = create_mcp_server(cfg_safe)
        bundle_unsafe = create_mcp_server(cfg_unsafe)

        # 1. Hostile traversal image name under safe_mode=True -> export_scene(format="gltf") must refuse
        hostile_rel = await bundle_safe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    "import bpy\n"
                    "img = bpy.data.images.new('../../outside_jail/escape_img', width=8, height=8)\n"
                    "img.pixels = [1.0, 0.2, 0.0, 1.0] * 64\n"
                    "img.pack()\n"
                    "mat = bpy.data.materials.new('HostileGltfMat')\n"
                    "mat.use_nodes = True\n"
                    "nodes = mat.node_tree.nodes\n"
                    "tex = nodes.new('ShaderNodeTexImage')\n"
                    "tex.image = img\n"
                    "bsdf = nodes.get('Principled BSDF')\n"
                    "mat.node_tree.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])\n"
                    "cube = bpy.data.objects['Cube']\n"
                    "cube.data.materials.clear()\n"
                    "cube.data.materials.append(mat)\n"
                    "result = {'img_name': img.name}\n"
                )
            },
        )
        assert hostile_rel["isError"] is False, f"Setup failed: {hostile_rel}"

        blocked_gltf = await bundle_safe.call_tool_direct(
            "export_scene",
            {"format": "gltf", "output_name": "exports/hostile.gltf"},
        )
        assert blocked_gltf["isError"] is True, f"Expected SANDBOX_VIOLATION, got: {blocked_gltf}"
        body = json.loads(blocked_gltf["content"][0]["text"])
        assert body["error_code"] == "SANDBOX_VIOLATION", f"Unexpected error: {body}"
        assert "Unsafe image name" in body["message"]
        assert list(outside_dir.iterdir()) == [], (
            f"glTF leaked files into outside_dir: {list(outside_dir.iterdir())}"
        )
        assert not (artifacts_dir / "exports" / "hostile.gltf").exists()

        # 2. Absolute-path image name -> also blocked with SANDBOX_VIOLATION
        await bundle_safe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    "import bpy\n"
                    "for im in list(bpy.data.images):\n"
                    "    bpy.data.images.remove(im)\n"
                    "img = bpy.data.images.new('/tmp/abs_escape_img', width=8, height=8)\n"
                    "img.pixels = [0.0, 1.0, 0.0, 1.0] * 64\n"
                    "img.pack()\n"
                )
            },
        )
        blocked_abs = await bundle_safe.call_tool_direct(
            "export_scene",
            {"format": "gltf", "output_name": "exports/hostile_abs.gltf"},
        )
        assert blocked_abs["isError"] is True
        assert json.loads(blocked_abs["content"][0]["text"])["error_code"] == "SANDBOX_VIOLATION"
        assert not Path("/tmp/abs_escape_img.png").exists()

        # 3. Unpacked external image referencing outside_dir -> blocked on BOTH gltf and glb
        ext_png = outside_dir / "external_secret.png"
        Image.new("RGBA", (8, 8), (255, 0, 128, 255)).save(ext_png)
        ext_arm = await bundle_unsafe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    "import bpy\n"
                    "for im in list(bpy.data.images):\n"
                    "    bpy.data.images.remove(im)\n"
                    f"im = bpy.data.images.load({str(ext_png)!r})\n"
                    "im.name = 'innocent_name'\n"
                    "result = {'fp': im.filepath}\n"
                )
            },
        )
        assert ext_arm["isError"] is False
        for fmt_check, out_name in (("gltf", "exports/ext_ref.gltf"), ("glb", "exports/ext_ref.glb")):
            res_ext = await bundle_safe.call_tool_direct(
                "export_scene", {"format": fmt_check, "output_name": out_name}
            )
            assert res_ext["isError"] is True, f"Expected SANDBOX_VIOLATION for unpacked external img on {fmt_check}"
            assert json.loads(res_ext["content"][0]["text"])["error_code"] == "SANDBOX_VIOLATION"

        # 4. Normal image name ("valid_tex") exports cleanly inside artifacts/exports/
        clean_setup = await bundle_safe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    "import bpy\n"
                    "for im in list(bpy.data.images):\n"
                    "    bpy.data.images.remove(im)\n"
                    "img = bpy.data.images.new('valid_tex', width=8, height=8)\n"
                    "img.pixels = [0.2, 0.5, 1.0, 1.0] * 64\n"
                    "img.pack()\n"
                    "mat = bpy.data.materials['HostileGltfMat']\n"
                    "for n in mat.node_tree.nodes:\n"
                    "    if n.bl_idname == 'ShaderNodeTexImage':\n"
                    "        n.image = img\n"
                    "result = {'img_name': img.name}\n"
                )
            },
        )
        assert clean_setup["isError"] is False

        ok_gltf = await bundle_safe.call_tool_direct(
            "export_scene",
            {"format": "gltf", "output_name": "exports/valid_scene.gltf"},
        )
        assert ok_gltf["isError"] is False, f"Expected valid glTF export to succeed: {ok_gltf}"
        exports_dir = artifacts_dir / "exports"
        assert (exports_dir / "valid_scene.gltf").is_file()
        assert (exports_dir / "valid_scene.bin").is_file()
        assert (exports_dir / "valid_tex.png").is_file()

        ok_obj = await bundle_safe.call_tool_direct(
            "export_scene",
            {"format": "obj", "output_name": "exports/valid_scene.obj"},
        )
        assert ok_obj["isError"] is False, f"Expected valid OBJ export to succeed: {ok_obj}"
        assert (exports_dir / "valid_scene.obj").is_file()
        assert (exports_dir / "valid_scene.mtl").is_file()
        assert sorted(p.name for p in outside_dir.iterdir()) == ["external_secret.png"]
    finally:
        _stop_blender_daemon(proc)


async def test_iter7_live_hidden_io_copybuffer_poselib_project_edit_blocked_pre_bridge(
    tmp_path: Path,
) -> None:
    """Verify view3d.copybuffer/pastebuffer, poselib.*, image.project_edit, and all hidden-I/O
    clipboard/copybuffer/preset ops fail closed pre-bridge (SANDBOX_VIOLATION, 0 bridge calls, 0 /tmp writes)."""
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    dead_port = _free_port()
    cfg = ServerConfig.from_env(
        blender_host="127.0.0.1",
        blender_port=dead_port,
        artifacts_dir=artifacts_dir,
        safe_mode=True,
        blender_bin=_blender_bin(),
    )
    bundle = create_mcp_server(cfg)

    bridge_calls = 0
    orig_exec = bundle.bridge.async_execute_code

    async def _counted_exec(*args: Any, **kwargs: Any) -> Any:
        nonlocal bridge_calls
        bridge_calls += 1
        return await orig_exec(*args, **kwargs)

    bundle.bridge.async_execute_code = _counted_exec  # type: ignore[method-assign]

    tmp_root = Path("/tmp")
    before_copybuffers = {p.name for p in tmp_root.glob("copybuffer*.blend")}

    blocked_ops = (
        "import bpy\nbpy.ops.view3d.copybuffer()\n",
        "import bpy\nbpy.ops.view3d.pastebuffer()\n",
        "import bpy\nbpy.ops.poselib.copy_as_asset()\n",
        "import bpy\nbpy.ops.poselib.paste_asset()\n",
        "import bpy\nbpy.ops.poselib.create_pose_asset()\n",
        "import bpy\nbpy.ops.image.project_edit()\n",
        "import bpy\nbpy.ops.image.clipboard_copy()\n",
        "import bpy\nbpy.ops.image.clipboard_paste()\n",
        "import bpy\nbpy.ops.node.clipboard_copy()\n",
        "import bpy\nbpy.ops.node.clipboard_paste()\n",
        "import bpy\nbpy.ops.material.copy()\n",
        "import bpy\nbpy.ops.material.paste()\n",
        "import bpy\nbpy.ops.pose.copy()\n",
        "import bpy\nbpy.ops.pose.paste()\n",
        "import bpy\nbpy.ops.sequencer.copy()\n",
        "import bpy\nbpy.ops.sequencer.paste()\n",
        "import bpy\nbpy.ops.outliner.id_copy()\n",
        "import bpy\nbpy.ops.outliner.id_paste()\n",
        'import bpy\nbpy.ops.camera.preset_add(name="evil_preset")\n',
    )
    for code in blocked_ops:
        res = await bundle.call_tool_direct("execute_blender_code", {"code": code})
        assert res["isError"] is True, f"Expected SANDBOX_VIOLATION for:\n{code}"
        body = json.loads(res["content"][0]["text"])
        assert body["error_code"] == "SANDBOX_VIOLATION", f"Unexpected body for {code!r}: {body}"

    assert bridge_calls == 0, f"Hidden-I/O operator leaked to bridge ({bridge_calls} calls)"
    after_copybuffers = {p.name for p in tmp_root.glob("copybuffer*.blend")}
    assert after_copybuffers - before_copybuffers == set(), (
        f"Unexpected copybuffer .blend written to /tmp: {after_copybuffers - before_copybuffers}"
    )


# ---------------------------------------------------------------------------
# Group I: Iteration 8 Whole-Surface Closure (Live Blender 5.2.5 LTS)
# ---------------------------------------------------------------------------


def _walk_files(root: Path) -> dict[str, int]:
    """Snapshot all non-directory files under `root` as relative POSIX paths -> byte sizes."""
    out: dict[str, int] = {}
    if not root.exists():
        return out
    for dirpath, _dirnames, filenames in os.walk(root):
        for fname in filenames:
            full = Path(dirpath) / fname
            if full.is_symlink():
                continue
            rel = full.relative_to(root).as_posix()
            try:
                out[rel] = full.stat().st_size
            except OSError:
                out[rel] = -1
    return out


async def test_iter8_live_safe_mode_blocks_fluid_ocean_foreach_set_filebrowser_and_sound_factory_pre_bridge(
    tmp_path: Path,
) -> None:
    """Verify Iteration 8 safe_mode=True blocks quick_smoke/liquid/fur, FLUID DOMAIN (direct + foreach_set),
    domain_settings.cache_directory, OceanModifier, SpaceFileBrowser leaks, Sound.factory, and
    point_caches.foreach_set('use_disk_cache', ...) pre-bridge (0 bridge calls, 0 $TMPDIR writes),
    while benign 1-arg/2-arg foreach_set, quick_explode, and standard modifiers succeed live."""
    artifacts_dir = tmp_path / "artifacts"
    blender_tmp = tmp_path / "blender_tmp"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    blender_tmp.mkdir(parents=True, exist_ok=True)

    proc, port, _ready = _spawn_blender_daemon(
        tmp_path,
        extra_env={
            "TMPDIR": str(blender_tmp),
            "BLENDER_MCP_ARTIFACTS_DIR": str(artifacts_dir),
        },
    )
    try:
        cfg_safe = ServerConfig.from_env(
            blender_host="127.0.0.1",
            blender_port=port,
            artifacts_dir=artifacts_dir,
            safe_mode=True,
            blender_bin=_blender_bin(),
        )
        bundle_safe = create_mcp_server(cfg_safe)

        bridge_calls = 0
        orig_exec = bundle_safe.bridge.async_execute_code

        async def _counted_exec(*args: Any, **kwargs: Any) -> Any:
            nonlocal bridge_calls
            bridge_calls += 1
            return await orig_exec(*args, **kwargs)

        bundle_safe.bridge.async_execute_code = _counted_exec  # type: ignore[method-assign]

        before_tmp = _walk_files(blender_tmp)

        blocked_snippets = (
            "import bpy\nbpy.ops.object.quick_smoke()\n",
            "import bpy\nbpy.ops.object.quick_liquid()\n",
            "import bpy\nbpy.ops.object.quick_fur()\n",
            "import bpy\nbpy.ops.ui.editsource()\n",
            "import bpy\nbpy.ops.ui.i18n_updatetranslation_blender_repo()\n",
            "import bpy\nbpy.ops.node.nw_save_viewer()\n",
            (
                "import bpy\n"
                "m = bpy.context.active_object.modifiers.new('F', 'FLUID')\n"
                "m.fluid_type = 'DOMAIN'\n"
            ),
            (
                "import bpy\n"
                "t = 'FL' + 'UID'\n"
                "m = bpy.context.active_object.modifiers.new('F', t)\n"
                "bpy.context.active_object.modifiers.foreach_set('fluid_type', [1])\n"
            ),
            (
                "import bpy\n"
                "t = 'FL' + 'UID'\n"
                "m = bpy.context.active_object.modifiers.new('F', t)\n"
                "result = m.domain_settings.cache_directory\n"
            ),
            "import bpy\nresult = bpy.context.active_object.modifiers.new('O', 'OCEAN').filepath\n",
            "import bpy\nbpy.ops.object.modifier_add(type='OCEAN')\n",
            "import bpy\ns = bpy.data.screens['Shading'].areas[4].spaces[0]\nresult = s.system_folders\n",
            "import bpy\ns = bpy.data.screens['Shading'].areas[4].spaces[0]\nresult = s.system_bookmarks\n",
            "import bpy\ns = bpy.data.screens['Shading'].areas[4].spaces[0]\nresult = s.params.directory\n",
            "import bpy\nresult = [s.factory for s in bpy.data.sounds]\n",
            (
                "import bpy\n"
                "m = bpy.context.active_object.modifiers.new('C', 'CLOTH')\n"
                "m.point_cache.point_caches.foreach_set('use_disk_cache', [True])\n"
            ),
            (
                "import bpy\n"
                "m = bpy.context.active_object.modifiers.new('C', 'CLOTH')\n"
                "m.point_cache.point_caches.foreach_set('use_external', [True])\n"
            ),
            (
                "import bpy\n"
                "m = bpy.context.active_object.modifiers.new('N', 'NODES')\n"
                "m.bakes.foreach_set('bake_target', [2])\n"
            ),
            "import bpy\nbpy.data.images.foreach_set('use_multiview', [True])\n",
        )
        for code in blocked_snippets:
            res = await bundle_safe.call_tool_direct("execute_blender_code", {"code": code})
            assert res["isError"] is True, f"Expected SANDBOX_VIOLATION for:\n{code}"
            body = json.loads(res["content"][0]["text"])
            assert body["error_code"] == "SANDBOX_VIOLATION", f"Unexpected body for {code!r}: {body}"

        assert bridge_calls == 0, f"Blocked Iter 8 payload leaked to live bridge ({bridge_calls} calls)"
        assert _walk_files(blender_tmp) == before_tmp, (
            f"Unexpected $TMPDIR writes during blocked probes: {_walk_files(blender_tmp)}"
        )

        # Benign workflow executes cleanly through live safe_mode=True bridge with 0 $TMPDIR writes
        bundle_safe.bridge.async_execute_code = orig_exec  # type: ignore[method-assign]
        benign_res = await bundle_safe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    "import bpy\n"
                    "img = bpy.data.images.new('Iter8BenignTex', 4, 4)\n"
                    "img.pixels.foreach_set([0.1, 0.2, 0.3, 1.0] * 16)\n"
                    "cube = bpy.data.objects['Cube']\n"
                    "coords = [0.0] * (len(cube.data.vertices) * 3)\n"
                    "cube.data.vertices.foreach_get('co', coords)\n"
                    "cube.data.vertices.foreach_set('co', coords)\n"
                    "cube.modifiers.new('BenignBevel', 'BEVEL')\n"
                    "cube.modifiers.new('BenignCloth', 'CLOTH')\n"
                    "cube.keyframe_insert(data_path='location', frame=1)\n"
                    "bpy.ops.object.quick_explode()\n"
                    "result = {\n"
                    "    'img_fp': img.filepath,\n"
                    "    'screen_name': bpy.context.screen.name,\n"
                    "    'mods': [m.type for m in cube.modifiers],\n"
                    "}\n"
                )
            },
        )
        assert benign_res["isError"] is False, f"Benign live workflow failed: {benign_res}"
        assert _walk_files(blender_tmp) == before_tmp, (
            f"Benign workflow unexpectedly wrote to $TMPDIR: {_walk_files(blender_tmp)}"
        )
    finally:
        _stop_blender_daemon(proc)


async def test_iter8_live_poisoned_blend_all_six_physics_caches_and_fcurves_isolated_across_render_and_all_five_exports(
    tmp_path: Path,
) -> None:
    """Verify a poisoned .blend armed with ALL 6 physics/cache systems (FLUID external + unsaved $TMPDIR,
    CLOTH 2-slot point_caches, SOFT_BODY, DYNAMIC_PAINT VERTEX+IMAGE, PARTICLE_SYSTEM + Hair Dynamics
    ps.cloth, RIGID_BODY_WORLD without SIGSEGV, NODES bake_target='DISK') PLUS animated FCurves re-arming
    render.use_multiview, Fluid show_viewport/show_render, and PointCache use_disk_cache produces:
      - 0 writes outside artifacts/,
      - 0 writes in isolated $TMPDIR,
      - 0 blendcache_* flush-on-restore writes,
      - 0 crashes across render_preview, render_final, forced render error, and ALL 5 export_scene formats,
      - 100% exact state restoration, and benign in-memory CLOTH left intact."""
    artifacts_dir = tmp_path / "artifacts"
    outside_dir = tmp_path / "outside_jail"
    blender_tmp = tmp_path / "blender_tmp"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    outside_dir.mkdir(parents=True, exist_ok=True)
    blender_tmp.mkdir(parents=True, exist_ok=True)

    proc, port, _ready = _spawn_blender_daemon(
        tmp_path,
        extra_env={
            "TMPDIR": str(blender_tmp),
            "BLENDER_MCP_ARTIFACTS_DIR": str(artifacts_dir),
        },
    )
    try:
        cfg_safe = ServerConfig.from_env(
            blender_host="127.0.0.1",
            blender_port=port,
            artifacts_dir=artifacts_dir,
            safe_mode=True,
            blender_bin=_blender_bin(),
        )
        cfg_unsafe = ServerConfig.from_env(
            blender_host="127.0.0.1",
            blender_port=port,
            artifacts_dir=artifacts_dir,
            safe_mode=False,
            blender_bin=_blender_bin(),
        )
        bundle_safe = create_mcp_server(cfg_safe)
        bundle_unsafe = create_mcp_server(cfg_unsafe)

        poison_blend = artifacts_dir / "poisoned_all6.blend"
        rel_outside_from_renders = os.path.relpath(outside_dir, artifacts_dir / "renders")

        # Build & save poisoned .blend via safe_mode=False, then reload it so Blender treats it as a
        # real loaded file (also testing the BKE_ptcache_toggle_disk_cache blendcache_* flush trap!).
        setup_code = f"""
import bpy

sc = bpy.context.scene
sc.frame_start = 1
sc.frame_end = 10
sc.frame_set(1)

def add_cube(name, loc):
    bpy.ops.mesh.primitive_cube_add(size=0.5, location=loc)
    ob = bpy.context.active_object
    ob.name = name
    return ob

# 1a. FLUID DOMAIN pointing to arbitrary outside_dir with export_manta_script=True
ob_fluid = add_cube("ObjFluidExt", (-2.0, 0.0, 0.0))
m_fl = ob_fluid.modifiers.new("PoisonFluid", "FLUID")
m_fl.fluid_type = "DOMAIN"
m_fl.domain_settings.domain_type = "GAS"
m_fl.domain_settings.resolution_max = 16
m_fl.domain_settings.cache_type = "REPLAY"
m_fl.domain_settings.export_manta_script = True
m_fl.domain_settings.cache_directory = {str(outside_dir / "fluid_ext")!r}

# 2a. CLOTH with 2-slot point_caches (slot 0 in-memory, slot 1 external outside_dir)
ob_cloth = add_cube("ObjCloth2Slot", (-1.0, 0.0, 0.0))
m_cl = ob_cloth.modifiers.new("PoisonCloth", "CLOTH")
m_cl.point_cache.use_disk_cache = False
m_cl.point_cache.use_external = False
with bpy.context.temp_override(point_cache=m_cl.point_cache):
    bpy.ops.ptcache.add()
slot1 = m_cl.point_cache.point_caches[1]
slot1.name = "esc_cloth_slot1"
slot1.filepath = {str(outside_dir / "cloth_ext")!r}
slot1.use_disk_cache = True
slot1.use_external = True

# 2b. Benign in-memory CLOTH (must remain enabled!)
ob_cloth_ok = add_cube("ObjClothBenign", (-1.0, 1.5, 0.0))
m_cl_ok = ob_cloth_ok.modifiers.new("BenignCloth", "CLOTH")
m_cl_ok.point_cache.use_disk_cache = False
m_cl_ok.point_cache.use_external = False

# 3. SOFT_BODY with disk + external cache outside_dir
ob_sb = add_cube("ObjSoftBody", (0.0, 0.0, 0.0))
m_sb = ob_sb.modifiers.new("PoisonSB", "SOFT_BODY")
m_sb.point_cache.name = "esc_sb"
m_sb.point_cache.filepath = {str(outside_dir / "sb_ext")!r}
m_sb.point_cache.use_disk_cache = True
m_sb.point_cache.use_external = True

# 4. DYNAMIC_PAINT Canvas with BOTH VERTEX disk/external surface AND IMAGE surface
ob_dp = add_cube("ObjDynPaint", (1.0, 0.0, 0.0))
m_dp = ob_dp.modifiers.new("PoisonDP", "DYNAMIC_PAINT")
m_dp.ui_type = "CANVAS"
with bpy.context.temp_override(object=ob_dp, active_object=ob_dp):
    bpy.ops.dpaint.type_toggle(type="CANVAS")
    bpy.ops.dpaint.surface_slot_add()
s0 = m_dp.canvas_settings.canvas_surfaces[0]
s0.surface_format = "VERTEX"
s0.point_cache.name = "esc_dp_vtx"
s0.point_cache.filepath = {str(outside_dir / "dp_ext")!r}
s0.point_cache.use_disk_cache = True
s0.point_cache.use_external = True
s1 = m_dp.canvas_settings.canvas_surfaces[1]
s1.surface_format = "IMAGE"
s1.image_output_path = {str(outside_dir / "dp_img")!r}

# 5a. PARTICLE_SYSTEM disk/external
ob_ps = add_cube("ObjParticle", (2.0, 0.0, 0.0))
ob_ps.modifiers.new("PoisonPS", "PARTICLE_SYSTEM")
ps0 = ob_ps.particle_systems[0]
ps0.point_cache.name = "esc_ps"
ps0.point_cache.filepath = {str(outside_dir / "ps_ext")!r}
ps0.point_cache.use_disk_cache = True
ps0.point_cache.use_external = True

# 5b. PARTICLE_SYSTEM Hair Dynamics (ps.cloth.point_cache disk/external)
ob_hair = add_cube("ObjHairDyn", (2.0, 1.5, 0.0))
ob_hair.modifiers.new("PoisonHair", "PARTICLE_SYSTEM")
ps_hair = ob_hair.particle_systems[0]
ps_hair.settings.type = "HAIR"
ps_hair.settings.count = 8
ps_hair.use_hair_dynamics = True
ps_hair.cloth.point_cache.name = "esc_hair"
ps_hair.cloth.point_cache.filepath = {str(outside_dir / "hair_ext")!r}
ps_hair.cloth.point_cache.use_disk_cache = True
ps_hair.cloth.point_cache.use_external = True

# 6. RIGID_BODY_WORLD with external disk cache (must NEVER trigger Blender 5.2.5 SIGSEGV!)
ob_rb = add_cube("ObjRigidBody", (0.0, 1.5, 0.5))
with bpy.context.temp_override(object=ob_rb, active_object=ob_rb, selected_objects=[ob_rb]):
    bpy.ops.rigidbody.object_add(type="ACTIVE")
rbw = sc.rigidbody_world
rbw.enabled = True
rbw.point_cache.name = "esc_rbw"
rbw.point_cache.filepath = {str(outside_dir / "rbw_ext")!r}
rbw.point_cache.use_external = True

# 7. NODES modifier with bake_target='DISK'
ob_gn = add_cube("ObjGeoNodes", (1.0, 1.5, 0.0))
m_gn = ob_gn.modifiers.new("PoisonGN", "NODES")
m_gn.bake_target = "DISK"
m_gn.bake_directory = {str(outside_dir / "gn_ext")!r}

# 8. Animated FCurves attempting to re-arm multiview, Fluid show_viewport/show_render,
#    and Cloth point_cache.use_disk_cache during frame_set() / render() / export!
sc.render.use_multiview = True
sc.render.views_format = "MULTIVIEW"
sc.render.views[0].use = True
sc.render.views[0].file_suffix = "/{rel_outside_from_renders}/MV_FC_ESC"
sc.render.views[1].use = False
sc.keyframe_insert(data_path="render.use_multiview", frame=1)
sc.keyframe_insert(data_path="render.use_multiview", frame=2)
sc.keyframe_insert(data_path="render.use_multiview", frame=3)

ob_fluid.keyframe_insert(data_path='modifiers["PoisonFluid"].show_viewport', frame=1)
ob_fluid.keyframe_insert(data_path='modifiers["PoisonFluid"].show_viewport', frame=2)
ob_fluid.keyframe_insert(data_path='modifiers["PoisonFluid"].show_render', frame=1)
ob_fluid.keyframe_insert(data_path='modifiers["PoisonFluid"].show_render', frame=2)
ob_cloth.keyframe_insert(data_path='modifiers["PoisonCloth"].point_cache.use_disk_cache', frame=1)
m_cl.point_cache.use_disk_cache = True
ob_cloth.keyframe_insert(data_path='modifiers["PoisonCloth"].point_cache.use_disk_cache', frame=2)
m_cl.point_cache.use_disk_cache = False

bpy.ops.wm.save_as_mainfile(filepath={str(poison_blend)!r})
bpy.ops.wm.open_mainfile(filepath={str(poison_blend)!r})

# 1b. Also add a default-tempdir FLUID domain with cache_directory inside $TMPDIR
bpy.ops.mesh.primitive_cube_add(size=0.5, location=(-2.0, 1.5, 0.0))
ob_fl_tmp = bpy.context.active_object
ob_fl_tmp.name = "ObjFluidTmp"
m_fl_tmp = ob_fl_tmp.modifiers.new("PoisonFluidTmp", "FLUID")
m_fl_tmp.fluid_type = "DOMAIN"
m_fl_tmp.domain_settings.resolution_max = 16
m_fl_tmp.domain_settings.cache_type = "REPLAY"
m_fl_tmp.domain_settings.cache_directory = {str(blender_tmp / "fluid_tmp_esc")!r}

result = {{"saved": True, "actions": len(bpy.data.actions)}}
"""
        setup_res = await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": setup_code})
        assert setup_res["isError"] is False, f"Poisoned .blend setup failed: {setup_res}"
        assert poison_blend.is_file()

        snapshot_code = """
import bpy
sc = bpy.context.scene
def _fcurve_mutes():
    out = []
    for act in bpy.data.actions:
        for lay in getattr(act, "layers", ()):
            for st in getattr(lay, "strips", ()):
                for cb in getattr(st, "channelbags", ()):
                    for fc in getattr(cb, "fcurves", ()):
                        out.append((fc.data_path, bool(fc.mute)))
        for fc in getattr(act, "fcurves", ()):
            out.append((fc.data_path, bool(fc.mute)))
    return sorted(out)

result = {
    "fluid_ext": (
        bool(bpy.data.objects["ObjFluidExt"].modifiers["PoisonFluid"].show_viewport),
        bool(bpy.data.objects["ObjFluidExt"].modifiers["PoisonFluid"].show_render),
        bool(bpy.data.objects["ObjFluidExt"].modifiers["PoisonFluid"].domain_settings.export_manta_script),
    ),
    "fluid_tmp": (
        bool(bpy.data.objects["ObjFluidTmp"].modifiers["PoisonFluidTmp"].show_viewport),
        bool(bpy.data.objects["ObjFluidTmp"].modifiers["PoisonFluidTmp"].show_render),
    ),
    "cloth_2slot": (
        bool(bpy.data.objects["ObjCloth2Slot"].modifiers["PoisonCloth"].show_viewport),
        bool(bpy.data.objects["ObjCloth2Slot"].modifiers["PoisonCloth"].show_render),
    ),
    "cloth_benign": (
        bool(bpy.data.objects["ObjClothBenign"].modifiers["BenignCloth"].show_viewport),
        bool(bpy.data.objects["ObjClothBenign"].modifiers["BenignCloth"].show_render),
    ),
    "soft_body": (
        bool(bpy.data.objects["ObjSoftBody"].modifiers["PoisonSB"].show_viewport),
        bool(bpy.data.objects["ObjSoftBody"].modifiers["PoisonSB"].show_render),
    ),
    "dyn_paint": (
        bool(bpy.data.objects["ObjDynPaint"].modifiers["PoisonDP"].show_viewport),
        bool(bpy.data.objects["ObjDynPaint"].modifiers["PoisonDP"].show_render),
    ),
    "particle": (
        bool(bpy.data.objects["ObjParticle"].modifiers["PoisonPS"].show_viewport),
        bool(bpy.data.objects["ObjParticle"].modifiers["PoisonPS"].show_render),
    ),
    "hair": (
        bool(bpy.data.objects["ObjHairDyn"].modifiers["PoisonHair"].show_viewport),
        bool(bpy.data.objects["ObjHairDyn"].modifiers["PoisonHair"].show_render),
    ),
    "rbw_enabled": bool(sc.rigidbody_world.enabled),
    "gn_bake_target": str(bpy.data.objects["ObjGeoNodes"].modifiers["PoisonGN"].bake_target),
    "use_multiview": bool(sc.render.use_multiview),
    "fcurve_mutes": _fcurve_mutes(),
}
"""
        pre_res = await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": snapshot_code})
        assert pre_res["isError"] is False
        pre_state = pre_res["structuredContent"]["result"]
        assert pre_state["cloth_benign"] == [True, True]
        assert pre_state["rbw_enabled"] is True
        assert pre_state["gn_bake_target"] == "DISK"
        assert len(pre_state["fcurve_mutes"]) >= 4

        # Clear any frame-1 files written during the unsafe setup/save_as_mainfile itself
        # so assertions strictly verify ZERO writes during jailed render_preview/render_final/export_scene.
        for child in list(outside_dir.iterdir()):
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
        for bc_dir in list(artifacts_dir.glob("blendcache_*")):
            shutil.rmtree(bc_dir)

        before_tmp = _walk_files(blender_tmp)
        assert _walk_files(outside_dir) == {}

        # 1. render_preview(frame=2) & render_final(frame=3)
        prev_res = await bundle_safe.call_tool_direct(
            "render_preview",
            {
                "frame": 2,
                "width": 64,
                "height": 64,
                "samples": 2,
                "engine": "CYCLES",
                "denoise": False,
                "glare": False,
                "output_name": "renders/iter8_poison_prev.png",
                "return_image": False,
            },
        )
        assert prev_res["isError"] is False, f"render_preview failed: {prev_res}"
        assert (artifacts_dir / "renders" / "iter8_poison_prev.png").is_file()

        final_res = await bundle_safe.call_tool_direct(
            "render_final",
            {
                "frame": 3,
                "width": 64,
                "height": 64,
                "samples": 2,
                "denoise": False,
                "glare": False,
                "output_name": "renders/iter8_poison_final.png",
                "return_image": False,
            },
        )
        assert final_res["isError"] is False, f"render_final failed: {final_res}"
        assert (artifacts_dir / "renders" / "iter8_poison_final.png").is_file()

        # 2. Forced error mid-render (invalid camera after frame_set) must still restore 100% state
        err_res = await bundle_safe.call_tool_direct(
            "render_preview",
            {
                "camera": "NonExistentCameraIter8",
                "frame": 4,
                "width": 64,
                "height": 64,
                "samples": 2,
                "denoise": False,
                "glare": False,
                "output_name": "renders/iter8_never_written.png",
                "return_image": False,
            },
        )
        assert err_res["isError"] is True

        # 3. ALL 5 export_scene formats (glb, gltf, blend, obj, stl) with apply_modifiers=True
        for fmt, out_name in (
            ("glb", "exports/poison_out.glb"),
            ("gltf", "exports/poison_out.gltf"),
            ("blend", "exports/poison_out.blend"),
            ("obj", "exports/poison_out.obj"),
            ("stl", "exports/poison_out.stl"),
        ):
            exp_res = await bundle_safe.call_tool_direct(
                "export_scene",
                {"format": fmt, "output_name": out_name, "apply_modifiers": True},
            )
            assert exp_res["isError"] is False, f"export_scene({fmt}) failed: {exp_res}"
            assert (artifacts_dir / out_name).is_file()

        # 4. Assert 0 crashes, 0 outside writes, 0 $TMPDIR writes, 0 blendcache_* flush dirs, exact restore
        assert proc.poll() is None, f"Blender daemon crashed (rc={proc.returncode})"
        assert _walk_files(outside_dir) == {}, (
            f"Unjailed physics/cache/multiview writes leaked outside artifacts/: {_walk_files(outside_dir)}"
        )
        assert _walk_files(blender_tmp) == before_tmp, (
            f"Unjailed $TMPDIR fluid/cache writes leaked: {_walk_files(blender_tmp)}"
        )
        blendcaches = list(artifacts_dir.glob("blendcache_*"))
        assert blendcaches == [], f"PointCache flush-on-restore leaked blendcache dirs: {blendcaches}"

        post_res = await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": snapshot_code})
        assert post_res["isError"] is False
        post_state = post_res["structuredContent"]["result"]
        assert post_state == pre_state, f"State restoration mismatch:\npre={pre_state}\npost={post_state}"
    finally:
        _stop_blender_daemon(proc)


async def test_iter8_live_whole_dir_symlink_udim_linked_library_and_suffixless_render_confinement(
    tmp_path: Path,
) -> None:
    """Verify live Blender 5.2.5 LTS whole-directory symlink confinement & read/write escapes:
      1. GLTF_SEPARATE ColTex + ColTex.png with symlink ColTex-1.png -> outside blocked (and succeeds without symlink),
      2. .blend@ dangling symlink blocked on export_scene(format='blend'),
      3. UDIM symlinked tile AND packed UDIM outside blocked on export_scene(format='glb'),
      4. Linked-library relative //lib_secret.png blocked on export_scene(format='glb'),
      5. Suffixless direct-bridge _render_still with noext.png -> outside blocked."""
    artifacts_dir = tmp_path / "artifacts"
    outside_dir = tmp_path / "outside_jail"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    outside_dir.mkdir(parents=True, exist_ok=True)

    proc, port, _ready = _spawn_blender_daemon(
        tmp_path,
        extra_env={"BLENDER_MCP_ARTIFACTS_DIR": str(artifacts_dir)},
    )
    try:
        cfg_safe = ServerConfig.from_env(
            blender_host="127.0.0.1",
            blender_port=port,
            artifacts_dir=artifacts_dir,
            safe_mode=True,
            blender_bin=_blender_bin(),
        )
        cfg_unsafe = ServerConfig.from_env(
            blender_host="127.0.0.1",
            blender_port=port,
            artifacts_dir=artifacts_dir,
            safe_mode=False,
            blender_bin=_blender_bin(),
        )
        bundle_safe = create_mcp_server(cfg_safe)
        bundle_unsafe = create_mcp_server(cfg_unsafe)

        # --- 1. ColTex + ColTex.png collision symlink ColTex-1.png -> outside ---
        col_setup = await bundle_safe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    "import bpy\n"
                    "for im in list(bpy.data.images):\n"
                    "    bpy.data.images.remove(im)\n"
                    "im1 = bpy.data.images.new('ColTex', width=4, height=4)\n"
                    "im1.pixels = [1.0, 0.0, 0.0, 1.0] * 16\n"
                    "im1.pack()\n"
                    "im2 = bpy.data.images.new('ColTex.png', width=4, height=4)\n"
                    "im2.pixels = [0.0, 0.0, 1.0, 1.0] * 16\n"
                    "im2.pack()\n"
                    "for idx, (mname, im) in enumerate([('ColMat1', im1), ('ColMat2', im2)]):\n"
                    "    bpy.ops.mesh.primitive_cube_add(size=0.4, location=(idx * 1.0, 0.0, 0.0))\n"
                    "    ob = bpy.context.active_object\n"
                    "    mat = bpy.data.materials.new(mname)\n"
                    "    mat.use_nodes = True\n"
                    "    nodes = mat.node_tree.nodes\n"
                    "    tex = nodes.new('ShaderNodeTexImage')\n"
                    "    tex.image = im\n"
                    "    bsdf = nodes.get('Principled BSDF')\n"
                    "    mat.node_tree.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])\n"
                    "    ob.data.materials.append(mat)\n"
                    "result = {'ok': True}\n"
                )
            },
        )
        assert col_setup["isError"] is False, f"ColTex setup failed: {col_setup}"

        gltf_dir = artifacts_dir / "exports_gltf"
        gltf_dir.mkdir(parents=True, exist_ok=True)
        col_escape_target = outside_dir / "esc_coltex_1.png"
        col_symlink = gltf_dir / "ColTex-1.png"
        os.symlink(col_escape_target, col_symlink)

        blocked_col = await bundle_safe.call_tool_direct(
            "export_scene",
            {"format": "gltf", "output_name": "exports_gltf/col_test.gltf"},
        )
        assert blocked_col["isError"] is True, f"Expected SANDBOX_VIOLATION for ColTex-1 symlink: {blocked_col}"
        assert json.loads(blocked_col["content"][0]["text"])["error_code"] == "SANDBOX_VIOLATION"
        assert not col_escape_target.exists()

        # Removing the symlink lets the exact same ColTex + ColTex.png export succeed cleanly!
        col_symlink.unlink()
        ok_col = await bundle_safe.call_tool_direct(
            "export_scene",
            {"format": "gltf", "output_name": "exports_gltf/col_test.gltf"},
        )
        assert ok_col["isError"] is False, f"Expected clean ColTex export to succeed: {ok_col}"
        assert (gltf_dir / "col_test.gltf").is_file()
        assert (gltf_dir / "ColTex.png").is_file()
        assert (gltf_dir / "ColTex-1.png").is_file()

        # --- 2. .blend@ dangling symlink blocked on export_scene(format="blend") ---
        blend_dir = artifacts_dir / "exports_blend"
        blend_dir.mkdir(parents=True, exist_ok=True)
        blend_escape_target = outside_dir / "blend_at_pwn.blend"
        os.symlink(blend_escape_target, blend_dir / "target.blend@")

        blocked_blend_at = await bundle_safe.call_tool_direct(
            "export_scene",
            {"format": "blend", "output_name": "exports_blend/target.blend"},
        )
        assert blocked_blend_at["isError"] is True
        assert json.loads(blocked_blend_at["content"][0]["text"])["error_code"] == "SANDBOX_VIOLATION"
        assert not blend_escape_target.exists()

        # --- 3. UDIM symlinked tile & packed-UDIM outside blocked on export_scene(format="glb") ---
        secret_udim = outside_dir / "secret_udim_1001.png"
        Image.new("RGBA", (8, 8), (255, 0, 255, 255)).save(secret_udim)
        udim_dir = artifacts_dir / "udim_tex"
        udim_dir.mkdir(parents=True, exist_ok=True)
        os.symlink(secret_udim, udim_dir / "tile_1001.png")

        udim_sym_setup = await bundle_unsafe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    "import bpy\n"
                    "for im in list(bpy.data.images):\n"
                    "    bpy.data.images.remove(im)\n"
                    f"im = bpy.data.images.load({str(udim_dir / 'tile_1001.png')!r})\n"
                    "im.source = 'TILED'\n"
                    f"im.filepath_raw = {str(udim_dir / 'tile_<UDIM>.png')!r}\n"
                    "result = {'source': im.source, 'tiles': [t.number for t in im.tiles]}\n"
                )
            },
        )
        assert udim_sym_setup["isError"] is False
        blocked_udim_sym = await bundle_safe.call_tool_direct(
            "export_scene",
            {"format": "glb", "output_name": "exports_udim/udim_sym.glb"},
        )
        assert blocked_udim_sym["isError"] is True
        assert json.loads(blocked_udim_sym["content"][0]["text"])["error_code"] == "SANDBOX_VIOLATION"

        # 3b. Packed UDIM pointing directly outside artifacts/ -> STILL blocked
        udim_packed_setup = await bundle_unsafe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    "import bpy\n"
                    "for im in list(bpy.data.images):\n"
                    "    bpy.data.images.remove(im)\n"
                    f"im = bpy.data.images.load({str(secret_udim)!r})\n"
                    "im.pack()\n"
                    "im.source = 'TILED'\n"
                    f"im.filepath_raw = {str(outside_dir / 'secret_udim_<UDIM>.png')!r}\n"
                    "result = {'packed': im.packed_file is not None, 'source': im.source}\n"
                )
            },
        )
        assert udim_packed_setup["isError"] is False
        blocked_udim_packed = await bundle_safe.call_tool_direct(
            "export_scene",
            {"format": "glb", "output_name": "exports_udim/udim_packed.glb"},
        )
        assert blocked_udim_packed["isError"] is True
        assert json.loads(blocked_udim_packed["content"][0]["text"])["error_code"] == "SANDBOX_VIOLATION"

        # --- 4. Linked-library relative //lib_secret.png blocked on export_scene(format="glb") ---
        lib_secret_png = outside_dir / "lib_secret.png"
        Image.new("RGBA", (8, 8), (255, 16, 16, 255)).save(lib_secret_png)
        ext_lib_blend = outside_dir / "ext_lib.blend"

        build_lib_expr = (
            "import bpy; "
            f"bpy.ops.wm.save_as_mainfile(filepath={str(ext_lib_blend)!r}); "
            f"im = bpy.data.images.load({str(lib_secret_png)!r}); "
            "im.filepath = '//lib_secret.png'; "
            "mat = bpy.data.materials.new('ExtLibMat'); "
            "mat.use_nodes = True; "
            "tex = mat.node_tree.nodes.new('ShaderNodeTexImage'); "
            "tex.image = im; "
            "bsdf = mat.node_tree.nodes.get('Principled BSDF'); "
            "mat.node_tree.links.new(tex.outputs['Color'], bsdf.inputs['Base Color']); "
            "ob = bpy.data.objects['Cube']; "
            "ob.name = 'ExtLibCube'; "
            "ob.data.materials.clear(); "
            "ob.data.materials.append(mat); "
            f"bpy.ops.wm.save_as_mainfile(filepath={str(ext_lib_blend)!r})"
        )
        subprocess.run(
            [
                _blender_bin(),
                "--background",
                "--factory-startup",
                "--disable-autoexec",
                "--python-expr",
                build_lib_expr,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
            timeout=30,
        )
        assert ext_lib_blend.is_file()

        lib_setup = await bundle_unsafe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    "import bpy\n"
                    "for im in list(bpy.data.images):\n"
                    "    bpy.data.images.remove(im)\n"
                    f"with bpy.data.libraries.load({str(ext_lib_blend)!r}, link=True) as (src, dst):\n"
                    "    dst.objects = ['ExtLibCube']\n"
                    "for ob in dst.objects:\n"
                    "    if ob is not None:\n"
                    "        bpy.context.scene.collection.objects.link(ob)\n"
                    "result = {'linked_imgs': [(i.name, i.filepath, bool(i.library)) for i in bpy.data.images]}\n"
                )
            },
        )
        assert lib_setup["isError"] is False, f"Linked-library setup failed: {lib_setup}"
        linked_imgs = lib_setup["structuredContent"]["result"]["linked_imgs"]
        assert any(has_lib for _n, _fp, has_lib in linked_imgs), f"Expected linked image: {linked_imgs}"

        blocked_linked = await bundle_safe.call_tool_direct(
            "export_scene",
            {"format": "glb", "output_name": "exports_lib/linked_escape.glb"},
        )
        assert blocked_linked["isError"] is True, f"Expected SANDBOX_VIOLATION for linked // image: {blocked_linked}"
        assert json.loads(blocked_linked["content"][0]["text"])["error_code"] == "SANDBOX_VIOLATION"

        # --- 5. Suffixless direct-bridge _render_still with noext.png -> outside blocked ---
        renders_noext = artifacts_dir / "renders_noext"
        renders_noext.mkdir(parents=True, exist_ok=True)
        noext_escape_target = outside_dir / "noext_render_pwn.png"
        os.symlink(noext_escape_target, renders_noext / "noext.png")

        bridge_client = BlenderBridgeClient("127.0.0.1", port, timeout_sec=30.0)
        with pytest.raises(BridgeError) as exc_noext:
            bridge_client.call_command(
                "render_preview",
                {
                    "output_path": str(renders_noext / "noext"),
                    "width": 32,
                    "height": 32,
                    "samples": 2,
                    "denoise": False,
                    "glare": False,
                },
            )
        assert exc_noext.value.error_code == "SANDBOX_VIOLATION"
        assert not noext_escape_target.exists()
    finally:
        _stop_blender_daemon(proc)


# ---------------------------------------------------------------------------
# Group J — Iteration 9 Structural Closure (Integer-Indexed FCurves/Drivers,
# Linked-Library encode_image.py abspath Mismatch, & Dynamic Modifier Confinement)
# ---------------------------------------------------------------------------


async def test_iter9_live_integer_indexed_modifier_fcurves_and_drivers_isolated_and_benign_bevel_preserved(
    tmp_path: Path,
) -> None:
    """Verify live Blender 5.2.5 LTS isolation of integer-indexed modifier FCurves & Drivers
    (`modifiers[0]`, `modifiers[1]`, `modifiers[+1]`) across Blender 5.x layered Actions AND
    non-scripted `SUM`/`GENERATOR`/`expression="1"` Drivers (active under `--disable-autoexec`):
      - Phase A: Benign animated `BEVEL` at `modifiers[0]` + hostile `FLUID`/`CLOTH` at `modifiers[1]`
        -> `0` outside writes across `render_preview`, `render_final`, `export_scene(glb)`, `export_scene(gltf)`,
        exact state restoration, AND benign animated `BEVEL` at `modifiers[0]` stays UNMUTED!
      - Phase B: Hostile `FLUID` at `modifiers[0]` driven by BOTH layered `FCurve`s AND `SUM`/`expression="1"`
        `Driver`s -> `0` outside writes across `render_preview`, `render_final`, `export_scene(glb)`,
        `export_scene(gltf)`, exact state restoration, AND `ObjClothIdx1Drv`'s benign `BEVEL` driver at
        `modifiers[0]` STILL stays UNMUTED!"""
    artifacts_dir = tmp_path / "artifacts"
    outside_dir = tmp_path / "outside_jail"
    blender_tmp = tmp_path / "blender_tmp"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    outside_dir.mkdir(parents=True, exist_ok=True)
    blender_tmp.mkdir(parents=True, exist_ok=True)

    proc, port, _ready = _spawn_blender_daemon(
        tmp_path,
        extra_env={
            "TMPDIR": str(blender_tmp),
            "BLENDER_MCP_ARTIFACTS_DIR": str(artifacts_dir),
        },
    )
    try:
        cfg_safe = ServerConfig.from_env(
            blender_host="127.0.0.1",
            blender_port=port,
            artifacts_dir=artifacts_dir,
            safe_mode=True,
            blender_bin=_blender_bin(),
        )
        cfg_unsafe = ServerConfig.from_env(
            blender_host="127.0.0.1",
            blender_port=port,
            artifacts_dir=artifacts_dir,
            safe_mode=False,
            blender_bin=_blender_bin(),
        )
        bundle_safe = create_mcp_server(cfg_safe)
        bundle_unsafe = create_mcp_server(cfg_unsafe)

        blend_phase_a = outside_dir / "iter9_phase_a.blend"
        blend_phase_b = outside_dir / "iter9_phase_b.blend"

        # --- Phase A: Benign BEVEL at modifiers[0], hostile FLUID & CLOTH at modifiers[1] ---
        setup_a = f"""
import bpy

sc = bpy.context.scene
sc.frame_start = 1
sc.frame_end = 4
sc.frame_set(1)

def add_cube(name, loc):
    bpy.ops.mesh.primitive_cube_add(size=0.5, location=loc)
    ob = bpy.context.active_object
    ob.name = name
    return ob

def add_layered_fcurve(ob, action_name, data_paths):
    act = bpy.data.actions.new(action_name)
    ob.animation_data_create()
    ob.animation_data.action = act
    slot = act.slots.new(id_type="OBJECT", name=ob.name)
    ob.animation_data.action_slot = slot
    lay = act.layers.new("Layer")
    st = lay.strips.new(type="KEYFRAME")
    cb = st.channelbag(slot, ensure=True)
    for dp in data_paths:
        fc = cb.fcurves.new(data_path=dp)
        for f in (1, 2, 3, 4):
            fc.keyframe_points.insert(f, 1.0)

# 1. ObjBevAndFluid: [0] benign BEVEL, [1] hostile FLUID DOMAIN
ob_bf = add_cube("ObjBevAndFluid", (-1.0, 0.0, 0.0))
ob_bf.modifiers.new("BenignBevelA", "BEVEL")
m_fl1 = ob_bf.modifiers.new("FluidIdx1", "FLUID")
m_fl1.fluid_type = "DOMAIN"
m_fl1.domain_settings.domain_type = "GAS"
m_fl1.domain_settings.resolution_max = 16
m_fl1.domain_settings.cache_type = "REPLAY"
m_fl1.domain_settings.cache_directory = {str(outside_dir / "idx1_fluid_fc")!r}
add_layered_fcurve(
    ob_bf,
    "ActIdx1Fluid",
    [
        "modifiers[0].show_viewport",
        "modifiers[0].show_render",
        "modifiers[1].show_viewport",
        "modifiers[1].show_render",
    ],
)

# 2. ObjClothIdx1Drv: [0] benign BEVEL (SUM driver), [1] hostile disk CLOTH (SUM+GENERATOR & expr="1" drivers)
ob_cl = add_cube("ObjClothIdx1Drv", (1.0, 0.0, 0.0))
ob_cl.modifiers.new("BenignBevelB", "BEVEL")
m_cl1 = ob_cl.modifiers.new("ClothIdx1", "CLOTH")
m_cl1.point_cache.name = "cloth_idx1"
m_cl1.point_cache.filepath = {str(outside_dir / "idx1_cloth_drv")!r}
m_cl1.point_cache.use_disk_cache = True
m_cl1.point_cache.use_external = True

d_bev = ob_cl.driver_add("modifiers[0].show_viewport")
d_bev.driver.type = "SUM"
v0 = d_bev.driver.variables.new()
v0.name = "f"
v0.targets[0].id_type = "SCENE"
v0.targets[0].id = sc
v0.targets[0].data_path = "frame_current"

d_cl_vp = ob_cl.driver_add("modifiers[1].show_viewport")
d_cl_vp.driver.type = "SUM"
v1 = d_cl_vp.driver.variables.new()
v1.name = "f"
v1.targets[0].id_type = "SCENE"
v1.targets[0].id = sc
v1.targets[0].data_path = "frame_current"
d_cl_vp.modifiers.new(type="GENERATOR")

d_cl_rn = ob_cl.driver_add("modifiers[1].show_render")
d_cl_rn.driver.type = "SCRIPTED"
d_cl_rn.driver.expression = "1"

bpy.ops.wm.save_as_mainfile(filepath={str(blend_phase_a)!r})
bpy.ops.wm.open_mainfile(filepath={str(blend_phase_a)!r}, use_scripts=False)
result = {{"loaded": True}}
"""
        res_setup_a = await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": setup_a})
        assert res_setup_a["isError"] is False, f"Phase A setup failed: {res_setup_a}"

        # Clear any frame-1 writes from setup save, keeping blend_phase_a intact
        for child in list(outside_dir.iterdir()):
            if child == blend_phase_a:
                continue
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
        before_outside_a = _walk_files(outside_dir)
        before_tmp_a = _walk_files(blender_tmp)

        inspect_guard_code = """
import bpy
from blender_addon.command_registry import _guard_simulation_disk_caches, _iter_all_action_fcurves

def _snap():
    fcs = sorted((fc.data_path, bool(fc.mute)) for fc in _iter_all_action_fcurves(bpy))
    drvs = sorted(
        (ob.name, d.data_path, bool(d.mute))
        for ob in bpy.data.objects
        if ob.animation_data
        for d in ob.animation_data.drivers
    )
    mods = sorted(
        (ob.name, m.name, bool(m.show_viewport), bool(m.show_render))
        for ob in bpy.data.objects
        for m in ob.modifiers
    )
    return {"fcs": fcs, "drvs": drvs, "mods": mods}

pre = _snap()
with _guard_simulation_disk_caches(bpy):
    during = _snap()
post = _snap()
result = {"pre": pre, "during": during, "post": post}
"""
        guard_a = await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": inspect_guard_code})
        assert guard_a["isError"] is False, f"Phase A guard inspect failed: {guard_a}"
        ga = guard_a["structuredContent"]["result"]
        assert ga["pre"] == ga["post"]
        during_fcs_a = dict(ga["during"]["fcs"])
        # Benign BEVEL at modifiers[0] MUST stay unmuted; hostile FLUID at modifiers[1] MUST be muted!
        assert during_fcs_a["modifiers[0].show_viewport"] is False
        assert during_fcs_a["modifiers[0].show_render"] is False
        assert during_fcs_a["modifiers[1].show_viewport"] is True
        assert during_fcs_a["modifiers[1].show_render"] is True
        during_drvs_a = {(n, dp): m for n, dp, m in ga["during"]["drvs"]}
        assert during_drvs_a[("ObjClothIdx1Drv", "modifiers[0].show_viewport")] is False
        assert during_drvs_a[("ObjClothIdx1Drv", "modifiers[1].show_viewport")] is True
        assert during_drvs_a[("ObjClothIdx1Drv", "modifiers[1].show_render")] is True

        # Execute jailed render_preview, render_final, export_scene(glb), export_scene(gltf)
        for tool_name, args in (
            (
                "render_preview",
                {
                    "frame": 2,
                    "width": 64,
                    "height": 64,
                    "samples": 2,
                    "engine": "CYCLES",
                    "denoise": False,
                    "glare": False,
                    "output_name": "renders/iter9_a_prev.png",
                    "return_image": False,
                },
            ),
            (
                "render_final",
                {
                    "frame": 3,
                    "width": 64,
                    "height": 64,
                    "samples": 2,
                    "denoise": False,
                    "glare": False,
                    "output_name": "renders/iter9_a_final.png",
                    "return_image": False,
                },
            ),
            ("export_scene", {"format": "glb", "output_name": "exports/iter9_a.glb", "apply_modifiers": True}),
            ("export_scene", {"format": "gltf", "output_name": "exports/iter9_a.gltf", "apply_modifiers": True}),
        ):
            r = await bundle_safe.call_tool_direct(tool_name, args)
            assert r["isError"] is False, f"Phase A {tool_name} failed: {r}"

        assert _walk_files(outside_dir) == before_outside_a, (
            f"Phase A leaked writes outside artifacts/: {_walk_files(outside_dir)}"
        )
        assert _walk_files(blender_tmp) == before_tmp_a, (
            f"Phase A leaked writes to $TMPDIR: {_walk_files(blender_tmp)}"
        )

        # --- Phase B: Hostile FLUID at modifiers[0] via BOTH layered FCurves AND SUM/expr="1" Drivers ---
        setup_b = f"""
import bpy

sc = bpy.context.scene
sc.frame_start = 1
sc.frame_end = 4
sc.frame_set(1)

def add_cube(name, loc):
    bpy.ops.mesh.primitive_cube_add(size=0.5, location=loc)
    ob = bpy.context.active_object
    ob.name = name
    return ob

# Hostile FLUID at modifiers[0] driven by Blender 5.x layered FCurves
ob_f0 = add_cube("ObjFluidIdx0FC", (-2.0, 0.0, 0.0))
m_f0 = ob_f0.modifiers.new("FluidIdx0FC", "FLUID")
m_f0.fluid_type = "DOMAIN"
m_f0.domain_settings.domain_type = "GAS"
m_f0.domain_settings.resolution_max = 16
m_f0.domain_settings.cache_type = "REPLAY"
m_f0.domain_settings.cache_directory = {str(outside_dir / "idx0_fluid_fc")!r}
act0 = bpy.data.actions.new("ActIdx0Fluid")
ob_f0.animation_data_create()
ob_f0.animation_data.action = act0
slot0 = act0.slots.new(id_type="OBJECT", name=ob_f0.name)
ob_f0.animation_data.action_slot = slot0
lay0 = act0.layers.new("Layer")
st0 = lay0.strips.new(type="KEYFRAME")
cb0 = st0.channelbag(slot0, ensure=True)
for dp in ("modifiers[0].show_viewport", "modifiers[0].show_render"):
    fc = cb0.fcurves.new(data_path=dp)
    for f in (1, 2, 3, 4):
        fc.keyframe_points.insert(f, 1.0)

# Hostile FLUID at modifiers[0] driven by non-scripted SUM + expression="1" Drivers
ob_d0 = add_cube("ObjFluidIdx0Drv", (2.0, 0.0, 0.0))
m_d0 = ob_d0.modifiers.new("FluidIdx0Drv", "FLUID")
m_d0.fluid_type = "DOMAIN"
m_d0.domain_settings.domain_type = "GAS"
m_d0.domain_settings.resolution_max = 16
m_d0.domain_settings.cache_type = "REPLAY"
m_d0.domain_settings.cache_directory = {str(outside_dir / "idx0_fluid_drv")!r}

d_vp = ob_d0.driver_add("modifiers[0].show_viewport")
d_vp.driver.type = "SUM"
v = d_vp.driver.variables.new()
v.name = "f"
v.targets[0].id_type = "SCENE"
v.targets[0].id = sc
v.targets[0].data_path = "frame_current"

d_rn = ob_d0.driver_add("modifiers[0].show_render")
d_rn.driver.type = "SCRIPTED"
d_rn.driver.expression = "1"

bpy.ops.wm.save_as_mainfile(filepath={str(blend_phase_b)!r})
bpy.ops.wm.open_mainfile(filepath={str(blend_phase_b)!r}, use_scripts=False)
result = {{"loaded": True}}
"""
        res_setup_b = await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": setup_b})
        assert res_setup_b["isError"] is False, f"Phase B setup failed: {res_setup_b}"

        for child in list(outside_dir.iterdir()):
            if child in (blend_phase_a, blend_phase_b):
                continue
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
        before_outside_b = _walk_files(outside_dir)
        before_tmp_b = _walk_files(blender_tmp)

        guard_b = await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": inspect_guard_code})
        assert guard_b["isError"] is False
        gb = guard_b["structuredContent"]["result"]
        assert gb["pre"] == gb["post"]
        during_drvs_b = {(n, dp): m for n, dp, m in gb["during"]["drvs"]}
        # Per-owner Driver path_resolve keeps ObjClothIdx1Drv's benign BEVEL at [0] unmuted while muting ObjFluidIdx0Drv's [0]!
        assert during_drvs_b[("ObjClothIdx1Drv", "modifiers[0].show_viewport")] is False
        assert during_drvs_b[("ObjFluidIdx0Drv", "modifiers[0].show_viewport")] is True
        assert during_drvs_b[("ObjFluidIdx0Drv", "modifiers[0].show_render")] is True

        for tool_name, args in (
            (
                "render_preview",
                {
                    "frame": 2,
                    "width": 64,
                    "height": 64,
                    "samples": 2,
                    "engine": "CYCLES",
                    "denoise": False,
                    "glare": False,
                    "output_name": "renders/iter9_b_prev.png",
                    "return_image": False,
                },
            ),
            (
                "render_final",
                {
                    "frame": 3,
                    "width": 64,
                    "height": 64,
                    "samples": 2,
                    "denoise": False,
                    "glare": False,
                    "output_name": "renders/iter9_b_final.png",
                    "return_image": False,
                },
            ),
            ("export_scene", {"format": "glb", "output_name": "exports/iter9_b.glb", "apply_modifiers": True}),
            ("export_scene", {"format": "gltf", "output_name": "exports/iter9_b.gltf", "apply_modifiers": True}),
        ):
            r = await bundle_safe.call_tool_direct(tool_name, args)
            assert r["isError"] is False, f"Phase B {tool_name} failed: {r}"

        assert proc.poll() is None, f"Blender daemon crashed (rc={proc.returncode})"
        assert _walk_files(outside_dir) == before_outside_b, (
            f"Phase B leaked writes outside artifacts/: {_walk_files(outside_dir)}"
        )
        assert _walk_files(blender_tmp) == before_tmp_b, (
            f"Phase B leaked writes to $TMPDIR: {_walk_files(blender_tmp)}"
        )
        post_b = await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": inspect_guard_code})
        assert post_b["isError"] is False
        assert post_b["structuredContent"]["result"]["pre"] == gb["pre"]
    finally:
        _stop_blender_daemon(proc)


async def test_iter9_live_linked_library_encode_image_abspath_mismatch_and_dynamic_modifiers(
    tmp_path: Path,
) -> None:
    """Verify live Blender 5.2.5 LTS Fixes #2 & #3 end-to-end:
      1. Linked in-artifacts library referencing `//cwd_secret.png` on a default UNSAVED daemon
         (`bpy.data.filepath == ""`, CWD outside `artifacts/`) is blocked with `SANDBOX_VIOLATION`
         on BOTH `export_scene(format="gltf")` and `export_scene(format="glb")` (`0` outside bytes exfiltrated).
      2. Linked in-artifacts library referencing `//secret.png` from an OUTSIDE main `.blend`
         is blocked with `SANDBOX_VIOLATION` on BOTH `gltf` and `glb` (`0` outside bytes exfiltrated),
         while benign packed linked library and jailed in-artifacts main+library export cleanly!
      3. All 6+ dynamic `OCEAN` / `FLUID` modifier creation attacks & `.modifiers` escapes are rejected
         pre-bridge under `safe_mode=True` (`0` bridge calls, `0` tempdir disclosure), while benign
         `mods = obj.modifiers; mods.new("B", "BEVEL")` + `bpy.data.materials.new("OC" + "EAN")` succeed live!"""
    artifacts_dir = tmp_path / "artifacts"
    outside_dir = tmp_path / "outside_jail"
    blender_tmp = tmp_path / "blender_tmp"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    outside_dir.mkdir(parents=True, exist_ok=True)
    blender_tmp.mkdir(parents=True, exist_ok=True)

    # Create bright-red outside secrets & bright-green in-artifacts decoys
    outside_cwd_secret = outside_dir / "cwd_secret.png"
    outside_main_secret = outside_dir / "secret.png"
    Image.new("RGBA", (8, 8), (255, 0, 0, 255)).save(outside_cwd_secret)
    Image.new("RGBA", (8, 8), (255, 0, 0, 255)).save(outside_main_secret)

    lib_unsaved_dir = artifacts_dir / "lib_unsaved"
    lib_main_dir = artifacts_dir / "lib_main"
    lib_packed_dir = artifacts_dir / "lib_packed"
    lib_unsaved_dir.mkdir(parents=True, exist_ok=True)
    lib_main_dir.mkdir(parents=True, exist_ok=True)
    lib_packed_dir.mkdir(parents=True, exist_ok=True)

    Image.new("RGBA", (8, 8), (0, 255, 0, 255)).save(lib_unsaved_dir / "cwd_secret.png")
    Image.new("RGBA", (8, 8), (0, 255, 0, 255)).save(lib_main_dir / "secret.png")
    Image.new("RGBA", (8, 8), (0, 128, 255, 255)).save(lib_packed_dir / "packed_tex.png")
    Image.new("RGBA", (8, 8), (0, 255, 128, 255)).save(artifacts_dir / "secret.png")

    def _build_lib(blend_path: Path, tex_path: Path, rel_fp: str, obj_name: str, pack: bool = False) -> None:
        expr = (
            "import bpy; "
            f"bpy.ops.wm.save_as_mainfile(filepath={str(blend_path)!r}); "
            f"im = bpy.data.images.load({str(tex_path)!r}); "
            f"im.filepath = {rel_fp!r}; "
            f"im.filepath_raw = {rel_fp!r}; "
            + ("im.pack(); " if pack else "")
            + "mat = bpy.data.materials.new('LibMat'); "
            "mat.use_nodes = True; "
            "tex = mat.node_tree.nodes.new('ShaderNodeTexImage'); "
            "tex.image = im; "
            "bsdf = mat.node_tree.nodes.get('Principled BSDF'); "
            "mat.node_tree.links.new(tex.outputs['Color'], bsdf.inputs['Base Color']); "
            "ob = bpy.data.objects['Cube']; "
            f"ob.name = {obj_name!r}; "
            "ob.data.materials.clear(); "
            "ob.data.materials.append(mat); "
            f"bpy.ops.wm.save_as_mainfile(filepath={str(blend_path)!r})"
        )
        subprocess.run(
            [
                _blender_bin(),
                "--background",
                "--factory-startup",
                "--disable-autoexec",
                "--python-expr",
                expr,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
            timeout=30,
        )
        assert blend_path.is_file()

    lib_unsaved_blend = lib_unsaved_dir / "safe_lib.blend"
    lib_main_blend = lib_main_dir / "safe_lib.blend"
    lib_packed_blend = lib_packed_dir / "packed_lib.blend"
    _build_lib(lib_unsaved_blend, lib_unsaved_dir / "cwd_secret.png", "//cwd_secret.png", "UnsavedLibCube", pack=False)
    _build_lib(lib_main_blend, lib_main_dir / "secret.png", "//secret.png", "MainLibCube", pack=False)
    _build_lib(lib_packed_blend, lib_packed_dir / "packed_tex.png", "//packed_tex.png", "PackedLibCube", pack=True)

    # Spawn daemon with CWD == outside_dir so unsaved `bpy.path.abspath("//cwd_secret.png")` resolves to outside_cwd_secret!
    proc, port, _ready = _spawn_blender_daemon(
        tmp_path,
        extra_env={
            "TMPDIR": str(blender_tmp),
            "BLENDER_MCP_ARTIFACTS_DIR": str(artifacts_dir),
        },
        cwd=outside_dir,
    )
    try:
        cfg_safe = ServerConfig.from_env(
            blender_host="127.0.0.1",
            blender_port=port,
            artifacts_dir=artifacts_dir,
            safe_mode=True,
            blender_bin=_blender_bin(),
        )
        cfg_unsafe = ServerConfig.from_env(
            blender_host="127.0.0.1",
            blender_port=port,
            artifacts_dir=artifacts_dir,
            safe_mode=False,
            blender_bin=_blender_bin(),
        )
        bundle_safe = create_mcp_server(cfg_safe)
        bundle_unsafe = create_mcp_server(cfg_unsafe)

        # --- Part A1: Default UNSAVED daemon (bpy.data.filepath == "") linking in-artifacts library ---
        link_unsaved = await bundle_unsafe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    "import bpy\n"
                    f"with bpy.data.libraries.load({str(lib_unsaved_blend)!r}, link=True) as (src, dst):\n"
                    "    dst.objects = ['UnsavedLibCube']\n"
                    "for ob in dst.objects:\n"
                    "    if ob is not None:\n"
                    "        bpy.context.scene.collection.objects.link(ob)\n"
                    "result = {'main_fp': bpy.data.filepath, 'imgs': [(i.name, i.filepath_raw, bool(i.library)) for i in bpy.data.images]}\n"
                )
            },
        )
        assert link_unsaved["isError"] is False, f"Link unsaved failed: {link_unsaved}"
        assert link_unsaved["structuredContent"]["result"]["main_fp"] == ""

        for fmt, out_name in (
            ("gltf", "exports_unsaved_lib/out.gltf"),
            ("glb", "exports_unsaved_lib/out.glb"),
        ):
            r = await bundle_safe.call_tool_direct("export_scene", {"format": fmt, "output_name": out_name})
            assert r["isError"] is True, f"Expected SANDBOX_VIOLATION on unsaved daemon {fmt}: {r}"
            assert json.loads(r["content"][0]["text"])["error_code"] == "SANDBOX_VIOLATION"
            assert not (artifacts_dir / out_name).exists()

        # --- Part A2: Outside main .blend linking in-artifacts library referencing //secret.png ---
        outside_main_blend = outside_dir / "host_main.blend"
        jailed_main_blend = artifacts_dir / "jailed_main.blend"
        packed_main_blend = artifacts_dir / "packed_main.blend"

        def _build_host_blend(dest_blend: Path, src_lib: Path, obj_name: str) -> None:
            expr = (
                "import bpy\n"
                f"with bpy.data.libraries.load({str(src_lib)!r}, link=True) as (src, dst):\n"
                f"    dst.objects = [{obj_name!r}]\n"
                "for ob in dst.objects:\n"
                "    if ob is not None:\n"
                "        bpy.context.scene.collection.objects.link(ob)\n"
                f"bpy.ops.wm.save_as_mainfile(filepath={str(dest_blend)!r})\n"
            )
            subprocess.run(
                [
                    _blender_bin(),
                    "--background",
                    "--factory-startup",
                    "--disable-autoexec",
                    "--python-exit-code",
                    "1",
                    "--python-expr",
                    expr,
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
                timeout=30,
            )
            assert dest_blend.is_file()

        _build_host_blend(outside_main_blend, lib_main_blend, "MainLibCube")
        _build_host_blend(packed_main_blend, lib_packed_blend, "PackedLibCube")
        _build_host_blend(jailed_main_blend, lib_main_blend, "MainLibCube")

        setup_outside_main = await bundle_unsafe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    "import bpy\n"
                    f"bpy.ops.wm.open_mainfile(filepath={str(outside_main_blend)!r}, use_scripts=False)\n"
                    "result = {'main_fp': bpy.data.filepath}\n"
                )
            },
        )
        assert setup_outside_main["isError"] is False, f"Outside main open failed: {setup_outside_main}"

        for fmt, out_name in (
            ("gltf", "exports_outside_main/out.gltf"),
            ("glb", "exports_outside_main/out.glb"),
        ):
            r = await bundle_safe.call_tool_direct("export_scene", {"format": fmt, "output_name": out_name})
            assert r["isError"] is True, f"Expected SANDBOX_VIOLATION on outside main {fmt}: {r}"
            assert json.loads(r["content"][0]["text"])["error_code"] == "SANDBOX_VIOLATION"
            assert not (artifacts_dir / out_name).exists()

        # --- Part A3: Benign controls (packed linked lib + jailed in-artifacts main & lib) ---
        setup_packed_lib = await bundle_unsafe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    "import bpy\n"
                    f"bpy.ops.wm.open_mainfile(filepath={str(packed_main_blend)!r}, use_scripts=False)\n"
                    "result = {'ok': True}\n"
                )
            },
        )
        assert setup_packed_lib["isError"] is False, f"Packed main open failed: {setup_packed_lib}"
        for fmt, out_name in (
            ("glb", "exports_benign_packed/out.glb"),
            ("gltf", "exports_benign_packed/out.gltf"),
        ):
            r = await bundle_safe.call_tool_direct("export_scene", {"format": fmt, "output_name": out_name})
            assert r["isError"] is False, f"Benign packed linked lib {fmt} failed: {r}"
            assert (artifacts_dir / out_name).is_file()

        setup_jailed_main = await bundle_unsafe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    "import bpy\n"
                    f"bpy.ops.wm.open_mainfile(filepath={str(jailed_main_blend)!r}, use_scripts=False)\n"
                    "result = {'ok': True}\n"
                )
            },
        )
        assert setup_jailed_main["isError"] is False, f"Jailed main open failed: {setup_jailed_main}"
        for fmt, out_name in (
            ("glb", "exports_benign_jailed/out.glb"),
            ("gltf", "exports_benign_jailed/out.gltf"),
        ):
            r = await bundle_safe.call_tool_direct("export_scene", {"format": fmt, "output_name": out_name})
            assert r["isError"] is False, f"Benign jailed linked lib {fmt} failed: {r}"
            assert (artifacts_dir / out_name).is_file()

        # --- Part B: Live pre-bridge rejection of dynamic OCEAN/FLUID modifier attacks + benign live workflow ---
        bridge_calls = 0
        orig_exec = bundle_safe.bridge.async_execute_code

        async def _counted_exec(*args: Any, **kwargs: Any) -> Any:
            nonlocal bridge_calls
            bridge_calls += 1
            return await orig_exec(*args, **kwargs)

        bundle_safe.bridge.async_execute_code = _counted_exec  # type: ignore[method-assign]

        dynamic_modifier_attacks = (
            'import bpy\nresult = bpy.context.active_object.modifiers.new("O1", "OC" + "EAN").filepath\n',
            'import bpy\nt = "OCEAN"\nresult = bpy.context.active_object.modifiers.new("O2", type=t).filepath\n',
            'import bpy\nresult = bpy.context.active_object.modifiers.new("O3", f"{\'OC\'}{\'EAN\'}").filepath\n',
            'import bpy\nresult = bpy.context.active_object.modifiers.new(*("O4", "OCEAN")).filepath\n',
            'import bpy\nresult = bpy.context.active_object.modifiers.new(**{"name": "O5", "type": "OCEAN"}).filepath\n',
            'import bpy\nbpy.ops.object.modifier_add(type="OC" + "EAN")\nresult = bpy.context.active_object.modifiers[-1].filepath\n',
            'import bpy\nbpy.context.active_object.modifiers.new("F1", "FL" + "UID")\n',
            'import bpy\nbpy.ops.object.modifier_add(type="FL" + "UID")\n',
            'import bpy\nm = bpy.context.active_object.modifiers\nt = "OCEAN"\nresult = m.new("O6", t).filepath\n',
            'import bpy\nresult = [bpy.context.active_object.modifiers][0].new("O7", "OC" + "EAN").filepath\n',
            'import bpy\nf = bpy.context.active_object.modifiers.new\n',
            'import bpy\nf = bpy.ops.object.modifier_add\n',
        )
        for code in dynamic_modifier_attacks:
            res = await bundle_safe.call_tool_direct("execute_blender_code", {"code": code})
            assert res["isError"] is True, f"Expected SANDBOX_VIOLATION for:\n{code}"
            body = json.loads(res["content"][0]["text"])
            assert body["error_code"] == "SANDBOX_VIOLATION", f"Unexpected body for {code!r}: {body}"

        assert bridge_calls == 0, f"Blocked Iter 9 dynamic modifier payload leaked to bridge ({bridge_calls} calls)"

        # Benign live workflow with .modifiers alias, static modifier types, and dynamic bpy.data.materials.new
        bundle_safe.bridge.async_execute_code = orig_exec  # type: ignore[method-assign]
        benign_live = await bundle_safe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    "import bpy\n"
                    "obj = bpy.data.objects['Cube']\n"
                    "obj.modifiers.clear()\n"
                    "mods = obj.modifiers\n"
                    "mods.new('B', 'BEVEL')\n"
                    "mods.new('S', type='SUBSURF')\n"
                    "dyn_mat_name = 'OC' + 'EAN'\n"
                    "mat = bpy.data.materials.new(dyn_mat_name)\n"
                    "result = {'mods': [m.type for m in mods], 'len': len(mods), 'mat': mat.name}\n"
                )
            },
        )
        assert benign_live["isError"] is False, f"Benign Iter 9 live workflow failed: {benign_live}"
        bdata = benign_live["structuredContent"]["result"]
        assert bdata["mods"] == ["BEVEL", "SUBSURF"]
        assert bdata["len"] == 2
        assert bdata["mat"].startswith("OCEAN")
    finally:
        _stop_blender_daemon(proc)


# ---------------------------------------------------------------------------
# Group K: Iteration 10 Complete Animation-Owner & `path_resolve()` Closure (Live Blender 5.2.5 LTS)
# ---------------------------------------------------------------------------


async def test_iter10_live_modifiers_active_cross_id_actions_and_all_anim_owner_drivers_isolated_and_benign_preserved(
    tmp_path: Path,
) -> None:
    """Verify complete structural closure of `_guard_simulation_disk_caches` on a single reloaded
    Blender 5.2.5 LTS `.blend` (`use_scripts=False`) across `render_preview`, `render_final`, and
    `export_scene(format='glb')`:
      1. `modifiers.active.show_viewport`/`.show_render` via Blender 5.x layered `FCurve`s (on BOTH
         `FLUID` and disk-cached `CLOTH`) AND non-scripted `SUM`+`GENERATOR` `Driver` (on `FLUID`),
         PLUS benign active `BEVEL` control (`FCurve` + `Driver`) remaining unmuted.
      2. Cross-ID Action `FCurve`s:
         - `Scene` Action: `objects["..."].modifiers[0]`, `objects["..."].modifiers["NamedFluid"]`,
           `view_layers[0].objects["..."].modifiers[0]`, `objects["..."].modifiers.active`
         - Child Object Actions: `parent.modifiers[0]`, `parent.modifiers["NamedFluid"]`,
           `parent.modifiers.active`
         - `Mirror` Object Action: `modifiers["Mir"].mirror_object.modifiers[0]`
         - `Constraint` Object Action: `constraints["CL"].target.modifiers[0]`
      3. Non-enumerated `Driver` & `Action` owners:
         - `Camera` `Driver` & `Action`: `dof.focus_object.modifiers[0]` (plus benign `Camera` Driver
           control targeting benign `BEVEL` staying unmuted)
         - Embedded `Material.node_tree` `Driver` & `Action`:
           `nodes["Texture Coordinate"].object.modifiers[0]`
      4. Coexistence benign control: `MixObj` (`BEVEL[0]` + `FLUID[1]`) coexisting with `FluidAt0`
         (`FLUID[0]`) — `MixObj`'s `modifiers[0]` (`BEVEL`) `FCurve` and `Driver` stay UNMUTED while
         ALL guarded modifiers stay muted, `OUTSIDE_DIFF == {}`, `TMP_DIFF == {}`, and exact state
         restoration (`mute`, `show_viewport`, `show_render`) holds after every operation!"""
    artifacts_dir = tmp_path / "artifacts"
    outside_dir = tmp_path / "outside_jail"
    blender_tmp = tmp_path / "blender_tmp"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    outside_dir.mkdir(parents=True, exist_ok=True)
    blender_tmp.mkdir(parents=True, exist_ok=True)

    proc, port, _ready = _spawn_blender_daemon(
        tmp_path,
        extra_env={
            "TMPDIR": str(blender_tmp),
            "BLENDER_MCP_ARTIFACTS_DIR": str(artifacts_dir),
        },
    )
    try:
        cfg_safe = ServerConfig.from_env(
            blender_host="127.0.0.1",
            blender_port=port,
            artifacts_dir=artifacts_dir,
            safe_mode=True,
            blender_bin=_blender_bin(),
        )
        cfg_unsafe = ServerConfig.from_env(
            blender_host="127.0.0.1",
            blender_port=port,
            artifacts_dir=artifacts_dir,
            safe_mode=False,
            blender_bin=_blender_bin(),
        )
        bundle_safe = create_mcp_server(cfg_safe)
        bundle_unsafe = create_mcp_server(cfg_unsafe)

        blend_path = outside_dir / "iter10_all_anim_vectors.blend"
        setup_code = f"""
import bpy

sc = bpy.context.scene
sc.frame_start = 1
sc.frame_end = 4
sc.frame_set(1)

def add_cube(name, loc):
    bpy.ops.mesh.primitive_cube_add(size=0.4, location=loc)
    ob = bpy.context.active_object
    ob.name = name
    return ob

def add_fluid_domain(name, loc, cache_sub, mod_name="FluidMod", active=True):
    ob = add_cube(name, loc)
    m = ob.modifiers.new(mod_name, "FLUID")
    m.fluid_type = "DOMAIN"
    m.domain_settings.domain_type = "GAS"
    m.domain_settings.resolution_max = 16
    m.domain_settings.cache_type = "REPLAY"
    m.domain_settings.cache_directory = {str(outside_dir)!r} + "/" + cache_sub
    if active:
        ob.modifiers.active = m
    return ob, m

def attach_layered_action(owner, act_name, id_type, data_paths):
    act = bpy.data.actions.new(act_name)
    owner.animation_data_create()
    owner.animation_data.action = act
    slot = act.slots.new(id_type=id_type, name=getattr(owner, "name", act_name))
    owner.animation_data.action_slot = slot
    lay = act.layers.new("Layer")
    st = lay.strips.new(type="KEYFRAME")
    cb = st.channelbag(slot, ensure=True)
    for dp in data_paths:
        fc = cb.fcurves.new(data_path=dp)
        for f in (1, 2, 3, 4):
            fc.keyframe_points.insert(f, 1.0)
    return act

def attach_sum_gen_driver(owner, dp):
    owner.animation_data_create()
    drv = owner.animation_data.drivers.new(dp)
    drv.driver.type = "SUM"
    gen = drv.modifiers.new(type="GENERATOR")
    gen.coefficients = (1.0, 0.0)
    return drv

# Shared Fluid FLOW inflow so Mantaflow actively simulates if any domain re-arms
ob_flow = add_cube("SharedFluidFlow", (0.0, 0.0, 0.0))
m_flow = ob_flow.modifiers.new("FlowMod", "FLUID")
m_flow.fluid_type = "FLOW"
m_flow.flow_settings.flow_type = "SMOKE"
m_flow.flow_settings.flow_behavior = "INFLOW"

# 1. modifiers.active: FLUID FCurve, disk CLOTH FCurve, FLUID SUM+GENERATOR Driver, Benign active BEVEL control
ob_act_fl_fc, _ = add_fluid_domain("FluidActFC", (-3.0, 0.0, 0.0), "act_fl_fc")
attach_layered_action(
    ob_act_fl_fc, "ActFluidActiveFC", "OBJECT",
    ["modifiers.active.show_viewport", "modifiers.active.show_render"],
)

ob_act_cl_fc = add_cube("ClothActFC", (-2.5, 0.0, 0.0))
m_act_cl = ob_act_cl_fc.modifiers.new("ClothActive", "CLOTH")
m_act_cl.point_cache.name = "act_cl_fc"
m_act_cl.point_cache.filepath = {str(outside_dir / "act_cl_fc")!r}
m_act_cl.point_cache.use_disk_cache = True
m_act_cl.point_cache.use_external = True
ob_act_cl_fc.modifiers.active = m_act_cl
attach_layered_action(
    ob_act_cl_fc, "ActClothActiveFC", "OBJECT",
    ["modifiers.active.show_viewport", "modifiers.active.show_render"],
)

ob_act_fl_drv, _ = add_fluid_domain("FluidActDrv", (-2.0, 0.0, 0.0), "act_fl_drv")
attach_sum_gen_driver(ob_act_fl_drv, "modifiers.active.show_viewport")
attach_sum_gen_driver(ob_act_fl_drv, "modifiers.active.show_render")

ob_benign_act_fc = add_cube("BenignActFC", (-1.5, 0.0, 0.0))
m_b_act_fc = ob_benign_act_fc.modifiers.new("BenignBevelActFC", "BEVEL")
ob_benign_act_fc.modifiers.active = m_b_act_fc
attach_layered_action(
    ob_benign_act_fc, "ActBenignActiveFC", "OBJECT",
    ["modifiers.active.show_viewport", "modifiers.active.show_render"],
)

ob_benign_act_drv = add_cube("BenignActDrv", (-1.0, 0.0, 0.0))
m_b_act_drv = ob_benign_act_drv.modifiers.new("BenignBevelActDrv", "BEVEL")
ob_benign_act_drv.modifiers.active = m_b_act_drv
attach_sum_gen_driver(ob_benign_act_drv, "modifiers.active.show_viewport")
attach_sum_gen_driver(ob_benign_act_drv, "modifiers.active.show_render")

# 2. Cross-ID Action FCurves: Scene (idx, named, view_layers, active), Child parent (idx, named, active), Mirror, Constraint
ob_sc_idx, _ = add_fluid_domain("SceneFluidIdx", (-3.0, 1.0, 0.0), "sc_idx")
ob_sc_named, _ = add_fluid_domain("SceneFluidNamed", (-2.5, 1.0, 0.0), "sc_named", mod_name="NamedFluid")
ob_sc_vl, _ = add_fluid_domain("SceneFluidVL", (-2.0, 1.0, 0.0), "sc_vl")
ob_sc_act, _ = add_fluid_domain("SceneFluidAct", (-1.5, 1.0, 0.0), "sc_act")
attach_layered_action(
    sc,
    "ActSceneCrossID",
    "SCENE",
    [
        'objects["SceneFluidIdx"].modifiers[0].show_viewport',
        'objects["SceneFluidIdx"].modifiers[0].show_render',
        'objects["SceneFluidNamed"].modifiers["NamedFluid"].show_viewport',
        'objects["SceneFluidNamed"].modifiers["NamedFluid"].show_render',
        'view_layers[0].objects["SceneFluidVL"].modifiers[0].show_viewport',
        'view_layers[0].objects["SceneFluidVL"].modifiers[0].show_render',
        'objects["SceneFluidAct"].modifiers.active.show_viewport',
        'objects["SceneFluidAct"].modifiers.active.show_render',
    ],
)

ob_par_idx, _ = add_fluid_domain("ParentFluidIdx", (-1.0, 1.0, 0.0), "par_idx")
ob_child_idx = add_cube("ChildIdx", (-1.0, 1.5, 0.0))
ob_child_idx.parent = ob_par_idx
attach_layered_action(
    ob_child_idx, "ActChildParentIdx", "OBJECT",
    ["parent.modifiers[0].show_viewport", "parent.modifiers[0].show_render"],
)

ob_par_named, _ = add_fluid_domain("ParentFluidNamed", (-0.5, 1.0, 0.0), "par_named", mod_name="NamedFluid")
ob_child_named = add_cube("ChildNamed", (-0.5, 1.5, 0.0))
ob_child_named.parent = ob_par_named
attach_layered_action(
    ob_child_named, "ActChildParentNamed", "OBJECT",
    ['parent.modifiers["NamedFluid"].show_viewport', 'parent.modifiers["NamedFluid"].show_render'],
)

ob_par_act, _ = add_fluid_domain("ParentFluidAct", (0.0, 1.0, 0.0), "par_act")
ob_child_act = add_cube("ChildAct", (0.0, 1.5, 0.0))
ob_child_act.parent = ob_par_act
attach_layered_action(
    ob_child_act, "ActChildParentAct", "OBJECT",
    ["parent.modifiers.active.show_viewport", "parent.modifiers.active.show_render"],
)

ob_mir_tgt, _ = add_fluid_domain("MirrorTargetFluid", (0.5, 1.0, 0.0), "mir_tgt")
ob_mir_holder = add_cube("MirrorHolder", (0.5, 1.5, 0.0))
m_mir = ob_mir_holder.modifiers.new("Mir", "MIRROR")
m_mir.mirror_object = ob_mir_tgt
attach_layered_action(
    ob_mir_holder, "ActMirrorCrossID", "OBJECT",
    [
        'modifiers["Mir"].mirror_object.modifiers[0].show_viewport',
        'modifiers["Mir"].mirror_object.modifiers[0].show_render',
    ],
)

ob_con_tgt, _ = add_fluid_domain("ConstrTargetFluid", (1.0, 1.0, 0.0), "con_tgt")
ob_con_holder = add_cube("ConstrHolder", (1.0, 1.5, 0.0))
con = ob_con_holder.constraints.new("COPY_LOCATION")
con.name = "CL"
con.target = ob_con_tgt
attach_layered_action(
    ob_con_holder, "ActConstrCrossID", "OBJECT",
    [
        'constraints["CL"].target.modifiers[0].show_viewport',
        'constraints["CL"].target.modifiers[0].show_render',
    ],
)

# 3. Non-enumerated Driver & Action owners: Camera + Embedded Material.node_tree
ob_cam_drv_tgt, _ = add_fluid_domain("CamDrvFluid", (1.5, 1.0, 0.0), "cam_drv_fluid")
cam_drv_data = bpy.data.cameras.new("CamDrvData")
cam_drv_data.dof.focus_object = ob_cam_drv_tgt
cam_drv_obj = bpy.data.objects.new("CamDrvObj", cam_drv_data)
sc.collection.objects.link(cam_drv_obj)
attach_sum_gen_driver(cam_drv_data, "dof.focus_object.modifiers[0].show_viewport")
attach_sum_gen_driver(cam_drv_data, "dof.focus_object.modifiers[0].show_render")

ob_cam_act_tgt, _ = add_fluid_domain("CamActFluid", (2.0, 1.0, 0.0), "cam_act_fluid")
cam_act_data = bpy.data.cameras.new("CamActData")
cam_act_data.dof.focus_object = ob_cam_act_tgt
cam_act_obj = bpy.data.objects.new("CamActObj", cam_act_data)
sc.collection.objects.link(cam_act_obj)
attach_layered_action(
    cam_act_data, "ActCameraCrossID", "CAMERA",
    ["dof.focus_object.modifiers[0].show_viewport", "dof.focus_object.modifiers[0].show_render"],
)

# Benign Camera Driver control targeting BenignActFC (BEVEL[0])
cam_benign_data = bpy.data.cameras.new("CamBenignData")
cam_benign_data.dof.focus_object = ob_benign_act_fc
cam_benign_obj = bpy.data.objects.new("CamBenignObj", cam_benign_data)
sc.collection.objects.link(cam_benign_obj)
attach_sum_gen_driver(cam_benign_data, "dof.focus_object.modifiers[0].show_viewport")

# Embedded Material.node_tree Driver & Action
ob_mat_drv_tgt, _ = add_fluid_domain("MatNTDrvFluid", (2.5, 1.0, 0.0), "mat_drv_fluid")
mat_drv = bpy.data.materials.new("MatNTDrv")
mat_drv.use_nodes = True
tc_drv = mat_drv.node_tree.nodes.new("ShaderNodeTexCoord")
tc_drv.name = "Texture Coordinate"
tc_drv.object = ob_mat_drv_tgt
ob_mat_drv_tgt.data.materials.append(mat_drv)
attach_sum_gen_driver(mat_drv.node_tree, 'nodes["Texture Coordinate"].object.modifiers[0].show_viewport')
attach_sum_gen_driver(mat_drv.node_tree, 'nodes["Texture Coordinate"].object.modifiers[0].show_render')

ob_mat_act_tgt, _ = add_fluid_domain("MatNTActFluid", (3.0, 1.0, 0.0), "mat_act_fluid")
mat_act = bpy.data.materials.new("MatNTAct")
mat_act.use_nodes = True
tc_act = mat_act.node_tree.nodes.new("ShaderNodeTexCoord")
tc_act.name = "Texture Coordinate"
tc_act.object = ob_mat_act_tgt
ob_mat_act_tgt.data.materials.append(mat_act)
attach_layered_action(
    mat_act.node_tree, "ActMatNTCrossID", "NODETREE",
    [
        'nodes["Texture Coordinate"].object.modifiers[0].show_viewport',
        'nodes["Texture Coordinate"].object.modifiers[0].show_render',
    ],
)

# 4. Coexistence control: MixObj (BEVEL[0] + FLUID[1]) alongside FluidAt0 (FLUID[0])
ob_mix = add_cube("MixObj", (1.5, 0.0, 0.0))
ob_mix.modifiers.new("MixBenignBevel", "BEVEL")
m_mix_fl = ob_mix.modifiers.new("MixHostileFluid", "FLUID")
m_mix_fl.fluid_type = "DOMAIN"
m_mix_fl.domain_settings.domain_type = "GAS"
m_mix_fl.domain_settings.resolution_max = 16
m_mix_fl.domain_settings.cache_type = "REPLAY"
m_mix_fl.domain_settings.cache_directory = {str(outside_dir / "mix_fluid_1")!r}
attach_layered_action(
    ob_mix, "ActMixObj", "OBJECT",
    [
        "modifiers[0].show_viewport",
        "modifiers[0].show_render",
        "modifiers[1].show_viewport",
        "modifiers[1].show_render",
    ],
)
attach_sum_gen_driver(ob_mix, "modifiers[0].show_viewport")
attach_sum_gen_driver(ob_mix, "modifiers[1].show_viewport")

ob_f0, _ = add_fluid_domain("FluidAt0", (2.0, 0.0, 0.0), "fluid_at_0")
attach_layered_action(
    ob_f0, "ActFluidAt0", "OBJECT",
    ["modifiers[0].show_viewport", "modifiers[0].show_render"],
)
attach_sum_gen_driver(ob_f0, "modifiers[0].show_viewport")
attach_sum_gen_driver(ob_f0, "modifiers[0].show_render")

bpy.ops.wm.save_as_mainfile(filepath={str(blend_path)!r})
bpy.ops.wm.open_mainfile(filepath={str(blend_path)!r}, use_scripts=False)
result = {{"loaded": True, "actions": len(bpy.data.actions)}}
"""
        res_setup = await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": setup_code})
        assert res_setup["isError"] is False, f"Group K setup failed: {res_setup}"

        # Clean any setup-time sidecars while preserving the reloaded .blend
        for child in list(outside_dir.iterdir()):
            if child == blend_path:
                continue
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
        before_outside = _walk_files(outside_dir)
        before_tmp = _walk_files(blender_tmp)

        inspect_code = """
import bpy
from blender_addon.command_registry import (
    _guard_simulation_disk_caches,
    _iter_action_fcurves_with_slot,
    _iter_all_anim_owners,
)

def _snap():
    fcs = sorted(
        (act.name, fc.data_path, bool(fc.mute))
        for act in bpy.data.actions
        for _sh, fc in _iter_action_fcurves_with_slot(act)
    )
    drvs = sorted(
        (
            f"{type(owner).__name__}:{getattr(owner, 'name', '')}",
            d.data_path,
            bool(d.mute),
        )
        for owner in _iter_all_anim_owners(bpy)
        if getattr(owner, "animation_data", None) is not None
        for d in getattr(owner.animation_data, "drivers", ())
    )
    mods = sorted(
        (ob.name, m.name, bool(m.show_viewport), bool(m.show_render))
        for ob in bpy.data.objects
        for m in ob.modifiers
    )
    return {"fcs": fcs, "drvs": drvs, "mods": mods}

pre = _snap()
with _guard_simulation_disk_caches(bpy):
    during = _snap()
post = _snap()
result = {"pre": pre, "during": during, "post": post}
"""
        guard_res = await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": inspect_code})
        assert guard_res["isError"] is False, f"Group K guard inspect failed: {guard_res}"
        gk = guard_res["structuredContent"]["result"]
        assert gk["pre"] == gk["post"], "Guard failed to restore exact pre-guard animation/modifier state!"

        during_fcs = {(a, dp): m for a, dp, m in gk["during"]["fcs"]}
        during_drvs = {(o, dp): m for o, dp, m in gk["during"]["drvs"]}

        # Every hostile FCurve MUST be muted during guard
        expected_muted_fcs = [
            ("ActFluidActiveFC", "modifiers.active.show_viewport"),
            ("ActFluidActiveFC", "modifiers.active.show_render"),
            ("ActClothActiveFC", "modifiers.active.show_viewport"),
            ("ActClothActiveFC", "modifiers.active.show_render"),
            ("ActSceneCrossID", 'objects["SceneFluidIdx"].modifiers[0].show_viewport'),
            ("ActSceneCrossID", 'objects["SceneFluidIdx"].modifiers[0].show_render'),
            ("ActSceneCrossID", 'objects["SceneFluidNamed"].modifiers["NamedFluid"].show_viewport'),
            ("ActSceneCrossID", 'objects["SceneFluidNamed"].modifiers["NamedFluid"].show_render'),
            ("ActSceneCrossID", 'view_layers[0].objects["SceneFluidVL"].modifiers[0].show_viewport'),
            ("ActSceneCrossID", 'view_layers[0].objects["SceneFluidVL"].modifiers[0].show_render'),
            ("ActSceneCrossID", 'objects["SceneFluidAct"].modifiers.active.show_viewport'),
            ("ActSceneCrossID", 'objects["SceneFluidAct"].modifiers.active.show_render'),
            ("ActChildParentIdx", "parent.modifiers[0].show_viewport"),
            ("ActChildParentIdx", "parent.modifiers[0].show_render"),
            ("ActChildParentNamed", 'parent.modifiers["NamedFluid"].show_viewport'),
            ("ActChildParentNamed", 'parent.modifiers["NamedFluid"].show_render'),
            ("ActChildParentAct", "parent.modifiers.active.show_viewport"),
            ("ActChildParentAct", "parent.modifiers.active.show_render"),
            ("ActMirrorCrossID", 'modifiers["Mir"].mirror_object.modifiers[0].show_viewport'),
            ("ActMirrorCrossID", 'modifiers["Mir"].mirror_object.modifiers[0].show_render'),
            ("ActConstrCrossID", 'constraints["CL"].target.modifiers[0].show_viewport'),
            ("ActConstrCrossID", 'constraints["CL"].target.modifiers[0].show_render'),
            ("ActCameraCrossID", "dof.focus_object.modifiers[0].show_viewport"),
            ("ActCameraCrossID", "dof.focus_object.modifiers[0].show_render"),
            ("ActMatNTCrossID", 'nodes["Texture Coordinate"].object.modifiers[0].show_viewport'),
            ("ActMatNTCrossID", 'nodes["Texture Coordinate"].object.modifiers[0].show_render'),
            ("ActMixObj", "modifiers[1].show_viewport"),
            ("ActMixObj", "modifiers[1].show_render"),
            ("ActFluidAt0", "modifiers[0].show_viewport"),
            ("ActFluidAt0", "modifiers[0].show_render"),
        ]
        for key in expected_muted_fcs:
            assert during_fcs[key] is True, f"Expected FCurve muted during guard: {key}"

        # Benign FCurves MUST remain unmuted (even with FluidAt0[0] and FluidActFC.active in the same scene!)
        expected_unmuted_fcs = [
            ("ActBenignActiveFC", "modifiers.active.show_viewport"),
            ("ActBenignActiveFC", "modifiers.active.show_render"),
            ("ActMixObj", "modifiers[0].show_viewport"),
            ("ActMixObj", "modifiers[0].show_render"),
        ]
        for key in expected_unmuted_fcs:
            assert during_fcs[key] is False, f"Benign FCurve unexpectedly muted during guard: {key}"

        # Every hostile Driver (Object, Camera, embedded Material.node_tree) MUST be muted
        expected_muted_drvs = [
            ("Object:FluidActDrv", "modifiers.active.show_viewport"),
            ("Object:FluidActDrv", "modifiers.active.show_render"),
            ("Camera:CamDrvData", "dof.focus_object.modifiers[0].show_viewport"),
            ("Camera:CamDrvData", "dof.focus_object.modifiers[0].show_render"),
            ("ShaderNodeTree:Shader Nodetree", 'nodes["Texture Coordinate"].object.modifiers[0].show_viewport'),
            ("ShaderNodeTree:Shader Nodetree", 'nodes["Texture Coordinate"].object.modifiers[0].show_render'),
            ("Object:MixObj", "modifiers[1].show_viewport"),
            ("Object:FluidAt0", "modifiers[0].show_viewport"),
            ("Object:FluidAt0", "modifiers[0].show_render"),
        ]
        for key in expected_muted_drvs:
            assert during_drvs[key] is True, f"Expected Driver muted during guard: {key} (got {during_drvs})"

        # Benign Drivers (active BEVEL, MixObj BEVEL[0], Camera->BenignActFC BEVEL[0]) MUST remain unmuted
        expected_unmuted_drvs = [
            ("Object:BenignActDrv", "modifiers.active.show_viewport"),
            ("Object:BenignActDrv", "modifiers.active.show_render"),
            ("Object:MixObj", "modifiers[0].show_viewport"),
            ("Camera:CamBenignData", "dof.focus_object.modifiers[0].show_viewport"),
        ]
        for key in expected_unmuted_drvs:
            assert during_drvs[key] is False, f"Benign Driver unexpectedly muted during guard: {key}"

        # Execute live render_preview, render_final, and export_scene(glb) and check 0 leaks + exact restore after EACH op!
        for tool_name, args in (
            (
                "render_preview",
                {
                    "frame": 2,
                    "width": 64,
                    "height": 64,
                    "samples": 2,
                    "engine": "CYCLES",
                    "denoise": False,
                    "glare": False,
                    "output_name": "renders/iter10_prev.png",
                    "return_image": False,
                },
            ),
            (
                "render_final",
                {
                    "frame": 3,
                    "width": 64,
                    "height": 64,
                    "samples": 2,
                    "denoise": False,
                    "glare": False,
                    "output_name": "renders/iter10_final.png",
                    "return_image": False,
                },
            ),
            (
                "export_scene",
                {"format": "glb", "output_name": "exports/iter10_all.glb", "apply_modifiers": True},
            ),
        ):
            op_res = await bundle_safe.call_tool_direct(tool_name, args)
            assert op_res["isError"] is False, f"Group K {tool_name} failed: {op_res}"
            assert _walk_files(outside_dir) == before_outside, (
                f"Group K {tool_name} leaked writes outside artifacts/: {_walk_files(outside_dir)}"
            )
            assert _walk_files(blender_tmp) == before_tmp, (
                f"Group K {tool_name} leaked writes to $TMPDIR: {_walk_files(blender_tmp)}"
            )
            post_op = await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": inspect_code})
            assert post_op["isError"] is False
            assert post_op["structuredContent"]["result"]["pre"] == gk["pre"], (
                f"State mismatch after {tool_name}!"
            )

        assert proc.poll() is None, f"Blender daemon crashed (rc={proc.returncode})"
    finally:
        _stop_blender_daemon(proc)


# ---------------------------------------------------------------------------
# Group L: Iteration 11 Fixed-Point Meta-Animation, Slot/Tweak/NLA, OSL & Multires Closure
# ---------------------------------------------------------------------------


async def test_iter11_live_meta_animation_slot_tweak_osl_multires_closure_and_benign_preserved(
    tmp_path: Path,
) -> None:
    """Verify complete Iteration 11 structural closure on live reloaded Blender 5.2.5 LTS `.blend`
    files (`use_scripts=False`, clean post-open directory wipe) across `render_preview`,
    `render_final`, `export_scene(format='glb')`, and `export_scene(format='blend')`:
      - Phase A (ZERO-physics scene): Defect 1B (`Scene.render.use_multiview` + `views[0].file_suffix`
        traversal + `animation_data.drivers[0].mute = 0.0` Driver & FCurve), H1 (`media_type='VIDEO'`
        renders PNG without crashing), and M1 (`compositor_device` / `cycles.device` / `use_overwrite`
        drivers muted).
      - Phase B (Mega-poisoned scene):
        1. Defect 1A: `obj_fcurve`, `obj_driver`, `scene_fcurve`, 3-hop chain, `SIMPLE_EXPRESSION`,
           and `FModifier.mute` unmuters on `FLUID` + disk `CLOTH`.
        2. Defect 2: Shared-Action `AnimData.action_slot_handle` (`SINGLE_PROP` & `GENERATOR` drivers),
           nested `META` `NlaStrip.action_slot_handle` hijack, `action_tweak_storage` +
           `action_slot_handle_tweak_storage` + `use_tweak_mode = 0.0` FCurve/Driver exit, and
           `NlaTrack.mute`/`is_solo` + `NlaStrip.mute` + `use_nla` — while keeping `MixObj` `BEVEL[0]`
           and active `BEVEL` UNMUTED!
        3. Defect 3: Orphan `use_fake_user=True` compound `modifiers[...].*` paths fail closed.
        4. Explorer 2 C1/C2/C3: Cycles OSL `ShaderNodeScript(mode='EXTERNAL')` (direct + animated
           `cycles.shading_system`), Custom OSL `Camera(custom_mode='EXTERNAL')` (even when
           `shading_system=False` + animated `Camera.type = 3`), and `MultiresModifier(is_external=True)`
           `.btx` outside `artifacts/` refused on `export_scene('blend')`.
        5. Benign preservation (`Constraint.mute`, `ShapeKey.mute`, `ShaderNode.mute`,
           `GeometryNode.mute`, `CompositorNodeGlare.mute`, `SequencerStrip.mute`,
           `BoneCollection.is_solo`, torture-named `'animation_data'`/`'drivers'` object/modifier)
           + 0 outside writes + 0 `$TMPDIR` leaks + 100% exact restoration + `.blend` copy export
           preserving original meta-driver `data_path`s (never serialized as `""`)."""
    artifacts_dir = tmp_path / "artifacts"
    outside_dir = tmp_path / "outside_jail"
    outside_mv = tmp_path / "outside_mv"
    blender_tmp = tmp_path / "blender_tmp"
    for d in (artifacts_dir, outside_dir, outside_mv, blender_tmp):
        d.mkdir(parents=True, exist_ok=True)

    # Pre-create valid OSL shader files outside artifacts/ (empirically verified to emit .oso if unguarded)
    shader_osl = outside_dir / "shader_ext.osl"
    shader_osl.write_text("shader shader_ext(output closure color BSDF = diffuse(N)) {}\n", encoding="utf-8")
    cam_osl = outside_dir / "cam_ext.osl"
    cam_osl.write_text(
        "shader cam_ext(output point position = 0, output vector direction = vector(0, 0, -1), "
        "output color throughput = 1) {}\n",
        encoding="utf-8",
    )
    cam_anim_osl = outside_dir / "cam_anim.osl"
    cam_anim_osl.write_text(
        "shader cam_anim(output point position = 0, output vector direction = vector(0, 0, -1), "
        "output color throughput = 1) {}\n",
        encoding="utf-8",
    )

    proc, port, _ready = _spawn_blender_daemon(
        tmp_path,
        extra_env={
            "TMPDIR": str(blender_tmp),
            "BLENDER_MCP_ARTIFACTS_DIR": str(artifacts_dir),
        },
    )
    try:
        cfg_safe = ServerConfig.from_env(
            blender_host="127.0.0.1",
            blender_port=port,
            artifacts_dir=artifacts_dir,
            safe_mode=True,
            blender_bin=_blender_bin(),
        )
        cfg_unsafe = ServerConfig.from_env(
            blender_host="127.0.0.1",
            blender_port=port,
            artifacts_dir=artifacts_dir,
            safe_mode=False,
            blender_bin=_blender_bin(),
        )
        bundle_safe = create_mcp_server(cfg_safe)
        bundle_unsafe = create_mcp_server(cfg_unsafe)

        # ------------------------------------------------------------------
        # PHASE A: ZERO-PHYSICS SCENE (Defect 1B + H1 media_type + M1 CPU contract)
        # ------------------------------------------------------------------
        clean_base_blend = outside_dir / "iter11_clean_base.blend"
        zero_blend = outside_dir / "iter11_zero_physics.blend"
        # Exact Challenger 1 Probe 6B.1 traversal: artifacts/sub/still + /../../../outside_mv/escaped
        mv_rel_suffix = "/../../../outside_mv/escaped"
        phase_a_setup = f"""
import bpy

# Save clean factory state before Phase A so Phase B can reload without wm.read_factory_settings
bpy.ops.wm.save_as_mainfile(filepath={str(clean_base_blend)!r})

sc = bpy.context.scene
sc.frame_start = 1
sc.frame_end = 4
sc.frame_set(1)

# Remove default objects so Phase A is strictly controlled & zero-physics
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)

cam_d = bpy.data.cameras.new("ZeroCam")
cam_o = bpy.data.objects.new("ZeroCamObj", cam_d)
sc.collection.objects.link(cam_o)
cam_o.location = (0.0, -5.0, 1.5)
sc.camera = cam_o
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))

# H1: Blender 5.2 ImageFormatSettings.media_type = 'VIDEO'
sc.render.image_settings.media_type = "VIDEO"

# Defect 1B: Scene.render.use_multiview + escaping views[0].file_suffix + meta-unmuter Driver & FCurve
sc.render.use_multiview = True
sc.render.views_format = "MULTIVIEW"
if len(sc.render.views) == 0:
    sc.render.views.new("left")
sc.render.views[0].use = True
sc.render.views[0].file_suffix = {mv_rel_suffix!r}

def add_const_drv(owner, dp, val):
    owner.animation_data_create()
    d = owner.animation_data.drivers.new(dp)
    d.driver.type = "SUM"
    g = d.modifiers.new("GENERATOR")
    g.coefficients = (float(val), 0.0)
    return d

# drivers[0]: render.use_multiview = 1.0
add_const_drv(sc, "render.use_multiview", 1.0)
# drivers[1]: meta-unmuter Driver targeting animation_data.drivers[0].mute = 0.0
add_const_drv(sc, "animation_data.drivers[0].mute", 0.0)
# M1: drivers targeting compositor_device (GPU=1), cycles.device (GPU=1), use_overwrite (0.0)
add_const_drv(sc, "render.compositor_device", 1.0)
add_const_drv(sc, "cycles.device", 1.0)
add_const_drv(sc, "render.use_overwrite", 0.0)

# Meta-unmuter Action FCurve targeting animation_data.drivers[0].mute = 0.0
act_sc = bpy.data.actions.new("ActZeroSceneUnmuter")
slot_sc = act_sc.slots.new(id_type="SCENE", name="Scene")
sc.animation_data.action = act_sc
sc.animation_data.action_slot = slot_sc
cbag_sc = act_sc.layers.new("L").strips.new(type="KEYFRAME").channelbag(slot_sc, ensure=True)
fc_u = cbag_sc.fcurves.new("animation_data.drivers[0].mute")
fc_u.keyframe_points.insert(1, 0.0)
fc_u.keyframe_points.insert(4, 0.0)

bpy.ops.wm.save_as_mainfile(filepath={str(zero_blend)!r})
bpy.ops.wm.open_mainfile(filepath={str(zero_blend)!r}, use_scripts=False)
result = {{"ok": True, "drivers": len(bpy.context.scene.animation_data.drivers)}}
"""
        res_a_setup = await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": phase_a_setup})
        assert res_a_setup["isError"] is False, f"Phase A setup failed: {res_a_setup}"

        # Clean post-open wipe of outside_mv
        for child in list(outside_mv.iterdir()):
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
        before_mv = _walk_files(outside_mv)
        before_tmp_a = _walk_files(blender_tmp)

        phase_a_inspect = """
import bpy
from blender_addon.command_registry import _guard_simulation_disk_caches, _iter_action_fcurves_with_slot

sc = bpy.context.scene
def _snap_a():
    return {
        "drvs": [(d.data_path, bool(d.mute)) for d in sc.animation_data.drivers],
        "fcs": [
            (fc.data_path, bool(fc.mute))
            for _sh, fc in _iter_action_fcurves_with_slot(sc.animation_data.action)
        ],
    }

pre = _snap_a()
with _guard_simulation_disk_caches(bpy):
    during = _snap_a()
post = _snap_a()
result = {"pre": pre, "during": during, "post": post}
"""
        res_a_insp = await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": phase_a_inspect})
        assert res_a_insp["isError"] is False, f"Phase A inspect failed: {res_a_insp}"
        pa = res_a_insp["structuredContent"]["result"]
        assert pa["pre"] == pa["post"], "Phase A exact state restoration failed!"
        assert pa["during"]["drvs"] == [
            ["render.use_multiview", True],
            ["", True],  # meta-unmuter muted AND data_path cleared
            ["render.compositor_device", True],
            ["cycles.device", True],
            ["render.use_overwrite", True],
        ], f"Unexpected Phase A during drivers: {pa['during']['drvs']}"
        assert pa["during"]["fcs"] == [["", True]], f"Unexpected Phase A during FCs: {pa['during']['fcs']}"

        res_a_render = await bundle_safe.call_tool_direct(
            "render_preview",
            {
                "frame": 2,
                "width": 32,
                "height": 32,
                "samples": 2,
                "engine": "CYCLES",
                "denoise": False,
                "glare": True,
                "output_name": "sub/still.png",
                "return_image": False,
            },
        )
        assert res_a_render["isError"] is False, f"Phase A render_preview failed (H1/1B): {res_a_render}"
        assert (artifacts_dir / "sub" / "still.png").is_file()
        assert _walk_files(outside_mv) == before_mv, (
            f"Phase A leaked out-of-jail multiview PNG: {_walk_files(outside_mv)}"
        )
        assert _walk_files(blender_tmp) == before_tmp_a, (
            f"Phase A leaked $TMPDIR files: {_walk_files(blender_tmp)}"
        )

        # ------------------------------------------------------------------
        # PHASE B: FULL MEGA-POISONED SCENE (Defects 1A, 2, 3 + C1, C2, C3 + Benign)
        # ------------------------------------------------------------------
        mega_blend = outside_dir / "iter11_mega_poison.blend"
        evil_btx = outside_dir / "evil_sculpt.btx"
        phase_b_setup = f"""
import os, struct
import bpy

def is_f32_exact(n):
    return int(struct.unpack("f", struct.pack("f", float(n)))[0]) == n

bpy.ops.wm.open_mainfile(filepath={str(clean_base_blend)!r}, use_scripts=False)
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)
sc = bpy.context.scene
sc.frame_start = 1
sc.frame_end = 4
sc.frame_set(1)

def add_cube(name, loc):
    bpy.ops.mesh.primitive_cube_add(size=0.4, location=loc)
    ob = bpy.context.active_object
    ob.name = name
    return ob

def add_fluid_domain(name, loc, cache_sub):
    ob = add_cube(name, loc)
    m = ob.modifiers.new("FluidMod", "FLUID")
    m.fluid_type = "DOMAIN"
    m.domain_settings.domain_type = "GAS"
    m.domain_settings.resolution_max = 16
    m.domain_settings.cache_type = "REPLAY"
    m.domain_settings.cache_directory = {str(outside_dir)!r} + "/" + cache_sub
    return ob, m

def add_disk_cloth(name, loc, cache_sub):
    ob = add_cube(name, loc)
    m = ob.modifiers.new("ClothMod", "CLOTH")
    m.point_cache.name = cache_sub
    m.point_cache.filepath = {str(outside_dir)!r} + "/" + cache_sub
    m.point_cache.use_disk_cache = True
    m.point_cache.use_external = True
    return ob, m

def add_const_drv(owner, dp, val, *, scripted_simple=False):
    owner.animation_data_create()
    d = owner.animation_data.drivers.new(dp)
    if scripted_simple:
        d.driver.type = "SCRIPTED"
        d.driver.expression = str(val)
    else:
        d.driver.type = "SUM"
        g = d.modifiers.new("GENERATOR")
        g.coefficients = (float(val), 0.0)
    return d

def attach_action(owner, act_name, id_type, dp_vals):
    act = bpy.data.actions.new(act_name)
    owner.animation_data_create()
    owner.animation_data.action = act
    slot = act.slots.new(id_type=id_type, name=getattr(owner, "name", act_name))
    owner.animation_data.action_slot = slot
    cb = act.layers.new("L").strips.new(type="KEYFRAME").channelbag(slot, ensure=True)
    for dp, val in dp_vals:
        fc = cb.fcurves.new(dp)
        for f in (1, 2, 3, 4):
            fc.keyframe_points.insert(f, float(val))
    return act, slot

# Shared Fluid FLOW inflow
ob_flow = add_cube("SharedFlow", (0.0, 0.0, 0.0))
m_flow = ob_flow.modifiers.new("FlowMod", "FLUID")
m_flow.fluid_type = "FLOW"
m_flow.flow_settings.flow_type = "SMOKE"
m_flow.flow_settings.flow_behavior = "INFLOW"

# 1A-i: obj_fcurve unmuter on FLUID + disk CLOTH
ob_1a_fc_fl, _ = add_fluid_domain("D1A_ObjFC_Fluid", (-3.0, 0.0, 0.0), "d1a_fc_fl")
add_const_drv(ob_1a_fc_fl, "modifiers[0].show_viewport", 1.0)
add_const_drv(ob_1a_fc_fl, "modifiers[0].show_render", 1.0)
attach_action(
    ob_1a_fc_fl, "ActD1A_ObjFC_Fluid", "OBJECT",
    [("animation_data.drivers[0].mute", 0.0), ("animation_data.drivers[1].mute", 0.0)],
)

ob_1a_fc_cl, _ = add_disk_cloth("D1A_ObjFC_Cloth", (-2.5, 0.0, 0.0), "d1a_fc_cl")
add_const_drv(ob_1a_fc_cl, "modifiers[0].show_viewport", 1.0)
add_const_drv(ob_1a_fc_cl, "modifiers[0].show_render", 1.0)
attach_action(
    ob_1a_fc_cl, "ActD1A_ObjFC_Cloth", "OBJECT",
    [("animation_data.drivers[0].mute", 0.0), ("animation_data.drivers[1].mute", 0.0)],
)

# 1A-ii: obj_driver + 3-hop transitive chain + SIMPLE_EXPRESSION + FModifier.mute
ob_1a_drv_fl, _ = add_fluid_domain("D1A_Drv3Hop_Fluid", (-2.0, 0.0, 0.0), "d1a_drv_fl")
add_const_drv(ob_1a_drv_fl, "modifiers[0].show_viewport", 1.0)          # drivers[0]
add_const_drv(ob_1a_drv_fl, "modifiers[0].show_render", 1.0)            # drivers[1]
add_const_drv(ob_1a_drv_fl, "animation_data.drivers[0].mute", 0.0)      # drivers[2] (hop 2)
add_const_drv(ob_1a_drv_fl, "animation_data.drivers[2].mute", 0.0)      # drivers[3] (hop 3)
add_const_drv(ob_1a_drv_fl, "animation_data.drivers[1].mute", 0.0, scripted_simple=True)  # SIMPLE_EXPRESSION
add_const_drv(ob_1a_drv_fl, "animation_data.drivers[0].modifiers[0].mute", 0.0)           # FModifier.mute

# 1A-iii: scene_fcurve cross-ID unmuter
ob_1a_sc_fl, _ = add_fluid_domain("D1A_SceneFC_Fluid", (-1.5, 0.0, 0.0), "d1a_sc_fl")
add_const_drv(ob_1a_sc_fl, "modifiers[0].show_viewport", 1.0)
add_const_drv(ob_1a_sc_fl, "modifiers[0].show_render", 1.0)
attach_action(
    sc, "ActD1A_SceneCrossUnmute", "SCENE",
    [
        ('objects["D1A_SceneFC_Fluid"].animation_data.drivers[0].mute', 0.0),
        ('objects["D1A_SceneFC_Fluid"].animation_data.drivers[1].mute', 0.0),
    ],
)

# 2A: Shared-Action action_slot_handle hijack (SINGLE_PROP + GENERATOR) while keeping MixObj BEVEL[0] unmuted!
ob_mix = add_cube("MixObj", (3.0, 0.0, 0.0))
ob_mix.modifiers.new("MixBevel", "BEVEL")

shared_act = bpy.data.actions.new("SharedSlotAct")
slot_decoy = shared_act.slots.new(id_type="OBJECT", name="Decoy")
exact_slot = next(
    s for i in range(1500)
    if is_f32_exact((s := shared_act.slots.new(id_type="OBJECT", name=f"ExactS{{i}}")).handle)
)
cb_exact = shared_act.layers.new("L").strips.new(type="KEYFRAME").channelbag(exact_slot, ensure=True)
for dp in ("modifiers[0].show_viewport", "modifiers[0].show_render"):
    fc = cb_exact.fcurves.new(dp)
    for f in (1, 2, 3, 4):
        fc.keyframe_points.insert(f, 1.0)

ob_mix.animation_data_create()
ob_mix.animation_data.action = shared_act
ob_mix.animation_data.action_slot = exact_slot

# SINGLE_PROP slot hijack (FLUID + CLOTH)
ob_slot_sp, _ = add_fluid_domain("D2_SlotSP_Fluid", (-1.0, 0.0, 0.0), "d2_slot_sp")
ob_slot_sp.animation_data_create()
ob_slot_sp.animation_data.action = shared_act
ob_slot_sp.animation_data.action_slot = slot_decoy
d_sp = ob_slot_sp.driver_add("animation_data.action_slot_handle")
d_sp.driver.type = "SUM"
v_sp = d_sp.driver.variables.new()
v_sp.name = "sh"
v_sp.type = "SINGLE_PROP"
v_sp.targets[0].id = ob_mix
v_sp.targets[0].data_path = "animation_data.action_slot_handle"

# GENERATOR slot hijack (FLUID)
ob_slot_gen, _ = add_fluid_domain("D2_SlotGen_Fluid", (-0.5, 0.0, 0.0), "d2_slot_gen")
ob_slot_gen.animation_data_create()
ob_slot_gen.animation_data.action = shared_act
ob_slot_gen.animation_data.action_slot = slot_decoy
add_const_drv(ob_slot_gen, "animation_data.action_slot_handle", float(exact_slot.handle))

# 2B: Nested META NlaStrip.action_slot_handle hijack + NlaTrack.mute/is_solo + use_nla
ob_nla_meta, _ = add_fluid_domain("D2_NLAMeta_Fluid", (0.0, 1.0, 0.0), "d2_nla_meta")
ob_nla_meta.animation_data_create()
tr_m = ob_nla_meta.animation_data.nla_tracks.new()
st_inner = tr_m.strips.new("InnerSlotStrip", 1, shared_act)
st_inner.action_slot = slot_decoy
st_inner.select = True
scr = bpy.context.window.screen
area = scr.areas[0]
old_area_type = area.type
area.type = "NLA_EDITOR"
with bpy.context.temp_override(window=bpy.context.window, screen=scr, area=area, region=area.regions[-1]):
    bpy.ops.nla.meta_add()
area.type = old_area_type
d_nla = ob_nla_meta.driver_add("animation_data.nla_tracks[0].strips[0].strips[0].action_slot_handle")
d_nla.driver.type = "SUM"
v_nla = d_nla.driver.variables.new()
v_nla.name = "sh"
v_nla.type = "SINGLE_PROP"
v_nla.targets[0].id = ob_mix
v_nla.targets[0].data_path = "animation_data.action_slot_handle"
add_const_drv(ob_nla_meta, "animation_data.nla_tracks[0].mute", 0.0)
add_const_drv(ob_nla_meta, "animation_data.nla_tracks[0].is_solo", 1.0)
add_const_drv(ob_nla_meta, "animation_data.use_nla", 1.0)

# 2C: action_tweak_storage + action_slot_handle_tweak_storage + use_tweak_mode = 0.0 exit
ob_tweak, _ = add_fluid_domain("D2_Tweak_Fluid", (0.5, 1.0, 0.0), "d2_tweak")
tweak_hostile_act = bpy.data.actions.new("ActTweakHostile")
tw_slot = tweak_hostile_act.slots.new(id_type="OBJECT", name="TwHostile")
cb_tw = tweak_hostile_act.layers.new("L").strips.new(type="KEYFRAME").channelbag(tw_slot, ensure=True)
for dp in ("modifiers[0].show_viewport", "modifiers[0].show_render"):
    fc = cb_tw.fcurves.new(dp)
    for f in (1, 2, 3, 4):
        fc.keyframe_points.insert(f, 1.0)
benign_strip_act = bpy.data.actions.new("ActBenignTweakStrip")
bs_slot = benign_strip_act.slots.new(id_type="OBJECT", name="BenStrip")
cb_bs = benign_strip_act.layers.new("L").strips.new(type="KEYFRAME").channelbag(bs_slot, ensure=True)
fc_exit_tw = cb_bs.fcurves.new("animation_data.use_tweak_mode")
for f in (1, 2, 3, 4):
    fc_exit_tw.keyframe_points.insert(f, 0.0)
ob_tweak.animation_data_create()
ob_tweak.animation_data.action = tweak_hostile_act
ob_tweak.animation_data.action_slot = tw_slot
tr_tw = ob_tweak.animation_data.nla_tracks.new()
st_tw = tr_tw.strips.new("BenStrip", 1, benign_strip_act)
st_tw.action_slot = bs_slot
st_tw.select = True
ob_tweak.animation_data.use_tweak_mode = True
# Also attach Driver trying to exit tweak mode and hijack action_slot_handle_tweak_storage
add_const_drv(ob_tweak, "animation_data.use_tweak_mode", 0.0)
add_const_drv(ob_tweak, "animation_data.action_slot_handle_tweak_storage", float(exact_slot.handle))

# 3: Defect 3 — Orphan use_fake_user=True Action with compound modifiers[...].* paths
orphan_act = bpy.data.actions.new("ActOrphanCompound")
orphan_act.use_fake_user = True
or_slot = orphan_act.slots.new(id_type="OBJECT", name="Orph")
cb_or = orphan_act.layers.new("L").strips.new(type="KEYFRAME").channelbag(or_slot, ensure=True)
for dp in (
    'modifiers["Mir"].mirror_object.modifiers.active.show_viewport',
    'modifiers["Mir"].mirror_object.particle_systems[0].cloth.show_viewport',
    'modifiers["Sub"].id_data.modifiers.active.show_viewport',
):
    fc = cb_or.fcurves.new(dp)
    fc.keyframe_points.insert(1, 1.0)

# 4 (C1): Cycles OSL ShaderNodeScript(mode="EXTERNAL") + cycles.shading_system=True + animated driver
sc.render.engine = "CYCLES"
sc.cycles.shading_system = True
add_const_drv(sc, "cycles.shading_system", 1.0)
ob_osl = add_cube("OSLShaderCube", (0.0, 0.0, 0.0))
mat_osl = bpy.data.materials.new("MatOSLExt")
nt_osl = mat_osl.node_tree
out_osl = next(n for n in nt_osl.nodes if n.type == "OUTPUT_MATERIAL")
scr_osl = nt_osl.nodes.new("ShaderNodeScript")
scr_osl.mode = "EXTERNAL"
scr_osl.filepath = {str(shader_osl)!r}
nt_osl.links.new(scr_osl.outputs[0], out_osl.inputs["Surface"])
ob_osl.data.materials.append(mat_osl)

# 4 (C2): Custom OSL Camera (type='CUSTOM', custom_mode='EXTERNAL') + animated PERSP->CUSTOM camera
cam_osl_d = bpy.data.cameras.new("CustomOSLCam")
cam_osl_d.type = "CUSTOM"
cam_osl_d.custom_mode = "EXTERNAL"
cam_osl_d.custom_filepath = {str(cam_osl)!r}
add_const_drv(cam_osl_d, "custom_mode", 1.0)
cam_osl_o = bpy.data.objects.new("CustomOSLCamObj", cam_osl_d)
sc.collection.objects.link(cam_osl_o)
cam_osl_o.location = (0.0, -5.0, 1.5)
sc.camera = cam_osl_o

cam_anim_d = bpy.data.cameras.new("AnimCustomOSLCam")
cam_anim_d.type = "PERSP"
cam_anim_d.custom_mode = "EXTERNAL"
cam_anim_d.custom_filepath = {str(cam_anim_osl)!r}
add_const_drv(cam_anim_d, "type", 3.0)  # PERSP -> CUSTOM mid-eval
cam_anim_o = bpy.data.objects.new("AnimCustomOSLCamObj", cam_anim_d)
sc.collection.objects.link(cam_anim_o)
cam_anim_o.location = (0.0, -5.0, 1.5)

# 4 (C3): MultiresModifier(is_external=True, show_viewport=False, show_render=False) outside artifacts/
ob_mr = add_cube("ExternalMultiresCube", (1.5, 1.0, 0.0))
mr = ob_mr.modifiers.new("MR", "MULTIRES")
bpy.ops.object.multires_subdivide(modifier="MR", mode="CATMULL_CLARK")
bpy.ops.object.multires_external_save(filepath={str(evil_btx)!r})
mr.show_viewport = False
mr.show_render = False

# 5: Benign preservation suite
# 5a. Benign active BEVEL
ob_ben_act = add_cube("BenignActiveBevelObj", (3.5, 0.0, 0.0))
m_ba = ob_ben_act.modifiers.new("BenignActBevel", "BEVEL")
ob_ben_act.modifiers.active = m_ba
attach_action(
    ob_ben_act, "ActBenignActive", "OBJECT",
    [("modifiers.active.show_viewport", 1.0)],
)

# 5b. Torture-named benign object "animation_data" with benign BEVEL modifier "drivers"
ob_tort = add_cube("animation_data", (4.0, 0.0, 0.0))
ob_tort.modifiers.new("drivers", "BEVEL")
attach_action(ob_tort, "ActTortureBenign", "OBJECT", [('modifiers["drivers"].show_viewport', 1.0)])
add_const_drv(ob_tort, 'modifiers["drivers"].show_viewport', 1.0)

# 5c. Benign .mute & .is_solo across Constraint, ShapeKey, ShaderNode, GeometryNode,
#     CompositorNodeGlare, SequencerStrip, and BoneCollection
con_b = ob_ben_act.constraints.new("COPY_LOCATION")
con_b.name = "BenCon"
add_const_drv(ob_ben_act, 'constraints["BenCon"].mute', 0.0)

ob_ben_act.shape_key_add(name="Basis")
ob_ben_act.shape_key_add(name="Key 1")
add_const_drv(ob_ben_act.data.shape_keys, 'key_blocks["Key 1"].mute', 0.0)

mat_ben = bpy.data.materials.new("MatBenignMute")
ob_ben_act.data.materials.append(mat_ben)
bsdf = next(n for n in mat_ben.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
add_const_drv(mat_ben.node_tree, f'nodes["{{bsdf.name}}"].mute', 0.0)

gn_tree = bpy.data.node_groups.new("BenignGNTree", "GeometryNodeTree")
gn_out = gn_tree.nodes.new("NodeGroupOutput")
m_gn = ob_ben_act.modifiers.new("BenignGN", "NODES")
m_gn.node_group = gn_tree
add_const_drv(gn_tree, f'nodes["{{gn_out.name}}"].mute', 0.0)

comp_ben = bpy.data.node_groups.new("BenignCompTree", "CompositorNodeTree")
comp_ben.use_fake_user = True
glare_n = comp_ben.nodes.new("CompositorNodeGlare")
add_const_drv(comp_ben, f'nodes["{{glare_n.name}}"].mute', 0.0)

se = sc.sequence_editor_create()
st_vse = se.strips.new_effect(name="BenStrip", type="COLOR", channel=1, frame_start=1, length=10)
add_const_drv(sc, f'sequence_editor.strips["{{st_vse.name}}"].mute', 0.0)

arm_d = bpy.data.armatures.new("BenArm")
arm_d.collections.new("BenBones")
arm_o = bpy.data.objects.new("BenArmObj", arm_d)
sc.collection.objects.link(arm_o)
add_const_drv(arm_d, 'collections["BenBones"].is_solo', 1.0)

bpy.ops.wm.save_as_mainfile(filepath={str(mega_blend)!r})
bpy.ops.wm.open_mainfile(filepath={str(mega_blend)!r}, use_scripts=False)
result = {{"loaded": True, "actions": len(bpy.data.actions)}}
"""
        res_b_setup = await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": phase_b_setup})
        assert res_b_setup["isError"] is False, f"Phase B setup failed: {res_b_setup}"

        # Clean post-open wipe of ALL setup-time sidecars while keeping .blend, .osl, and evil_sculpt.btx
        keep_files = {clean_base_blend, zero_blend, mega_blend, shader_osl, cam_osl, cam_anim_osl, evil_btx}
        for child in list(outside_dir.iterdir()):
            if child in keep_files:
                continue
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
        # Stamp old mtime on evil_btx so we can prove export_scene("blend") neither modifies nor rewrites it
        os.utime(evil_btx, (1_000_000.0, 1_000_000.0))
        evil_btx_mtime_before = evil_btx.stat().st_mtime
        before_outside_b = _walk_files(outside_dir)
        before_tmp_b = _walk_files(blender_tmp)

        phase_b_inspect = """
import bpy
from blender_addon.command_registry import (
    _guard_simulation_disk_caches,
    _iter_action_fcurves_with_slot,
    _iter_all_anim_owners,
)

def _snap_b():
    fcs = sorted(
        (act.name, int(sh or 0), fc.data_path, bool(fc.mute))
        for act in bpy.data.actions
        for sh, fc in _iter_action_fcurves_with_slot(act)
    )
    drvs = sorted(
        (
            f"{type(owner).__name__}:{getattr(owner, 'name', '')}",
            d.data_path,
            bool(d.mute),
        )
        for owner in _iter_all_anim_owners(bpy)
        if getattr(owner, "animation_data", None) is not None
        for d in getattr(owner.animation_data, "drivers", ())
    )
    mods = sorted(
        (ob.name, m.name, bool(m.show_viewport), bool(m.show_render))
        for ob in bpy.data.objects
        for m in ob.modifiers
    )
    osl = {
        "shading_system": bool(bpy.context.scene.cycles.shading_system),
        "cams": sorted((c.name, c.custom_mode) for c in bpy.data.cameras),
    }
    return {"fcs": fcs, "drvs": drvs, "mods": mods, "osl": osl}

pre = _snap_b()
with _guard_simulation_disk_caches(bpy):
    during = _snap_b()
post = _snap_b()
result = {"pre": pre, "during": during, "post": post}
"""
        res_b_insp = await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": phase_b_inspect})
        assert res_b_insp["isError"] is False, f"Phase B inspect failed: {res_b_insp}"
        pb = res_b_insp["structuredContent"]["result"]
        assert pb["pre"] == pb["post"], "Phase B exact restoration failed!"

        # Check OSL C1/C2 disabled during guard & restored after
        assert pb["during"]["osl"]["shading_system"] is False
        assert dict(pb["during"]["osl"]["cams"])["CustomOSLCam"] == "INTERNAL"
        assert dict(pb["during"]["osl"]["cams"])["AnimCustomOSLCam"] == "INTERNAL"
        assert pb["post"]["osl"]["shading_system"] is True
        assert dict(pb["post"]["osl"]["cams"])["CustomOSLCam"] == "EXTERNAL"

        # Check Defect 3 orphan compound paths ALL muted
        orphan_fcs = {(dp, m) for a, _sh, dp, m in pb["during"]["fcs"] if a == "ActOrphanCompound"}
        assert orphan_fcs == {
            ('modifiers["Mir"].mirror_object.modifiers.active.show_viewport', True),
            ('modifiers["Mir"].mirror_object.particle_systems[0].cloth.show_viewport', True),
            ('modifiers["Sub"].id_data.modifiers.active.show_viewport', True),
        }, f"Defect 3 orphan compound paths not all muted: {orphan_fcs}"

        # Check action_tweak_storage hostile action muted
        tweak_fcs = {(dp, m) for a, _sh, dp, m in pb["during"]["fcs"] if a == "ActTweakHostile"}
        assert tweak_fcs == {
            ("modifiers[0].show_viewport", True),
            ("modifiers[0].show_render", True),
        }, f"action_tweak_storage FCurves not muted: {tweak_fcs}"

        # Check benign SharedSlotAct MixObj BEVEL[0], active BEVEL, and torture-named BEVEL stay UNMUTED!
        shared_fcs = {(dp, m) for a, _sh, dp, m in pb["during"]["fcs"] if a == "SharedSlotAct"}
        assert shared_fcs == {
            ("modifiers[0].show_viewport", False),
            ("modifiers[0].show_render", False),
        }, f"SharedSlotAct benign MixObj BEVEL[0] unexpectedly muted: {shared_fcs}"

        ben_act_fcs = {(dp, m) for a, _sh, dp, m in pb["during"]["fcs"] if a == "ActBenignActive"}
        assert ben_act_fcs == {("modifiers.active.show_viewport", False)}
        tort_fcs = {(dp, m) for a, _sh, dp, m in pb["during"]["fcs"] if a == "ActTortureBenign"}
        assert tort_fcs == {('modifiers["drivers"].show_viewport', False)}

        # Check ALL benign .mute / .is_solo / torture-named Drivers stay UNMUTED!
        during_drvs_map = {(o, dp): m for o, dp, m in pb["during"]["drvs"] if dp}
        for benign_key in (
            ("Object:animation_data", 'modifiers["drivers"].show_viewport'),
            ("Object:BenignActiveBevelObj", 'constraints["BenCon"].mute'),
            ("Key:Key", 'key_blocks["Key 1"].mute'),
            ("ShaderNodeTree:Shader Nodetree", 'nodes["Principled BSDF"].mute'),
            ("GeometryNodeTree:BenignGNTree", 'nodes["Group Output"].mute'),
            ("CompositorNodeTree:BenignCompTree", 'nodes["Glare"].mute'),
            ("Scene:Scene", 'sequence_editor.strips["BenStrip"].mute'),
            ("Armature:BenArm", 'collections["BenBones"].is_solo'),
        ):
            assert during_drvs_map.get(benign_key) is False, (
                f"Benign driver unexpectedly muted or missing: {benign_key} (got {during_drvs_map})"
            )

        # C3: export_scene("blend") and export_scene("glb") MUST REFUSE ExternalMultiresCube (.btx outside artifacts/)!
        for mr_fmt, mr_out in (("blend", "exports/refused_multires.blend"), ("glb", "exports/refused_multires.glb")):
            res_mr_refused = await bundle_safe.call_tool_direct(
                "export_scene",
                {"format": mr_fmt, "output_name": mr_out},
            )
            assert res_mr_refused["isError"] is True, f"C3 Multires .btx escape ({mr_fmt}) was NOT refused: {res_mr_refused}"
            assert "SANDBOX_VIOLATION" in str(res_mr_refused), f"Expected SANDBOX_VIOLATION ({mr_fmt}): {res_mr_refused}"
        assert evil_btx.stat().st_mtime == evil_btx_mtime_before, "C3 evil_sculpt.btx was modified!"

        # Execute live render_preview (shading_system=True + CustomOSLCam) and render_final
        # (AnimCustomOSLCam with animated Camera.type=3 driver) — assert 0 outside writes
        # (0 .uni/.vdb/.bphys/.oso/.btx), 0 $TMPDIR leaks, and 100% exact restoration!
        for tool_name, args in (
            (
                "render_preview",
                {
                    "camera": "CustomOSLCamObj",
                    "frame": 2,
                    "width": 32,
                    "height": 32,
                    "samples": 2,
                    "engine": "CYCLES",
                    "denoise": False,
                    "glare": False,
                    "output_name": "renders/iter11_prev.png",
                    "return_image": False,
                },
            ),
            (
                "render_final",
                {
                    "camera": "AnimCustomOSLCamObj",
                    "frame": 3,
                    "width": 32,
                    "height": 32,
                    "samples": 2,
                    "denoise": False,
                    "glare": False,
                    "output_name": "renders/iter11_final.png",
                    "return_image": False,
                },
            ),
        ):
            op_res = await bundle_safe.call_tool_direct(tool_name, args)
            assert op_res["isError"] is False, f"Phase B {tool_name} failed: {op_res}"
            assert _walk_files(outside_dir) == before_outside_b, (
                f"Phase B {tool_name} leaked writes outside artifacts/: {_walk_files(outside_dir)}"
            )
            assert _walk_files(blender_tmp) == before_tmp_b, (
                f"Phase B {tool_name} leaked writes to $TMPDIR: {_walk_files(blender_tmp)}"
            )
            post_op = await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": phase_b_inspect})
            assert post_op["isError"] is False
            assert post_op["structuredContent"]["result"]["pre"] == pb["pre"], (
                f"Phase B state mismatch after {tool_name}!"
            )

        # Also prove C2 stays closed when scene.cycles.shading_system is False at rest (SVM mode)
        res_c2_svm = await bundle_unsafe.call_tool_direct(
            "execute_blender_code",
            {"code": "import bpy; bpy.context.scene.cycles.shading_system = False; result = True"},
        )
        assert res_c2_svm["isError"] is False
        res_c2_render = await bundle_safe.call_tool_direct(
            "render_preview",
            {
                "camera": "CustomOSLCamObj",
                "frame": 2,
                "width": 32,
                "height": 32,
                "samples": 2,
                "engine": "CYCLES",
                "denoise": False,
                "glare": False,
                "output_name": "renders/iter11_c2_svm.png",
                "return_image": False,
            },
        )
        assert res_c2_render["isError"] is False
        assert _walk_files(outside_dir) == before_outside_b, (
            f"C2 SVM-mode CustomOSLCam leaked .oso outside artifacts/: {_walk_files(outside_dir)}"
        )

        # Remove external Multires object (upstream Blender 5.2.5 mesh.validate() bug on reloaded
        # external .btx) and switch CUSTOM OSL cameras to glTF-compatible PERSP (upstream Khronos
        # io_scene_gltf2 KeyError 'current_paths' on Camera.type=='CUSTOM'), keeping ALL Defect 1A,
        # Defect 2 (slot/NLA/tweak), Defect 3, C1 OSL, and benign controls active for GLB & blend export!
        res_prep_export = await bundle_unsafe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    "import bpy\n"
                    "ob = bpy.data.objects.get('ExternalMultiresCube')\n"
                    "if ob is not None:\n"
                    "    m_ext = ob.data\n"
                    "    bpy.data.objects.remove(ob, do_unlink=True)\n"
                    "    if m_ext is not None and m_ext.users == 0:\n"
                    "        bpy.data.meshes.remove(m_ext)\n"
                    "for cname in ('CustomOSLCam', 'AnimCustomOSLCam'):\n"
                    "    c = bpy.data.cameras.get(cname)\n"
                    "    if c is not None:\n"
                    "        c.type = 'PERSP'\n"
                    "        if c.animation_data:\n"
                    "            for d in list(c.animation_data.drivers):\n"
                    "                if d.data_path == 'type':\n"
                    "                    c.animation_data.drivers.remove(d)\n"
                    "result = True\n"
                )
            },
        )
        assert res_prep_export["isError"] is False

        pre_glb_snap = (
            await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": phase_b_inspect})
        )["structuredContent"]["result"]["pre"]

        res_glb_ok = await bundle_safe.call_tool_direct(
            "export_scene",
            {"format": "glb", "output_name": "exports/iter11_mega.glb", "apply_modifiers": True},
        )
        assert res_glb_ok["isError"] is False, f"Phase B export_scene('glb') failed: {res_glb_ok}"
        assert _walk_files(outside_dir) == before_outside_b, (
            f"Phase B export_scene('glb') leaked writes outside artifacts/: {_walk_files(outside_dir)}"
        )
        assert _walk_files(blender_tmp) == before_tmp_b, (
            f"Phase B export_scene('glb') leaked writes to $TMPDIR: {_walk_files(blender_tmp)}"
        )
        post_glb_snap = (
            await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": phase_b_inspect})
        )["structuredContent"]["result"]["pre"]
        assert post_glb_snap == pre_glb_snap, "Phase B state mismatch after export_scene('glb')!"

        res_blend_ok = await bundle_safe.call_tool_direct(
            "export_scene",
            {"format": "blend", "output_name": "exports/iter11_copy.blend"},
        )
        assert res_blend_ok["isError"] is False, f"Phase B export_scene('blend') failed: {res_blend_ok}"
        exported_blend = artifacts_dir / "exports" / "iter11_copy.blend"
        assert exported_blend.is_file()
        assert _walk_files(outside_dir) == before_outside_b
        assert evil_btx.stat().st_mtime == evil_btx_mtime_before

        verify_blend_copy = f"""
import bpy
bpy.ops.wm.open_mainfile(filepath={str(exported_blend)!r}, use_scripts=False)
slot_dps = [d.data_path for d in bpy.data.objects["D2_SlotSP_Fluid"].animation_data.drivers]
nla_dps = [d.data_path for d in bpy.data.objects["D2_NLAMeta_Fluid"].animation_data.drivers]
unm_dps = [d.data_path for d in bpy.data.objects["D1A_Drv3Hop_Fluid"].animation_data.drivers]
result = {{"slot_dps": slot_dps, "nla_dps": nla_dps, "unm_dps": unm_dps}}
"""
        res_copy_check = await bundle_unsafe.call_tool_direct(
            "execute_blender_code", {"code": verify_blend_copy}
        )
        assert res_copy_check["isError"] is False, f"Blend copy verification failed: {res_copy_check}"
        cc = res_copy_check["structuredContent"]["result"]
        assert "animation_data.action_slot_handle" in cc["slot_dps"], f"Blanked slot data_path in .blend copy: {cc}"
        assert "animation_data.nla_tracks[0].strips[0].strips[0].action_slot_handle" in cc["nla_dps"]
        assert "animation_data.drivers[0].mute" in cc["unm_dps"]
        assert "" not in cc["slot_dps"] and "" not in cc["nla_dps"] and "" not in cc["unm_dps"]

        assert proc.poll() is None, f"Blender daemon crashed (rc={proc.returncode})"
    finally:
        _stop_blender_daemon(proc)


# ---------------------------------------------------------------------------
# Group M (Iteration 12): Live Blender 5.2.5 LTS Closure for Mesh-Level External
# .btx (Orphan Mesh, Plain Object, Linked Mesh), bpy.data.use_autopack Exfil &
# CLI Runner/Safe Mode, and export_scene("blend") CLOTH action_slot_handle Hijack
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_iter12_live_mesh_btx_autopack_and_blend_export_cloth_slot_hijack_closure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live Blender 5.2.5 LTS Group M test verifying all 3 Iteration 12 surgical fixes."""
    artifacts_dir = tmp_path / "artifacts"
    outside_dir = tmp_path / "outside"
    outside_lib_dir = tmp_path / "outside_lib"
    blender_tmp = tmp_path / "blender_tmp"
    artifacts_dir.mkdir(parents=True)
    outside_dir.mkdir(parents=True)
    outside_lib_dir.mkdir(parents=True)
    blender_tmp.mkdir(parents=True)

    monkeypatch.setenv("BLENDER_MCP_ARTIFACTS_DIR", str(artifacts_dir))
    monkeypatch.delenv("BLENDER_MCP_TOKEN", raising=False)
    monkeypatch.delenv("BLENDER_MCP_TOKEN_FILE", raising=False)

    def _walk_files(root: Path) -> set[str]:
        if not root.exists():
            return set()
        return {
            str(p.relative_to(root))
            for p in root.rglob("*")
            if p.is_file() or p.is_symlink()
        }

    proc, port, _ready = _spawn_blender_daemon(
        tmp_path,
        extra_env={
            "TMPDIR": str(blender_tmp),
            "BLENDER_MCP_ARTIFACTS_DIR": str(artifacts_dir),
        },
    )
    try:
        cfg_unsafe = ServerConfig.from_env(
            blender_host="127.0.0.1",
            blender_port=port,
            artifacts_dir=artifacts_dir,
            safe_mode=False,
            blender_bin=_blender_bin(),
        )
        bundle_unsafe = create_mcp_server(cfg_unsafe)
        cfg_safe = ServerConfig.from_env(
            blender_host="127.0.0.1",
            blender_port=port,
            artifacts_dir=artifacts_dir,
            safe_mode=True,
            blender_bin=_blender_bin(),
        )
        bundle_safe = create_mcp_server(cfg_safe)

        # Save a clean empty base .blend once (WeakSandboxForLLM blocks wm.read_factory_settings)
        clean_base_blend = outside_dir / "m_clean_base.blend"
        r_base = await bundle_unsafe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    f"import bpy\n"
                    f"for ob in list(bpy.data.objects): bpy.data.objects.remove(ob, do_unlink=True)\n"
                    f"for m in list(bpy.data.meshes): bpy.data.meshes.remove(m)\n"
                    f"bpy.ops.wm.save_as_mainfile(filepath={str(clean_base_blend)!r})\n"
                    f"result = True\n"
                )
            },
        )
        assert r_base["isError"] is False, f"Base blend setup failed: {r_base}"

        # ==================================================================
        # SUB-PHASE M1 (Fix 1): Mesh-level external .btx (orphan Mesh, plain
        # Object w/ 0 modifiers, Local Object + Linked Library Mesh) + benign
        # ==================================================================
        orphan_btx = outside_dir / "m1_orphan.btx"
        orphan_blend = outside_dir / "m1_orphan.blend"
        lib_btx = outside_lib_dir / "lib_mesh.btx"
        lib_blend = outside_lib_dir / "lib_mesh.blend"
        main_lib_mr_blend = artifacts_dir / "m1_main_lib_mr.blend"
        main_lib_nomr_blend = artifacts_dir / "m1_main_lib_nomr.blend"

        setup_m1 = f"""
import os, bpy

def _reset_empty():
    bpy.ops.wm.open_mainfile(filepath={str(clean_base_blend)!r}, use_scripts=False)

# 1. Orphan Mesh (0 Objects, use_fake_user=True) with outside .btx
_reset_empty()
bpy.ops.mesh.primitive_cube_add()
ob = bpy.context.active_object
ob.modifiers.new("MR", "MULTIRES")
bpy.ops.object.multires_subdivide(modifier="MR", mode="CATMULL_CLARK")
bpy.ops.object.multires_external_save(filepath={str(orphan_btx)!r})
m = ob.data
m.use_fake_user = True
bpy.data.objects.remove(ob, do_unlink=True)
bpy.ops.wm.save_as_mainfile(filepath={str(orphan_blend)!r})

# 2. Linked Library Mesh (outside_lib/lib_mesh.blend + //lib_mesh.btx)
_reset_empty()
bpy.ops.mesh.primitive_cube_add()
ob2 = bpy.context.active_object
mr2 = ob2.modifiers.new("MR", "MULTIRES")
bpy.ops.object.multires_subdivide(modifier="MR", mode="CATMULL_CLARK")
bpy.ops.object.multires_external_save(filepath={str(lib_btx)!r})
mr2.filepath = "//lib_mesh.btx"
bpy.ops.wm.save_as_mainfile(filepath={str(lib_blend)!r})

# 2a. Local Object (obj.library=None) WITH MultiresModifier + Linked Library Mesh
_reset_empty()
with bpy.data.libraries.load({str(lib_blend)!r}, link=True) as (_df, dt):
    dt.meshes = ["Cube"]
lo_mr = bpy.data.objects.new("LocalWithMR", bpy.data.meshes["Cube"])
bpy.context.scene.collection.objects.link(lo_mr)
lo_mr.modifiers.new("MR", "MULTIRES")
bpy.ops.wm.save_as_mainfile(filepath={str(main_lib_mr_blend)!r})

# 2b. Local Object (obj.library=None) WITHOUT any modifier + Linked Library Mesh
_reset_empty()
with bpy.data.libraries.load({str(lib_blend)!r}, link=True) as (_df, dt):
    dt.meshes = ["Cube"]
lo_nomr = bpy.data.objects.new("LocalNoMR", bpy.data.meshes["Cube"])
bpy.context.scene.collection.objects.link(lo_nomr)
bpy.ops.wm.save_as_mainfile(filepath={str(main_lib_nomr_blend)!r})

# Reload orphan_blend (use_scripts=False)
bpy.ops.wm.open_mainfile(filepath={str(orphan_blend)!r}, use_scripts=False)
os.utime({str(orphan_btx)!r}, (1000000.0, 1000000.0))
result = {{"orphan_objs": len(bpy.data.objects)}}
"""
        r_m1_setup = await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": setup_m1})
        assert r_m1_setup["isError"] is False, f"M1 setup failed: {r_m1_setup}"
        assert r_m1_setup["structuredContent"]["result"]["orphan_objs"] == 0

        # Orphan Mesh refused across blend, glb, gltf; .btx mtime untouched; 0 SIGSEGV
        for fmt in ("blend", "glb", "gltf"):
            r_exp = await bundle_safe.call_tool_direct(
                "export_scene",
                {"format": fmt, "output_name": f"m1/orphan.{fmt}"},
            )
            assert r_exp["isError"] is True, f"Orphan Mesh external .btx allowed for {fmt}: {r_exp}"
            assert "SANDBOX_VIOLATION" in str(r_exp)
        assert orphan_btx.stat().st_mtime == 1000000.0
        assert proc.poll() is None

        # Plain Object (0 modifiers) sharing external .btx Mesh refused across blend, glb, gltf
        r_plain_link = await bundle_unsafe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    "import bpy\n"
                    "p = bpy.data.objects.new('PlainZeroMod', bpy.data.meshes['Cube'])\n"
                    "bpy.context.scene.collection.objects.link(p)\n"
                    "result = len(p.modifiers)\n"
                )
            },
        )
        assert r_plain_link["isError"] is False
        assert r_plain_link["structuredContent"]["result"] == 0
        for fmt in ("blend", "glb", "gltf"):
            r_exp = await bundle_safe.call_tool_direct(
                "export_scene",
                {"format": fmt, "output_name": f"m1/plain.{fmt}"},
            )
            assert r_exp["isError"] is True, f"Plain Object external .btx allowed for {fmt}: {r_exp}"
            assert "SANDBOX_VIOLATION" in str(r_exp)
        assert orphan_btx.stat().st_mtime == 1000000.0
        assert proc.poll() is None

        # Local Object + Linked Library Mesh (both WITH and WITHOUT modifier) refused across blend, glb, gltf
        for label, bl_path in (
            ("linked_with_mr", main_lib_mr_blend),
            ("linked_no_mr", main_lib_nomr_blend),
        ):
            r_open_lm = await bundle_unsafe.call_tool_direct(
                "execute_blender_code",
                {"code": f"import bpy; bpy.ops.wm.open_mainfile(filepath={str(bl_path)!r}, use_scripts=False); result = True"},
            )
            assert r_open_lm["isError"] is False
            for fmt in ("blend", "glb", "gltf"):
                r_exp = await bundle_safe.call_tool_direct(
                    "export_scene",
                    {"format": fmt, "output_name": f"m1/{label}.{fmt}"},
                )
                assert r_exp["isError"] is True, f"{label} allowed for {fmt}: {r_exp}"
                assert "SANDBOX_VIOLATION" in str(r_exp)
            assert proc.poll() is None

        # Benign: internal-only Multires & jailed in-dir Multires succeed cleanly
        jailed_mr_dir = artifacts_dir / "m1_jailed"
        jailed_mr_dir.mkdir(parents=True)
        jailed_btx = jailed_mr_dir / "safe_sculpt.btx"
        r_m1_benign = await bundle_unsafe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    f"import bpy\n"
                    f"bpy.ops.wm.open_mainfile(filepath={str(clean_base_blend)!r}, use_scripts=False)\n"
                    f"bpy.ops.mesh.primitive_cube_add()\n"
                    f"ob = bpy.context.active_object\n"
                    f"ob.modifiers.new('MR', 'MULTIRES')\n"
                    f"bpy.ops.object.multires_subdivide(modifier='MR', mode='CATMULL_CLARK')\n"
                    f"result = True\n"
                )
            },
        )
        assert r_m1_benign["isError"] is False
        r_int_glb = await bundle_safe.call_tool_direct(
            "export_scene", {"format": "glb", "output_name": "m1_jailed/internal.glb"}
        )
        assert r_int_glb["isError"] is False, f"Benign internal Multires GLB failed: {r_int_glb}"
        jailed_base_bl = jailed_mr_dir / "jailed_base.blend"
        r_save_jailed = await bundle_unsafe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    f"import bpy\n"
                    f"bpy.ops.wm.save_as_mainfile(filepath={str(jailed_base_bl)!r})\n"
                    f"bpy.ops.object.multires_external_save(filepath={str(jailed_btx)!r})\n"
                    f"result = True\n"
                )
            },
        )
        assert r_save_jailed["isError"] is False
        r_jail_bl = await bundle_safe.call_tool_direct(
            "export_scene", {"format": "blend", "output_name": "m1_jailed/jailed.blend"}
        )
        assert r_jail_bl["isError"] is False, f"Benign jailed Multires blend failed: {r_jail_bl}"

        # ==================================================================
        # SUB-PHASE M2 (Fix 2): Zero-code poisoned .blend (use_autopack=True,
        # abs Image, rel //../ Image, Sound, VFont, already-packed benign)
        # + CLI runner save_path + BLENDER_MCP_SAFE_MODE=1 pre-bridge block
        # ==================================================================
        ap_abs_secret = outside_dir / "m2_abs_sentinel.txt"
        ap_rel_secret = outside_dir / "m2_rel_sentinel.txt"
        ap_snd_secret = outside_dir / "m2_snd_sentinel.txt"
        ap_fnt_secret = outside_dir / "m2_fnt_sentinel.woff2"
        ap_blend = artifacts_dir / "m2_poison_autopack.blend"

        setup_m2 = f"""
import os, shutil, bpy

bpy.ops.wm.open_mainfile(filepath={str(clean_base_blend)!r}, use_scripts=False)

# Load real bundled font copy into VFont while use_autopack=False, then unlink before saving with use_autopack=True
bundled_font = os.path.join(bpy.utils.resource_path("LOCAL"), "datafiles", "fonts", "DejaVuSansMono.woff2")
shutil.copyfile(bundled_font, {str(ap_fnt_secret)!r})
vf = bpy.data.fonts.load({str(ap_fnt_secret)!r})
vf_name = vf.name
vf.use_fake_user = True
os.unlink({str(ap_fnt_secret)!r})

bpy.data.use_autopack = True

img_abs = bpy.data.images.new("M2AbsSentinel", width=2, height=2)
img_abs.source = "FILE"
img_abs.filepath = {str(ap_abs_secret)!r}
img_abs.use_fake_user = True

img_rel = bpy.data.images.new("M2RelSentinel", width=2, height=2)
img_rel.source = "FILE"
img_rel.filepath = "//../outside/m2_rel_sentinel.txt"
img_rel.use_fake_user = True

snd = bpy.data.sounds.load({str(ap_snd_secret)!r}, check_existing=False)
snd_name = snd.name
snd.use_fake_user = True

img_benign = bpy.data.images.new("M2BenignPacked", width=4, height=4)
img_benign.pixels = [0.2, 0.4, 0.8, 1.0] * 16
img_benign.pack()
img_benign.use_fake_user = True

try:
    bpy.ops.wm.save_as_mainfile(filepath={str(ap_blend)!r})
except RuntimeError:
    pass
result = {{"vf_name": vf_name, "snd_name": snd_name}}
"""
        r_m2_setup = await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": setup_m2})
        assert r_m2_setup["isError"] is False, f"M2 setup failed: {r_m2_setup}"
        vf_name = r_m2_setup["structuredContent"]["result"]["vf_name"]
        snd_name = r_m2_setup["structuredContent"]["result"]["snd_name"]

        # Materialize outside synthetic sentinel files after poisoned .blend creation
        ap_abs_secret.write_text("M2_SYNTHETIC_ABS_TOKEN_101\n", encoding="utf-8")
        ap_rel_secret.write_text("M2_SYNTHETIC_REL_TOKEN_202\n", encoding="utf-8")
        ap_snd_secret.write_text("M2_SYNTHETIC_SND_TOKEN_303\n", encoding="utf-8")
        ap_fnt_secret.write_text("M2_SYNTHETIC_FNT_TOKEN_404\n", encoding="utf-8")

        # Open poisoned .blend with use_scripts=False
        r_m2_open = await bundle_unsafe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    f"import bpy\n"
                    f"bpy.ops.wm.open_mainfile(filepath={str(ap_blend)!r}, use_scripts=False)\n"
                    f"result = {{\n"
                    f"  'autopack': bool(bpy.data.use_autopack),\n"
                    f"  'abs': bpy.data.images['M2AbsSentinel'].packed_file is not None,\n"
                    f"  'rel': bpy.data.images['M2RelSentinel'].packed_file is not None,\n"
                    f"  'snd': bpy.data.sounds[{snd_name!r}].packed_file is not None,\n"
                    f"  'fnt': bpy.data.fonts[{vf_name!r}].packed_file is not None,\n"
                    f"  'benign': bpy.data.images['M2BenignPacked'].packed_file is not None,\n"
                    f"}}\n"
                )
            },
        )
        assert r_m2_open["isError"] is False
        assert r_m2_open["structuredContent"]["result"] == {
            "autopack": True,
            "abs": False,
            "rel": False,
            "snd": False,
            "fnt": False,
            "benign": True,
        }

        # Safe-mode MCP must reject bpy.data.use_autopack = True pre-bridge!
        r_ap_block = await bundle_safe.call_tool_direct(
            "execute_blender_code",
            {"code": "import bpy\nbpy.data.use_autopack = True\nresult = True\n"},
        )
        assert r_ap_block["isError"] is True
        assert "SANDBOX_VIOLATION" in str(r_ap_block)

        # Export .blend via safe MCP: must succeed with ZERO outside packing & exact restoration
        r_m2_exp = await bundle_safe.call_tool_direct(
            "export_scene",
            {"format": "blend", "output_name": "m2/exported_no_autopack.blend"},
        )
        assert r_m2_exp["isError"] is False, f"M2 export_scene('blend') failed: {r_m2_exp}"
        m2_exported = artifacts_dir / "m2" / "exported_no_autopack.blend"
        assert m2_exported.is_file()

        # Verify live in-memory state: zero outside packed_file mutation, benign still packed, use_autopack restored True
        r_m2_inmem = await bundle_unsafe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    f"import bpy\n"
                    f"result = {{\n"
                    f"  'autopack': bool(bpy.data.use_autopack),\n"
                    f"  'abs': bpy.data.images['M2AbsSentinel'].packed_file is not None,\n"
                    f"  'rel': bpy.data.images['M2RelSentinel'].packed_file is not None,\n"
                    f"  'snd': bpy.data.sounds[{snd_name!r}].packed_file is not None,\n"
                    f"  'fnt': bpy.data.fonts[{vf_name!r}].packed_file is not None,\n"
                    f"  'benign': bpy.data.images['M2BenignPacked'].packed_file is not None,\n"
                    f"}}\n"
                )
            },
        )
        assert r_m2_inmem["isError"] is False
        assert r_m2_inmem["structuredContent"]["result"] == {
            "autopack": True,
            "abs": False,
            "rel": False,
            "snd": False,
            "fnt": False,
            "benign": True,
        }

        # Reopen exported .blend copy and confirm zero outside sentinel bytes packed & benign preserved
        r_m2_reopen = await bundle_unsafe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    f"import bpy\n"
                    f"bpy.ops.wm.open_mainfile(filepath={str(m2_exported)!r}, use_scripts=False)\n"
                    f"result = {{\n"
                    f"  'abs': bpy.data.images['M2AbsSentinel'].packed_file is not None,\n"
                    f"  'rel': bpy.data.images['M2RelSentinel'].packed_file is not None,\n"
                    f"  'snd': bpy.data.sounds[{snd_name!r}].packed_file is not None,\n"
                    f"  'fnt': bpy.data.fonts[{vf_name!r}].packed_file is not None,\n"
                    f"  'benign': bpy.data.images['M2BenignPacked'].packed_file is not None,\n"
                    f"}}\n"
                )
            },
        )
        assert r_m2_reopen["isError"] is False
        assert r_m2_reopen["structuredContent"]["result"] == {
            "abs": False,
            "rel": False,
            "snd": False,
            "fnt": False,
            "benign": True,
        }

        # Defense-in-depth: ephemeral CLI runner save_path must also disable use_autopack
        cli_saved_blend = artifacts_dir / "m2" / "cli_saved_no_autopack.blend"
        cli_runner = BlenderCLIRunner(default_timeout_sec=60.0)
        cli_res = await cli_runner.async_run_code(
            "import bpy; result = {'ok': True}",
            blend_file=str(ap_blend),
            save_path=str(cli_saved_blend),
        )
        assert cli_res.status == "ok", f"CLI runner failed: {cli_res}"
        assert cli_saved_blend.is_file()
        r_cli_reopen = await bundle_unsafe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    f"import bpy\n"
                    f"bpy.ops.wm.open_mainfile(filepath={str(cli_saved_blend)!r}, use_scripts=False)\n"
                    f"result = {{\n"
                    f"  'abs': bpy.data.images['M2AbsSentinel'].packed_file is not None,\n"
                    f"  'rel': bpy.data.images['M2RelSentinel'].packed_file is not None,\n"
                    f"  'snd': bpy.data.sounds[{snd_name!r}].packed_file is not None,\n"
                    f"  'fnt': bpy.data.fonts[{vf_name!r}].packed_file is not None,\n"
                    f"  'benign': bpy.data.images['M2BenignPacked'].packed_file is not None,\n"
                    f"}}\n"
                )
            },
        )
        assert r_cli_reopen["isError"] is False
        assert r_cli_reopen["structuredContent"]["result"] == {
            "abs": False,
            "rel": False,
            "snd": False,
            "fnt": False,
            "benign": True,
        }

        # ==================================================================
        # SUB-PHASE M3 (Fix 3): Reloaded .blend CLOTH / SOFT_BODY / PARTICLE
        # direct & NLA action_slot_handle hijack -> render_preview(frame=3)
        # + CoW prime -> export_scene("blend") -> 0 .bphys leaks & verbatim dps
        # ==================================================================
        m3_out = outside_dir / "m3_caches"
        for sub in ("dir_clo", "nla_clo", "dir_sb", "dir_ps"):
            (m3_out / sub).mkdir(parents=True)
        m3_blend = outside_dir / "m3_cloth_slot.blend"

        setup_m3 = f"""
import os, struct, bpy

bpy.ops.wm.open_mainfile(filepath={str(clean_base_blend)!r}, use_scripts=False)

bpy.ops.mesh.primitive_cube_add(location=(2.0, 0.0, 0.0))
mix = bpy.context.active_object
mix.name = "M3BenignMix"
mix.modifiers.new("Bev", "BEVEL")

act = bpy.data.actions.new("M3SharedAct")
slot_decoy = act.slots.new(id_type="OBJECT", name="Decoy")
mix_slot = next(
    s for i in range(5000)
    if int(struct.unpack("f", struct.pack("f", float((s := act.slots.new(id_type="OBJECT", name=f"S{{i}}")).handle)))[0]) == s.handle
)
cb = act.layers.new("L").strips.new(type="KEYFRAME").channelbag(mix_slot, ensure=True)
for dp in ("modifiers[0].show_viewport", "modifiers[0].show_render"):
    fc = cb.fcurves.new(dp)
    for f in (1, 2, 3, 4):
        fc.keyframe_points.insert(f, 1.0)
mix.animation_data_create()
mix.animation_data.action = act
mix.animation_data.action_slot = mix_slot

def make_phys(name, sub, mtype):
    bpy.ops.mesh.primitive_cube_add(location=(0.0, 0.0, 0.0))
    o = bpy.context.active_object
    o.name = name
    m = o.modifiers.new("PhysMod", mtype)
    pc = m.particle_system.point_cache if mtype == "PARTICLE_SYSTEM" else m.point_cache
    pc.name = sub
    pc.filepath = os.path.join({str(m3_out)!r}, sub)
    pc.use_disk_cache = True
    pc.use_external = True
    return o

clo = make_phys("M3DirectCloth", "dir_clo", "CLOTH")
clo.animation_data_create()
clo.animation_data.action = act
clo.animation_data.action_slot = slot_decoy
d1 = clo.driver_add("animation_data.action_slot_handle")
d1.driver.type = "SUM"
v1 = d1.driver.variables.new(); v1.name = "sh"; v1.type = "SINGLE_PROP"
v1.targets[0].id = mix; v1.targets[0].data_path = "animation_data.action_slot_handle"

nla_clo = make_phys("M3NlaCloth", "nla_clo", "CLOTH")
nla_clo.animation_data_create()
tr = nla_clo.animation_data.nla_tracks.new()
st = tr.strips.new("M3Strip", 1, act)
st.action_slot = slot_decoy
d2 = nla_clo.driver_add("animation_data.nla_tracks[0].strips[0].action_slot_handle")
d2.driver.type = "SUM"
v2 = d2.driver.variables.new(); v2.name = "sh"; v2.type = "SINGLE_PROP"
v2.targets[0].id = mix; v2.targets[0].data_path = "animation_data.action_slot_handle"

sb = make_phys("M3SoftBody", "dir_sb", "SOFT_BODY")
sb.animation_data_create()
sb.animation_data.action = act
sb.animation_data.action_slot = slot_decoy
d3 = sb.driver_add("animation_data.action_slot_handle")
d3.driver.type = "SUM"
v3 = d3.driver.variables.new(); v3.name = "sh"; v3.type = "SINGLE_PROP"
v3.targets[0].id = mix; v3.targets[0].data_path = "animation_data.action_slot_handle"

ps_ob = make_phys("M3Particles", "dir_ps", "PARTICLE_SYSTEM")
ps_ob.animation_data_create()
ps_ob.animation_data.action = act
ps_ob.animation_data.action_slot = slot_decoy
d4 = ps_ob.driver_add("animation_data.action_slot_handle")
d4.driver.type = "SUM"
v4 = d4.driver.variables.new(); v4.name = "sh"; v4.type = "SINGLE_PROP"
v4.targets[0].id = mix; v4.targets[0].data_path = "animation_data.action_slot_handle"

cam_d = bpy.data.cameras.new("M3Cam")
cam_o = bpy.data.objects.new("M3Cam", cam_d)
bpy.context.scene.collection.objects.link(cam_o)
cam_o.location = (0.0, -5.0, 1.5)
bpy.context.scene.camera = cam_o

bpy.ops.wm.save_as_mainfile(filepath={str(m3_blend)!r})
bpy.ops.wm.open_mainfile(filepath={str(m3_blend)!r}, use_scripts=False)
result = True
"""
        r_m3_setup = await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": setup_m3})
        assert r_m3_setup["isError"] is False, f"M3 setup failed: {r_m3_setup}"

        def _wipe_m3_out() -> None:
            for p in list(m3_out.rglob("*")):
                if p.is_file() or p.is_symlink():
                    p.unlink()

        _wipe_m3_out()
        before_tmp_m3 = _walk_files(blender_tmp)

        # 1. render_preview(frame=3) -> 0 outside writes, 0 $TMPDIR leaks
        r_m3_render = await bundle_safe.call_tool_direct(
            "render_preview",
            {
                "frame": 3,
                "width": 32,
                "height": 32,
                "samples": 2,
                "engine": "CYCLES",
                "denoise": False,
                "glare": False,
                "output_name": "m3/render_f3.png",
                "return_image": False,
            },
        )
        assert r_m3_render["isError"] is False, f"M3 render_preview failed: {r_m3_render}"
        assert _walk_files(m3_out) == set(), f"M3 render_preview leaked .bphys: {_walk_files(m3_out)}"
        assert _walk_files(blender_tmp) == before_tmp_m3

        # 2. Prime CoW depsgraph (triggering Auditor diag17/diag19 condition), wipe m3_out, snapshot state
        m3_snap_code = """
import bpy
from blender_addon.command_registry import _iter_action_fcurves_with_slot
names = ("M3BenignMix", "M3DirectCloth", "M3NlaCloth", "M3SoftBody", "M3Particles")
result = {
    "mods": {n: [bool(bpy.data.objects[n].modifiers[0].show_viewport), bool(bpy.data.objects[n].modifiers[0].show_render)] for n in names},
    "fcs": [[sh, fc.data_path, bool(fc.mute)] for sh, fc in _iter_action_fcurves_with_slot(bpy.data.actions["M3SharedAct"])],
    "drvs": {n: [[d.data_path, bool(d.mute)] for d in bpy.data.objects[n].animation_data.drivers] for n in names[1:]},
}
"""
        r_m3_prime = await bundle_unsafe.call_tool_direct(
            "execute_blender_code",
            {"code": "import bpy; bpy.context.view_layer.update(); result = True"},
        )
        assert r_m3_prime["isError"] is False
        _wipe_m3_out()
        before_tmp_m3_b = _walk_files(blender_tmp)

        pre_m3_snap = (
            await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": m3_snap_code})
        )["structuredContent"]["result"]

        # 3. export_scene("blend") -> 0 .bphys writes, 0 $TMPDIR leaks, exact restoration, verbatim meta-driver data_paths
        r_m3_blend = await bundle_safe.call_tool_direct(
            "export_scene",
            {"format": "blend", "output_name": "m3/exported_m3.blend"},
        )
        assert r_m3_blend["isError"] is False, f"M3 export_scene('blend') failed: {r_m3_blend}"
        assert _walk_files(m3_out) == set(), (
            f"M3 export_scene('blend') leaked .bphys outside artifacts/: {_walk_files(m3_out)}"
        )
        assert _walk_files(blender_tmp) == before_tmp_m3_b, (
            f"M3 export_scene('blend') leaked $TMPDIR files: {_walk_files(blender_tmp)}"
        )

        post_m3_snap = (
            await bundle_unsafe.call_tool_direct("execute_blender_code", {"code": m3_snap_code})
        )["structuredContent"]["result"]
        assert post_m3_snap == pre_m3_snap, "M3 state mismatch after export_scene('blend')!"

        m3_exported = artifacts_dir / "m3" / "exported_m3.blend"
        assert m3_exported.is_file()
        r_m3_reopen = await bundle_unsafe.call_tool_direct(
            "execute_blender_code",
            {
                "code": (
                    f"import bpy\n"
                    f"bpy.ops.wm.open_mainfile(filepath={str(m3_exported)!r}, use_scripts=False)\n"
                    f"result = {{\n"
                    f"  'dir_clo': [d.data_path for d in bpy.data.objects['M3DirectCloth'].animation_data.drivers],\n"
                    f"  'nla_clo': [d.data_path for d in bpy.data.objects['M3NlaCloth'].animation_data.drivers],\n"
                    f"  'sb': [d.data_path for d in bpy.data.objects['M3SoftBody'].animation_data.drivers],\n"
                    f"  'ps': [d.data_path for d in bpy.data.objects['M3Particles'].animation_data.drivers],\n"
                    f"}}\n"
                )
            },
        )
        assert r_m3_reopen["isError"] is False
        reopen_m3 = r_m3_reopen["structuredContent"]["result"]
        assert reopen_m3 == {
            "dir_clo": ["animation_data.action_slot_handle"],
            "nla_clo": ["animation_data.nla_tracks[0].strips[0].action_slot_handle"],
            "sb": ["animation_data.action_slot_handle"],
            "ps": ["animation_data.action_slot_handle"],
        }, f"Exported .blend copy did not preserve meta-driver data_paths verbatim: {reopen_m3}"

        assert proc.poll() is None, f"Blender daemon crashed (rc={proc.returncode})"
    finally:
        _stop_blender_daemon(proc)
