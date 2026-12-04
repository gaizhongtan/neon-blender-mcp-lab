"""Tier 1 opaque-box E2E tests for Features F01–F06 (Runtime, Bridge, CLI, MCP, Security).

Covers 36 isolated happy-path tests (`@pytest.mark.tier1`) derived strictly from
`PROJECT.md` and `TEST_INFRA.md §3.1`:
- F01 (6): Blender 5.2.5 LTS & FFmpeg Linux Runtime Bootstrap
- F02 (6): Dual-Mode Blender 5.2 Bridge Extension (NUL-delimited TCP)
- F03 (6): Ephemeral Headless CLI Subprocess Fallback
- F04 (6): MCP Server Dual Transport (`stdio` + Streamable HTTP `/mcp`)
- F05 (6): MCP Tools, Resources, Prompts & Live `bpy` Introspection
- F06 (6): Security Guardrails (AST Safe Mode & Path Jail)
"""

from __future__ import annotations

import http.client
import json
import os
import re
import secrets
import socket
import time
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from .helpers import (
    MCP_PROMPT_NAMES,
    MCP_RESOURCE_TEMPLATE_URIS,
    MCP_STATIC_RESOURCE_URIS,
    MCP_TOOL_ANNOTATIONS,
    MCP_TOOL_NAMES,
    STATION_ORDER,
    SUPPORTED_MCP_VERSIONS,
    BlenderDaemonHandle,
    BlenderTcpClient,
    McpHttpServerHandle,
    McpStdioClient,
    ProtocolError,
    TempArtifactManager,
    attach_bridge_auth,
    build_sut_env,
    extract_mcp_images,
    extract_mcp_tool_json,
    extract_mcp_tool_text,
    inspect_blend_file,
    is_mcp_error_result,
    parse_png_header,
    run_blender_background,
    run_subprocess_capture,
    sha256_file,
    verify_blend_magic,
)

pytestmark = pytest.mark.tier1


def _parse_sentinel_json(stdout: str, sentinel: str) -> dict[str, Any]:
    """Extract and parse JSON payload following `sentinel` from subprocess stdout."""
    for line in reversed(stdout.splitlines()):
        if sentinel in line:
            raw = line.split(sentinel, 1)[1].strip()
            parsed = json.loads(raw)
            assert isinstance(parsed, dict), f"Expected JSON object after {sentinel}, got {parsed!r}"
            return parsed
    raise AssertionError(f"Sentinel {sentinel!r} not found in stdout:\n{stdout[-2000:]}")


def _resolve_jailed_output_path(
    payload: Any,
    artifacts_dir: Path,
    rel_name: str,
    *,
    extra_subdirs: tuple[str, ...] = (),
) -> Path:
    """Resolve an artifact file returned by an MCP tool strictly inside `artifacts_dir`."""
    real_root = artifacts_dir.resolve()
    candidates: list[Path] = []
    if isinstance(payload, dict):
        for key in ("output_path", "path", "filepath", "file_path", "saved_path", "blend_path", "image_path"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                p = Path(val.strip())
                if p.is_absolute():
                    candidates.append(p)
                else:
                    candidates.append(artifacts_dir / p)
                    candidates.append(artifacts_dir.parent / p)
    candidates.append(artifacts_dir / rel_name)
    for sub in extra_subdirs:
        candidates.append(artifacts_dir / sub / rel_name)

    for cand in candidates:
        if cand.is_file():
            resolved = cand.resolve()
            assert real_root in resolved.parents, (
                f"Resolved artifact path {resolved} escaped artifacts jail {real_root}"
            )
            return resolved
    raise AssertionError(
        f"Expected output file for {rel_name!r} not found; checked {[str(c) for c in candidates]} "
        f"(payload={payload!r})"
    )


def _discover_non_loopback_ipv4() -> list[str]:
    """Discover local non-loopback IPv4 interface addresses via stdlib socket probes."""
    ips: set[str] = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            addr = info[4][0]
            if isinstance(addr, str) and not addr.startswith("127.") and addr != "0.0.0.0":
                ips.add(addr)
    except OSError:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 80))
            addr = s.getsockname()[0]
            if isinstance(addr, str) and not addr.startswith("127.") and addr != "0.0.0.0":
                ips.add(addr)
    except OSError:
        pass
    return sorted(ips)


# =============================================================================
# Feature F01 — Blender 5.2.5 LTS & FFmpeg Linux Runtime Bootstrap (6 tests)
# =============================================================================


@pytest.mark.tier1
def test_t1_f01_blender_binary_resolves_version_5_2_lts(blender_bin: Path) -> None:
    """F01: Real Blender binary executes `--version` and reports Blender 5.2.x (5.2.5 LTS)."""
    proc = run_subprocess_capture([str(blender_bin), "--version"], timeout=30.0)
    assert proc.returncode == 0, f"`blender --version` failed (rc={proc.returncode}): {proc.stderr}"

    non_empty_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert non_empty_lines, f"Empty stdout from `{blender_bin} --version`"
    first_line = non_empty_lines[0]
    assert re.search(r"Blender\s+5\.2\.\d+", first_line), (
        f"Expected Blender 5.2.x version banner, got: {first_line!r}"
    )
    assert ("5.2.5" in proc.stdout) or ("LTS" in proc.stdout), (
        f"Expected Blender 5.2.5 / LTS identifier in version output: {proc.stdout!r}"
    )


@pytest.mark.tier1
def test_t1_f01_blender_bundled_python_3_13_cycles_oidn(
    blender_bin: Path, project_root: Path
) -> None:
    """F01: Headless Blender `--factory-startup` has bundled Python 3.13, Cycles CPU, OIDN, and glTF."""
    expr = (
        "import json, sys, bpy, _cycles\n"
        "scene = bpy.context.scene\n"
        "scene.render.engine = 'CYCLES'\n"
        "scene.cycles.device = 'CPU'\n"
        "scene.cycles.use_denoising = True\n"
        "scene.cycles.denoiser = 'OPENIMAGEDENOISE'\n"
        "payload = {\n"
        "  'py_major': sys.version_info.major,\n"
        "  'py_minor': sys.version_info.minor,\n"
        "  'blender_version': list(bpy.app.version[:3]),\n"
        "  'engine': scene.render.engine,\n"
        "  'device': scene.cycles.device,\n"
        "  'denoiser': scene.cycles.denoiser,\n"
        "  'oidn': bool(getattr(_cycles, 'with_openimagedenoise', False)),\n"
        "  'gltf_callable': callable(getattr(bpy.ops.export_scene, 'gltf', None)),\n"
        "}\n"
        "print('F01_PROBE::' + json.dumps(payload), flush=True)\n"
    )
    proc = run_blender_background(
        blender_bin,
        ["--factory-startup", "--python-exit-code", "1", "--python-expr", expr],
        project_root=project_root,
        timeout=60.0,
    )
    assert proc.returncode == 0, f"Blender capability probe failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    data = _parse_sentinel_json(proc.stdout, "F01_PROBE::")
    assert data["py_major"] == 3 and data["py_minor"] == 13, f"Expected bundled Python 3.13, got {data}"
    assert data["blender_version"][:2] == [5, 2], f"Expected Blender 5.2.x, got {data['blender_version']}"
    assert data["engine"] == "CYCLES" and data["device"] == "CPU"
    assert data["oidn"] is True, f"Expected OpenImageDenoise compiled into Cycles: {data}"
    assert data["denoiser"] == "OPENIMAGEDENOISE"
    assert data["gltf_callable"] is True, "bpy.ops.export_scene.gltf must be available"


@pytest.mark.tier1
def test_t1_f01_ffmpeg_and_ffprobe_installed_with_h264_aac(
    ffmpeg_bin: Path, ffprobe_bin: Path
) -> None:
    """F01: `ffmpeg` and `ffprobe` are installed and expose H.264 and AAC encoders."""
    p_ff = run_subprocess_capture([str(ffmpeg_bin), "-version"], timeout=15.0)
    assert p_ff.returncode == 0, f"ffmpeg -version failed: {p_ff.stderr}"
    assert "ffmpeg version" in p_ff.stdout.lower()

    p_fp = run_subprocess_capture([str(ffprobe_bin), "-version"], timeout=15.0)
    assert p_fp.returncode == 0, f"ffprobe -version failed: {p_fp.stderr}"
    assert "ffprobe version" in p_fp.stdout.lower()

    p_enc = run_subprocess_capture([str(ffmpeg_bin), "-hide_banner", "-encoders"], timeout=15.0)
    assert p_enc.returncode == 0, f"ffmpeg -encoders failed: {p_enc.stderr}"
    enc_lower = p_enc.stdout.lower()
    assert re.search(r"\b(libx264|h264)\b", enc_lower), "H.264 encoder (libx264/h264) missing from ffmpeg"
    assert re.search(r"\baac\b", enc_lower), "AAC encoder missing from ffmpeg"


@pytest.mark.tier1
def test_t1_f01_install_script_exists_executable_and_valid_bash(project_root: Path) -> None:
    """F01: `scripts/install_blender.sh` exists, is executable, passes `bash -n`, and targets 5.2.5 LTS."""
    script = project_root / "scripts" / "install_blender.sh"
    assert script.is_file(), f"Missing installer script: {script}"
    assert os.access(script, os.X_OK), f"Installer script is not executable: {script}"

    syntax_proc = run_subprocess_capture(["bash", "-n", str(script)], cwd=project_root, timeout=15.0)
    assert syntax_proc.returncode == 0, f"`bash -n` failed on {script}:\n{syntax_proc.stderr}"

    text = script.read_text(encoding="utf-8")
    assert "5.2.5" in text, "Installer script should reference Blender 5.2.5 LTS"
    assert "download.blender.org" in text, "Installer script should reference official download.blender.org"
    assert "linux-x64.tar.xz" in text, "Installer script should reference official linux-x64.tar.xz tarball"


@pytest.mark.tier1
def test_t1_f01_install_script_idempotent_rerun_keeps_repo_clean(project_root: Path) -> None:
    """F01: Re-running `scripts/install_blender.sh` is idempotent (<= 60s) and writes zero archives inside repo."""
    script = project_root / "scripts" / "install_blender.sh"
    assert script.is_file(), f"Missing installer script: {script}"

    skip_dirs = {".git", ".venv", ".agents", "__pycache__", ".pytest_cache", "node_modules"}

    def _scan_disallowed_repo_binaries() -> set[str]:
        found: set[str] = set()
        for root_str, dirs, files in os.walk(project_root):
            dirs[:] = [d for d in dirs if d not in skip_dirs]
            root_path = Path(root_str)
            for d in list(dirs):
                if re.match(r"^blender-5\.", d):
                    found.add(str((root_path / d).relative_to(project_root)))
            for f in files:
                if f.endswith((".tar.xz", ".tar.gz", ".tar.bz2")) or f == "blender":
                    found.add(str((root_path / f).relative_to(project_root)))
        return found

    before_bad = _scan_disallowed_repo_binaries()
    before_top = {
        p.name for p in project_root.iterdir() if p.name not in skip_dirs
    }

    t0 = time.monotonic()
    proc = run_subprocess_capture(["bash", str(script)], cwd=project_root, timeout=60.0)
    elapsed = time.monotonic() - t0

    assert proc.returncode == 0, (
        f"Idempotent rerun of install_blender.sh failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
    )
    assert elapsed <= 60.0, f"Idempotent install rerun exceeded 60s budget: {elapsed:.2f}s"

    after_bad = _scan_disallowed_repo_binaries()
    new_bad = after_bad - before_bad
    assert not new_bad, f"install_blender.sh wrote unexpected archives/binaries inside repo: {sorted(new_bad)}"

    after_top = {
        p.name for p in project_root.iterdir() if p.name not in skip_dirs
    }
    suspicious_top = {
        name for name in (after_top - before_top)
        if name.startswith("blender") or name.endswith((".tar.xz", ".tar.gz", ".tmp"))
    }
    assert not suspicious_top, f"Unexpected top-level installer leftovers in repo: {sorted(suspicious_top)}"


@pytest.mark.tier1
def test_t1_f01_blender_installed_outside_git_repo_and_symlinked(
    blender_bin: Path, project_root: Path
) -> None:
    """F01: Resolved Blender binary lies strictly outside git repo and is symlinked on PATH."""
    repo = project_root.resolve()
    real_blender = blender_bin.resolve()
    assert real_blender.is_file() and os.access(real_blender, os.X_OK), (
        f"Resolved Blender binary is not executable: {real_blender}"
    )
    assert real_blender != repo and repo not in real_blender.parents, (
        f"Blender binary must be installed outside git repo: {real_blender} vs {repo}"
    )

    usr_local_blender = Path("/usr/local/bin/blender")
    assert blender_bin.is_symlink() or usr_local_blender.is_symlink(), (
        f"Expected symlinked Blender entrypoint ({blender_bin} or {usr_local_blender})"
    )
    if usr_local_blender.exists():
        assert usr_local_blender.resolve() == real_blender, (
            f"/usr/local/bin/blender points to {usr_local_blender.resolve()}, expected {real_blender}"
        )


# =============================================================================
# Feature F02 — Dual-Mode Blender 5.2 Bridge Extension (NUL TCP) (6 tests)
# =============================================================================


@pytest.mark.tier1
def test_t1_f02_extension_manifest_valid_blender_5_1_plus(project_root: Path) -> None:
    """F02: `blender_addon/blender_manifest.toml` parses via `tomllib` as a Blender 5.1+ add-on."""
    manifest_path = project_root / "blender_addon" / "blender_manifest.toml"
    assert manifest_path.is_file(), f"Missing Blender extension manifest: {manifest_path}"

    data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    assert data.get("type") == "add-on", f"Expected manifest type='add-on', got {data.get('type')!r}"
    for key in ("id", "name", "version", "schema_version"):
        assert isinstance(data.get(key), str) and data[key].strip(), (
            f"Manifest field {key!r} must be a non-empty string: {data}"
        )

    min_ver_raw = str(data.get("blender_version_min", "")).strip()
    parts = [int(p) for p in re.findall(r"\d+", min_ver_raw)[:3]]
    while len(parts) < 3:
        parts.append(0)
    assert tuple(parts) >= (5, 1, 0), f"Expected blender_version_min >= 5.1.0, got {min_ver_raw!r}"

    perms = data.get("permissions")
    assert isinstance(perms, dict) and "network" in perms, (
        f"Extension manifest must declare network permission: {perms!r}"
    )


@pytest.mark.tier1
def test_t1_f02_headless_daemon_ping_handshake(blender_client: BlenderTcpClient) -> None:
    """F02: Raw NUL-delimited TCP `ping` returns ok envelope with Blender 5.2 metadata & commands."""
    resp = blender_client.ping(timeout=15.0)
    assert resp.get("status") == "ok", f"Expected status='ok', got {resp!r}"
    assert isinstance(resp.get("duration_ms"), int) and resp["duration_ms"] >= 0

    result = resp.get("result")
    assert isinstance(result, dict), f"Expected dict result in ping response, got {result!r}"
    assert result.get("pong") is True
    assert str(result.get("blender_version", "")).startswith("5.2."), (
        f"Expected Blender 5.2.x version in ping, got {result.get('blender_version')!r}"
    )
    assert result.get("background") is True
    assert isinstance(result.get("oidn_available"), bool)
    commands = result.get("commands")
    assert isinstance(commands, list) and len(commands) > 0, f"Expected non-empty commands list: {commands!r}"


@pytest.mark.tier1
def test_t1_f02_structured_command_dispatch_get_scene_info(blender_client: BlenderTcpClient) -> None:
    """F02: Structured TCP command `get_scene_info` returns ok status, duration_ms, and scene payload."""
    resp = blender_client.command("get_scene_info", {}, timeout=30.0)
    assert resp.get("status") == "ok", f"Structured command failed: {resp!r}"
    assert isinstance(resp.get("duration_ms"), int) and resp["duration_ms"] >= 0

    result = resp.get("result")
    assert isinstance(result, dict), f"Expected dict scene payload, got {result!r}"
    assert isinstance(result.get("scene_name"), str) and result["scene_name"].strip()
    assert isinstance(result.get("objects"), list)
    assert ("render_engine" in result) or ("engine" in result), (
        f"Scene payload missing render engine metadata: {sorted(result.keys())}"
    )


@pytest.mark.tier1
def test_t1_f02_execute_mode_returns_result_and_captured_stdout(
    blender_client: BlenderTcpClient,
) -> None:
    """F02: TCP `execute` with `strict_json=True` returns JSON result dict and captured stdout."""
    code = "print('e2e_f02_stdout_marker')\nresult = {'sum': 19 + 23, 'ok': True}"
    resp = blender_client.execute(code, strict_json=True, timeout=30.0)
    assert resp.get("status") == "ok", f"TCP execute failed: {resp!r}"
    assert resp.get("result") == {"sum": 42, "ok": True}
    assert "e2e_f02_stdout_marker" in str(resp.get("stdout", "")), (
        f"Expected captured stdout marker, got {resp.get('stdout')!r}"
    )
    assert isinstance(resp.get("duration_ms"), int) and resp["duration_ms"] >= 0


@pytest.mark.tier1
def test_t1_f02_execute_strict_json_false_repr_fallback(
    blender_client: BlenderTcpClient,
) -> None:
    """F02: TCP `execute` with `strict_json=False` safely falls back to `repr` on bpy objects."""
    code = "import bpy\nresult = {'scene': bpy.context.scene, 'name': bpy.context.scene.name}"
    resp = blender_client.execute(code, strict_json=False, timeout=30.0)
    assert resp.get("status") == "ok", f"Non-strict execute failed: {resp!r}"
    result = resp.get("result")
    assert isinstance(result, dict), f"Expected dict result, got {result!r}"
    assert isinstance(result.get("scene"), str) and len(result["scene"]) > 0
    assert isinstance(result.get("name"), str) and result["name"] in result["scene"], (
        f"Expected scene name {result.get('name')!r} inside repr {result.get('scene')!r}"
    )


@pytest.mark.tier1
def test_t1_f02_optional_hmac_sha256_authenticated_session(
    spawn_blender_daemon: Callable[..., BlenderDaemonHandle],
    tmp_path: Path,
) -> None:
    """F02: Ephemeral daemon with `0600` `BLENDER_MCP_TOKEN_FILE` accepts valid HMAC-SHA256 requests."""
    secret = secrets.token_hex(24)
    token_file = tmp_path / "e2e_bridge.token"
    token_file.write_text(secret + "\n", encoding="utf-8")
    os.chmod(token_file, 0o600)

    daemon = spawn_blender_daemon(token_file=token_file)
    assert daemon.initial_ping.get("status") == "ok"
    assert daemon.initial_ping.get("result", {}).get("pong") is True

    client = daemon.new_client(timeout=20.0)
    r1 = client.ping(timeout=15.0)
    assert r1.get("status") == "ok" and r1.get("result", {}).get("pong") is True

    # Pure ASCII payload for canonical JSON parity (§6 #7)
    signed = attach_bridge_auth({"type": "ping"}, secret)
    r2 = client.request(signed, auto_auth=False, timeout=15.0)
    assert r2.get("status") == "ok" and r2.get("result", {}).get("pong") is True

    r3 = client.command("get_scene_info", {}, timeout=15.0)
    assert r3.get("status") == "ok" and isinstance(r3.get("result"), dict)


# =============================================================================
# Feature F03 — Ephemeral Headless CLI Subprocess Fallback (6 tests)
# =============================================================================


@pytest.mark.tier1
def test_t1_f03_headless_cli_factory_startup_exits_cleanly_with_devnull_stdin(
    blender_bin: Path, project_root: Path
) -> None:
    """F03: `blender --background --factory-startup` with `stdin=DEVNULL` completes cleanly."""
    proc = run_blender_background(
        blender_bin,
        [
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python-expr",
            "import bpy; print('F03_OK', bpy.app.background, len(bpy.data.objects), flush=True)",
        ],
        project_root=project_root,
        timeout=30.0,
    )
    assert proc.returncode == 0, f"Headless CLI exited non-zero: {proc.stderr}"
    assert "F03_OK True" in proc.stdout, f"Missing expected marker in stdout: {proc.stdout!r}"


@pytest.mark.tier1
def test_t1_f03_mcp_cli_fallback_when_daemon_absent_health_check(
    spawn_mcp_stdio: Callable[..., McpStdioClient],
    free_tcp_port: int,
) -> None:
    """F03: MCP server pointed at an absent daemon port handles `blender_health` without crashing."""
    client = spawn_mcp_stdio(host="127.0.0.1", port=free_tcp_port, safe_mode="1")
    res = client.call_tool("blender_health", {}, timeout=30.0)

    assert client.process.poll() is None, "MCP stdio server crashed on absent-daemon health check"
    client.assert_clean_stdout()
    assert not is_mcp_error_result(res), f"Unexpected error result from blender_health: {res!r}"

    data = extract_mcp_tool_json(res)
    assert isinstance(data, dict), f"Expected dict from blender_health, got {data!r}"
    assert "connected" in data and "mode" in data, f"Missing connected/mode fields: {data!r}"
    if data["connected"] is False:
        assert str(data["mode"]).lower() in ("disconnected", "offline", "unavailable", "cli")
    else:
        assert str(data["mode"]).lower() == "cli"
        assert "5.2" in str(data.get("blender_version", ""))

    tools = client.list_tools(timeout=20.0)
    assert len(tools) >= len(MCP_TOOL_NAMES)
    client.assert_clean_stdout()


@pytest.mark.tier1
def test_t1_f03_cli_fallback_execute_or_create_saves_blend_with_sha256(
    blender_bin: Path,
    project_root: Path,
    artifacts_dir: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F03: Ephemeral headless CLI saves a jailed `.blend` with valid header, SHA-256, and object."""
    rel_name = temp_artifact_name("cli_saved.blend")
    out_path = temp_artifact_name.path_for(rel_name)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    expr = (
        "import hashlib, json, os, bpy\n"
        f"out = {str(out_path)!r}\n"
        "bpy.ops.mesh.primitive_cube_add(location=(0.1, 0.2, 0.3))\n"
        "obj = bpy.context.active_object\n"
        "obj.name = 'E2E_F03_Saved_Box'\n"
        "bpy.ops.wm.save_as_mainfile(filepath=out)\n"
        "h = hashlib.sha256()\n"
        "with open(out, 'rb') as f:\n"
        "    h.update(f.read())\n"
        "receipt = {'path': out, 'sha256': h.hexdigest(), 'bytes': os.path.getsize(out)}\n"
        "print('F03_RECEIPT::' + json.dumps(receipt), flush=True)\n"
    )
    proc = run_blender_background(
        blender_bin,
        ["--factory-startup", "--python-exit-code", "1", "--python-expr", expr],
        project_root=project_root,
        timeout=60.0,
    )
    assert proc.returncode == 0, f"CLI save_as_mainfile failed:\n{proc.stdout}\n{proc.stderr}"
    receipt = _parse_sentinel_json(proc.stdout, "F03_RECEIPT::")

    assert out_path.is_file(), f"Saved .blend file missing: {out_path}"
    assert artifacts_dir.resolve() in out_path.resolve().parents
    assert out_path.stat().st_size == receipt["bytes"] and receipt["bytes"] > 1024
    assert sha256_file(out_path) == receipt["sha256"]

    magic = verify_blend_magic(out_path)
    assert magic["valid"] is True and magic["format"] in ("uncompressed", "zstd", "gzip"), (
        f"Invalid .blend magic: {magic!r}"
    )

    info = inspect_blend_file(blender_bin, out_path, project_root=project_root, timeout=60.0)
    assert "E2E_F03_Saved_Box" in info["objects"], (
        f"Reloaded .blend missing E2E_F03_Saved_Box: {sorted(info['objects'].keys())}"
    )


@pytest.mark.tier1
def test_t1_f03_cli_fallback_process_isolation_across_invocations(
    blender_bin: Path, project_root: Path
) -> None:
    """F03: Sequential `--factory-startup` CLI runs share zero in-memory datablocks."""
    expr_create = (
        "import bpy\n"
        "bpy.ops.mesh.primitive_cube_add()\n"
        "bpy.context.active_object.name = 'E2E_F03_Ephemeral_Sentinel'\n"
        "print('CREATED=' + str('E2E_F03_Ephemeral_Sentinel' in bpy.data.objects), flush=True)\n"
    )
    p1 = run_blender_background(
        blender_bin,
        ["--factory-startup", "--python-exit-code", "1", "--python-expr", expr_create],
        project_root=project_root,
        timeout=30.0,
    )
    assert p1.returncode == 0 and "CREATED=True" in p1.stdout, (
        f"First CLI run failed to create sentinel: rc={p1.returncode}, out={p1.stdout!r}"
    )

    expr_check = (
        "import bpy\n"
        "print('FOUND=' + str('E2E_F03_Ephemeral_Sentinel' in bpy.data.objects), flush=True)\n"
    )
    p2 = run_blender_background(
        blender_bin,
        ["--factory-startup", "--python-exit-code", "1", "--python-expr", expr_check],
        project_root=project_root,
        timeout=30.0,
    )
    assert p2.returncode == 0 and "FOUND=False" in p2.stdout, (
        f"Second CLI run leaked state from first invocation: rc={p2.returncode}, out={p2.stdout!r}"
    )


@pytest.mark.tier1
def test_t1_f03_cli_fallback_captures_stdout_and_stderr_separately(
    blender_bin: Path, project_root: Path
) -> None:
    """F03: Headless Blender CLI captures `stdout` and `stderr` onto distinct streams."""
    expr = (
        "import sys\n"
        "print('F03_STDOUT_TOKEN', flush=True)\n"
        "print('F03_STDERR_TOKEN', file=sys.stderr, flush=True)\n"
    )
    proc = run_blender_background(
        blender_bin,
        ["--factory-startup", "--python-exit-code", "1", "--python-expr", expr],
        project_root=project_root,
        timeout=30.0,
    )
    assert proc.returncode == 0, f"CLI stdout/stderr probe failed: {proc.stderr}"
    assert "F03_STDOUT_TOKEN" in proc.stdout
    assert "F03_STDERR_TOKEN" not in proc.stdout
    assert "F03_STDERR_TOKEN" in proc.stderr
    assert "F03_STDOUT_TOKEN" not in proc.stderr


@pytest.mark.tier1
def test_t1_f03_cli_fallback_render_preview_with_write_still(
    blender_bin: Path,
    project_root: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F03: Headless Cycles CPU 160x90 4-sample render with `write_still=True` emits valid PNG."""
    rel_png = temp_artifact_name("cli_cycles.png")
    out_png = temp_artifact_name.path_for(rel_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    expr = (
        "import bpy\n"
        "scene = bpy.context.scene\n"
        "scene.render.engine = 'CYCLES'\n"
        "scene.cycles.device = 'CPU'\n"
        "scene.cycles.samples = 4\n"
        "scene.cycles.use_adaptive_sampling = True\n"
        "scene.cycles.use_denoising = False\n"
        "scene.render.resolution_x = 160\n"
        "scene.render.resolution_y = 90\n"
        "scene.render.resolution_percentage = 100\n"
        "scene.render.image_settings.file_format = 'PNG'\n"
        f"scene.render.filepath = {str(out_png)!r}\n"
        "bpy.ops.render.render(write_still=True)\n"
    )
    proc = run_blender_background(
        blender_bin,
        ["--factory-startup", "--python-exit-code", "1", "--python-expr", expr],
        project_root=project_root,
        timeout=60.0,
    )
    assert proc.returncode == 0, f"Headless Cycles render failed:\n{proc.stdout}\n{proc.stderr}"
    assert out_png.is_file(), f"Render output PNG not written at {out_png}"

    hdr = parse_png_header(out_png)
    assert hdr["valid"] is True
    assert hdr["width"] == 160 and hdr["height"] == 90
    assert hdr["has_idat"] is True and hdr["has_iend"] is True
    assert hdr["byte_length"] > 100


# =============================================================================
# Feature F04 — MCP Server Dual Transport (`stdio` + Streamable HTTP) (6 tests)
# =============================================================================


@pytest.mark.tier1
def test_t1_f04_stdio_initialize_and_clean_stdout(mcp_stdio_client: McpStdioClient) -> None:
    """F04: MCP `stdio` handshake + `tools/list` emits strictly valid JSON-RPC on stdout."""
    assert mcp_stdio_client.negotiated_version in SUPPORTED_MCP_VERSIONS, (
        f"Unexpected negotiated MCP version: {mcp_stdio_client.negotiated_version!r}"
    )
    assert isinstance(mcp_stdio_client.server_info, dict) and bool(
        mcp_stdio_client.server_info.get("name")
    )

    tools = mcp_stdio_client.list_tools(timeout=30.0)
    assert isinstance(tools, list) and len(tools) >= len(MCP_TOOL_NAMES)
    mcp_stdio_client.assert_clean_stdout()
    assert len(mcp_stdio_client.raw_stdout_lines) >= 2
    assert mcp_stdio_client.stdout_pollution == []


@pytest.mark.tier1
def test_t1_f04_stdio_protocol_2025_11_25_and_2026_07_28_handshake(
    spawn_mcp_stdio: Callable[..., McpStdioClient],
) -> None:
    """F04: Both `2025-11-25` and `2026-07-28` client initialize handshakes succeed over `stdio`."""
    for requested_ver in ("2025-11-25", "2026-07-28"):
        client = spawn_mcp_stdio(protocol_version=requested_ver, auto_initialize=False)
        init_resp = client.initialize(protocol_version=requested_ver, timeout=20.0)
        assert "error" not in init_resp, f"Initialize failed for {requested_ver}: {init_resp!r}"
        assert isinstance(init_resp.get("result"), dict)
        assert client.negotiated_version in SUPPORTED_MCP_VERSIONS, (
            f"Negotiated version {client.negotiated_version!r} not in {SUPPORTED_MCP_VERSIONS}"
        )
        tools = client.list_tools(timeout=20.0)
        assert len(tools) >= len(MCP_TOOL_NAMES)
        client.assert_clean_stdout()
        rc = client.close(eof_timeout=10.0)
        assert rc == 0, f"Stdio client for {requested_ver} did not exit cleanly (rc={rc})"


@pytest.mark.tier1
def test_t1_f04_stdio_clean_eof_shutdown(
    spawn_mcp_stdio: Callable[..., McpStdioClient],
) -> None:
    """F04: Closing stdin terminates MCP `stdio` server cleanly with exit code 0 within 10s."""
    client = spawn_mcp_stdio(protocol_version="2026-07-28", auto_initialize=True)
    assert client.process.poll() is None
    tools = client.list_tools(timeout=20.0)
    assert len(tools) >= len(MCP_TOOL_NAMES)

    t0 = time.monotonic()
    rc = client.close(eof_timeout=10.0)
    elapsed = time.monotonic() - t0

    assert rc == 0, f"Expected clean EOF exit code 0, got {rc} (stderr={client.stderr_tail()!r})"
    assert elapsed < 10.0, f"EOF shutdown took too long: {elapsed:.2f}s"
    client.assert_clean_stdout()


@pytest.mark.tier1
def test_t1_f04_streamable_http_initialize_and_tools_list(
    mcp_http_server: McpHttpServerHandle,
) -> None:
    """F04: Standalone Streamable HTTP `/mcp` completes initialize + `tools/list` with localhost Origin."""
    client = mcp_http_server.new_client(origin=mcp_http_server.base_url)
    try:
        init_resp = client.initialize(protocol_version="2026-07-28", timeout=20.0)
        assert init_resp.status == 200, f"HTTP initialize failed: status={init_resp.status}, body={init_resp.raw_body!r}"
        assert init_resp.content_type in ("application/json", "text/event-stream")
        assert init_resp.json_rpc is not None and "result" in init_resp.json_rpc
        assert client.negotiated_version in SUPPORTED_MCP_VERSIONS

        tools = client.list_tools(timeout=30.0)
        tool_names = {t["name"] for t in tools}
        assert set(MCP_TOOL_NAMES).issubset(tool_names), (
            f"Missing canonical tools on Streamable HTTP: {sorted(set(MCP_TOOL_NAMES) - tool_names)}"
        )
    finally:
        try:
            client.delete_session(timeout=5.0)
        except (OSError, http.client.HTTPException, ProtocolError):
            pass


@pytest.mark.tier1
def test_t1_f04_streamable_http_notification_returns_202(
    mcp_http_server: McpHttpServerHandle,
) -> None:
    """F04: Streamable HTTP POST `notifications/initialized` returns HTTP 202 (or 200/204)."""
    client = mcp_http_server.new_client(origin=mcp_http_server.base_url)
    try:
        init_resp = client.initialize(
            protocol_version="2026-07-28",
            send_initialized=False,
            timeout=20.0,
        )
        assert init_resp.status == 200, f"Initialize failed: {init_resp.status}"
        notif_resp = client.notify("notifications/initialized", timeout=15.0)
        assert notif_resp.status in (202, 200, 204), (
            f"Expected 202 (or 200/204) for notification, got {notif_resp.status} ({notif_resp.raw_body!r})"
        )
    finally:
        try:
            client.delete_session(timeout=5.0)
        except (OSError, http.client.HTTPException, ProtocolError):
            pass


@pytest.mark.tier1
def test_t1_f04_mcp_config_example_valid_json_structure(project_root: Path) -> None:
    """F04: `configs/mcp_config.example.json` is valid JSON configuring loopback MCP entrypoints."""
    cfg_path = project_root / "configs" / "mcp_config.example.json"
    assert cfg_path.is_file(), f"Missing MCP example config: {cfg_path}"

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert isinstance(cfg, dict)
    servers = cfg.get("mcpServers")
    assert isinstance(servers, dict) and len(servers) >= 1, f"Expected non-empty mcpServers: {cfg!r}"

    has_stdio_entry = False
    for name, entry in servers.items():
        assert isinstance(entry, dict), f"Server config {name!r} must be a dict"
        serialized = json.dumps(entry)
        assert "0.0.0.0" not in serialized, f"MCP config {name!r} must not bind 0.0.0.0"

        if isinstance(entry.get("command"), str):
            cmd_blob = " ".join([entry["command"], *[str(a) for a in entry.get("args", [])]])
            if "mcp_server" in cmd_blob or "neon-blender-mcp" in cmd_blob:
                has_stdio_entry = True
            env_map = entry.get("env")
            if isinstance(env_map, dict) and "BLENDER_MCP_HOST" in env_map:
                assert env_map["BLENDER_MCP_HOST"] in ("127.0.0.1", "localhost")

        url = entry.get("url")
        if isinstance(url, str) and "/mcp" in url:
            assert ("127.0.0.1" in url) or ("localhost" in url), (
                f"HTTP MCP URL in {name!r} must target loopback: {url!r}"
            )

    assert has_stdio_entry, f"Expected a stdio MCP server entrypoint in {cfg_path}"


# =============================================================================
# Feature F05 — MCP Tools, Resources, Prompts & Live `bpy` Introspection (6 tests)
# =============================================================================


@pytest.mark.tier1
def test_t1_f05_tools_list_exposes_all_13_canonical_tools_with_annotations(
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F05: `tools/list` exposes all 13 canonical tools with object `inputSchema` and annotations."""
    tools = mcp_stdio_client.list_tools(timeout=30.0)
    by_name = {t["name"]: t for t in tools}

    for name in MCP_TOOL_NAMES:
        assert name in by_name, f"Canonical MCP tool missing from tools/list: {name!r}"
        tool = by_name[name]
        schema = tool.get("inputSchema")
        assert isinstance(schema, dict) and schema.get("type") == "object", (
            f"Tool {name!r} missing valid object inputSchema: {schema!r}"
        )
        ann = tool.get("annotations")
        assert isinstance(ann, dict), f"Tool {name!r} missing annotations dict: {tool!r}"
        for hint_key, hint_val in MCP_TOOL_ANNOTATIONS[name].items():
            assert ann.get(hint_key) is hint_val, (
                f"Tool {name!r} annotation {hint_key!r}={ann.get(hint_key)!r}, expected {hint_val!r}"
            )

    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier1
def test_t1_f05_core_crud_tools_create_material_inspect_camera(
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F05: Core CRUD tools (`create_or_update_object`, `set_material`, `get_object_info`, `get_scene_info`, `set_camera_view`) roundtrip."""
    obj_name = "E2E_T1_F05_CrudCube"
    mat_name = "E2E_T1_F05_CrudMat"

    r_create = mcp_stdio_client.call_tool(
        "create_or_update_object",
        {
            "name": obj_name,
            "primitive": "CUBE",
            "location": [0.25, -0.5, 0.75],
            "scale": [0.5, 0.5, 0.5],
        },
        timeout=30.0,
    )
    assert not is_mcp_error_result(r_create), f"create_or_update_object failed: {extract_mcp_tool_text(r_create)}"
    create_data = extract_mcp_tool_json(r_create)
    assert isinstance(create_data, dict) and create_data.get("name") == obj_name

    r_mat = mcp_stdio_client.call_tool(
        "set_material",
        {
            "object_name": obj_name,
            "material_name": mat_name,
            "base_color": [0.1, 0.6, 0.9, 1.0],
            "roughness": 0.3,
            "metallic": 0.2,
        },
        timeout=30.0,
    )
    assert not is_mcp_error_result(r_mat), f"set_material failed: {extract_mcp_tool_text(r_mat)}"
    mat_data = extract_mcp_tool_json(r_mat)
    assert mat_name in json.dumps(mat_data) and obj_name in json.dumps(mat_data)

    r_obj = mcp_stdio_client.call_tool("get_object_info", {"name": obj_name}, timeout=30.0)
    assert not is_mcp_error_result(r_obj), f"get_object_info failed: {extract_mcp_tool_text(r_obj)}"
    obj_info = extract_mcp_tool_json(r_obj)
    assert obj_info.get("name") == obj_name
    loc = obj_info.get("location")
    assert isinstance(loc, list) and len(loc) == 3
    for actual, expected in zip(loc, (0.25, -0.5, 0.75)):
        assert abs(float(actual) - expected) <= 1e-3, f"Location mismatch: {loc!r}"
    mats = obj_info.get("materials", [])
    mat_names = [m["name"] if isinstance(m, dict) else str(m) for m in mats]
    assert mat_name in mat_names, f"Assigned material {mat_name!r} not in object materials: {mat_names!r}"

    r_scene = mcp_stdio_client.call_tool(
        "get_scene_info",
        {"query": obj_name, "include_materials": True},
        timeout=30.0,
    )
    assert not is_mcp_error_result(r_scene), f"get_scene_info failed: {extract_mcp_tool_text(r_scene)}"
    scene_info = extract_mcp_tool_json(r_scene)
    scene_objs = [o["name"] if isinstance(o, dict) else str(o) for o in scene_info.get("objects", [])]
    assert obj_name in scene_objs, f"Created object {obj_name!r} missing from get_scene_info: {scene_objs!r}"

    r_cam = mcp_stdio_client.call_tool(
        "set_camera_view",
        {"location": [0.0, -3.5, 1.8], "target": [0.25, -0.5, 0.75], "lens_mm": 55.0},
        timeout=30.0,
    )
    assert not is_mcp_error_result(r_cam), f"set_camera_view failed: {extract_mcp_tool_text(r_cam)}"
    cam_info = extract_mcp_tool_json(r_cam)
    assert abs(float(cam_info["lens_mm"]) - 55.0) < 0.1, f"Camera lens mismatch: {cam_info!r}"

    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier1
def test_t1_f05_render_preview_returns_image_content_png(
    mcp_stdio_client: McpStdioClient,
    artifacts_dir: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F05: `render_preview(320x180, samples=8, return_image=True)` returns TextContent + valid PNG ImageContent."""
    cam_res = mcp_stdio_client.call_tool(
        "set_camera_view",
        {"location": [0.0, -4.0, 2.0], "target": [0.0, 0.0, 0.0], "lens_mm": 50.0},
        timeout=30.0,
    )
    assert not is_mcp_error_result(cam_res), f"set_camera_view failed: {extract_mcp_tool_text(cam_res)}"

    rel_png = temp_artifact_name("f05_preview.png")
    res = mcp_stdio_client.call_tool(
        "render_preview",
        {
            "width": 320,
            "height": 180,
            "samples": 8,
            "output_name": rel_png,
            "return_image": True,
        },
        timeout=120.0,
    )
    assert not is_mcp_error_result(res), f"render_preview failed: {extract_mcp_tool_text(res)}"

    meta = extract_mcp_tool_json(res)
    assert isinstance(meta, dict)
    assert meta.get("width") == 320 and meta.get("height") == 180

    images = extract_mcp_images(res)
    assert len(images) >= 1, f"Expected ImageContent in render_preview response: {res!r}"
    mime, png_bytes = images[0]
    assert mime == "image/png", f"Expected image/png MIME type, got {mime!r}"

    hdr = parse_png_header(png_bytes)
    assert hdr["valid"] is True
    assert hdr["width"] == 320 and hdr["height"] == 180
    assert hdr["has_idat"] is True and hdr["has_iend"] is True

    disk_png = _resolve_jailed_output_path(meta, artifacts_dir, rel_png, extra_subdirs=("renders",))
    assert disk_png.stat().st_size == len(png_bytes)
    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier1
def test_t1_f05_resources_list_and_read_all_5_blender_uris(
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F05: Lists static & template `blender://` resources and reads all 5 canonical URIs."""
    static_uris = {r["uri"] for r in mcp_stdio_client.list_resources(timeout=30.0)}
    assert set(MCP_STATIC_RESOURCE_URIS).issubset(static_uris), (
        f"Missing static MCP resources: {sorted(set(MCP_STATIC_RESOURCE_URIS) - static_uris)}"
    )

    tmpl_uris = {t["uriTemplate"] for t in mcp_stdio_client.list_resource_templates(timeout=30.0)}
    assert set(MCP_RESOURCE_TEMPLATE_URIS).issubset(tmpl_uris), (
        f"Missing MCP resource templates: {sorted(set(MCP_RESOURCE_TEMPLATE_URIS) - tmpl_uris)}"
    )

    obj_name = "E2E_T1_F05_ResObj"
    mat_name = "E2E_T1_F05_ResMat"
    assert not is_mcp_error_result(
        mcp_stdio_client.call_tool(
            "create_or_update_object",
            {"name": obj_name, "primitive": "SPHERE", "location": [0.0, 0.0, 0.5]},
            timeout=30.0,
        )
    )
    assert not is_mcp_error_result(
        mcp_stdio_client.call_tool(
            "set_material",
            {"object_name": obj_name, "material_name": mat_name, "base_color": [0.8, 0.2, 0.2, 1.0]},
            timeout=30.0,
        )
    )

    concrete_uris = (
        "blender://scene/summary",
        "blender://scene/elements",
        f"blender://object/{obj_name}",
        f"blender://material/{mat_name}",
        "blender://artifacts/list",
    )
    parsed_by_uri: dict[str, Any] = {}
    for uri in concrete_uris:
        resp = mcp_stdio_client.read_resource(uri, timeout=30.0)
        assert "error" not in resp, f"read_resource({uri!r}) returned JSON-RPC error: {resp!r}"
        contents = resp.get("result", {}).get("contents", [])
        assert isinstance(contents, list) and len(contents) >= 1, f"Empty contents for {uri!r}: {resp!r}"
        item = contents[0]
        assert item.get("mimeType") == "application/json", (
            f"Expected application/json for {uri!r}, got {item.get('mimeType')!r}"
        )
        parsed_by_uri[uri] = json.loads(item["text"])

    assert isinstance(parsed_by_uri["blender://scene/summary"], dict)
    assert ("objects" in parsed_by_uri["blender://scene/summary"]) or (
        "scene_name" in parsed_by_uri["blender://scene/summary"]
    )

    elements_blob = json.dumps(parsed_by_uri["blender://scene/elements"]).lower()
    for elem in STATION_ORDER:
        assert elem in elements_blob, f"Element {elem!r} missing from blender://scene/elements"

    assert parsed_by_uri[f"blender://object/{obj_name}"].get("name") == obj_name
    assert parsed_by_uri[f"blender://material/{mat_name}"].get("name") == mat_name
    assert isinstance(parsed_by_uri["blender://artifacts/list"], (dict, list))

    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier1
def test_t1_f05_prompts_list_and_get_all_3_workflow_prompts(
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F05: `prompts/list` and `prompts/get` serve all 3 canonical workflow prompts."""
    prompts = mcp_stdio_client.list_prompts(timeout=30.0)
    prompt_names = {p["name"] for p in prompts}
    assert set(MCP_PROMPT_NAMES).issubset(prompt_names), (
        f"Missing canonical prompts: {sorted(set(MCP_PROMPT_NAMES) - prompt_names)}"
    )

    prompt_texts: dict[str, str] = {}
    for pname in MCP_PROMPT_NAMES:
        resp = mcp_stdio_client.get_prompt(pname, timeout=30.0)
        assert "error" not in resp, f"get_prompt({pname!r}) failed: {resp!r}"
        messages = resp.get("result", {}).get("messages", [])
        assert isinstance(messages, list) and len(messages) >= 1, (
            f"Prompt {pname!r} returned no messages: {resp!r}"
        )
        parts: list[str] = []
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, dict) and isinstance(content.get("text"), str):
                parts.append(content["text"])
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and isinstance(block.get("text"), str):
                        parts.append(block["text"])
        full_text = "\n".join(parts).strip()
        assert len(full_text) >= 50, f"Prompt {pname!r} content unexpectedly short: {full_text!r}"
        prompt_texts[pname] = full_text

    guardrails_text = prompt_texts["blender_5_2_api_guardrails"]
    assert any(
        tok in guardrails_text
        for tok in ("compositing_node_group", "AgX - Punchy", "BLENDER_EEVEE", "write_still")
    ), f"blender_5_2_api_guardrails prompt missing Blender 5.2 rules: {guardrails_text[:300]!r}"

    reconstruct_lower = prompt_texts["reconstruct_gemini_elements_lab"].lower()
    assert "build_elements_lab" in reconstruct_lower, (
        f"reconstruct prompt missing build_elements_lab step: {reconstruct_lower[:300]!r}"
    )
    assert ("render_preview" in reconstruct_lower) or ("render_final" in reconstruct_lower), (
        f"reconstruct prompt missing render step: {reconstruct_lower[:300]!r}"
    )
    assert (
        ("export_scene" in reconstruct_lower)
        or ("blender://scene/elements" in reconstruct_lower)
        or all(elem in reconstruct_lower for elem in STATION_ORDER)
    ), f"reconstruct prompt missing elements/export workflow guidance: {reconstruct_lower[:300]!r}"

    critique_lower = prompt_texts["visual_critique_loop"].lower()
    assert any(
        tok in critique_lower
        for tok in ("render_preview", "critique", "camera", "visual", "inspect")
    ), f"visual_critique_loop prompt missing visual critique guidance: {critique_lower[:300]!r}"

    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier1
def test_t1_f05_inspect_bpy_api_live_blender_5_2_introspection(
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F05: `inspect_bpy_api` introspects live Blender 5.2 types and operators."""
    r1 = mcp_stdio_client.call_tool(
        "inspect_bpy_api",
        {"symbol": "bpy.types.CompositorNodeGlare"},
        timeout=30.0,
    )
    assert not is_mcp_error_result(r1), f"inspect_bpy_api CompositorNodeGlare failed: {extract_mcp_tool_text(r1)}"
    d1 = extract_mcp_tool_json(r1)
    assert isinstance(d1, dict)
    assert "CompositorNodeGlare" in str(d1.get("symbol", ""))
    assert bool(d1.get("properties")) or bool(d1.get("rna_identifier")) or bool(d1.get("doc")), (
        f"Expected live RNA metadata for CompositorNodeGlare: {d1!r}"
    )

    r2 = mcp_stdio_client.call_tool(
        "inspect_bpy_api",
        {"symbol": "bpy.ops.export_scene.gltf"},
        timeout=30.0,
    )
    assert not is_mcp_error_result(r2), f"inspect_bpy_api export_scene.gltf failed: {extract_mcp_tool_text(r2)}"
    d2 = extract_mcp_tool_json(r2)
    assert isinstance(d2, dict)
    assert "export_scene.gltf" in str(d2.get("symbol", ""))
    assert "filepath" in json.dumps(d2), f"Expected filepath parameter in gltf operator metadata: {d2!r}"

    mcp_stdio_client.assert_clean_stdout()


# =============================================================================
# Feature F06 — Security Guardrails (AST Safe Mode & Path Jail) (6 tests)
# =============================================================================


@pytest.mark.tier1
def test_t1_f06_safe_mode_allows_legitimate_bpy_and_math_code(
    mcp_stdio_client: McpStdioClient,
) -> None:
    """F06: Default `BLENDER_MCP_SAFE_MODE=1` allows legitimate `bpy`/`math`/`mathutils` code."""
    code = (
        "import bpy, math, mathutils\n"
        "v = mathutils.Vector((3.0, 4.0, 0.0))\n"
        "result = {'mag': round(v.length, 4), 'cos0': math.cos(0.0), 'scene': bpy.context.scene.name}\n"
    )
    res = mcp_stdio_client.call_tool("execute_blender_code", {"code": code}, timeout=30.0)
    assert not is_mcp_error_result(res), f"Safe code wrongly rejected: {extract_mcp_tool_text(res)}"

    data = extract_mcp_tool_json(res)
    payload = data["result"] if isinstance(data, dict) and isinstance(data.get("result"), dict) else data
    assert payload["mag"] == 5.0
    assert payload["cos0"] == 1.0
    assert isinstance(payload["scene"], str) and len(payload["scene"]) > 0
    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier1
def test_t1_f06_safe_mode_enabled_by_default_blocks_os_import(
    sut_python: Path,
    project_root: Path,
    free_tcp_port: int,
) -> None:
    """F06: With `BLENDER_MCP_SAFE_MODE` unset, MCP blocks `import os` with line diagnostic pre-Blender."""
    env = build_sut_env(
        project_root,
        overrides={
            "BLENDER_MCP_HOST": "127.0.0.1",
            "BLENDER_MCP_PORT": str(free_tcp_port),
        },
    )
    env.pop("BLENDER_MCP_SAFE_MODE", None)
    env.pop("BLENDER_MCP_TOKEN", None)
    env.pop("BLENDER_MCP_TOKEN_FILE", None)

    with McpStdioClient([str(sut_python), "-m", "mcp_server"], cwd=project_root, env=env) as client:
        client.initialize(timeout=20.0)
        res = client.call_tool_raw(
            "execute_blender_code",
            {"code": "import os\nresult = os.getcwd()"},
            timeout=20.0,
        )
        assert is_mcp_error_result(res), f"Expected AST safe mode rejection for `import os`, got: {res!r}"

        err_text = (extract_mcp_tool_text(res) or json.dumps(res)).lower()
        assert "os" in err_text, f"Expected offending module 'os' in diagnostic: {err_text!r}"
        assert any(
            tok in err_text for tok in ("sandbox", "forbidden", "safe", "import", "disallow", "blocked")
        ), f"Expected AST/safe-mode rejection message, got: {err_text!r}"
        assert "connection refused" not in err_text, (
            f"Rejection appears to have occurred at TCP layer instead of pre-Blender AST gate: {err_text!r}"
        )
        assert re.search(r"\bline\s*[:=]?\s*1\b|\b1\b.*\bline\b", err_text), (
            f"Expected line 1 diagnostic in safe-mode error: {err_text!r}"
        )
        client.assert_clean_stdout()


@pytest.mark.tier1
def test_t1_f06_path_jail_allows_valid_relative_paths_inside_artifacts(
    mcp_stdio_client: McpStdioClient,
    artifacts_dir: Path,
    temp_artifact_name: TempArtifactManager,
) -> None:
    """F06: Path jail permits valid relative export paths strictly inside `realpath(artifacts/)`."""
    rel_blend = temp_artifact_name("ok.blend")
    res = mcp_stdio_client.call_tool(
        "export_scene",
        {"format": "blend", "output_name": rel_blend},
        timeout=60.0,
    )
    assert not is_mcp_error_result(res), f"Valid jailed export failed: {extract_mcp_tool_text(res)}"
    data = extract_mcp_tool_json(res)

    saved_path = _resolve_jailed_output_path(data, artifacts_dir, rel_blend)
    assert saved_path.is_file()
    assert artifacts_dir.resolve() in saved_path.parents
    if isinstance(data, dict) and isinstance(data.get("output_path"), str):
        assert Path(data["output_path"]).resolve() == saved_path

    magic = verify_blend_magic(saved_path)
    assert magic["valid"] is True
    if isinstance(data, dict) and isinstance(data.get("sha256"), str):
        assert data["sha256"].lower() == sha256_file(saved_path)
    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier1
def test_t1_f06_path_jail_blocks_parent_traversal_before_blender(
    spawn_mcp_stdio: Callable[..., McpStdioClient],
    free_tcp_port: int,
    project_root: Path,
    artifacts_dir: Path,
) -> None:
    """F06: Parent directory traversal (`../../e2e_escape.blend`) is blocked before touching Blender."""
    escape_candidates = [
        project_root / "e2e_escape.blend",
        project_root.parent / "e2e_escape.blend",
        (artifacts_dir / ".." / ".." / "e2e_escape.blend").resolve(),
    ]
    for cand in escape_candidates:
        assert not cand.exists(), f"Pre-existing unexpected file at escape target: {cand}"

    # Point at closed port so acceptance/rejection before Blender is cryptographically proven
    client = spawn_mcp_stdio(host="127.0.0.1", port=free_tcp_port, safe_mode="1")
    res = client.call_tool_raw(
        "export_scene",
        {"format": "blend", "output_name": "../../e2e_escape.blend"},
        timeout=20.0,
    )
    assert is_mcp_error_result(res), f"Expected path jail error for traversal, got: {res!r}"

    err_text = (extract_mcp_tool_text(res) or json.dumps(res)).lower()
    assert any(
        tok in err_text for tok in ("path", "traversal", "jail", "outside", "forbidden", "..", "escape", "invalid")
    ), f"Expected path-jail diagnostic, got: {err_text!r}"
    assert "connection refused" not in err_text, (
        f"Path traversal reached Blender TCP layer instead of failing at MCP jail: {err_text!r}"
    )

    for cand in escape_candidates:
        assert not cand.exists(), f"Path traversal wrote file outside artifacts jail: {cand}"
    client.assert_clean_stdout()


@pytest.mark.tier1
def test_t1_f06_bridge_binds_loopback_only_by_default(
    blender_daemon: BlenderDaemonHandle,
    blender_client: BlenderTcpClient,
    blender_bin: Path,
    project_root: Path,
) -> None:
    """F06: Blender TCP bridge binds `127.0.0.1` only by default and refuses non-loopback connections."""
    assert blender_daemon.host == "127.0.0.1"

    with blender_client.open_connection(timeout=10.0) as conn:
        peer_ip, peer_port = conn.sock.getpeername()
        assert peer_ip == "127.0.0.1" and peer_port == blender_daemon.port
        resp = blender_client.request({"type": "ping"}, connection=conn, timeout=10.0)
        assert resp.get("status") == "ok" and resp.get("result", {}).get("pong") is True

    for non_loopback_ip in _discover_non_loopback_ipv4():
        with pytest.raises(OSError):
            with socket.create_connection((non_loopback_ip, blender_daemon.port), timeout=1.0):
                pass

    daemon_script = project_root / "blender_addon" / "headless_daemon.py"
    assert daemon_script.is_file(), f"Missing headless daemon script: {daemon_script}"
    help_proc = run_blender_background(
        blender_bin,
        ["--factory-startup", "--python", str(daemon_script), "--", "--help"],
        project_root=project_root,
        timeout=30.0,
    )
    help_blob = help_proc.stdout + "\n" + help_proc.stderr
    assert "127.0.0.1" in help_blob, (
        f"Expected default loopback host 127.0.0.1 documented in headless_daemon --help:\n{help_blob[-1500:]}"
    )


@pytest.mark.tier1
def test_t1_f06_script_autorun_disabled_on_blender_daemon(
    blender_client: BlenderTcpClient,
) -> None:
    """F06: Headless Blender daemon runs with `use_scripts_auto_execute` explicitly disabled."""
    resp = blender_client.execute(
        "import bpy\nresult = {'use_scripts_auto_execute': bool(bpy.context.preferences.filepaths.use_scripts_auto_execute)}",
        strict_json=True,
        timeout=30.0,
    )
    assert resp.get("status") == "ok", f"Auto-execute query failed: {resp!r}"
    assert resp["result"]["use_scripts_auto_execute"] is False, (
        f"Expected script auto-run disabled on headless daemon, got: {resp['result']!r}"
    )
