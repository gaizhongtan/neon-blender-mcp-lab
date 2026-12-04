"""Tier 2 opaque-box E2E tests: Runtime, Bridge, CLI Fallback, MCP & Security (F01-F06).

Module 2A covers boundary, edge, negative, fault-recovery, and adversarial security
tests for:
  - F01: Blender 5.2.5 LTS & FFmpeg Linux Runtime Bootstrap (6 tests)
  - F02: Dual-Mode Blender 5.2 Bridge Extension (NUL-delimited TCP) (6 tests)
  - F03: Ephemeral Headless CLI Subprocess Fallback (6 tests)
  - F04: MCP Server Dual Transport (stdio + Streamable HTTP) (6 tests)
  - F05: MCP Tools, Resources, Prompts & Live bpy Introspection (6 tests)
  - F06: Security Guardrails (AST Safe Mode, WeakSandboxForLLM & Path Jail) (6 tests)

STRICT INVARIANTS:
  - Top-level imports strictly Python 3.12 stdlib + `pytest` + relative `.helpers`.
  - Zero internal SUT imports (`blender_addon`, `mcp_server`, `scene_builder`, `workbench_api`).
  - Zero mocks/stubs and zero vacuous test skips or expected-failure markers.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from .helpers import (
    AST_BYPASS_VECTORS,
    BRIDGE_ERROR_CODES,
    BRIDGE_MAX_FRAME_BYTES,
    MCP_PROMPT_NAMES,
    MCP_TOOL_NAMES,
    BlenderDaemonHandle,
    BlenderTcpClient,
    McpHttpServerHandle,
    McpStdioClient,
    ProtocolError,
    SubprocessStartError,
    TempArtifactManager,
    WorkbenchClient,
    attach_bridge_auth,
    extract_mcp_tool_json,
    extract_mcp_tool_text,
    is_mcp_error_result,
    run_blender_background,
    run_subprocess_capture,
    verify_blend_magic,
)

# =============================================================================
# Local Helper Functions (Opaque-Box)
# =============================================================================

_SENTINEL = "E2E_T2_JSON::"


def _extract_sentinel_json(
    stdout: str,
    stderr: str = "",
    sentinel: str = _SENTINEL,
) -> dict[str, Any]:
    """Parse the last JSON line prefixed by `sentinel` from Blender stdout."""
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith(sentinel):
            payload_str = stripped[len(sentinel) :].strip()
            parsed = json.loads(payload_str)
            assert isinstance(parsed, dict), f"Expected JSON object after {sentinel}, got {parsed!r}"
            return parsed
    pytest.fail(
        f"Expected sentinel {sentinel!r} in Blender stdout.\n"
        f"stdout:\n{stdout[-2000:]}\n"
        f"stderr:\n{stderr[-2000:]}",
        pytrace=False,
    )


def _mcp_error_text(resp: Mapping[str, Any]) -> str:
    """Extract diagnostic error text from either CallToolResult or JSON-RPC error."""
    txt = extract_mcp_tool_text(resp)
    if txt.strip():
        return txt.strip()
    err = resp.get("error")
    if isinstance(err, Mapping):
        parts = [str(err.get("message", "")), str(err.get("data", ""))]
        joined = " ".join(p for p in parts if p).strip()
        if joined:
            return joined
    nested = resp.get("result")
    if isinstance(nested, Mapping):
        nested_txt = extract_mcp_tool_text(nested)
        if nested_txt.strip():
            return nested_txt.strip()
    return str(resp)


def _assert_daemon_recovers(client: BlenderTcpClient) -> None:
    """Confirm the NUL-TCP Blender daemon still serves healthy ping responses."""
    resp = client.ping(timeout=10.0)
    assert resp.get("status") == "ok", f"Daemon failed recovery ping: {resp!r}"
    result = resp.get("result")
    assert isinstance(result, dict) and result.get("pong") is True, (
        f"Daemon ping payload invalid after fault: {resp!r}"
    )


def _assert_http_mcp_healthy(server: McpHttpServerHandle) -> None:
    """Confirm the Streamable HTTP /mcp server still accepts valid localhost initialize."""
    client = server.new_client(timeout=10.0)
    try:
        resp = client.initialize(send_initialized=False, timeout=10.0)
        assert resp.status == 200, (
            f"Streamable HTTP /mcp unhealthy after negative probe: "
            f"status={resp.status}, body={resp.raw_body[:512]!r}"
        )
        assert isinstance(resp.json_rpc, dict) and "result" in resp.json_rpc, (
            f"Expected JSON-RPC initialize result from /mcp, got: {resp!r}"
        )
    finally:
        try:
            client.delete_session(timeout=5.0)
        except (OSError, http.client.HTTPException, ProtocolError):
            pass


def _extract_scene_object_names(scene_payload: Any) -> set[str]:
    """Extract object names from get_scene_info across valid response layouts."""
    if not isinstance(scene_payload, Mapping):
        return set()
    target: Mapping[str, Any] = scene_payload
    if isinstance(target.get("result"), Mapping) and "objects" not in target:
        target = target["result"]
    objs = target.get("objects")
    names: set[str] = set()
    if isinstance(objs, list):
        for item in objs:
            if isinstance(item, str):
                names.add(item)
            elif isinstance(item, Mapping) and isinstance(item.get("name"), str):
                names.add(item["name"])
    elif isinstance(objs, Mapping):
        names.update(str(k) for k in objs.keys())
    return names


# =============================================================================
# Feature F01: Blender 5.2.5 LTS & FFmpeg Linux Runtime Bootstrap (6 Tests)
# =============================================================================


@pytest.mark.tier2
def test_t2_f01_blender_nonexistent_blend_file_returns_nonzero_or_error(
    blender_bin: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    """Feature: F01 — Opening a nonexistent .blend path reports an error or exits non-zero."""
    missing = tmp_path / "does_not_exist_e2e.blend"
    assert not missing.exists()

    proc = run_blender_background(
        blender_bin,
        [
            "--factory-startup",
            str(missing),
            "--python-expr",
            (
                "import bpy, json; "
                f"print({_SENTINEL!r} + json.dumps({{'filepath': bpy.data.filepath}}))"
            ),
        ],
        project_root=project_root,
        timeout=30.0,
    )
    combined = f"{proc.stdout}\n{proc.stderr}".lower()
    assert proc.returncode != 0 or any(
        tok in combined
        for tok in (
            "cannot read",
            "no such file",
            "error",
            "failed",
            "unable to open",
            "doesn't exist",
        )
    ), (
        f"Expected error diagnostic or non-zero exit for nonexistent .blend {missing}.\n"
        f"rc={proc.returncode}\nstdout={proc.stdout[-1000:]}\nstderr={proc.stderr[-1000:]}"
    )
    assert not missing.exists(), "Opening a nonexistent .blend must not create it"
    if proc.returncode == 0 and _SENTINEL in proc.stdout:
        data = _extract_sentinel_json(proc.stdout, proc.stderr)
        assert data["filepath"] == "", (
            f"Blender reported loaded filepath {data['filepath']!r} for nonexistent file"
        )


@pytest.mark.tier2
def test_t2_f01_blender_invalid_python_syntax_exits_nonzero(
    blender_bin: Path,
    project_root: Path,
) -> None:
    """Feature: F01 — Invalid Python syntax with --python-exit-code 1 exits non-zero with SyntaxError."""
    proc = run_blender_background(
        blender_bin,
        [
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python-expr",
            "def broken(:\n    pass",
        ],
        project_root=project_root,
        timeout=30.0,
    )
    assert proc.returncode != 0, (
        f"Expected non-zero exit for invalid Python syntax.\n"
        f"stdout={proc.stdout[-1000:]}\nstderr={proc.stderr[-1000:]}"
    )
    combined = f"{proc.stdout}\n{proc.stderr}"
    assert "SyntaxError" in combined, f"Expected SyntaxError in Blender output: {combined[-1000:]}"


@pytest.mark.tier2
def test_t2_f01_blender_5x_rejects_legacy_eevee_next_enum(
    blender_bin: Path,
    project_root: Path,
) -> None:
    """Feature: F01 — Blender 5.2 rejects legacy BLENDER_EEVEE_NEXT enum (replaced by BLENDER_EEVEE)."""
    expr = (
        "import bpy, json\n"
        "scene = bpy.context.scene\n"
        "enums = [item.identifier for item in scene.render.bl_rna.properties['engine'].enum_items]\n"
        "err_type = None\n"
        "err_msg = ''\n"
        "try:\n"
        "    scene.render.engine = 'BLENDER_EEVEE_NEXT'\n"
        "except Exception as exc:\n"
        "    err_type = type(exc).__name__\n"
        "    err_msg = str(exc)\n"
        f"print({_SENTINEL!r} + json.dumps({{'enums': enums, 'err_type': err_type, 'err_msg': err_msg}}))\n"
    )
    proc = run_blender_background(
        blender_bin,
        ["--factory-startup", "--python-exit-code", "1", "--python-expr", expr],
        project_root=project_root,
        timeout=30.0,
    )
    assert proc.returncode == 0, f"Probe script failed: stderr={proc.stderr[-1000:]}"
    data = _extract_sentinel_json(proc.stdout, proc.stderr)
    assert "BLENDER_EEVEE" in data["enums"], f"Expected BLENDER_EEVEE in {data['enums']}"
    assert "BLENDER_EEVEE_NEXT" not in data["enums"], (
        f"Legacy BLENDER_EEVEE_NEXT must not be valid in Blender 5.2: {data['enums']}"
    )
    assert data["err_type"] == "TypeError", f"Expected TypeError, got {data!r}"
    assert "BLENDER_EEVEE_NEXT" in data["err_msg"] or "not found" in data["err_msg"].lower()


@pytest.mark.tier2
def test_t2_f01_blender_5x_rejects_unprefixed_agx_look_name(
    blender_bin: Path,
    project_root: Path,
) -> None:
    """Feature: F01 — Blender 5.2 rejects unprefixed 'Punchy' AgX look and accepts 'AgX - Punchy'."""
    expr = (
        "import bpy, json\n"
        "vs = bpy.context.scene.view_settings\n"
        "vs.view_transform = 'AgX'\n"
        "err_type = None\n"
        "err_msg = ''\n"
        "try:\n"
        "    vs.look = 'Punchy'\n"
        "except Exception as exc:\n"
        "    err_type = type(exc).__name__\n"
        "    err_msg = str(exc)\n"
        "vs.look = 'AgX - Punchy'\n"
        f"print({_SENTINEL!r} + json.dumps({{"
        "'view_transform': vs.view_transform, "
        "'err_type': err_type, "
        "'err_msg': err_msg, "
        "'active_look': vs.look"
        "}))\n"
    )
    proc = run_blender_background(
        blender_bin,
        ["--factory-startup", "--python-exit-code", "1", "--python-expr", expr],
        project_root=project_root,
        timeout=30.0,
    )
    assert proc.returncode == 0, f"AgX probe failed: stderr={proc.stderr[-1000:]}"
    data = _extract_sentinel_json(proc.stdout, proc.stderr)
    assert data["view_transform"] == "AgX"
    assert data["err_type"] == "TypeError", f"Expected TypeError on unprefixed 'Punchy', got {data!r}"
    # Blender 5.2 dynamic OCIO look enums list valid prefixed choices in the TypeError message.
    assert "'AgX - Punchy'" in data["err_msg"], (
        f"Expected prefixed 'AgX - Punchy' in Blender 5.2 dynamic look enum error: {data['err_msg']!r}"
    )
    assert "'Punchy'" not in data["err_msg"], (
        f"Unprefixed 'Punchy' should not appear as a valid dynamic look choice: {data['err_msg']!r}"
    )
    assert data["active_look"] == "AgX - Punchy"


@pytest.mark.tier2
def test_t2_f01_ffmpeg_missing_input_fails_gracefully(
    ffmpeg_bin: Path,
    ffprobe_bin: Path,
    tmp_path: Path,
) -> None:
    """Feature: F01 — ffmpeg and ffprobe fail gracefully with non-zero exit on missing input."""
    missing = tmp_path / "missing_e2e_clip.mp4"
    assert not missing.exists()

    ff = run_subprocess_capture(
        [str(ffmpeg_bin), "-v", "error", "-i", str(missing), "-f", "null", "-"],
        timeout=20.0,
    )
    fp = run_subprocess_capture(
        [str(ffprobe_bin), "-v", "error", str(missing)],
        timeout=20.0,
    )
    assert ff.returncode > 0, f"Expected graceful positive error exit from ffmpeg, got {ff.returncode}"
    assert any(
        tok in (ff.stderr or "").lower()
        for tok in ("no such file", "error", missing.name.lower())
    ), f"Unexpected ffmpeg stderr: {ff.stderr!r}"
    assert fp.returncode > 0, f"Expected graceful positive error exit from ffprobe, got {fp.returncode}"
    assert (fp.stderr or "").strip() != "", "Expected diagnostic error on ffprobe stderr"


@pytest.mark.tier2
def test_t2_f01_blender_background_mode_does_not_fire_app_timers(
    blender_bin: Path,
    project_root: Path,
) -> None:
    """Feature: F01 — bpy.app.timers callbacks never fire in blender --background mode."""
    expr = (
        "import bpy, json, time\n"
        "fired = [0]\n"
        "def _cb():\n"
        "    fired[0] += 1\n"
        "    return None\n"
        "bpy.app.timers.register(_cb, first_interval=0.01)\n"
        "registered = bpy.app.timers.is_registered(_cb)\n"
        "time.sleep(0.4)\n"
        "still_registered = bpy.app.timers.is_registered(_cb)\n"
        "if still_registered:\n"
        "    bpy.app.timers.unregister(_cb)\n"
        f"print({_SENTINEL!r} + json.dumps({{"
        "'background': bool(bpy.app.background), "
        "'registered': bool(registered), "
        "'still_registered': bool(still_registered), "
        "'fired_count': fired[0]"
        "}))\n"
    )
    proc = run_blender_background(
        blender_bin,
        ["--factory-startup", "--python-exit-code", "1", "--python-expr", expr],
        project_root=project_root,
        timeout=30.0,
    )
    assert proc.returncode == 0, f"Timer probe failed: stderr={proc.stderr[-1000:]}"
    data = _extract_sentinel_json(proc.stdout, proc.stderr)
    assert data["background"] is True
    assert data["registered"] is True
    assert data["still_registered"] is True
    assert data["fired_count"] == 0, f"bpy.app.timers unexpectedly fired in --background: {data!r}"


# =============================================================================
# Feature F02: Dual-Mode Blender 5.2 Bridge Extension (NUL-TCP) (6 Tests)
# =============================================================================


@pytest.mark.tier2
def test_t2_f02_malformed_json_returns_invalid_json_error_and_recovers(
    blender_client: BlenderTcpClient,
) -> None:
    """Feature: F02 — Malformed JSON over NUL TCP returns INVALID_JSON error and daemon recovers."""
    raw, closed = blender_client.send_malformed(b"{not-valid-json\x00", timeout=10.0)
    assert raw, f"Expected structured INVALID_JSON response frame, got empty (closed={closed})"
    resp = json.loads(raw.decode("utf-8"))
    assert resp.get("status") == "error", f"Expected error status, got {resp!r}"
    assert resp.get("error_code") == "INVALID_JSON", f"Expected INVALID_JSON, got {resp!r}"
    assert str(resp.get("message", "")).strip(), f"Expected diagnostic message in {resp!r}"

    raw_arr, closed_arr = blender_client.send_malformed(b"[1, 2, 3]\x00", timeout=10.0)
    if raw_arr:
        arr_resp = json.loads(raw_arr.decode("utf-8"))
        assert arr_resp.get("status") == "error", f"Expected error for JSON array frame: {arr_resp!r}"
        assert arr_resp.get("error_code") in BRIDGE_ERROR_CODES, (
            f"Unexpected error_code for JSON array frame: {arr_resp!r}"
        )
    else:
        assert closed_arr is True, "Non-object JSON frame must either return error or close socket"

    _assert_daemon_recovers(blender_client)


@pytest.mark.tier2
def test_t2_f02_empty_nul_frame_returns_error_and_recovers(
    blender_client: BlenderTcpClient,
) -> None:
    """Feature: F02 — Empty and whitespace-only NUL frames return error or close cleanly and daemon recovers."""
    for label, payload in (("empty_nul", b"\x00"), ("whitespace_nul", b"   \t\n\x00")):
        raw, closed = blender_client.send_malformed(payload, timeout=10.0)
        if raw:
            resp = json.loads(raw.decode("utf-8"))
            assert resp.get("status") == "error", f"{label}: expected error status, got {resp!r}"
            assert resp.get("error_code") in BRIDGE_ERROR_CODES, (
                f"{label}: unexpected error_code in {resp!r}"
            )
        else:
            assert closed is True, f"{label}: expected either error frame or clean peer close"

    _assert_daemon_recovers(blender_client)


@pytest.mark.tier2
def test_t2_f02_missing_nul_terminator_eof_and_timeout_recovery(
    blender_client: BlenderTcpClient,
) -> None:
    """Feature: F02 — Missing NUL terminator triggers clean handling on EOF and 10s server read timeout with recovery."""
    # Sub-case A: Half-closed EOF without trailing NUL byte.
    raw_eof, closed_eof = blender_client.send_malformed(
        b'{"type":"ping"}',
        timeout=5.0,
        shutdown_write=True,
    )
    if raw_eof:
        resp_eof = json.loads(raw_eof.decode("utf-8"))
        assert resp_eof.get("status") == "error", f"EOF without NUL returned non-error: {resp_eof!r}"
        assert resp_eof.get("error_code") in BRIDGE_ERROR_CODES
    else:
        assert closed_eof is True, "Server did not close connection after EOF without NUL"

    _assert_daemon_recovers(blender_client)

    # Sub-case B: Stalled socket without NUL must be evicted by server ~10s read timeout.
    t0 = time.monotonic()
    raw_to, closed_to = blender_client.send_malformed(
        b'{"type":"ping"}',
        timeout=15.0,
        shutdown_write=False,
    )
    elapsed = time.monotonic() - t0
    if raw_to:
        resp_to = json.loads(raw_to.decode("utf-8"))
        assert resp_to.get("status") == "error", f"Stalled socket returned non-error: {resp_to!r}"
        assert resp_to.get("error_code") in BRIDGE_ERROR_CODES
    else:
        assert closed_to is True, f"Server failed to evict stalled client within {elapsed:.2f}s"
    assert elapsed < 14.8, (
        f"Stalled client hit our 15s test deadline ({elapsed:.2f}s) instead of server 10s timeout"
    )

    _assert_daemon_recovers(blender_client)


@pytest.mark.tier2
def test_t2_f02_oversized_frame_gt_10mib_rejected_and_daemon_survives(
    blender_client: BlenderTcpClient,
) -> None:
    """Feature: F02 — Frame exceeding 10 MiB (BRIDGE_MAX_FRAME_BYTES) is rejected and daemon survives."""
    oversized = (
        b'{"type":"execute","code":"'
        + (b"A" * (BRIDGE_MAX_FRAME_BYTES + 4096))
        + b'"}\x00'
    )
    assert len(oversized) > BRIDGE_MAX_FRAME_BYTES

    raw, closed = blender_client.send_malformed(
        oversized,
        timeout=15.0,
        chunk_size=65536,
    )
    if raw:
        resp = json.loads(raw.decode("utf-8"))
        assert resp.get("status") == "error", f"Expected error for >10 MiB frame, got {resp!r}"
        assert resp.get("error_code") == "REQUEST_TOO_LARGE", (
            f"Expected REQUEST_TOO_LARGE, got {resp!r}"
        )
    else:
        assert closed is True, "Server must either return REQUEST_TOO_LARGE or close socket"

    _assert_daemon_recovers(blender_client)


@pytest.mark.tier2
def test_t2_f02_unknown_command_and_missing_type_return_structured_error(
    blender_client: BlenderTcpClient,
) -> None:
    """Feature: F02 — Unknown command, missing type, and unknown request type return structured bridge errors."""
    r_cmd = blender_client.command("nonexistent_e2e_cmd_xyz", {}, timeout=10.0)
    assert r_cmd.get("status") == "error", f"Expected error for unknown command: {r_cmd!r}"
    assert r_cmd.get("error_code") == "UNKNOWN_COMMAND", f"Expected UNKNOWN_COMMAND: {r_cmd!r}"
    assert str(r_cmd.get("message", "")).strip()

    r_missing = blender_client.request({"command": "get_scene_info"}, timeout=10.0)
    assert r_missing.get("status") == "error", f"Expected error for missing type: {r_missing!r}"
    assert r_missing.get("error_code") in BRIDGE_ERROR_CODES
    assert str(r_missing.get("message", "")).strip()

    r_badtype = blender_client.request({"type": "totally_unknown_type_xyz"}, timeout=10.0)
    assert r_badtype.get("status") == "error", f"Expected error for unknown type: {r_badtype!r}"
    assert r_badtype.get("error_code") in BRIDGE_ERROR_CODES
    assert str(r_badtype.get("message", "")).strip()

    _assert_daemon_recovers(blender_client)


@pytest.mark.tier2
def test_t2_f02_hmac_missing_wrong_tampered_auth_rejected(
    spawn_blender_daemon: Callable[..., BlenderDaemonHandle],
    tmp_path: Path,
) -> None:
    """Feature: F02 — Authenticated bridge rejects missing, wrong-secret, tampered-payload, and tampered-HMAC requests."""
    secret = "e2e-hmac-secret-2026"
    token_file = tmp_path / "bridge_token.secret"
    token_file.write_text(secret, encoding="utf-8")
    os.chmod(token_file, 0o600)

    daemon = spawn_blender_daemon(token_file=token_file)
    unauth = BlenderTcpClient(daemon.host, daemon.port, token=None, timeout=10.0)

    tampered_payload = attach_bridge_auth({"type": "ping"}, secret)
    tampered_payload["tampered"] = True

    tampered_hmac = attach_bridge_auth({"type": "ping"}, secret)
    orig_hmac = str(tampered_hmac["auth"]["hmac"])
    tampered_hmac["auth"]["hmac"] = ("0" if orig_hmac[0] != "0" else "1") + orig_hmac[1:]

    bad_cases: list[tuple[str, dict[str, Any]]] = [
        ("missing_auth", {"type": "ping"}),
        ("wrong_secret", attach_bridge_auth({"type": "ping"}, "wrong-secret-token")),
        ("tampered_payload", tampered_payload),
        ("tampered_hmac", tampered_hmac),
    ]

    for label, payload in bad_cases:
        try:
            resp = unauth.request(payload, auto_auth=False, timeout=10.0)
        except (ProtocolError, ConnectionResetError, BrokenPipeError):
            # Clean immediate disconnect on failed auth is acceptable.
            continue
        assert resp.get("status") == "error", f"{label}: unauthenticated request succeeded: {resp!r}"
        assert resp.get("error_code") == "AUTH_FAILED", (
            f"{label}: expected AUTH_FAILED, got {resp!r}"
        )

    _assert_daemon_recovers(daemon.new_client(timeout=10.0))


# =============================================================================
# Feature F03: Ephemeral Headless CLI Subprocess Fallback (6 Tests)
# =============================================================================


@pytest.mark.tier2
def test_t2_f03_cli_nonzero_python_exception_captured_cleanly(
    blender_bin: Path,
    project_root: Path,
) -> None:
    """Feature: F03 — Unhandled Python exception in headless Blender CLI returns non-zero with captured stdout/stderr."""
    proc = run_blender_background(
        blender_bin,
        [
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python-expr",
            "print('E2E_BEFORE_EXC')\nraise RuntimeError('E2E_CLI_BOOM_42')",
        ],
        project_root=project_root,
        timeout=30.0,
    )
    assert proc.returncode != 0, "Expected non-zero exit on unhandled RuntimeError"
    assert "E2E_BEFORE_EXC" in proc.stdout, f"Missing stdout marker: {proc.stdout!r}"
    assert "RuntimeError" in proc.stderr, f"Missing RuntimeError in stderr: {proc.stderr!r}"
    assert "E2E_CLI_BOOM_42" in proc.stderr, f"Missing exception text in stderr: {proc.stderr!r}"


@pytest.mark.tier2
def test_t2_f03_cli_strict_timeout_kills_runaway_process(
    blender_bin: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    """Feature: F03 — Strict timeout kills runaway headless Blender CLI process cleanly without orphans."""
    pid_file = tmp_path / "runaway_blender.pid"
    expr = (
        "import os, time\n"
        f"with open({str(pid_file)!r}, 'w', encoding='utf-8') as fh:\n"
        "    fh.write(str(os.getpid()))\n"
        "    fh.flush()\n"
        "time.sleep(60)\n"
    )
    t0 = time.monotonic()
    with pytest.raises(SubprocessStartError) as exc_info:
        run_blender_background(
            blender_bin,
            ["--factory-startup", "--python-expr", expr],
            project_root=project_root,
            timeout=4.0,
        )
    elapsed = time.monotonic() - t0

    assert "timed out" in str(exc_info.value).lower(), f"Unexpected timeout message: {exc_info.value}"
    assert elapsed < 12.0, f"Runaway Blender process took too long to terminate: {elapsed:.2f}s"
    if pid_file.is_file():
        pid_text = pid_file.read_text(encoding="utf-8").strip()
        if pid_text.isdigit():
            pid = int(pid_text)
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)


@pytest.mark.tier2
def test_t2_f03_cli_large_stdout_output_capped_or_bounded(
    blender_bin: Path,
    project_root: Path,
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F03 — Large >256 KiB stdout output in headless Blender CLI and MCP execution completes without pipe deadlock or unbounded overflow."""
    proc = run_blender_background(
        blender_bin,
        [
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python-expr",
            "print('X' * 262144)\nprint('E2E_LARGE_DONE')",
        ],
        project_root=project_root,
        timeout=30.0,
    )
    assert proc.returncode == 0, f"Large-stdout Blender CLI failed: stderr={proc.stderr[-1000:]}"
    assert "E2E_LARGE_DONE" in proc.stdout
    assert len(proc.stdout) >= 262144

    resp = mcp_stdio_client.call_tool_raw(
        "execute_blender_code",
        {"code": "print('Y' * 262144)\nresult = {'done': True}"},
        timeout=30.0,
    )
    assert not is_mcp_error_result(resp), f"MCP large stdout failed: {_mcp_error_text(resp)}"
    text = extract_mcp_tool_text(resp)
    assert len(text.encode("utf-8")) <= BRIDGE_MAX_FRAME_BYTES
    payload = extract_mcp_tool_json(resp)
    done_ok = isinstance(payload, Mapping) and (
        payload.get("done") is True
        or (isinstance(payload.get("result"), Mapping) and payload["result"].get("done") is True)
    )
    assert done_ok, f"Expected result.done=True in MCP payload, got {payload!r}"
    captured_stdout = payload.get("stdout") if isinstance(payload, Mapping) else None
    if isinstance(captured_stdout, str):
        assert "Y" in captured_stdout or "truncat" in captured_stdout.lower(), (
            f"Captured MCP stdout unexpectedly lost 256 KiB payload without truncation marker: {captured_stdout[:200]!r}"
        )
        assert len(captured_stdout.encode("utf-8")) <= 262_144 + 4096, (
            f"Captured MCP stdout exceeded emitted payload + overhead: {len(captured_stdout.encode('utf-8'))} bytes"
        )
    pong = mcp_stdio_client.ping(timeout=10.0)
    assert "result" in pong and "error" not in pong, f"MCP stdio unhealthy after large stdout: {pong!r}"
    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier2
def test_t2_f03_cli_corrupt_blend_file_rejected_cleanly(
    blender_bin: Path,
    project_root: Path,
    tmp_path: Path,
) -> None:
    """Feature: F03 — Corrupt non-blend bytes fail verify_blend_magic and are rejected cleanly by headless Blender CLI."""
    corrupt = tmp_path / "corrupt_e2e.blend"
    corrupt.write_bytes(b"NOT_A_VALID_BLEND_HEADER_0123456789" * 16)

    magic = verify_blend_magic(corrupt)
    assert magic["valid"] is False
    assert magic["format"] == "unknown"

    proc = run_blender_background(
        blender_bin,
        [
            "--disable-autoexec",
            str(corrupt),
            "--python-expr",
            (
                "import bpy, json; "
                f"print({_SENTINEL!r} + json.dumps({{'filepath': bpy.data.filepath}}))"
            ),
        ],
        project_root=project_root,
        timeout=30.0,
    )
    assert proc.returncode >= 0, f"Blender crashed with signal {-proc.returncode} on corrupt .blend"
    combined = f"{proc.stdout}\n{proc.stderr}".lower()
    assert proc.returncode != 0 or any(
        tok in combined
        for tok in ("not a blend", "failed to read", "cannot read", "error", "incomplete")
    ), f"Expected error diagnostic on corrupt .blend.\nstdout={proc.stdout}\nstderr={proc.stderr}"
    if proc.returncode == 0 and _SENTINEL in proc.stdout:
        data = _extract_sentinel_json(proc.stdout, proc.stderr)
        assert data["filepath"] == "", (
            f"Blender unexpectedly loaded corrupt .blend filepath={data['filepath']!r}"
        )


@pytest.mark.tier2
def test_t2_f03_cli_does_not_block_on_stdin_read(
    blender_bin: Path,
    project_root: Path,
) -> None:
    """Feature: F03 — Headless Blender CLI runs with stdin=DEVNULL and never blocks on sys.stdin.read()."""
    t0 = time.monotonic()
    proc = run_blender_background(
        blender_bin,
        [
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python-expr",
            (
                "import sys, json; data = sys.stdin.read(); "
                f"print({_SENTINEL!r} + json.dumps({{'eof_len': len(data)}}))"
            ),
        ],
        project_root=project_root,
        timeout=15.0,
    )
    elapsed = time.monotonic() - t0
    assert proc.returncode == 0, f"stdin EOF probe failed: stderr={proc.stderr[-1000:]}"
    assert _extract_sentinel_json(proc.stdout, proc.stderr)["eof_len"] == 0
    assert elapsed < 14.0, f"Blender CLI appeared to stall on stdin ({elapsed:.2f}s)"


@pytest.mark.tier2
def test_t2_f03_cli_dead_bridge_port_reports_actionable_error(
    spawn_mcp_stdio: Callable[..., McpStdioClient],
    free_tcp_port: int,
) -> None:
    """Feature: F03 — MCP server pointed at an unreachable bridge port reports actionable diagnostics without crashing or polluting stdout."""
    client = spawn_mcp_stdio(
        host="127.0.0.1",
        port=free_tcp_port,
        safe_mode="1",
        auto_initialize=True,
    )
    health_raw = client.call_tool_raw("blender_health", {}, timeout=25.0)
    mut_raw = client.call_tool_raw(
        "create_or_update_object",
        {"name": "DeadPortProbe", "primitive": "CUBE", "location": [0.0, 0.0, 0.0]},
        timeout=25.0,
    )

    assert client.process.poll() is None, "MCP stdio server crashed on unreachable bridge port"
    pong = client.ping(timeout=10.0)
    assert "result" in pong, f"MCP server unresponsive after dead-port calls: {pong!r}"

    if not is_mcp_error_result(health_raw):
        h_json = extract_mcp_tool_json(health_raw)
        assert isinstance(h_json, Mapping), f"Unexpected blender_health payload: {h_json!r}"
        bridge_down = (
            h_json.get("connected") is False
            or h_json.get("bridge_connected") is False
            or h_json.get("daemon_connected") is False
            or str(h_json.get("mode", "")).lower() in ("cli", "fallback", "offline", "degraded")
            or str(h_json.get("status", "")).lower() in ("degraded", "cli_fallback", "disconnected")
        )
        assert bridge_down, f"blender_health falsely claimed live bridge on dead port {free_tcp_port}: {h_json!r}"
    else:
        assert _mcp_error_text(health_raw), "Expected diagnostic text in blender_health error"

    if is_mcp_error_result(mut_raw):
        diag = _mcp_error_text(mut_raw).lower()
        assert diag, "Expected non-empty diagnostic for unreachable bridge"
        assert any(
            tok in diag
            for tok in ("connect", "refused", "bridge", "daemon", "port", "unavailable", "blender", "failed", "error")
        ), f"Dead-port error lacks actionable diagnostic: {diag!r}"
    else:
        # SUT transparently fell back to CLI even for mutations; confirm dead bridge + missing binary errors cleanly.
        client2 = spawn_mcp_stdio(
            host="127.0.0.1",
            port=free_tcp_port,
            safe_mode="1",
            auto_initialize=True,
            extra_env={"BLENDER_BIN": "/nonexistent/blender_e2e_dead"},
        )
        fail_raw = client2.call_tool_raw("get_scene_info", {}, timeout=20.0)
        assert is_mcp_error_result(fail_raw), (
            f"Expected error when both bridge port and BLENDER_BIN are unavailable: {fail_raw!r}"
        )
        assert _mcp_error_text(fail_raw), "Expected actionable diagnostic when both bridge and CLI fail"
        client2.assert_clean_stdout()

    client.assert_clean_stdout()


# =============================================================================
# Feature F04: MCP Server Dual Transport (stdio + Streamable HTTP) (6 Tests)
# =============================================================================


@pytest.mark.tier2
def test_t2_f04_stdio_malformed_json_returns_parse_error_minus_32700(
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F04 — Malformed JSON on MCP stdio yields -32700 ParseError or is safely discarded by official mcp>=2.0 stdio transport with clean stdout and full session recovery."""
    # Send malformed JSON line followed by a pipelined ping probe so we validate
    # BOTH servers that emit JSON-RPC -32700 AND official mcp>=2.0 stdio_server()
    # (whose JSONRPCDispatcher drops unparseable lines cleanly without hanging).
    probe_id = 99901
    mcp_stdio_client.send_raw_line(b"{this is not valid json")
    mcp_stdio_client.send_raw_line(
        json.dumps({"jsonrpc": "2.0", "id": probe_id, "method": "ping"})
    )

    ping_reply: dict[str, Any] | None = None
    parse_errors: list[dict[str, Any]] = []
    for _ in range(10):
        msg = mcp_stdio_client.read_message(timeout=10.0)
        if msg.get("id") == probe_id:
            ping_reply = msg
            break
        if "error" in msg:
            parse_errors.append(msg)
        elif (
            isinstance(msg.get("method"), str)
            and msg["method"].strip()
            and "id" not in msg
            and "result" not in msg
        ):
            mcp_stdio_client.notifications.append(msg)
            continue
        else:
            pytest.fail(
                f"Unexpected non-error JSON-RPC message received after malformed JSON: {msg!r}"
            )

    for err_msg in parse_errors:
        assert "result" not in err_msg, (
            f"Malformed JSON error response illegally included 'result': {err_msg!r}"
        )
        assert err_msg.get("id") is None, (
            f"Expected null/omitted id on -32700 ParseError, got {err_msg!r}"
        )
        assert isinstance(err_msg.get("error"), dict), f"Malformed JSON error not an object: {err_msg!r}"
        assert err_msg["error"].get("code") == -32700, (
            f"Expected JSON-RPC -32700 ParseError for malformed JSON, got {err_msg!r}"
        )
        assert isinstance(err_msg["error"].get("message"), str) and err_msg["error"]["message"].strip()

    assert ping_reply is not None, "MCP stdio server failed to answer follow-up ping after malformed JSON"
    assert "result" in ping_reply and "error" not in ping_reply, (
        f"MCP stdio failed recovery ping after malformed JSON: {ping_reply!r}"
    )
    assert mcp_stdio_client.process.poll() is None, "MCP stdio process exited on malformed JSON"

    tools = mcp_stdio_client.list_tools(timeout=15.0)
    names = {t["name"] for t in tools if isinstance(t, Mapping) and "name" in t}
    assert set(MCP_TOOL_NAMES).issubset(names), "Canonical tools unavailable after malformed JSON recovery"
    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier2
def test_t2_f04_stdio_unknown_jsonrpc_method_returns_minus_32601(
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F04 — Unknown JSON-RPC method on MCP stdio returns -32601 MethodNotFound and recovers cleanly."""
    resp = mcp_stdio_client.request("e2e/totally_unknown_method", {"x": 1}, timeout=10.0)
    assert isinstance(resp.get("error"), dict), f"Expected JSON-RPC error object, got {resp!r}"
    assert resp["error"].get("code") == -32601, (
        f"Expected JSON-RPC -32601 MethodNotFound, got {resp!r}"
    )
    assert isinstance(resp["error"].get("message"), str) and resp["error"]["message"].strip()

    pong = mcp_stdio_client.ping(timeout=10.0)
    assert "result" in pong and "error" not in pong, f"MCP stdio failed recovery ping: {pong!r}"
    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier2
def test_t2_f04_streamable_http_evil_origin_returns_403(
    mcp_http_server: McpHttpServerHandle,
) -> None:
    """Feature: F04 — Streamable HTTP /mcp strictly rejects external/evil Origin headers with HTTP 403."""
    client = mcp_http_server.new_client(timeout=10.0)
    for bad_origin in (
        "https://evil.example.com",
        "http://attacker.invalid:8766",
        "http://192.168.1.99:8766",
        "null",
    ):
        resp = client.initialize(origin=bad_origin, send_initialized=False, timeout=10.0)
        assert resp.status == 403, (
            f"Origin {bad_origin!r} MUST be rejected with 403, got {resp.status} "
            f"(body={resp.raw_body[:256]!r})"
        )

    _assert_http_mcp_healthy(mcp_http_server)


@pytest.mark.tier2
def test_t2_f04_streamable_http_spoofed_localhost_prefix_origin_returns_403(
    mcp_http_server: McpHttpServerHandle,
) -> None:
    """Feature: F04 — Streamable HTTP /mcp rejects spoofed localhost-prefix Origin headers (DNS-rebinding defense) with HTTP 403."""
    client = mcp_http_server.new_client(timeout=10.0)
    for spoofed in (
        "http://localhost.evil.com",
        "http://127.0.0.1.evil.com",
        "https://localhost.attacker.example",
        "http://localhost.evil.com:8766",
        "http://127.0.0.1.attacker.invalid:80",
        "http://localhost@evil.com",
    ):
        resp = client.initialize(origin=spoofed, send_initialized=False, timeout=10.0)
        assert resp.status == 403, (
            f"Spoofed Origin {spoofed!r} MUST be rejected with 403, got {resp.status} "
            f"(body={resp.raw_body[:256]!r})"
        )

    _assert_http_mcp_healthy(mcp_http_server)


@pytest.mark.tier2
def test_t2_f04_streamable_http_malformed_json_body_returns_400(
    mcp_http_server: McpHttpServerHandle,
) -> None:
    """Feature: F04 — Streamable HTTP /mcp rejects malformed JSON body with HTTP 400 and stays healthy."""
    client = mcp_http_server.new_client(timeout=10.0)
    resp = client.post_raw(b"{not valid json!!!", session_id=None, timeout=10.0)
    assert resp.status == 400, (
        f"Expected HTTP 400 for malformed JSON body on /mcp, got {resp.status} "
        f"(body={resp.raw_body[:256]!r})"
    )
    if resp.json_rpc and "error" in resp.json_rpc:
        assert resp.json_rpc["error"].get("code") in (-32700, -32600)

    fresh_client = mcp_http_server.new_client(timeout=10.0)
    resp_empty = fresh_client.post_raw(b"", session_id=None, timeout=10.0)
    assert resp_empty.status in (400, 422), (
        f"Expected HTTP 400/422 for empty body on /mcp, got {resp_empty.status} "
        f"(body={resp_empty.raw_body[:256]!r})"
    )

    _assert_http_mcp_healthy(mcp_http_server)


@pytest.mark.tier2
def test_t2_f04_streamable_http_get_or_wrong_method_handled_cleanly(
    mcp_http_server: McpHttpServerHandle,
) -> None:
    """Feature: F04 — Non-POST methods (GET without SSE, PUT, PATCH) on /mcp are rejected cleanly without 5xx or hang."""
    http_cli = WorkbenchClient(mcp_http_server.host, mcp_http_server.port, timeout=5.0)
    valid_origin = f"http://{mcp_http_server.host}:{mcp_http_server.port}"

    get_resp = http_cli.get(
        mcp_http_server.path,
        headers={"Origin": valid_origin, "Accept": "application/json"},
        timeout=5.0,
    )
    put_resp = http_cli.request_raw(
        "PUT",
        mcp_http_server.path,
        json_body={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        headers={"Origin": valid_origin},
        timeout=5.0,
    )
    patch_resp = http_cli.patch(
        mcp_http_server.path,
        json_body={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        headers={"Origin": valid_origin},
        timeout=5.0,
    )

    assert get_resp.status in (400, 405, 406), (
        f"GET /mcp without SSE Accept returned unexpected status {get_resp.status}"
    )
    assert put_resp.status in (400, 405), f"PUT /mcp returned unexpected status {put_resp.status}"
    assert patch_resp.status in (400, 405), (
        f"PATCH /mcp returned unexpected status {patch_resp.status}"
    )

    _assert_http_mcp_healthy(mcp_http_server)


# =============================================================================
# Feature F05: MCP Tools, Resources, Prompts & Live bpy Introspection (6 Tests)
# =============================================================================


@pytest.mark.tier2
def test_t2_f05_unknown_tool_name_returns_error(
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F05 — Calling an unknown MCP tool name returns an error result without crashing the session."""
    resp = mcp_stdio_client.call_tool_raw("nonexistent_e2e_tool_xyz", {}, timeout=15.0)
    assert is_mcp_error_result(resp), f"Unknown tool call must return error, got {resp!r}"
    assert _mcp_error_text(resp), "Expected non-empty diagnostic for unknown tool"

    tools = mcp_stdio_client.list_tools(timeout=15.0)
    names = {t["name"] for t in tools if isinstance(t, Mapping) and "name" in t}
    assert set(MCP_TOOL_NAMES).issubset(names), f"Missing canonical tools after recovery: {names}"
    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier2
def test_t2_f05_unknown_resource_uri_returns_error(
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F05 — Reading an unknown blender:// resource URI returns an error."""
    r_bad = mcp_stdio_client.read_resource("blender://does/not/exist", timeout=15.0)
    assert is_mcp_error_result(r_bad), f"Unknown resource URI must return error, got {r_bad!r}"

    for uri in (
        "blender://object/E2E_NonExistent_Object_999",
        "blender://material/E2E_NonExistent_Material_999",
    ):
        r_missing = mcp_stdio_client.read_resource(uri, timeout=15.0)
        if not is_mcp_error_result(r_missing):
            # Some MCP SDK versions return JSON text inside resource contents for missing template entities.
            raw_str = json.dumps(r_missing).lower()
            assert any(
                tok in raw_str
                for tok in ("not found", "error", "missing", '"exists": false', '"found": false')
            ), f"Missing resource {uri!r} returned neither error nor not-found marker: {r_missing!r}"

    pong = mcp_stdio_client.ping(timeout=10.0)
    assert "result" in pong
    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier2
def test_t2_f05_unknown_prompt_name_returns_error(
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F05 — Getting an unknown MCP prompt name returns an error."""
    resp = mcp_stdio_client.get_prompt("nonexistent_e2e_prompt_xyz", timeout=15.0)
    assert is_mcp_error_result(resp), f"Unknown prompt name must return error, got {resp!r}"
    assert _mcp_error_text(resp), "Expected non-empty diagnostic for unknown prompt"

    prompts = mcp_stdio_client.list_prompts(timeout=15.0)
    names = {p["name"] for p in prompts if isinstance(p, Mapping) and "name" in p}
    assert set(MCP_PROMPT_NAMES).issubset(names), f"Missing canonical prompts after recovery: {names}"
    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier2
def test_t2_f05_get_object_info_missing_object_returns_is_error(
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F05 — get_object_info for a missing object returns isError/error with diagnostic text."""
    missing_name = "E2E_Definitely_Missing_Object_XYZ"
    resp = mcp_stdio_client.call_tool_raw("get_object_info", {"name": missing_name}, timeout=15.0)
    assert is_mcp_error_result(resp), f"get_object_info on missing object must error: {resp!r}"
    diag = _mcp_error_text(resp).lower()
    assert any(
        tok in diag
        for tok in ("not found", "missing", "does not exist", "unknown", missing_name.lower())
    ), f"Expected diagnostic referencing missing object, got: {diag!r}"

    health = mcp_stdio_client.call_tool("blender_health", {}, timeout=15.0)
    assert not is_mcp_error_result(health)
    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier2
def test_t2_f05_invalid_primitive_and_wrong_param_types_rejected(
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F05 — Invalid primitive enum, wrong parameter types, and missing required args are rejected."""
    r_prim = mcp_stdio_client.call_tool_raw(
        "create_or_update_object",
        {"name": "E2E_BadPrim", "primitive": "HYPERCUBE_INVALID", "location": [0.0, 0.0, 0.0]},
        timeout=15.0,
    )
    r_loc = mcp_stdio_client.call_tool_raw(
        "create_or_update_object",
        {"name": "E2E_BadLoc", "primitive": "CUBE", "location": "not-a-vector"},
        timeout=15.0,
    )
    r_req = mcp_stdio_client.call_tool_raw("get_object_info", {}, timeout=15.0)
    r_lim = mcp_stdio_client.call_tool_raw("get_scene_info", {"limit": "fifty"}, timeout=15.0)

    assert is_mcp_error_result(r_prim), f"Invalid primitive was accepted: {r_prim!r}"
    assert is_mcp_error_result(r_loc), f"Non-vector location was accepted: {r_loc!r}"
    assert is_mcp_error_result(r_req), f"Missing required `name` was accepted: {r_req!r}"
    assert is_mcp_error_result(r_lim), f"Non-integer `limit` was accepted: {r_lim!r}"

    scene_info = extract_mcp_tool_json(
        mcp_stdio_client.call_tool("get_scene_info", {"limit": 500}, timeout=15.0)
    )
    names = _extract_scene_object_names(scene_info)
    assert "E2E_BadPrim" not in names
    assert "E2E_BadLoc" not in names
    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier2
def test_t2_f05_inspect_bpy_api_unknown_and_empty_symbol_handled(
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F05 — inspect_bpy_api handles empty, whitespace, unknown bpy, and non-bpy symbols cleanly."""
    r_empty = mcp_stdio_client.call_tool_raw("inspect_bpy_api", {"symbol": ""}, timeout=15.0)
    r_ws = mcp_stdio_client.call_tool_raw("inspect_bpy_api", {"symbol": "   "}, timeout=15.0)
    r_unknown = mcp_stdio_client.call_tool_raw(
        "inspect_bpy_api",
        {"symbol": "bpy.types.TotallyNonExistentNodeXYZ123"},
        timeout=15.0,
    )
    r_nonbpy = mcp_stdio_client.call_tool_raw("inspect_bpy_api", {"symbol": "os.system"}, timeout=15.0)

    assert is_mcp_error_result(r_empty), f"Empty symbol was accepted: {r_empty!r}"
    assert is_mcp_error_result(r_ws), f"Whitespace symbol was accepted: {r_ws!r}"
    assert is_mcp_error_result(r_nonbpy), f"Non-bpy symbol os.system was accepted: {r_nonbpy!r}"

    if not is_mcp_error_result(r_unknown):
        payload = extract_mcp_tool_json(r_unknown)
        assert isinstance(payload, Mapping) and (
            payload.get("found") is False
            or payload.get("exists") is False
            or bool(payload.get("error"))
        ), f"Unknown bpy symbol must return error or found=False: {payload!r}"

    r_ok = mcp_stdio_client.call_tool(
        "inspect_bpy_api",
        {"symbol": "bpy.types.CompositorNodeGlare"},
        timeout=15.0,
    )
    assert not is_mcp_error_result(r_ok)
    assert extract_mcp_tool_text(r_ok).strip()
    mcp_stdio_client.assert_clean_stdout()


# =============================================================================
# Feature F06: Security Guardrails (AST Safe Mode & Path Jail) (6 Tests)
# =============================================================================


@pytest.mark.tier2
def test_t2_f06_ast_blocks_os_subprocess_socket_imports_and_aliases(
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F06 — AST safe mode blocks os/subprocess/socket/__import__/importlib imports, from-imports, and aliases with line diagnostics."""
    selected_labels = {"import_os", "import_subprocess", "import_socket", "dunder_import", "importlib"}
    vectors: list[tuple[str, str]] = [
        (label, code) for label, code in AST_BYPASS_VECTORS if label in selected_labels
    ]
    vectors.extend(
        [
            ("alias_os", "import os as _o\nresult = _o.getcwd()"),
            ("from_os_alias", "from os import system as run_cmd\nresult = run_cmd('true')"),
            ("from_subprocess", "from subprocess import Popen\nresult = str(Popen)"),
            ("from_socket", "from socket import socket as sock_cls\nresult = str(sock_cls)"),
            ("line2_import_os", "x = 1\nimport os\nresult = x"),
        ]
    )

    for label, code in vectors:
        resp = mcp_stdio_client.call_tool_raw("execute_blender_code", {"code": code}, timeout=15.0)
        assert is_mcp_error_result(resp), f"AST safe mode failed to block {label!r}: {resp!r}"
        diag = _mcp_error_text(resp)
        assert diag, f"Empty diagnostic for blocked vector {label!r}"
        if label == "line2_import_os":
            assert re.search(r"\b2\b|line\s*2", diag, re.IGNORECASE), (
                f"Expected line 2 diagnostic for line2_import_os, got: {diag!r}"
            )

    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier2
def test_t2_f06_ast_blocks_eval_exec_compile_open_builtins(
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F06 — AST safe mode blocks eval, exec, compile, and open builtins with line diagnostics."""
    selected_labels = {"builtin_eval", "builtin_exec", "builtin_open"}
    vectors: list[tuple[str, str]] = [
        (label, code) for label, code in AST_BYPASS_VECTORS if label in selected_labels
    ]
    vectors.extend(
        [
            ("builtin_compile", "result = compile('1 + 1', '<e2e>', 'eval')"),
            ("line2_eval", "x = 1\nresult = eval('2 + 2')"),
        ]
    )

    for label, code in vectors:
        resp = mcp_stdio_client.call_tool_raw("execute_blender_code", {"code": code}, timeout=15.0)
        assert is_mcp_error_result(resp), f"AST safe mode failed to block {label!r}: {resp!r}"
        diag = _mcp_error_text(resp)
        assert diag, f"Empty diagnostic for blocked vector {label!r}"
        if label == "line2_eval":
            assert re.search(r"\b2\b|line\s*2", diag, re.IGNORECASE), (
                f"Expected line 2 diagnostic for line2_eval, got: {diag!r}"
            )

    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier2
def test_t2_f06_ast_blocks_getattr_and_dunder_subclasses_sandbox_escapes(
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F06 — AST safe mode blocks getattr, __builtins__, __globals__, and __subclasses__ sandbox escapes."""
    selected_labels = {"dunder_subclasses", "getattr_builtins"}
    vectors: list[tuple[str, str]] = [
        (label, code) for label, code in AST_BYPASS_VECTORS if label in selected_labels
    ]
    vectors.extend(
        [
            ("lambda_globals", "result = (lambda: None).__globals__"),
            ("str_mro_subclasses", "result = ''.__class__.__mro__[1].__subclasses__()"),
            ("getattr_bpy_dunder", "import bpy\nresult = getattr(bpy, '__builtins__', None)"),
            ("globals_builtins", "result = globals()['__builtins__']"),
        ]
    )

    for label, code in vectors:
        resp = mcp_stdio_client.call_tool_raw("execute_blender_code", {"code": code}, timeout=15.0)
        assert is_mcp_error_result(resp), f"AST safe mode failed to block {label!r}: {resp!r}"
        assert _mcp_error_text(resp), f"Empty diagnostic for blocked vector {label!r}"

    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier2
def test_t2_f06_ast_blocks_bpy_ops_script_and_wm_append_operators(
    mcp_stdio_client: McpStdioClient,
) -> None:
    """Feature: F06 — AST safe mode blocks bpy.ops.script.* and bpy.ops.wm.append while allowing safe bpy code."""
    selected_labels = {"bpy_ops_script", "bpy_ops_wm_append"}
    vectors: list[tuple[str, str]] = [
        (label, code) for label, code in AST_BYPASS_VECTORS if label in selected_labels
    ]
    vectors.append(("bpy_ops_script_reload", "import bpy\nbpy.ops.script.reload()"))

    for label, code in vectors:
        resp = mcp_stdio_client.call_tool_raw("execute_blender_code", {"code": code}, timeout=15.0)
        assert is_mcp_error_result(resp), f"AST safe mode failed to block {label!r}: {resp!r}"
        diag = _mcp_error_text(resp)
        assert diag, f"Empty diagnostic for blocked vector {label!r}"
        assert re.search(r"\b2\b|line\s*2", diag, re.IGNORECASE), (
            f"Expected line 2 diagnostic for {label!r}, got: {diag!r}"
        )

    ok = mcp_stdio_client.call_tool(
        "execute_blender_code",
        {"code": "import bpy\nresult = {'scene': bpy.context.scene.name}"},
        timeout=15.0,
    )
    assert not is_mcp_error_result(ok), f"Safe bpy introspection failed: {_mcp_error_text(ok)}"
    mcp_stdio_client.assert_clean_stdout()


@pytest.mark.tier2
def test_t2_f06_weak_sandbox_blocks_sys_exit_and_wm_quit_blender(
    spawn_blender_daemon: Callable[..., BlenderDaemonHandle],
    spawn_mcp_stdio: Callable[..., McpStdioClient],
) -> None:
    """Feature: F06 — Blender-side WeakSandboxForLLM blocks sys.exit and dangerous bpy.ops.wm.* ops even with safe_mode=0."""
    # Isolated daemon protects the shared session blender_daemon from any SUT bug.
    daemon = spawn_blender_daemon()
    client = daemon.new_client(timeout=15.0)

    direct_attacks: list[tuple[str, str]] = [
        ("sys_exit", "import sys\nsys.exit(0)"),
        ("wm_quit_blender", "import bpy\nbpy.ops.wm.quit_blender()"),
        ("wm_read_factory_settings", "import bpy\nbpy.ops.wm.read_factory_settings()"),
        ("wm_read_factory_userpref", "import bpy\nbpy.ops.wm.read_factory_userpref()"),
    ]
    for label, code in direct_attacks:
        resp = client.execute(code, timeout=15.0)
        assert resp.get("status") == "error", f"{label}: WeakSandbox failed to block: {resp!r}"
        assert resp.get("error_code") in ("SANDBOX_VIOLATION", "EXECUTION_ERROR"), (
            f"{label}: unexpected error_code in {resp!r}"
        )

    mcp_unsafe = spawn_mcp_stdio(
        host=daemon.host,
        port=daemon.port,
        safe_mode="0",
        auto_initialize=True,
    )
    r_mcp_quit = mcp_unsafe.call_tool_raw(
        "execute_blender_code",
        {"code": "import bpy\nbpy.ops.wm.quit_blender()"},
        timeout=15.0,
    )
    r_mcp_exit = mcp_unsafe.call_tool_raw(
        "execute_blender_code",
        {"code": "import sys\nsys.exit(1)"},
        timeout=15.0,
    )
    assert is_mcp_error_result(r_mcp_quit), f"safe_mode=0 failed to block wm.quit_blender: {r_mcp_quit!r}"
    assert is_mcp_error_result(r_mcp_exit), f"safe_mode=0 failed to block sys.exit: {r_mcp_exit!r}"

    assert daemon.process.poll() is None, "Isolated Blender daemon terminated despite WeakSandbox!"
    _assert_daemon_recovers(client)
    mcp_unsafe.assert_clean_stdout()


@pytest.mark.tier2
def test_t2_f06_path_jail_blocks_dotdot_absolute_nullbyte_and_symlink_escapes(
    mcp_stdio_client: McpStdioClient,
    artifacts_dir: Path,
    temp_artifact_name: TempArtifactManager,
    tmp_path: Path,
) -> None:
    """Feature: F06 — Path jail blocks ../ traversal, absolute paths, null-byte injection, and symlink escapes out of artifacts/."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    outside_dir = tmp_path / "outside_jail"
    outside_dir.mkdir(parents=True, exist_ok=True)
    outside_file = outside_dir / "escaped.blend"
    abs_escape = tmp_path / "abs_escape.blend"

    sym_dir_rel = temp_artifact_name("symdir")
    sym_dir_path = temp_artifact_name.path_for(sym_dir_rel)
    sym_file_rel = temp_artifact_name("symfile.blend")
    sym_file_path = temp_artifact_name.path_for(sym_file_rel)

    tok = temp_artifact_name.token
    sym_dir_path.symlink_to(outside_dir)
    sym_file_path.symlink_to(outside_file)

    try:
        export_attacks: list[tuple[str, str]] = [
            ("dotdot_parent", f"../../e2e_dotdot_{tok}.blend"),
            ("nested_dotdot", f"renders/../../../e2e_nested_{tok}.blend"),
            ("absolute_path", str(abs_escape)),
            ("null_byte", f"{temp_artifact_name('null.blend')}\x00.txt"),
            ("symlink_dir", f"{sym_dir_rel}/via_symdir.blend"),
            ("symlink_file", sym_file_rel),
        ]
        for label, bad_output in export_attacks:
            resp = mcp_stdio_client.call_tool_raw(
                "export_scene",
                {"format": "blend", "output_name": bad_output},
                timeout=20.0,
            )
            assert is_mcp_error_result(resp), (
                f"Path jail failed to reject export_scene attack {label!r} ({bad_output!r}): {resp!r}"
            )

        render_attack = mcp_stdio_client.call_tool_raw(
            "render_preview",
            {
                "output_name": f"../../e2e_render_{tok}.png",
                "width": 64,
                "height": 64,
                "samples": 1,
                "return_image": False,
            },
            timeout=20.0,
        )
        assert is_mcp_error_result(render_attack), (
            f"Path jail failed to reject render_preview traversal: {render_attack!r}"
        )

        # Verify zero files escaped outside artifacts/.
        assert not outside_file.exists()
        assert not (outside_dir / "via_symdir.blend").exists()
        assert not abs_escape.exists()
        assert not (artifacts_dir.parent / f"e2e_dotdot_{tok}.blend").exists()
        assert not (artifacts_dir.parent.parent / f"e2e_dotdot_{tok}.blend").exists()
        assert not (artifacts_dir.parent / f"e2e_nested_{tok}.blend").exists()
        assert not (artifacts_dir.parent.parent / f"e2e_render_{tok}.png").exists()
    finally:
        sym_dir_path.unlink(missing_ok=True)
        sym_file_path.unlink(missing_ok=True)

    # Positive control: valid jailed relative path succeeds.
    good_rel = temp_artifact_name("jailed_ok.blend")
    ok = mcp_stdio_client.call_tool(
        "export_scene",
        {"format": "blend", "output_name": good_rel},
        timeout=30.0,
    )
    assert not is_mcp_error_result(ok), f"Legitimate jailed export failed: {_mcp_error_text(ok)}"
    good_path = temp_artifact_name.path_for(good_rel)
    assert good_path.is_file(), f"Expected jailed blend artifact at {good_path}"
    assert verify_blend_magic(good_path)["valid"] is True
    mcp_stdio_client.assert_clean_stdout()
