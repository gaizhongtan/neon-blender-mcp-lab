"""Ephemeral headless Blender CLI subprocess runner (F03).

Executes one-shot commands or sandboxed Python scripts in an isolated
`blender --background --factory-startup --disable-autoexec` process with:
  - `stdin=subprocess.DEVNULL` (never pollutes or stalls MCP `stdio`),
  - `start_new_session=True` + process-group `SIGKILL` on timeout,
  - per-call random token sentinel JSON framing (immune to noisy `print()`),
  - bounded 64 KiB `stdout`/`stderr` capture (head + tail preservation),
  - `WeakSandboxForLLM` inside subprocess,
  - SHA-256 save/export receipts.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import secrets
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

MAX_STREAM_CHARS: int = 65_536
_TRUNC_HALF: int = MAX_STREAM_CHARS // 2

_RUNNER_SCRIPT = r'''
import hashlib
import json
import os
import sys
import time
import traceback

def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if not argv:
        raise RuntimeError("Missing payload JSON path argument")
    payload_path = argv[0]
    with open(payload_path, "r", encoding="utf-8") as fh:
        spec = json.load(fh)
    try:
        os.unlink(payload_path)
    except OSError:
        pass

    repo_root = spec["repo_root"]
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    sentinel = spec["sentinel"]
    t0 = time.monotonic()

    import bpy  # type: ignore[import-not-found]
    from blender_addon.command_registry import create_default_registry, handle_request

    try:
        bpy.context.preferences.filepaths.use_scripts_auto_execute = False
    except Exception:
        pass

    blend_file = spec.get("blend_file")
    if blend_file:
        if not os.path.isfile(blend_file):
            envelope = {
                "status": "error",
                "error_code": "INVALID_PARAMS",
                "message": f"Blend file not found: {blend_file}",
                "traceback": "",
                "stdout": "",
                "stderr": "",
                "duration_ms": int((time.monotonic() - t0) * 1000),
            }
            sys.__stdout__.write("\n" + sentinel + json.dumps(envelope, ensure_ascii=True) + "\n")
            sys.__stdout__.flush()
            return 0
        bpy.ops.wm.open_mainfile(filepath=blend_file, load_ui=False, use_scripts=False)

    registry = create_default_registry()
    mode = spec["mode"]
    if mode == "command":
        req = {"type": "command", "command": spec["command"], "params": spec.get("params") or {}}
    elif mode == "execute":
        req = {
            "type": "execute",
            "code": spec["code"],
            "strict_json": bool(spec.get("strict_json", False)),
        }
    else:
        raise ValueError(f"Unsupported CLI runner mode: {mode!r}")

    envelope = handle_request(req, registry, use_log=False)

    save_path = spec.get("save_path")
    receipt = None
    if envelope.get("status") == "ok" and save_path:
        abs_save = os.path.abspath(save_path)
        parent = os.path.dirname(abs_save)
        if parent:
            os.makedirs(parent, exist_ok=True)
        prev_autopack = getattr(bpy.data, "use_autopack", False)
        try:
            if prev_autopack:
                bpy.data.use_autopack = False
            bpy.ops.wm.save_as_mainfile(filepath=abs_save, copy=True)
        finally:
            if prev_autopack:
                try:
                    bpy.data.use_autopack = prev_autopack
                except Exception:
                    pass
        if os.path.isfile(abs_save):
            receipt = {
                "path": os.path.realpath(abs_save),
                "bytes": os.path.getsize(abs_save),
                "sha256": _sha256_file(abs_save),
            }
    elif envelope.get("status") == "ok" and isinstance(envelope.get("result"), dict):
        out_path = envelope["result"].get("output_path")
        if isinstance(out_path, str) and os.path.isfile(out_path):
            receipt = {
                "path": os.path.realpath(out_path),
                "bytes": os.path.getsize(out_path),
                "sha256": _sha256_file(out_path),
            }

    if receipt is not None:
        envelope["receipt"] = receipt
    envelope["duration_ms"] = int((time.monotonic() - t0) * 1000)
    sys.__stdout__.write("\n" + sentinel + json.dumps(envelope, ensure_ascii=True) + "\n")
    sys.__stdout__.flush()
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc(file=sys.stderr)
        raise SystemExit(1)
'''


@dataclass(frozen=True)
class CliRunResult:
    """Structured result of an ephemeral headless Blender CLI invocation."""

    status: Literal["ok", "error"]
    result: Any
    error_code: str | None
    message: str | None
    traceback: str | None
    stdout: str
    stderr: str
    returncode: int
    duration_ms: int
    receipt: dict[str, Any] | None


def _cap_stream(text: str, max_chars: int = MAX_STREAM_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    omitted = len(text) - (2 * half)
    return f"{text[:half]}\n... <truncated {omitted} chars> ...\n{text[-half:]}"


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_blender_binary(blender_bin: str | None = None) -> str:
    candidate = (
        blender_bin
        or os.environ.get("BLENDER_BIN")
        or shutil.which("blender")
        or "/usr/local/bin/blender"
    )
    if not candidate or not os.path.isfile(candidate) or not os.access(candidate, os.X_OK):
        raise FileNotFoundError(
            f"Blender executable not found or not executable: {candidate!r}"
        )
    return candidate


def _extract_sentinel_envelope(raw_stdout: str, sentinel: str) -> tuple[dict[str, Any] | None, str]:
    """Scan stdout lines in reverse for exact sentinel and strip sentinel line from diagnostics."""
    lines = raw_stdout.splitlines()
    found_idx: int | None = None
    envelope: dict[str, Any] | None = None
    for idx in range(len(lines) - 1, -1, -1):
        line = lines[idx]
        if line.startswith(sentinel):
            payload_str = line[len(sentinel) :]
            try:
                parsed = json.loads(payload_str)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                found_idx = idx
                envelope = parsed
                break
    if found_idx is not None:
        cleaned_lines = [line for i, line in enumerate(lines) if i != found_idx]
        return envelope, "\n".join(cleaned_lines)
    return None, raw_stdout


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except PermissionError:
        try:
            proc.kill()
        except OSError:
            pass
    except OSError:
        try:
            proc.kill()
        except OSError:
            pass


class BlenderCLIRunner:
    """Ephemeral headless Blender CLI subprocess runner."""

    def __init__(
        self,
        *,
        blender_bin: str | None = None,
        repo_root: str | Path | None = None,
        default_timeout_sec: float = 120.0,
    ) -> None:
        self.blender_bin = blender_bin
        self.repo_root = (
            Path(repo_root).resolve()
            if repo_root is not None
            else Path(__file__).resolve().parent.parent
        )
        self.default_timeout_sec = float(default_timeout_sec)

    def _run_spec(
        self,
        spec: dict[str, Any],
        *,
        save_path: str | None = None,
        timeout_sec: float | None = None,
    ) -> CliRunResult:
        t0 = time.monotonic()
        effective_timeout = float(
            timeout_sec if timeout_sec is not None else self.default_timeout_sec
        )
        try:
            resolved_bin = _resolve_blender_binary(self.blender_bin)
        except FileNotFoundError as exc:
            return CliRunResult(
                status="error",
                result=None,
                error_code="BLENDER_NOT_FOUND",
                message=str(exc),
                traceback="",
                stdout="",
                stderr="",
                returncode=-1,
                duration_ms=int((time.monotonic() - t0) * 1000),
                receipt=None,
            )

        frame_token = secrets.token_urlsafe(24)
        sentinel = f"__NEON_BLMCP_FRAME_{frame_token}__"
        full_spec = {
            **spec,
            "repo_root": str(self.repo_root),
            "sentinel": sentinel,
        }
        if save_path is not None:
            full_spec["save_path"] = os.path.abspath(save_path)

        with tempfile.TemporaryDirectory(prefix="neon-blender-cli-") as tmpdir:
            payload_path = os.path.join(tmpdir, "payload.json")
            runner_path = os.path.join(tmpdir, "runner.py")
            with open(payload_path, "w", encoding="utf-8") as fh:
                json.dump(full_spec, fh, ensure_ascii=True)
            with open(runner_path, "w", encoding="utf-8") as fh:
                fh.write(_RUNNER_SCRIPT)

            cmd = [
                resolved_bin,
                "--background",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "--python",
                runner_path,
                "--",
                payload_path,
            ]
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                start_new_session=True,
                cwd=str(self.repo_root),
            )
            try:
                raw_stdout, raw_stderr = proc.communicate(timeout=effective_timeout)
            except subprocess.TimeoutExpired:
                _kill_process_group(proc)
                try:
                    partial_out, partial_err = proc.communicate(timeout=5.0)
                except Exception:
                    partial_out, partial_err = "", ""
                return CliRunResult(
                    status="error",
                    result=None,
                    error_code="TIMEOUT",
                    message=f"Blender CLI subprocess timed out after {effective_timeout:.1f}s",
                    traceback="",
                    stdout=_cap_stream(partial_out or ""),
                    stderr=_cap_stream(partial_err or ""),
                    returncode=proc.returncode if proc.returncode is not None else -9,
                    duration_ms=int((time.monotonic() - t0) * 1000),
                    receipt=None,
                )

        duration_ms = int((time.monotonic() - t0) * 1000)
        envelope, diag_stdout = _extract_sentinel_envelope(raw_stdout or "", sentinel)
        capped_stdout = _cap_stream(diag_stdout)
        capped_stderr = _cap_stream(raw_stderr or "")

        if envelope is None:
            return CliRunResult(
                status="error",
                result=None,
                error_code="EXECUTION_ERROR",
                message=f"No result sentinel in Blender CLI output (exit code {proc.returncode})",
                traceback="",
                stdout=capped_stdout,
                stderr=capped_stderr,
                returncode=int(proc.returncode or 0),
                duration_ms=duration_ms,
                receipt=None,
            )

        receipt = envelope.get("receipt") if isinstance(envelope.get("receipt"), dict) else None
        if receipt is None and save_path and envelope.get("status") == "ok":
            abs_save = os.path.abspath(save_path)
            if os.path.isfile(abs_save):
                receipt = {
                    "path": os.path.realpath(abs_save),
                    "bytes": os.path.getsize(abs_save),
                    "sha256": _sha256_file(abs_save),
                }

        inner_stdout = str(envelope.get("stdout") or "")
        inner_stderr = str(envelope.get("stderr") or "")
        combined_stdout = _cap_stream(inner_stdout if inner_stdout else capped_stdout)
        combined_stderr = _cap_stream(inner_stderr if inner_stderr else capped_stderr)

        if envelope.get("status") == "ok":
            return CliRunResult(
                status="ok",
                result=envelope.get("result"),
                error_code=None,
                message=None,
                traceback="",
                stdout=combined_stdout,
                stderr=combined_stderr,
                returncode=int(proc.returncode or 0),
                duration_ms=duration_ms,
                receipt=receipt,
            )

        return CliRunResult(
            status="error",
            result=None,
            error_code=str(envelope.get("error_code") or "EXECUTION_ERROR"),
            message=str(envelope.get("message") or "Blender CLI execution error"),
            traceback=str(envelope.get("traceback") or ""),
            stdout=combined_stdout,
            stderr=combined_stderr,
            returncode=int(proc.returncode or 0),
            duration_ms=duration_ms,
            receipt=receipt,
        )

    def run_command(
        self,
        command: str,
        params: dict[str, Any] | None = None,
        *,
        blend_file: str | None = None,
        save_path: str | None = None,
        timeout_sec: float | None = None,
    ) -> CliRunResult:
        return self._run_spec(
            {
                "mode": "command",
                "command": command,
                "params": params or {},
                "blend_file": os.path.abspath(blend_file) if blend_file else None,
            },
            save_path=save_path,
            timeout_sec=timeout_sec,
        )

    def run_code(
        self,
        code: str,
        *,
        blend_file: str | None = None,
        save_path: str | None = None,
        strict_json: bool = False,
        timeout_sec: float | None = None,
    ) -> CliRunResult:
        return self._run_spec(
            {
                "mode": "execute",
                "code": code,
                "strict_json": bool(strict_json),
                "blend_file": os.path.abspath(blend_file) if blend_file else None,
            },
            save_path=save_path,
            timeout_sec=timeout_sec,
        )

    async def async_run_command(
        self,
        command: str,
        params: dict[str, Any] | None = None,
        *,
        blend_file: str | None = None,
        save_path: str | None = None,
        timeout_sec: float | None = None,
    ) -> CliRunResult:
        return await asyncio.to_thread(
            self.run_command,
            command,
            params,
            blend_file=blend_file,
            save_path=save_path,
            timeout_sec=timeout_sec,
        )

    async def async_run_code(
        self,
        code: str,
        *,
        blend_file: str | None = None,
        save_path: str | None = None,
        strict_json: bool = False,
        timeout_sec: float | None = None,
    ) -> CliRunResult:
        return await asyncio.to_thread(
            self.run_code,
            code,
            blend_file=blend_file,
            save_path=save_path,
            strict_json=strict_json,
            timeout_sec=timeout_sec,
        )


def run_command_cli(
    command: str,
    params: dict[str, Any] | None = None,
    *,
    blend_file: str | None = None,
    save_path: str | None = None,
    timeout_sec: float = 120.0,
    blender_bin: str | None = None,
) -> CliRunResult:
    runner = BlenderCLIRunner(blender_bin=blender_bin, default_timeout_sec=timeout_sec)
    return runner.run_command(
        command,
        params,
        blend_file=blend_file,
        save_path=save_path,
        timeout_sec=timeout_sec,
    )


def run_code_cli(
    code: str,
    *,
    blend_file: str | None = None,
    save_path: str | None = None,
    strict_json: bool = False,
    timeout_sec: float = 120.0,
    blender_bin: str | None = None,
) -> CliRunResult:
    runner = BlenderCLIRunner(blender_bin=blender_bin, default_timeout_sec=timeout_sec)
    return runner.run_code(
        code,
        blend_file=blend_file,
        save_path=save_path,
        strict_json=strict_json,
        timeout_sec=timeout_sec,
    )
