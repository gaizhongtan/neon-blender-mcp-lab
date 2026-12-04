"""Single-flight Blender 5.2 LTS supervisor and serialized bridge client for `workbench_api`."""

from __future__ import annotations

import asyncio
import atexit
import collections
import contextlib
import contextvars
import json
import logging
import os
import signal
import subprocess
import tempfile
import threading
import time
import uuid
import weakref
from pathlib import Path
from typing import Any

from mcp_server.bridge_client import (
    BlenderBridgeClient,
    BridgeAuthError,
    BridgeConnectionError,
    BridgeError,
    BridgeTimeoutError,
)
from mcp_server.config import ServerConfig
from mcp_server.server import BlenderMCPApp
from workbench_api.models import (
    CAMERA_PRESETS,
    ELEMENT_NAMES,
    ElementName,
    RenderRequest,
    StationsMap,
    default_stations_map,
    utc_now_iso,
)
from workbench_api.ws_hub import EventHub

logger = logging.getLogger(__name__)

_IN_SUPERVISED_RENDER: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_workbench_in_supervised_render", default=False
)
_IN_SUPERVISED_REST: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_workbench_in_supervised_rest", default=False
)

_CANONICAL_LAB_COLLECTIONS: frozenset[str] = frozenset(
    {"Station_Argon", "Station_Carbon", "Station_Hydrogen", "Station_Neon"}
)


class SupervisorStartupError(RuntimeError):
    """Raised when managed Blender daemon auto-spawn fails to start or become ready."""


class RenderConflictError(RuntimeError):
    """Raised immediately when a single-flight render/build job is already active."""

    def __init__(self, active_job: dict[str, Any]) -> None:
        super().__init__("Another render job is currently in progress")
        self.active_job = dict(active_job)


def parse_mcp_tool_error(tool_res: dict[str, Any]) -> tuple[str, str, dict[str, Any] | None]:
    """Extract `(error_code, message, details)` from a `call_tool_direct()` error envelope."""
    content = tool_res.get("content") or []
    if content and isinstance(content[0], dict) and content[0].get("type") == "text":
        raw_text = str(content[0].get("text") or "")
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict) and "error_code" in parsed:
                details = parsed.get("details")
                return (
                    str(parsed["error_code"]),
                    str(parsed.get("message") or raw_text),
                    details if isinstance(details, dict) else None,
                )
        except json.JSONDecodeError:
            pass
        return ("EXECUTION_ERROR", raw_text or "MCP tool returned an error", None)
    return ("EXECUTION_ERROR", "MCP tool returned an error", None)


class SupervisedBridgeClient(BlenderBridgeClient):
    """Bridge client shared across `/mcp`, `/api/mcp/call`, and `/api/*`.

    Enforces bridge serialization (`_bridge_lock`), short-circuits `blender_health`
    when Blender's main thread is busy rendering, and enforces the atomic single-flight
    render lock even when `render_preview`/`render_final` are triggered directly over `/mcp`.
    """

    def __init__(
        self,
        supervisor: BlenderSupervisor,
        host: str,
        port: int,
        *,
        timeout_sec: float = 300.0,
        auth_token: str | None = None,
    ) -> None:
        super().__init__(
            host=host,
            port=port,
            timeout_sec=timeout_sec,
            auth_token=auth_token,
        )
        self._supervisor = supervisor

    def set_endpoint_exact(
        self,
        host: str,
        port: int,
        auth_token: str | None,
    ) -> None:
        """Atomically update endpoint and auth token (including clearing token to None)."""
        with self._endpoint_lock:
            self.host = host
            self.port = int(port)
            self.auth_token = auth_token

    async def async_raw_ping(self, *, timeout_sec: float = 2.0) -> dict[str, Any]:
        """Fast non-retried TCP ping offloaded to a worker thread."""
        return await asyncio.to_thread(super().ping, timeout_sec=timeout_sec)

    async def async_call_command(
        self,
        command: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        sup = self._supervisor
        if command == "blender_health" and (sup.active_job is not None or sup.is_bridge_busy):
            return {
                "status": "ok",
                "result": sup.cached_health_dict(),
                "stdout": "",
                "stderr": "",
                "duration_ms": 0,
            }

        if command in ("render_preview", "render_final") and not _IN_SUPERVISED_RENDER.get():
            return await self._run_unwrapped_render_command(
                command,
                params or {},
                timeout_sec=timeout_sec,
            )

        return await self._run_serialized_command(command, params or {}, timeout_sec=timeout_sec)

    async def _run_unwrapped_render_command(
        self,
        command: str,
        params: dict[str, Any],
        *,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        """Apply single-flight render lock for direct `/mcp` or `/api/mcp/call` renders."""
        sup = self._supervisor
        # Atomic zero-await check-and-acquire
        if sup._active_job is not None:
            raise BridgeError(
                "RENDER_IN_PROGRESS",
                "Another render job is currently in progress",
                details={"active_job": dict(sup._active_job)},
            )
        render_id = f"rnd_{uuid.uuid4().hex[:12]}"
        preset = "hero" if command == "render_final" else "preview"
        camera = str(params.get("camera") or sup.active_camera)
        width = int(params.get("width") or (1280 if preset == "hero" else 640))
        height = int(params.get("height") or (720 if preset == "hero" else 360))
        samples = int(params.get("samples") or (64 if preset == "hero" else 24))
        frame = params.get("frame")
        job_snapshot: dict[str, Any] = {
            "render_id": render_id,
            "type": "render",
            "preset": preset,
            "camera": camera,
            "frame": frame,
            "width": width,
            "height": height,
            "samples": samples,
            "started_at": utc_now_iso(),
        }
        t0 = time.monotonic()
        heartbeat: asyncio.Task[None] | None = None
        complete_payload: dict[str, Any] = {
            "render_id": render_id,
            "status": "error",
            "duration_ms": 0,
        }
        sup._active_job = job_snapshot
        try:
            await sup.ws_hub.broadcast(
                "render_progress",
                {
                    "render_id": render_id,
                    "phase": "started",
                    "status": "started",
                    "progress": 0.0,
                    "preset": preset,
                    "camera": camera,
                    "frame": frame,
                    "width": width,
                    "height": height,
                    "samples": samples,
                },
            )
            heartbeat = asyncio.create_task(
                sup._render_heartbeat(render_id, job_snapshot, t0),
                name=f"render-hb-{render_id}",
            )
            resp = await self._run_serialized_command(command, params, timeout_sec=timeout_sec)
            duration_ms = int((time.monotonic() - t0) * 1000)
            result = resp.get("result") if isinstance(resp.get("result"), dict) else {}
            rel_path = ""
            out_path = result.get("output_path")
            if isinstance(out_path, str) and out_path:
                with contextlib.suppress(Exception):
                    rel_path = sup.mcp_app.path_jail.relative_posix(out_path)
            if rel_path:
                sup.record_render_metadata(
                    rel_path,
                    camera=str(result.get("camera") or camera),
                    render_id=render_id,
                )
            complete_payload = {
                "render_id": render_id,
                "status": "ok",
                "image_url": f"/artifacts/{rel_path}" if rel_path else None,
                "camera": str(result.get("camera") or camera),
                "width": int(result.get("width") or width),
                "height": int(result.get("height") or height),
                "samples": int(result.get("samples") or samples),
                "sha256": str(result.get("sha256") or ""),
                "duration_ms": duration_ms,
            }
            return resp
        except asyncio.CancelledError:
            complete_payload = {
                "render_id": render_id,
                "status": "error",
                "error_code": "CANCELLED",
                "message": "Render cancelled",
                "duration_ms": int((time.monotonic() - t0) * 1000),
            }
            raise
        except BridgeError as exc:
            complete_payload = {
                "render_id": render_id,
                "status": "error",
                "error_code": exc.error_code,
                "message": exc.message,
                "duration_ms": int((time.monotonic() - t0) * 1000),
            }
            raise
        except Exception as exc:
            complete_payload = {
                "render_id": render_id,
                "status": "error",
                "error_code": "EXECUTION_ERROR",
                "message": str(exc),
                "duration_ms": int((time.monotonic() - t0) * 1000),
            }
            raise
        finally:
            try:
                if heartbeat is not None:
                    heartbeat.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await heartbeat
            finally:
                # Clear active job STRICTLY BEFORE broadcasting render_complete to prevent client 409 races.
                sup._active_job = None
            with contextlib.suppress(BaseException):
                await asyncio.shield(
                    sup.ws_hub.broadcast("render_complete", complete_payload)
                )

    async def _run_serialized_command(
        self,
        command: str,
        params: dict[str, Any],
        *,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        sup = self._supervisor
        async with sup._bridge_lock:
            sup._bridge_busy = True
            try:
                resp = await super().async_call_command(
                    command,
                    params,
                    timeout_sec=timeout_sec,
                )
            except BridgeConnectionError as exc:
                await sup._handle_connection_lost(exc.message)
                raise
            finally:
                sup._bridge_busy = False

        await sup._handle_command_success(command, params, resp)
        return resp

    async def async_execute_code(
        self,
        code: str,
        *,
        strict_json: bool = False,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        sup = self._supervisor
        async with sup._bridge_lock:
            sup._bridge_busy = True
            try:
                resp = await super().async_execute_code(
                    code,
                    strict_json=strict_json,
                    timeout_sec=timeout_sec,
                )
            except BridgeConnectionError as exc:
                await sup._handle_connection_lost(exc.message)
                raise
            finally:
                sup._bridge_busy = False

        if not sup._connected:
            sup._connected = True
            sup._last_error = None
            sup._fault_error = None
            sup._crash_emitted = False
            await sup.emit_bridge_status("connected")
        return resp


class BlenderSupervisor:
    """Manages external attach vs auto-spawned headless Blender 5.2 LTS daemon and single-flight locks."""

    def __init__(
        self,
        *,
        mcp_app: BlenderMCPApp,
        ws_hub: EventHub,
        auto_spawn: bool = True,
        startup_timeout_sec: float = 30.0,
        daemon_log: bool = False,
    ) -> None:
        self.mcp_app = mcp_app
        self.config: ServerConfig = mcp_app.config
        self.ws_hub = ws_hub
        self.auto_spawn = bool(auto_spawn)
        self.startup_timeout_sec = max(2.0, float(startup_timeout_sec))
        self.daemon_log = bool(daemon_log)

        self._lifecycle_lock = asyncio.Lock()
        self._bridge_lock = asyncio.Lock()
        self._started: bool = False
        self._managed: bool = False
        self._connected: bool = False
        self._bridge_busy: bool = False
        self._proc: subprocess.Popen[str] | None = None
        self._daemon_pid: int | None = None
        self._bound_host: str = self.config.blender_host
        self._bound_port: int = int(self.config.blender_port)
        self._cached_health: dict[str, Any] = {}
        self._last_error: str | None = None
        self._fault_error: str | None = None
        self._crash_emitted: bool = False
        self._stopping: bool = False

        self._active_job: dict[str, Any] | None = None

        self._stdout_tail: collections.deque[str] = collections.deque(maxlen=200)
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=200)
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._ready_tmpdir: tempfile.TemporaryDirectory[str] | None = None

        # Tracked scene/station/camera state for GET /api/scene
        self._scene_built: bool = False
        self._stations: StationsMap = default_stations_map()
        self._active_camera: str = "hero_wide"
        self._cached_live_cameras: list[str] = []
        self._cached_scene_info: dict[str, Any] | None = None
        self._render_metadata: dict[str, dict[str, str]] = {}

        # Install unified supervised bridge client onto BlenderMCPApp
        auth_token = self.config.resolve_auth_token()
        self._bridge = SupervisedBridgeClient(
            self,
            host=self.config.blender_host,
            port=self.config.blender_port,
            timeout_sec=self.config.bridge_timeout_sec,
            auth_token=auth_token,
        )
        self.mcp_app.set_bridge_client(self._bridge)

        # Process-exit safety net via weakref (never leaks self, never kills external daemons)
        self_ref = weakref.ref(self)

        def _atexit_cleanup() -> None:
            inst = self_ref()
            if inst is None:
                return
            proc = inst._proc
            if (
                inst._managed
                and proc is not None
                and (proc.poll() is None or BlenderSupervisor._pgid_alive(proc.pid))
            ):
                BlenderSupervisor._terminate_process_group(
                    proc,
                    grace_sec=3.0,
                    reader_threads=(inst._stdout_thread, inst._stderr_thread),
                )

        self._atexit_cb = _atexit_cleanup
        atexit.register(_atexit_cleanup)

    # ------------------------------------------------------------------
    # Properties & Read-Only State Accessors
    # ------------------------------------------------------------------

    @property
    def managed(self) -> bool:
        return self._managed

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def daemon_pid(self) -> int | None:
        return self._daemon_pid

    @property
    def bound_host(self) -> str:
        return self._bound_host

    @property
    def bound_port(self) -> int:
        return self._bound_port

    @property
    def active_job(self) -> dict[str, Any] | None:
        return dict(self._active_job) if self._active_job is not None else None

    @property
    def is_bridge_busy(self) -> bool:
        return self._bridge_busy

    @property
    def scene_built(self) -> bool:
        return self._scene_built

    @property
    def stations(self) -> StationsMap:
        return self._stations

    @property
    def active_camera(self) -> str:
        return self._active_camera

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def render_metadata(self) -> dict[str, dict[str, str]]:
        return self._render_metadata

    def record_render_metadata(
        self,
        rel_posix: str,
        *,
        camera: str,
        render_id: str,
        created_at: str | None = None,
    ) -> None:
        self._render_metadata[rel_posix] = {
            "camera": camera,
            "render_id": render_id,
            "created_at": created_at or utc_now_iso(),
        }
        # Bound cache size
        if len(self._render_metadata) > 512:
            oldest_key = next(iter(self._render_metadata))
            self._render_metadata.pop(oldest_key, None)

    def stdout_tail(self, lines: int = 40) -> str:
        return "\n".join(list(self._stdout_tail)[-lines:])

    def stderr_tail(self, lines: int = 40) -> str:
        return "\n".join(list(self._stderr_tail)[-lines:])

    def cached_health_dict(self) -> dict[str, Any]:
        payload = dict(self._cached_health)
        connected = self._connected
        if self._managed and self._proc is not None:
            connected = (self._proc.poll() is None) and self._connected
        payload["pong"] = connected
        payload["connected"] = connected
        payload.setdefault("blender_version", "")
        payload.setdefault("background", True)
        payload.setdefault("mode", "daemon" if connected else "disconnected")
        payload.setdefault("render_engine", "CYCLES" if connected else "")
        payload.setdefault("oidn_available", False)
        payload.setdefault("commands", [])
        return payload

    def bridge_status_snapshot(self, mode: str | None = None) -> dict[str, Any]:
        resolved_mode = mode
        if resolved_mode is None:
            if self._connected:
                resolved_mode = "spawned" if self._managed else "attached"
            else:
                resolved_mode = "disconnected"
        return {
            "connected": self._connected,
            "managed": self._managed,
            "mode": resolved_mode,
            "host": self._bound_host,
            "port": self._bound_port,
            "daemon_pid": self._daemon_pid,
            "blender_version": str(self._cached_health.get("blender_version") or ""),
            "oidn_available": bool(self._cached_health.get("oidn_available", False)),
            "active_job": self.active_job,
            "error": self._last_error,
        }

    async def emit_bridge_status(self, mode: str | None = None) -> None:
        await self.ws_hub.broadcast("bridge_status", self.bridge_status_snapshot(mode=mode))

    # ------------------------------------------------------------------
    # Pipe Drainers & Process-Group Teardown Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _drain_pipe(
        stream: Any,
        ring: collections.deque[str],
    ) -> None:
        if stream is None:
            return
        try:
            for line in iter(stream.readline, ""):
                ring.append(line.rstrip("\r\n"))
        except Exception:
            pass
        finally:
            with contextlib.suppress(Exception):
                stream.close()

    @staticmethod
    def _pgid_alive(pgid: int) -> bool:
        """Return True if any process in process group `pgid` still exists."""
        if pgid <= 0:
            return False
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False
        return True

    @staticmethod
    def _terminate_process_group(
        proc: subprocess.Popen[str],
        grace_sec: float = 8.0,
        reader_threads: tuple[threading.Thread | None, ...] = (),
    ) -> None:
        """Cleanly terminate ONLY the spawned Blender process group (SIGTERM -> SIGKILL + reap)."""
        pgid = proc.pid
        deadline = time.monotonic() + max(0.1, float(grace_sec))
        sigterm_sent = False

        # Step 1: Send SIGTERM if direct child or any same-PGID descendant is still alive.
        if proc.poll() is None or BlenderSupervisor._pgid_alive(pgid):
            sigterm_sent = True
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                if proc.poll() is None:
                    with contextlib.suppress(Exception):
                        proc.terminate()
            except (PermissionError, OSError):
                if proc.poll() is None:
                    with contextlib.suppress(Exception):
                        proc.terminate()

        # Step 2: Wait for direct child exit & reap up to `deadline`.
        if proc.poll() is None:
            wait_sec = max(0.05, deadline - time.monotonic())
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=wait_sec)
        else:
            with contextlib.suppress(Exception):
                proc.wait(timeout=1.0)

        # Step 3: Always check same-PGID descendants even after direct child exited/reaped.
        if proc.poll() is not None and BlenderSupervisor._pgid_alive(pgid):
            if not sigterm_sent:
                sigterm_sent = True
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    os.killpg(pgid, signal.SIGTERM)
            gc_grace = min(max(0.0, deadline - time.monotonic()), 1.0)
            gc_deadline = time.monotonic() + gc_grace
            while time.monotonic() < gc_deadline and BlenderSupervisor._pgid_alive(pgid):
                time.sleep(0.05)

        # Step 4: Escalate to SIGKILL if direct child or any same-PGID descendant survived.
        if proc.poll() is None or BlenderSupervisor._pgid_alive(pgid):
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                if proc.poll() is None:
                    with contextlib.suppress(Exception):
                        proc.kill()
            except (PermissionError, OSError):
                if proc.poll() is None:
                    with contextlib.suppress(Exception):
                        proc.kill()

            if proc.poll() is None:
                with contextlib.suppress(Exception):
                    proc.wait(timeout=2.0)

            # Briefly allow kernel/subreaper to finish reaping SIGKILL'd descendants.
            reap_deadline = time.monotonic() + 1.0
            while time.monotonic() < reap_deadline and BlenderSupervisor._pgid_alive(pgid):
                time.sleep(0.02)

        # Step 5: Join pipe drainer threads with bounded timeout.
        stdout_thread = reader_threads[0] if len(reader_threads) > 0 else None
        stderr_thread = reader_threads[1] if len(reader_threads) > 1 else None
        for thread in reader_threads:
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)

        # Step 6: NEVER call stream.close() while its drainer thread is still alive
        # (prevents permanent CPython BufferedReader lock deadlock).
        for stream, thread in (
            (proc.stdout, stdout_thread),
            (proc.stderr, stderr_thread),
        ):
            if stream is not None and (thread is None or not thread.is_alive()):
                with contextlib.suppress(Exception):
                    if not stream.closed:
                        stream.close()

    def _update_bridge_endpoint(
        self,
        host: str,
        port: int,
        auth_token: str | None,
    ) -> None:
        self.config.blender_host = host
        self.config.blender_port = int(port)
        if self.config.auth_token_file is None:
            self.config.auth_token = auth_token
        self._bridge.set_endpoint_exact(host, int(port), auth_token)

    # ------------------------------------------------------------------
    # Startup & Shutdown Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Start supervisor: attach to existing daemon if reachable, else auto-spawn or degrade."""
        async with self._lifecycle_lock:
            if self._started:
                return

            self._crash_emitted = False
            self._stopping = False

            # Step 1: Fail-closed auth token resolution
            auth_token = self.config.resolve_auth_token()
            self._update_bridge_endpoint(
                self.config.blender_host,
                int(self.config.blender_port),
                auth_token,
            )

            # Step 2 (Phase 1): Probe external daemon when port > 0
            if int(self.config.blender_port) > 0:
                try:
                    ping_res = await self._bridge.async_raw_ping(timeout_sec=2.0)
                except BridgeAuthError as exc:
                    self._managed = False
                    self._proc = None
                    self._daemon_pid = None
                    self._connected = False
                    self._last_error = f"AUTH_FAILED: {exc.message}"
                    self._fault_error = self._last_error
                    self._started = True
                    await self.emit_bridge_status("auth_failed")
                    return
                except BridgeTimeoutError as exc:
                    self._managed = False
                    self._proc = None
                    self._daemon_pid = None
                    self._connected = False
                    self._last_error = f"TIMEOUT: {exc.message}"
                    self._fault_error = self._last_error
                    self._started = True
                    await self.emit_bridge_status("timeout")
                    return
                except BridgeConnectionError:
                    ping_res = None
                except BridgeError as exc:
                    self._managed = False
                    self._proc = None
                    self._daemon_pid = None
                    self._connected = False
                    self._last_error = f"{exc.error_code}: {exc.message}"
                    self._fault_error = self._last_error
                    self._started = True
                    await self.emit_bridge_status("error")
                    return

                if isinstance(ping_res, dict) and ping_res.get("pong") is True:
                    self._managed = False
                    self._proc = None
                    raw_pid = ping_res.get("pid")
                    self._daemon_pid = (
                        raw_pid
                        if isinstance(raw_pid, int) and not isinstance(raw_pid, bool)
                        else None
                    )
                    self._bound_host = self.config.blender_host
                    self._bound_port = int(self.config.blender_port)
                    self._connected = True
                    self._cached_health = dict(ping_res)
                    self._last_error = None
                    self._fault_error = None
                    self._started = True
                    await self.emit_bridge_status("attached")
                    return

            # Step 3 (Phase 2): Auto-spawn opt-out -> clean degraded mode
            if not self.auto_spawn:
                self._managed = False
                self._proc = None
                self._daemon_pid = None
                self._connected = False
                self._last_error = "Blender bridge not reachable (auto-spawn disabled)"
                self._fault_error = None
                self._started = True
                await self.emit_bridge_status("disconnected")
                return

            # Step 4 (Phase 3): Managed auto-spawn
            await self._spawn_managed_daemon(auth_token)
            self._started = True

    async def _spawn_managed_daemon(self, auth_token: str | None) -> None:
        blender_bin = self.config.blender_bin
        if not (os.path.isfile(blender_bin) and os.access(blender_bin, os.X_OK)):
            raise SupervisorStartupError(
                f"Blender binary not found or not executable: {blender_bin!r}"
            )
        daemon_script = self.config.repo_root / "blender_addon" / "headless_daemon.py"
        if not daemon_script.is_file():
            raise SupervisorStartupError(
                f"Blender headless daemon script not found: {daemon_script}"
            )

        tmpdir = tempfile.TemporaryDirectory(prefix="neon-workbench-daemon-")
        ready_file = Path(tmpdir.name) / "ready.json"

        env = os.environ.copy()
        env["BLENDER_MCP_REPO_ROOT"] = str(self.config.repo_root)
        env["BLENDER_MCP_ARTIFACTS_DIR"] = str(self.config.artifacts_dir)
        env["BLENDER_MCP_HOST"] = self.config.blender_host
        env["BLENDER_MCP_PORT"] = str(int(self.config.blender_port))

        token_file_arg: str | None = None
        if self.config.auth_token is not None and self.config.auth_token.strip():
            env["BLENDER_MCP_TOKEN"] = self.config.auth_token.strip()
            env.pop("BLENDER_MCP_TOKEN_FILE", None)
        elif self.config.auth_token_file is not None:
            env.pop("BLENDER_MCP_TOKEN", None)
            env["BLENDER_MCP_TOKEN_FILE"] = str(self.config.auth_token_file)
            token_file_arg = str(self.config.auth_token_file)
        else:
            env.pop("BLENDER_MCP_TOKEN", None)
            env.pop("BLENDER_MCP_TOKEN_FILE", None)

        cmd: list[str] = [
            blender_bin,
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python",
            str(daemon_script),
            "--",
            "--host",
            self.config.blender_host,
            "--port",
            str(int(self.config.blender_port)),
            "--ready-file",
            str(ready_file),
        ]
        if token_file_arg is not None:
            cmd.extend(["--token-file", token_file_arg])
        if self.daemon_log:
            cmd.append("--log")

        self._stdout_tail.clear()
        self._stderr_tail.clear()

        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                cwd=str(self.config.repo_root),
                start_new_session=True,
            )
        except BaseException as exc:
            with contextlib.suppress(Exception):
                tmpdir.cleanup()
            if isinstance(exc, Exception):
                raise SupervisorStartupError(f"Failed to spawn Blender daemon: {exc}") from exc
            raise

        stdout_thread: threading.Thread | None = None
        stderr_thread: threading.Thread | None = None
        try:
            stdout_thread = threading.Thread(
                target=self._drain_pipe,
                args=(proc.stdout, self._stdout_tail),
                name=f"blender-stdout-{proc.pid}",
                daemon=True,
            )
            stderr_thread = threading.Thread(
                target=self._drain_pipe,
                args=(proc.stderr, self._stderr_tail),
                name=f"blender-stderr-{proc.pid}",
                daemon=True,
            )
            stdout_thread.start()
            stderr_thread.start()

            deadline = time.monotonic() + self.startup_timeout_sec
            ready_data: dict[str, Any] | None = None
            while time.monotonic() < deadline:
                rc = proc.poll()
                if rc is not None:
                    stdout_thread.join(timeout=0.3)
                    stderr_thread.join(timeout=0.3)
                    raise SupervisorStartupError(
                        f"Managed Blender daemon exited early (rc={rc})\n"
                        f"STDERR:\n{self.stderr_tail()}"
                    )
                if ready_file.is_file():
                    try:
                        parsed = json.loads(ready_file.read_text(encoding="utf-8"))
                        if isinstance(parsed, dict) and "port" in parsed:
                            ready_data = parsed
                            break
                    except (OSError, json.JSONDecodeError):
                        pass
                await asyncio.sleep(0.05)

            if ready_data is None:
                raise SupervisorStartupError(
                    f"Timed out after {self.startup_timeout_sec:.1f}s waiting for "
                    f"managed Blender daemon readiness\nSTDERR:\n{self.stderr_tail()}"
                )

            bound_host = str(ready_data.get("host") or self.config.blender_host)
            bound_port = int(ready_data["port"])
            self._update_bridge_endpoint(bound_host, bound_port, auth_token)

            ping_res = await self._bridge.async_raw_ping(timeout_sec=5.0)
            if not isinstance(ping_res, dict) or ping_res.get("pong") is not True:
                raise SupervisorStartupError(
                    f"Managed Blender daemon failed initial ping check: {ping_res!r}"
                )

            self._proc = proc
            self._managed = True
            self._daemon_pid = proc.pid
            self._bound_host = bound_host
            self._bound_port = bound_port
            self._connected = True
            self._cached_health = dict(ping_res)
            self._last_error = None
            self._fault_error = None
            self._crash_emitted = False
            self._stdout_thread = stdout_thread
            self._stderr_thread = stderr_thread
            self._ready_tmpdir = tmpdir
        except BaseException:
            # Guarantee child process group termination and tmpdir cleanup even on
            # asyncio.CancelledError (and if cancelled again during cleanup).
            cleanup_done = False
            try:
                await asyncio.shield(
                    asyncio.to_thread(
                        self._terminate_process_group,
                        proc,
                        5.0,
                        (stdout_thread, stderr_thread),
                    )
                )
                cleanup_done = True
            finally:
                if not cleanup_done:
                    self._terminate_process_group(
                        proc,
                        5.0,
                        (stdout_thread, stderr_thread),
                    )
                with contextlib.suppress(Exception):
                    tmpdir.cleanup()
            raise

        await self.emit_bridge_status("spawned")

    async def stop(self) -> None:
        """Stop supervisor; cleanly terminate ONLY managed Blender process group."""
        async with self._lifecycle_lock:
            self._stopping = True
            try:
                proc = self._proc
                was_managed = self._managed
                threads = (self._stdout_thread, self._stderr_thread)
                tmpdir = self._ready_tmpdir

                self._proc = None
                self._managed = False
                self._connected = False
                self._daemon_pid = None
                self._started = False
                self._crash_emitted = False
                self._stdout_thread = None
                self._stderr_thread = None
                self._ready_tmpdir = None

                try:
                    if was_managed and proc is not None:
                        cleanup_done = False
                        try:
                            await asyncio.shield(
                                asyncio.to_thread(
                                    self._terminate_process_group,
                                    proc,
                                    8.0,
                                    threads,
                                )
                            )
                            cleanup_done = True
                        finally:
                            if not cleanup_done:
                                self._terminate_process_group(proc, 8.0, threads)
                finally:
                    if tmpdir is not None:
                        with contextlib.suppress(Exception):
                            tmpdir.cleanup()
            finally:
                self._stopping = False

    # Alias for callers expecting shutdown()
    shutdown = stop

    # ------------------------------------------------------------------
    # Non-Blocking Health & State Sync
    # ------------------------------------------------------------------

    def _health_response_dict(
        self,
        *,
        connected: bool,
        status: str | None = None,
    ) -> dict[str, Any]:
        resolved_status = (
            status
            if status is not None
            else ("degraded" if self._fault_error is not None else "ok")
        )
        return {
            "status": resolved_status,
            "blender_connected": bool(connected),
            "blender_version": str(self._cached_health.get("blender_version") or ""),
            "daemon_pid": self._daemon_pid,
            "oidn_available": bool(self._cached_health.get("oidn_available", False)),
            "active_job": self.active_job,
            "artifacts_dir": str(self.mcp_app.path_jail.root),
        }

    async def _detect_managed_crash(self) -> bool:
        """Detect unexpected managed Blender process exit and emit `crashed` exactly once."""
        if self._stopping or not self._managed or self._proc is None:
            return False
        rc = self._proc.poll()
        if rc is None:
            return False
        self._connected = False
        self._fault_error = f"Managed Blender daemon exited unexpectedly (rc={rc})"
        self._last_error = self._fault_error
        if not self._crash_emitted:
            # Flip synchronously BEFORE awaiting so concurrent callers cannot duplicate.
            self._crash_emitted = True
            await self.emit_bridge_status("crashed")
        return True

    async def get_health(self) -> dict[str, Any]:
        """Return health payload; short-circuits (< 1 ms) during active renders/bridge ops."""
        if self._active_job is not None or self._bridge_busy:
            if self._managed and self._proc is not None:
                crashed = await self._detect_managed_crash()
                alive = not crashed
                connected = alive and self._connected
            else:
                connected = self._connected
            busy_status = "ok" if (connected and self._fault_error is None) else "degraded"
            return self._health_response_dict(connected=bool(connected), status=busy_status)

        # Idle path: check managed process liveness first
        if await self._detect_managed_crash():
            return self._health_response_dict(connected=False)
        if self._bound_port > 0:
            try:
                ping_res = await self._bridge.async_raw_ping(timeout_sec=1.5)
                if not self._started:
                    return self._health_response_dict(connected=False)
                if isinstance(ping_res, dict) and ping_res.get("pong") is True:
                    was_connected = self._connected
                    self._connected = True
                    self._cached_health = dict(ping_res)
                    if not self._managed:
                        raw_pid = ping_res.get("pid")
                        self._daemon_pid = (
                            raw_pid
                            if isinstance(raw_pid, int) and not isinstance(raw_pid, bool)
                            else None
                        )
                    self._last_error = None
                    self._fault_error = None
                    self._crash_emitted = False
                    if not was_connected:
                        await self.emit_bridge_status(
                            "spawned" if self._managed else "attached"
                        )
            except BridgeAuthError as exc:
                if not self._started:
                    return self._health_response_dict(connected=False)
                was_connected = self._connected
                self._connected = False
                self._last_error = f"AUTH_FAILED: {exc.message}"
                self._fault_error = self._last_error
                if was_connected:
                    await self.emit_bridge_status("auth_failed")
            except BridgeTimeoutError as exc:
                if not self._started:
                    return self._health_response_dict(connected=bool(self._connected))
                if self._active_job is not None or self._bridge_busy:
                    # A render or bridge command started while our idle ping was in flight;
                    # Blender's single-threaded main loop is busy, not disconnected.
                    if self._managed and self._proc is not None:
                        crashed = await self._detect_managed_crash()
                        alive = not crashed
                        connected = alive and self._connected
                    else:
                        connected = self._connected
                    busy_status = (
                        "ok" if (connected and self._fault_error is None) else "degraded"
                    )
                    return self._health_response_dict(
                        connected=bool(connected),
                        status=busy_status,
                    )
                if await self._detect_managed_crash():
                    return self._health_response_dict(connected=False)
                was_connected = self._connected
                self._connected = False
                self._last_error = exc.message
                if was_connected:
                    await self.emit_bridge_status("disconnected")
            except (BridgeConnectionError, BridgeError) as exc:
                if not self._started:
                    return self._health_response_dict(connected=False)
                if await self._detect_managed_crash():
                    return self._health_response_dict(connected=False)
                was_connected = self._connected
                self._connected = False
                self._last_error = exc.message
                if was_connected:
                    await self.emit_bridge_status("disconnected")

        return self._health_response_dict(connected=bool(self._connected))

    async def get_live_scene_info(self) -> dict[str, Any] | None:
        """Best-effort non-blocking scene summary; returns cached info while rendering/disconnected."""
        if self._active_job is not None or self._bridge_busy or not self._connected:
            return self._cached_scene_info
        try:
            resp = await self._bridge.async_call_command(
                "get_scene_info",
                {"limit": 50, "include_materials": False},
                timeout_sec=2.0,
            )
            result = resp.get("result")
            if isinstance(result, dict):
                self._cached_scene_info = result
                return result
        except BridgeError:
            pass
        return self._cached_scene_info

    async def _handle_connection_lost(self, message: str) -> None:
        if self._stopping:
            return
        if await self._detect_managed_crash():
            return
        was_connected = self._connected
        self._connected = False
        self._last_error = message
        if was_connected:
            await self.emit_bridge_status("disconnected")

    async def _handle_command_success(
        self,
        command: str,
        params: dict[str, Any],
        resp: dict[str, Any],
    ) -> None:
        result = resp.get("result") if isinstance(resp.get("result"), dict) else {}
        if not self._connected:
            self._connected = True
            self._last_error = None
            self._fault_error = None
            self._crash_emitted = False
            await self.emit_bridge_status("spawned" if self._managed else "attached")

        if command == "blender_health" and result:
            self._cached_health = dict(result)
        elif command == "get_scene_info" and result:
            self._cached_scene_info = dict(result)
            self._sync_from_scene_info(result)
        elif command == "build_elements_lab":
            self._scene_built = True
            self.apply_build_state(
                preset=params.get("preset"),
                stations_override=params.get("stations"),
                result=result,
            )
            if not _IN_SUPERVISED_REST.get():
                await self.ws_hub.broadcast(
                    "scene_updated",
                    {"action": "build", "preset": params.get("preset"), "built": True},
                )
        elif command == "configure_element_station":
            element = params.get("element")
            if element in ELEMENT_NAMES:
                self.update_station_state(
                    element,
                    enabled=params.get("enabled"),
                    intensity=params.get("intensity"),
                    voltage_kv=params.get("voltage_kv"),
                    flame_turbulence=params.get("flame_turbulence"),
                )
            if not _IN_SUPERVISED_REST.get():
                await self.ws_hub.broadcast(
                    "scene_updated",
                    {"action": "station_updated", "element": element},
                )
        elif command == "set_camera_view":
            cam = result.get("camera") or result.get("camera_name") or params.get("preset")
            if isinstance(cam, str) and cam:
                self._active_camera = cam
            if not _IN_SUPERVISED_REST.get():
                await self.ws_hub.broadcast(
                    "scene_updated",
                    {"action": "camera_updated", "active_camera": self._active_camera},
                )
        elif command == "export_scene":
            if not _IN_SUPERVISED_REST.get():
                await self.ws_hub.broadcast(
                    "scene_updated",
                    {
                        "action": "export",
                        "format": params.get("format"),
                    },
                )

    def _sync_from_scene_info(self, info: dict[str, Any]) -> None:
        active_cam = info.get("active_camera")
        if isinstance(active_cam, str) and active_cam:
            self._active_camera = active_cam
        cams = info.get("cameras")
        if isinstance(cams, list):
            self._cached_live_cameras = [str(c) for c in cams if isinstance(c, str) and c]
        collections_list = info.get("collections")
        if isinstance(collections_list, list):
            if _CANONICAL_LAB_COLLECTIONS.issubset(set(collections_list)):
                self._scene_built = True
        objs = info.get("objects")
        if isinstance(objs, list):
            if any(isinstance(o, dict) and o.get("name") == "Bench_Top" for o in objs):
                self._scene_built = True

    def merged_cameras(self) -> list[str]:
        seen: set[str] = set()
        merged: list[str] = []
        for cam in (*CAMERA_PRESETS, *self._cached_live_cameras):
            if cam not in seen:
                seen.add(cam)
                merged.append(cam)
        return merged

    def apply_build_state(
        self,
        *,
        preset: str | None = None,
        stations_override: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
    ) -> None:
        self._scene_built = True
        if preset == "all_off":
            for el in ELEMENT_NAMES:
                self._stations.get_station(el).enabled = False
        elif preset == "argon_solo":
            for el in ELEMENT_NAMES:
                self._stations.get_station(el).enabled = el == "argon"
        elif preset == "triptych_unlit_neon":
            for el in ELEMENT_NAMES:
                self._stations.get_station(el).enabled = el != "neon"
        elif preset in ("full_lit", "animated_20shot"):
            for el in ELEMENT_NAMES:
                self._stations.get_station(el).enabled = True

        if isinstance(stations_override, dict):
            for el, cfg in stations_override.items():
                if el in ELEMENT_NAMES and isinstance(cfg, dict):
                    self.update_station_state(
                        el,
                        enabled=cfg.get("enabled"),
                        intensity=cfg.get("intensity"),
                        voltage_kv=cfg.get("voltage_kv"),
                        flame_turbulence=cfg.get("flame_turbulence"),
                    )

        if isinstance(result, dict) and isinstance(result.get("stations"), dict):
            for el, cfg in result["stations"].items():
                if el in ELEMENT_NAMES and isinstance(cfg, dict):
                    self.update_station_state(
                        el,
                        enabled=cfg.get("enabled"),
                        intensity=cfg.get("intensity"),
                        voltage_kv=cfg.get("voltage_kv"),
                        flame_turbulence=cfg.get("flame_turbulence"),
                    )

    def update_station_state(
        self,
        element: ElementName,
        *,
        enabled: bool | None = None,
        intensity: float | None = None,
        voltage_kv: float | None = None,
        flame_turbulence: float | None = None,
    ) -> None:
        st = self._stations.get_station(element)
        if isinstance(enabled, bool):
            st.enabled = enabled
        if isinstance(intensity, (int, float)) and not isinstance(intensity, bool):
            st.intensity = max(0.0, min(3.0, float(intensity)))
        if (
            element in ("argon", "neon")
            and isinstance(voltage_kv, (int, float))
            and not isinstance(voltage_kv, bool)
        ):
            st.voltage_kv = max(0.0, min(20.0, float(voltage_kv)))
        if (
            element in ("carbon", "hydrogen")
            and isinstance(flame_turbulence, (int, float))
            and not isinstance(flame_turbulence, bool)
        ):
            st.flame_turbulence = max(0.0, min(5.0, float(flame_turbulence)))

    # ------------------------------------------------------------------
    # Single-Flight Render Execution (Atomic Zero-Await Lock)
    # ------------------------------------------------------------------

    async def _render_heartbeat(
        self,
        render_id: str,
        job_snapshot: dict[str, Any],
        started_monotonic: float,
    ) -> None:
        try:
            while True:
                await asyncio.sleep(1.5)
                elapsed_ms = int((time.monotonic() - started_monotonic) * 1000)
                await self.ws_hub.broadcast(
                    "render_progress",
                    {
                        "render_id": render_id,
                        "phase": "rendering",
                        "status": "rendering",
                        "elapsed_ms": elapsed_ms,
                        "camera": job_snapshot.get("camera"),
                        "width": job_snapshot.get("width"),
                        "height": job_snapshot.get("height"),
                        "samples": job_snapshot.get("samples"),
                        "preset": job_snapshot.get("preset"),
                    },
                )
        except asyncio.CancelledError:
            return

    def acquire_build_job(self, preset: str) -> dict[str, Any]:
        """Atomically acquire single-flight active job slot for `/api/scene/build` (zero-await)."""
        if self._active_job is not None:
            raise RenderConflictError(self._active_job)
        job_snapshot: dict[str, Any] = {
            "render_id": f"bld_{uuid.uuid4().hex[:12]}",
            "type": "build",
            "preset": str(preset),
            "started_at": utc_now_iso(),
        }
        self._active_job = job_snapshot
        return job_snapshot

    def release_build_job(self, job_snapshot: dict[str, Any]) -> None:
        """Release the single-flight build job slot if still owned by `job_snapshot`."""
        if self._active_job is job_snapshot:
            self._active_job = None

    async def execute_render(self, req: RenderRequest) -> tuple[str, dict[str, Any]]:
        """Acquire atomic single-flight render lock, execute render tool, and broadcast progress."""
        # Atomic zero-await check-and-acquire
        if self._active_job is not None:
            raise RenderConflictError(self._active_job)

        render_id = f"rnd_{uuid.uuid4().hex[:12]}"
        effective_width, effective_height, effective_samples = (
            req.effective_dimensions_and_samples()
        )
        effective_camera = req.camera or self._active_camera
        job_snapshot: dict[str, Any] = {
            "render_id": render_id,
            "type": "render",
            "preset": req.preset,
            "camera": effective_camera,
            "frame": req.frame,
            "width": effective_width,
            "height": effective_height,
            "samples": effective_samples,
            "started_at": utc_now_iso(),
        }
        t0 = time.monotonic()
        tool_name = "render_final" if req.preset == "hero" else "render_preview"
        tool_args: dict[str, Any] = {
            "width": effective_width,
            "height": effective_height,
            "samples": effective_samples,
            "glare": req.glare,
            "denoise": req.denoise,
            "return_image": False,
        }
        if req.camera is not None:
            tool_args["camera"] = req.camera
        if req.frame is not None:
            tool_args["frame"] = req.frame

        heartbeat: asyncio.Task[None] | None = None
        cv_render: contextvars.Token[bool] | None = None
        cv_rest: contextvars.Token[bool] | None = None
        complete_payload: dict[str, Any] = {
            "render_id": render_id,
            "status": "error",
            "duration_ms": 0,
        }

        self._active_job = job_snapshot
        try:
            await self.ws_hub.broadcast(
                "render_progress",
                {
                    "render_id": render_id,
                    "phase": "started",
                    "status": "started",
                    "progress": 0.0,
                    "preset": req.preset,
                    "camera": effective_camera,
                    "frame": req.frame,
                    "width": effective_width,
                    "height": effective_height,
                    "samples": effective_samples,
                },
            )
            heartbeat = asyncio.create_task(
                self._render_heartbeat(render_id, job_snapshot, t0),
                name=f"render-hb-{render_id}",
            )
            cv_render = _IN_SUPERVISED_RENDER.set(True)
            cv_rest = _IN_SUPERVISED_REST.set(True)

            tool_res = await self.mcp_app.call_tool_direct(tool_name, tool_args)
            duration_ms = int((time.monotonic() - t0) * 1000)
            if tool_res.get("isError"):
                err_code, err_msg, _ = parse_mcp_tool_error(tool_res)
                complete_payload = {
                    "render_id": render_id,
                    "status": "error",
                    "error_code": err_code,
                    "message": err_msg,
                    "duration_ms": duration_ms,
                }
            else:
                sc = tool_res.get("structuredContent") or {}
                rel_path = str(sc.get("relative_path") or "")
                cam_used = str(sc.get("camera") or effective_camera)
                if rel_path:
                    self.record_render_metadata(
                        rel_path,
                        camera=cam_used,
                        render_id=render_id,
                    )
                complete_payload = {
                    "render_id": render_id,
                    "status": "ok",
                    "image_url": f"/artifacts/{rel_path}" if rel_path else None,
                    "camera": cam_used,
                    "width": int(sc.get("width") or effective_width),
                    "height": int(sc.get("height") or effective_height),
                    "samples": int(sc.get("samples") or effective_samples),
                    "sha256": str(sc.get("sha256") or ""),
                    "duration_ms": duration_ms,
                }
            return render_id, tool_res
        except asyncio.CancelledError:
            complete_payload = {
                "render_id": render_id,
                "status": "error",
                "error_code": "CANCELLED",
                "message": "Render cancelled",
                "duration_ms": int((time.monotonic() - t0) * 1000),
            }
            raise
        except Exception as exc:
            complete_payload = {
                "render_id": render_id,
                "status": "error",
                "error_code": getattr(exc, "error_code", "EXECUTION_ERROR"),
                "message": str(exc),
                "duration_ms": int((time.monotonic() - t0) * 1000),
            }
            raise
        finally:
            try:
                if heartbeat is not None:
                    heartbeat.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await heartbeat
            finally:
                if cv_rest is not None:
                    _IN_SUPERVISED_REST.reset(cv_rest)
                if cv_render is not None:
                    _IN_SUPERVISED_RENDER.reset(cv_render)
                # CRITICAL: Clear active job STRICTLY BEFORE broadcasting render_complete!
                self._active_job = None
            with contextlib.suppress(BaseException):
                await asyncio.shield(
                    self.ws_hub.broadcast("render_complete", complete_payload)
                )
