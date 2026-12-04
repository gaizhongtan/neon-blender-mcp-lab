"""Loopback TCP client speaking NUL-delimited JSON + optional HMAC to `blender_addon/`.

Imports `blender_addon.protocol` directly so wire framing, size limits, and
HMAC-SHA256 canonicalization are guaranteed byte-for-byte identical.
"""

from __future__ import annotations

import asyncio
import math
import socket
import threading
import time
from typing import Any

from blender_addon.protocol import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    ERROR_AUTH_FAILED,
    ERROR_EXECUTION_ERROR,
    ERROR_TIMEOUT,
    MAX_FRAME_BYTES,
    RECV_BUFFER_SIZE,
    FrameDecoder,
    ProtocolError,
    decode_frame,
    encode_frame,
    sign_request,
)


class BridgeError(Exception):
    """Structured error raised when communicating with or executing in Blender."""

    def __init__(
        self,
        error_code: str,
        message: str,
        *,
        traceback_str: str = "",
        stdout: str = "",
        stderr: str = "",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.traceback = traceback_str
        self.stdout = stdout
        self.stderr = stderr
        self.details = details or {}


class BridgeConnectionError(BridgeError):
    """Raised when the Blender TCP bridge cannot be reached."""

    def __init__(self, message: str) -> None:
        super().__init__("BRIDGE_UNAVAILABLE", message)


class BridgeTimeoutError(BridgeError):
    """Raised when a bridge request times out."""

    def __init__(self, message: str) -> None:
        super().__init__(ERROR_TIMEOUT, message)


class BridgeAuthError(BridgeError):
    """Raised when the bridge rejects HMAC authentication."""

    def __init__(self, message: str) -> None:
        super().__init__(ERROR_AUTH_FAILED, message)


class BlenderBridgeClient:
    """Thread-safe loopback TCP client for `blender_addon`."""

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        *,
        timeout_sec: float = 300.0,
        auth_token: str | None = None,
        max_retries: int = 2,
        retry_backoff_sec: float = 0.15,
        max_frame_bytes: int = MAX_FRAME_BYTES,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.timeout_sec = float(timeout_sec)
        self.auth_token = auth_token
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_sec = float(retry_backoff_sec)
        self.max_frame_bytes = max_frame_bytes
        self._endpoint_lock = threading.Lock()

    def update_endpoint(
        self,
        host: str,
        port: int,
        *,
        auth_token: str | None = None,
    ) -> None:
        """Update target Blender daemon endpoint dynamically (used by M4 supervisor)."""
        with self._endpoint_lock:
            self.host = host
            self.port = int(port)
            if auth_token is not None:
                self.auth_token = auth_token

    def send_request(
        self,
        payload: dict[str, Any],
        *,
        timeout_sec: float | None = None,
        retries: int | None = None,
    ) -> dict[str, Any]:
        """Send one framed request over TCP and return the decoded response envelope."""
        effective_timeout = float(timeout_sec if timeout_sec is not None else self.timeout_sec)
        if not math.isfinite(effective_timeout) or effective_timeout <= 0.0:
            raise ValueError("timeout_sec must be a positive finite number")
        attempts = (self.max_retries if retries is None else max(0, int(retries))) + 1

        with self._endpoint_lock:
            host = self.host
            port = self.port
            auth_token = self.auth_token

        wire_payload = (
            sign_request(payload, auth_token)
            if auth_token is not None
            else dict(payload)
        )
        wire_bytes = encode_frame(wire_payload, strict_json=True, max_bytes=self.max_frame_bytes)

        last_conn_err: OSError | None = None
        for attempt in range(attempts):
            try:
                return self._round_trip(wire_bytes, effective_timeout, host=host, port=port)
            except (ConnectionRefusedError, ConnectionResetError, FileNotFoundError, OSError) as exc:
                if isinstance(exc, (socket.timeout, TimeoutError)):
                    raise BridgeTimeoutError(
                        f"Timed out after {effective_timeout:.1f}s waiting for Blender bridge at {host}:{port}"
                    ) from exc
                last_conn_err = exc
                if attempt + 1 < attempts:
                    time.sleep(self.retry_backoff_sec * (attempt + 1))
                    continue
                raise BridgeConnectionError(
                    f"Could not connect to Blender bridge at {host}:{port}: {exc}"
                ) from exc

        raise BridgeConnectionError(
            f"Could not connect to Blender bridge at {host}:{port}: {last_conn_err}"
        )

    def _round_trip(
        self,
        wire_bytes: bytes,
        timeout_sec: float,
        *,
        host: str | None = None,
        port: int | None = None,
    ) -> dict[str, Any]:
        target_host = self.host if host is None else host
        target_port = self.port if port is None else port
        deadline = time.monotonic() + timeout_sec
        connect_timeout = min(timeout_sec, 5.0)
        sock = socket.create_connection((target_host, target_port), timeout=connect_timeout)
        with sock:
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise TimeoutError("Bridge request timed out before sending payload")
                sock.settimeout(remaining)
                sock.sendall(wire_bytes)

                decoder = FrameDecoder(max_bytes=self.max_frame_bytes)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        raise TimeoutError("Bridge request timed out while reading response")
                    sock.settimeout(remaining)
                    chunk = sock.recv(RECV_BUFFER_SIZE)
                    if not chunk:
                        raise BridgeConnectionError(
                            f"Blender bridge at {target_host}:{target_port} closed connection before replying"
                        )
                    try:
                        frames = decoder.feed(chunk)
                    except ProtocolError as exc:
                        raise BridgeError(exc.error_code, exc.message) from exc
                    if frames:
                        try:
                            return decode_frame(frames[0], max_bytes=self.max_frame_bytes)
                        except ProtocolError as exc:
                            raise BridgeError(exc.error_code, exc.message) from exc
            except (socket.timeout, TimeoutError):
                raise
            except BridgeError:
                raise
            except OSError as exc:
                # Never retry post-connect transport errors to avoid re-executing non-idempotent commands.
                raise BridgeConnectionError(
                    f"Connection to Blender bridge at {target_host}:{target_port} lost during request: {exc}"
                ) from exc

    def _unwrap_response(self, resp: dict[str, Any]) -> dict[str, Any]:
        status = resp.get("status")
        if status == "ok":
            return resp
        code = str(resp.get("error_code") or ERROR_EXECUTION_ERROR)
        msg = str(resp.get("message") or "Unknown Blender bridge error")
        if code == ERROR_AUTH_FAILED:
            raise BridgeAuthError(msg)
        if code == ERROR_TIMEOUT:
            raise BridgeTimeoutError(msg)
        raise BridgeError(
            code,
            msg,
            traceback_str=str(resp.get("traceback") or ""),
            stdout=str(resp.get("stdout") or ""),
            stderr=str(resp.get("stderr") or ""),
            details=resp.get("details") if isinstance(resp.get("details"), dict) else None,
        )

    def ping(self, *, timeout_sec: float = 5.0) -> dict[str, Any]:
        resp = self._unwrap_response(
            self.send_request({"type": "ping"}, timeout_sec=timeout_sec, retries=0)
        )
        return dict(resp.get("result") or {})

    def call_command(
        self,
        command: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        resp = self._unwrap_response(
            self.send_request(
                {"type": "command", "command": command, "params": params or {}},
                timeout_sec=timeout_sec,
            )
        )
        return resp

    def execute_code(
        self,
        code: str,
        *,
        strict_json: bool = False,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        resp = self._unwrap_response(
            self.send_request(
                {"type": "execute", "code": code, "strict_json": strict_json},
                timeout_sec=timeout_sec,
            )
        )
        return resp

    # Async wrappers so MCPServer async tools never block the asyncio event loop
    async def async_ping(self, *, timeout_sec: float = 5.0) -> dict[str, Any]:
        return await asyncio.to_thread(self.ping, timeout_sec=timeout_sec)

    async def async_call_command(
        self,
        command: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            self.call_command, command, params, timeout_sec=timeout_sec
        )

    async def async_execute_code(
        self,
        code: str,
        *,
        strict_json: bool = False,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            self.execute_code,
            code,
            strict_json=strict_json,
            timeout_sec=timeout_sec,
        )
