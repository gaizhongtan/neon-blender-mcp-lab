"""Pure-stdlib NUL-delimited JSON TCP protocol & HMAC-SHA256 auth codec.

Shared directly between `blender_addon/` (Blender 5.2 bundled Python 3.13)
and `mcp_server/` (host Python 3.12) to guarantee zero framing or HMAC drift.
MUST NOT import `bpy` or any third-party packages.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import stat
import sys
from typing import Any

DEFAULT_HOST: str = "127.0.0.1"
DEFAULT_PORT: int = 9876
MAX_FRAME_BYTES: int = 10 * 1024 * 1024  # 10 MiB
MAX_PAYLOAD_BYTES: int = MAX_FRAME_BYTES
CLIENT_READ_TIMEOUT: float = 10.0
WRITE_DRAIN_TIMEOUT: float = 30.0
RECV_BUFFER_SIZE: int = 4096

# Standard bridge error codes (PROJECT.md §2)
ERROR_SANDBOX_VIOLATION = "SANDBOX_VIOLATION"
ERROR_EXECUTION_ERROR = "EXECUTION_ERROR"
ERROR_UNKNOWN_COMMAND = "UNKNOWN_COMMAND"
ERROR_AUTH_FAILED = "AUTH_FAILED"
ERROR_REQUEST_TOO_LARGE = "REQUEST_TOO_LARGE"
ERROR_INVALID_JSON = "INVALID_JSON"
ERROR_SCENE_BUILDER_NOT_INSTALLED = "SCENE_BUILDER_NOT_INSTALLED"
ERROR_TIMEOUT = "TIMEOUT"
ERROR_INVALID_PARAMS = "INVALID_PARAMS"


class ProtocolError(Exception):
    """Base protocol error carrying a structured bridge error_code."""

    error_code: str = ERROR_INVALID_JSON

    def __init__(self, message: str, *, error_code: str | None = None) -> None:
        super().__init__(message)
        if error_code is not None:
            self.error_code = error_code
        self.message = message


class FrameTooLargeError(ProtocolError):
    """Raised when a frame exceeds MAX_FRAME_BYTES."""

    error_code: str = ERROR_REQUEST_TOO_LARGE


RequestTooLargeError = FrameTooLargeError


class InvalidJsonError(ProtocolError):
    """Raised when a frame is not valid UTF-8 JSON object."""

    error_code: str = ERROR_INVALID_JSON


class AuthError(ProtocolError):
    """Raised when HMAC-SHA256 request authentication fails."""

    error_code: str = ERROR_AUTH_FAILED


def encode_frame(
    payload: dict[str, Any],
    *,
    strict_json: bool = True,
    max_bytes: int = MAX_FRAME_BYTES,
) -> bytes:
    """Serialize a JSON dict to a NUL-terminated UTF-8 wire frame.

    `ensure_ascii=True` escapes any embedded NUL character as `\\u0000`, ensuring
    that the single trailing `b"\\x00"` is always the unambiguous frame delimiter.
    """
    if not isinstance(payload, dict):
        raise TypeError("Bridge frame payload must be a dict")
    if strict_json:
        serialized = json.dumps(
            payload,
            ensure_ascii=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    else:
        serialized = json.dumps(
            payload,
            ensure_ascii=True,
            separators=(",", ":"),
            default=repr,
        )
    raw = serialized.encode("utf-8")
    if len(raw) > max_bytes:
        raise FrameTooLargeError(
            f"Encoded frame ({len(raw)} bytes) exceeds {max_bytes} byte limit"
        )
    return raw + b"\x00"


encode_message = encode_frame


def decode_frame(
    raw: bytes,
    *,
    max_bytes: int = MAX_FRAME_BYTES,
) -> dict[str, Any]:
    """Decode a single frame payload (without trailing NUL) into a dict."""
    if len(raw) > max_bytes:
        raise FrameTooLargeError(
            f"Frame size ({len(raw)} bytes) exceeds {max_bytes} byte limit"
        )
    if b"\x00" in raw:
        raise InvalidJsonError("Frame contains unexpected embedded NUL byte")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidJsonError(f"Frame is not valid UTF-8: {exc}") from exc
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise InvalidJsonError(f"Malformed JSON frame: {exc}") from exc
    if not isinstance(obj, dict):
        raise InvalidJsonError("Bridge frame JSON root must be an object")
    return obj


decode_message = decode_frame


class FrameDecoder:
    """Incremental NUL-delimited frame extractor with strict pre-delimiter cap.

    Handles arbitrarily fragmented chunks (including 1 byte at a time) and
    multiple pipelined frames arriving in a single TCP `recv()`.
    """

    def __init__(self, max_bytes: int = MAX_FRAME_BYTES) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self.max_bytes = max_bytes
        self._buf = bytearray()

    def feed(self, chunk: bytes) -> list[bytes]:
        """Append incoming bytes and return all complete raw frames (without NUL).

        Raises FrameTooLargeError immediately if any complete or incomplete frame
        exceeds `self.max_bytes`, clearing the internal buffer to prevent
        unbounded memory growth.
        """
        if not chunk:
            return []
        self._buf.extend(chunk)
        frames: list[bytes] = []
        while True:
            idx = self._buf.find(b"\x00")
            if idx == -1:
                break
            if idx > self.max_bytes:
                self._buf.clear()
                raise FrameTooLargeError(
                    f"Request frame ({idx} bytes) exceeds {self.max_bytes} byte limit"
                )
            frames.append(bytes(self._buf[:idx]))
            del self._buf[: idx + 1]

        if len(self._buf) > self.max_bytes:
            oversize = len(self._buf)
            self._buf.clear()
            raise FrameTooLargeError(
                f"Incomplete request ({oversize} bytes) exceeds {self.max_bytes} byte limit"
            )
        return frames

    def has_incomplete(self) -> bool:
        """Return True when unread bytes remain without a terminating NUL."""
        return len(self._buf) > 0

    def buffered_bytes(self) -> int:
        return len(self._buf)

    def clear(self) -> None:
        self._buf.clear()


def canonical_payload_json(payload: dict[str, Any]) -> str:
    """Deterministic canonical JSON serialization (without 'auth') across Py 3.12/3.13."""
    body = {k: v for k, v in payload.items() if k != "auth"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def compute_hmac(payload: dict[str, Any], token: str, nonce: str) -> str:
    """Compute hex HMAC-SHA256 over `canonical_payload_without_auth + ':' + nonce`."""
    canonical = canonical_payload_json(payload)
    msg = f"{canonical}:{nonce}".encode("utf-8")
    return hmac.new(token.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def sign_request(
    payload: dict[str, Any],
    token: str,
    *,
    nonce: str | None = None,
) -> dict[str, Any]:
    """Return a shallow copy of `payload` signed with HMAC-SHA256 auth block."""
    if not token:
        raise ValueError("HMAC auth token must be non-empty")
    actual_nonce = nonce if nonce is not None else secrets.token_hex(16)
    if not isinstance(actual_nonce, str) or not actual_nonce:
        raise ValueError("HMAC nonce must be a non-empty string")
    body = {k: v for k, v in payload.items() if k != "auth"}
    digest = compute_hmac(body, token, actual_nonce)
    body["auth"] = {"nonce": actual_nonce, "hmac": digest}
    return body


def verify_request(payload: dict[str, Any], token: str | None) -> bool:
    """Verify optional HMAC-SHA256 auth block using constant-time compare_digest."""
    if token is None:
        return True
    if not isinstance(token, str) or token == "":
        return False
    auth = payload.get("auth")
    if not isinstance(auth, dict):
        return False
    nonce = auth.get("nonce")
    provided = auth.get("hmac")
    if (
        not isinstance(nonce, str)
        or not nonce
        or not isinstance(provided, str)
        or not provided
    ):
        return False
    expected = compute_hmac(payload, token, nonce)
    return hmac.compare_digest(expected, provided)


def require_valid_auth(payload: dict[str, Any], token: str | None) -> None:
    """Raise AuthError if HMAC verification fails."""
    if not verify_request(payload, token):
        raise AuthError("Authentication failed: invalid or missing HMAC signature")


def write_token_file(path: str | os.PathLike[str], token: str) -> str:
    """Atomically write an auth token file with strict 0600 permissions."""
    if not token or not token.strip():
        raise ValueError("Token must be a non-empty string")
    target = os.fspath(path)
    parent = os.path.dirname(os.path.abspath(target))
    if parent:
        os.makedirs(parent, mode=0o700, exist_ok=True)
    tmp_path = f"{target}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, (token.strip() + "\n").encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp_path, target)
    return target


def load_auth_token(
    token_file_override: str | os.PathLike[str] | None = None,
    *,
    require_mode_0600: bool = True,
) -> str | None:
    """Resolve optional auth token from explicit file, BLENDER_MCP_TOKEN, or BLENDER_MCP_TOKEN_FILE.

    Fails closed (raises FileNotFoundError) if a token file path is explicitly
    configured but missing on disk.
    """
    if token_file_override is not None:
        return _read_token_file(os.fspath(token_file_override), require_mode_0600=require_mode_0600)

    env_token = os.environ.get("BLENDER_MCP_TOKEN")
    if env_token is not None and env_token.strip():
        return env_token.strip()

    env_file = os.environ.get("BLENDER_MCP_TOKEN_FILE")
    if env_file is not None and env_file.strip():
        return _read_token_file(env_file.strip(), require_mode_0600=require_mode_0600)

    return None


def _read_token_file(path: str, *, require_mode_0600: bool) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Configured auth token file not found: {path}")
    st = os.stat(path)
    perm_bits = stat.S_IMODE(st.st_mode)
    if perm_bits & 0o077:
        msg = f"Auth token file {path!r} has insecure permissions {oct(perm_bits)} (expected 0o600)"
        if require_mode_0600:
            raise PermissionError(msg)
        print(f"[blender_addon.protocol] WARNING: {msg}", file=sys.stderr, flush=True)
    with open(path, "r", encoding="utf-8") as fh:
        token = fh.read().strip()
    if not token:
        raise ValueError(f"Auth token file is empty: {path}")
    return token


def ok_response(
    result: Any,
    *,
    stdout: str = "",
    stderr: str = "",
    duration_ms: int = 0,
) -> dict[str, Any]:
    """Build standard success response envelope."""
    return {
        "status": "ok",
        "result": result,
        "stdout": stdout,
        "stderr": stderr,
        "duration_ms": int(max(0, duration_ms)),
    }


def error_response(
    error_code: str,
    message: str,
    *,
    traceback_str: str = "",
    stdout: str = "",
    stderr: str = "",
    duration_ms: int = 0,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build standard error response envelope."""
    payload: dict[str, Any] = {
        "status": "error",
        "error_code": error_code,
        "message": message,
        "traceback": traceback_str,
        "stdout": stdout,
        "stderr": stderr,
        "duration_ms": int(max(0, duration_ms)),
    }
    if details:
        payload["details"] = details
    return payload
