"""Official MCP Python SDK v2 (`mcp>=2.0,<3`) server for Neon Blender MCP Lab.

Supports:
  - Dual transport: `stdio` (zero stdout pollution) & `Streamable HTTP` (`/mcp`)
  - Strict outer ASGI `OriginValidationMiddleware` returning HTTP 403 immediately
    on invalid/external/null/malformed/prefix-bypass `Origin` headers
  - All 13 MCP tools (PROJECT.md §3), 5 `blender://` resources, and 3 prompts
  - Pre-bridge AST `safe_mode` & `realpath` `PathJail` security guardrails
  - Clean M4 `workbench_api` integration facade (`BlenderMCPApp`, `create_mcp_server`)
"""

from __future__ import annotations

import base64
import collections
import contextlib
import contextvars
import datetime
import inspect
import json
import logging
import math
import re
import secrets
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, AsyncIterator, Awaitable, Callable, Literal, Sequence
from urllib.parse import urlsplit

import uvicorn
from mcp.server import MCPServer
from mcp.server.mcpserver import Message, UserMessage
from mcp.server.mcpserver.exceptions import ResourceError
from mcp.server.streamable_http_manager import StreamableHTTPASGIApp
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import (
    CallToolResult,
    ImageContent,
    TextContent,
    ToolAnnotations,
)
from pydantic import BeforeValidator
from starlette.applications import Starlette
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from mcp_server.bridge_client import BlenderBridgeClient, BridgeConnectionError, BridgeError
from mcp_server.cli_runner import BlenderCLIRunner
from mcp_server.config import ServerConfig
from mcp_server.path_jail import PathJail, PathViolation
from mcp_server.safe_mode import SandboxViolation, validate_code

logger = logging.getLogger("neon_blender_mcp")

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_SAFE_SYMBOL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*$")
_INSPECT_ROOTS = frozenset({"bpy", "bmesh", "mathutils", "gpu"})

_CALL_SOURCE: contextvars.ContextVar[Literal["mcp_wire", "direct_api"]] = (
    contextvars.ContextVar("_mcp_call_source", default="mcp_wire")
)
_CALL_AUDITED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_mcp_call_audited", default=False
)

CameraPresetLiteral = Literal[
    "hero_wide",
    "triptych_maxres",
    "argon_closeup",
    "carbon_closeup",
    "hydrogen_closeup",
    "neon_closeup",
    "overhead",
    "S01",
    "S02",
    "S03",
    "S04",
    "S05",
    "S06",
    "S07",
    "S08",
    "S09",
    "S10",
    "S11",
    "S12",
    "S13",
    "S14",
    "S15",
    "S16",
    "S17",
    "S18",
    "S19",
]

LabPresetLiteral = Literal[
    "full_lit",
    "triptych_unlit_neon",
    "argon_solo",
    "all_off",
    "animated_20shot",
]

ElementLiteral = Literal["argon", "carbon", "hydrogen", "neon"]
PrimitiveLiteral = Literal["CUBE", "SPHERE", "CYLINDER", "CONE", "TORUS", "PLANE", "EMPTY"]
RenderEngineLiteral = Literal["CYCLES", "BLENDER_WORKBENCH", "BLENDER_EEVEE"]
ExportFormatLiteral = Literal["glb", "gltf", "blend", "obj", "stl"]


def _reject_bool_numeric(value: Any) -> Any:
    """Reject Python bools before Pydantic v2 numeric coercion while preserving int/float."""
    if isinstance(value, bool):
        raise ValueError("boolean values are not valid numbers")
    return value


StrictFloat = Annotated[float, BeforeValidator(_reject_bool_numeric)]
StrictInt = Annotated[int, BeforeValidator(_reject_bool_numeric)]

ELEMENTS_SPEC: dict[str, Any] = {
    "title": "Gemini Elements 3D: Gemini 4 Neon — Lab Bench Physical & Spectral Reference",
    "coordinate_system": {
        "units": "meters",
        "up_axis": "+Z",
        "back_axis": "+Y",
        "right_axis": "+X",
        "benchtop_z": 0.0,
        "station_spacing_m": 0.36,
    },
    "stations": {
        "argon": {
            "symbol": "Ar",
            "atomic_number": 18,
            "station_index": 1,
            "channel": "CH. 1",
            "x_m": -0.54,
            "y_m": 0.0,
            "apparatus": "Plucker/Geissler borosilicate discharge tube + brass HV socket + G-5000 PSU (left)",
            "pressure_torr": 4.2,
            "voltage_kv": 5.0,
            "current_ma_rms": 18.0,
            "spectral_nm": [415.9, 420.1, 451.1],
            "hex_palette": ["#6A4CFF", "#9C7EFF", "#D8CCFF"],
            "rear_gas_valve": "closed_unconnected",
            "tape_label": ["Argon"],
            "psu_serial": "54-0017",
        },
        "carbon": {
            "symbol": "C (CH4)",
            "atomic_number": 6,
            "station_index": 2,
            "x_m": -0.18,
            "y_m": 0.0,
            "apparatus": "Tirrill H-4000 Bunsen burner (partially closed air collar) + clamped rubber gas hose",
            "spectral_nm": [473.7, 516.5],
            "soot_temp_k": 1400,
            "hex_palette": ["#00E5FF", "#FFAA22", "#FF6B10"],
            "rear_gas_valve": "open_connected",
            "tape_label": ["Carbon", "(CH\u2084)"],
        },
        "hydrogen": {
            "symbol": "H2",
            "atomic_number": 1,
            "station_index": 3,
            "x_m": 0.18,
            "y_m": 0.0,
            "apparatus": "Tirrill H-4000 Bunsen burner (fully open air collar exposing brass spud jet) + clamped rubber gas hose",
            "spectral_nm": [310.0, 410.2, 434.0],
            "hex_palette": ["#3B6CFF", "#74A8FF", "#B8D8FF"],
            "rear_gas_valve": "open_connected",
            "tape_label": ["Hydrogen"],
        },
        "neon": {
            "symbol": "Ne",
            "atomic_number": 10,
            "station_index": 4,
            "channel": "CH. 4",
            "x_m": 0.54,
            "y_m": 0.0,
            "apparatus": "Plucker/Geissler borosilicate discharge tube + brass HV socket + G-5000 PSU (right, mirrored)",
            "pressure_torr": 5.5,
            "voltage_kv": 5.0,
            "current_ma_rms": 18.0,
            "spectral_nm": [585.2, 614.3, 640.2],
            "hex_palette": ["#FF2A18", "#FF6430", "#FFB088"],
            "rear_gas_valve": "closed_unconnected",
            "tape_label": ["Neon"],
            "psu_serial": "54-0024",
        },
    },
}


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")


def _sanitize_arguments(args: dict[str, Any], max_str_len: int = 2048) -> dict[str, Any]:
    clean: dict[str, Any] = {}
    for k, v in args.items():
        if isinstance(v, str) and len(v) > max_str_len:
            clean[k] = v[:max_str_len] + f"... <truncated {len(v) - max_str_len} chars>"
        else:
            clean[k] = v
    return clean


@dataclass(slots=True)
class AuditEntry:
    """Single recorded MCP tool invocation (shared by wire and direct API calls)."""

    id: str
    timestamp: str
    source: Literal["mcp_wire", "direct_api"]
    tool_name: str
    arguments: dict[str, Any]
    is_error: bool
    duration_ms: int
    error_message: str | None = None
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "source": self.source,
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "is_error": self.is_error,
            "duration_ms": self.duration_ms,
            "error_message": self.error_message,
            "summary": self.summary,
        }


ToolCallListener = Callable[[AuditEntry], Awaitable[None] | None]


class AuditLogger:
    """Bounded in-memory tool call audit log with sync/async subscriber hooks."""

    def __init__(self, maxlen: int = 500) -> None:
        self._entries: collections.deque[AuditEntry] = collections.deque(maxlen=maxlen)
        self._listeners: list[ToolCallListener] = []

    def add_listener(self, listener: ToolCallListener) -> Callable[[], None]:
        self._listeners.append(listener)

        def _unsubscribe() -> None:
            try:
                self._listeners.remove(listener)
            except ValueError:
                pass

        return _unsubscribe

    async def record(self, entry: AuditEntry) -> None:
        self._entries.append(entry)
        for listener in list(self._listeners):
            try:
                res = listener(entry)
                if inspect.isawaitable(res):
                    await res
            except Exception as exc:
                logger.warning("Audit listener error for %s: %s", entry.tool_name, exc)

    def recent(self, limit: int = 100) -> list[dict[str, Any]]:
        clamped = max(1, min(500, int(limit)))
        items = list(self._entries)[-clamped:]
        return [e.to_dict() for e in items]


def _canonicalize_origin(origin: str) -> str | None:
    """Parse and canonicalize an HTTP `Origin` (`scheme://host[:port]`), or return None."""
    if (
        not origin
        or origin.strip() != origin
        or any(ch.isspace() for ch in origin)
        or origin.lower() == "null"
    ):
        return None
    try:
        parsed = urlsplit(origin)
        port = parsed.port  # Validates numeric port; rejects e.g. '80.evil.com', '99999', 'abc'
    except ValueError:
        return None
    if port is not None and port == 0:
        return None
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if parsed.path != "" or parsed.query != "" or parsed.fragment != "":
        return None
    hostname = (parsed.hostname or "").lower()
    if not hostname:
        return None
    host_part = f"[{hostname}]" if ":" in hostname else hostname
    expected_netloc = f"{host_part}:{port}" if port is not None else host_part
    canonical = f"{scheme}://{expected_netloc}"
    if origin.lower() != canonical:
        return None
    return canonical


def _normalize_security_origin(origin: str) -> str:
    if origin.endswith(":*"):
        base = _canonicalize_origin(origin[:-2])
        return f"{base}:*" if base is not None else origin.lower()
    canonical = _canonicalize_origin(origin)
    return canonical if canonical is not None else origin.lower()


def is_allowed_origin(
    origin: str,
    extra_allowed: set[str] | frozenset[str] = frozenset(),
) -> bool:
    """Strictly validate an HTTP `Origin` header via `urllib.parse.urlsplit`.

    Closes prefix-match bypasses (`http://localhost:80.evil.com`), userinfo
    bypasses (`http://localhost:80@evil.com`), empty-port trailing colons
    (`http://localhost:`), `Origin: null`, and path/query smuggling.
    """
    canonical = _canonicalize_origin(origin)
    if canonical is None:
        return False
    if extra_allowed:
        for entry in extra_allowed:
            if entry.endswith(":*"):
                base = _canonicalize_origin(entry[:-2])
                if (
                    base is not None
                    and urlsplit(base).port is None
                    and canonical.startswith(base + ":")
                ):
                    return True
            else:
                norm_entry = _canonicalize_origin(entry)
                if norm_entry is not None and canonical == norm_entry:
                    return True
    hostname = (urlsplit(canonical).hostname or "").lower()
    return hostname in _LOOPBACK_HOSTS


class OriginValidationMiddleware:
    """Outer ASGI middleware enforcing MCP Streamable HTTP Origin validation.

    Runs BEFORE session-ID admission, Content-Type parsing, or Host checks so
    any invalid or duplicate `Origin` header immediately receives HTTP `403 Forbidden`,
    and valid mixed-case origins are canonicalized to lowercase for downstream checks.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        protected_paths: tuple[str, ...] = ("/mcp",),
        allowed_origins: Sequence[str] = (),
        extra_allowed_origins: Sequence[str] = (),
    ) -> None:
        self.app = app
        self.protected_paths = tuple(protected_paths)
        self.extra_allowed = frozenset((*allowed_origins, *extra_allowed_origins))

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            path = scope.get("path", "")
            matches_path = not self.protected_paths or any(
                path == p or path.startswith(p.rstrip("/") + "/")
                for p in self.protected_paths
            )
            if matches_path:
                origins = Headers(scope=scope).getlist("origin")
                if len(origins) > 1:
                    resp = JSONResponse(
                        {"error": "Forbidden: duplicate Origin header"},
                        status_code=403,
                    )
                    await resp(scope, receive, send)
                    return
                if len(origins) == 1:
                    origin = origins[0]
                    if not is_allowed_origin(origin, self.extra_allowed):
                        resp = JSONResponse(
                            {"error": "Forbidden: invalid Origin header"},
                            status_code=403,
                        )
                        await resp(scope, receive, send)
                        return
                    canonical = _canonicalize_origin(origin)
                    if canonical is not None and canonical != origin:
                        canonical_bytes = canonical.encode("latin-1")
                        raw_headers = scope.get("headers", ())
                        new_headers = [
                            (k, canonical_bytes if k.lower() == b"origin" else v)
                            for k, v in raw_headers
                        ]
                        scope = {**scope, "headers": new_headers}
        await self.app(scope, receive, send)


StrictOriginMiddleware = OriginValidationMiddleware


def build_transport_security(
    *,
    extra_hosts: Sequence[str] = (),
    extra_origins: Sequence[str] = (),
) -> TransportSecuritySettings:
    """Explicit TransportSecuritySettings permitting both bare and port-qualified loopback hosts."""
    norm_extra_origins = [_normalize_security_origin(o) for o in extra_origins]
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[
            "127.0.0.1",
            "127.0.0.1:*",
            "localhost",
            "localhost:*",
            "[::1]",
            "[::1]:*",
            "testserver",
            "testserver:*",
            *extra_hosts,
        ],
        allowed_origins=[
            "http://127.0.0.1",
            "http://127.0.0.1:*",
            "https://127.0.0.1",
            "https://127.0.0.1:*",
            "http://localhost",
            "http://localhost:*",
            "https://localhost",
            "https://localhost:*",
            "http://[::1]",
            "http://[::1]:*",
            "https://[::1]",
            "https://[::1]:*",
            *norm_extra_origins,
        ],
    )


def _ok_result(
    payload: dict[str, Any],
    *,
    image_bytes: bytes | None = None,
    image_mime: str = "image/png",
) -> CallToolResult:
    blocks: list[TextContent | ImageContent] = [
        TextContent(type="text", text=json.dumps(payload, indent=2, ensure_ascii=False))
    ]
    if image_bytes is not None:
        blocks.append(
            ImageContent(
                type="image",
                data=base64.b64encode(image_bytes).decode("ascii"),
                mime_type=image_mime,
            )
        )
    return CallToolResult(
        content=blocks,
        structured_content=payload,
        is_error=False,
    )


def _error_result(
    error_code: str,
    message: str,
    *,
    details: dict[str, Any] | None = None,
) -> CallToolResult:
    body: dict[str, Any] = {"error_code": error_code, "message": message}
    if details:
        body["details"] = details
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(body, indent=2, ensure_ascii=False))],
        is_error=True,
    )


def _extract_error_message(result: CallToolResult) -> str | None:
    if not result.is_error:
        return None
    for block in result.content:
        if isinstance(block, TextContent):
            return block.text[:500]
    return "Tool returned error"


def _compute_pixel_stats(image_path: Path) -> dict[str, Any] | None:
    try:
        import numpy as np
        from PIL import Image

        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
            arr = np.asarray(rgb, dtype=np.float32)
            luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
            return {
                "mean_rgb": [round(float(arr[..., c].mean()), 2) for c in range(3)],
                "max_rgb": [int(arr[..., c].max()) for c in range(3)],
                "std_luma": round(float(luma.std()), 2),
            }
    except Exception:
        return None


def _validate_vec3(values: list[float] | None, field: str) -> str | None:
    if values is None:
        return None
    if not isinstance(values, list) or len(values) != 3:
        return f"'{field}' must be a list of exactly 3 numbers [x, y, z]"
    if not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        for v in values
    ):
        return f"'{field}' values must be finite numbers"
    return None


def _validate_color(values: list[float] | None, field: str) -> str | None:
    if values is None:
        return None
    if not isinstance(values, list) or len(values) not in (3, 4):
        return f"'{field}' must be a list of 3 (RGB) or 4 (RGBA) floats"
    if not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        for v in values
    ):
        return f"'{field}' values must be finite numbers"
    return None


class BlenderMCPApp:
    """High-level MCP Server bundle and M4 Workbench integration facade."""

    def __init__(
        self,
        config: ServerConfig | None = None,
        *,
        bridge_client: BlenderBridgeClient | None = None,
        cli_runner: BlenderCLIRunner | None = None,
        on_tool_call: ToolCallListener | None = None,
    ) -> None:
        self.config = config if config is not None else ServerConfig.from_env()
        self.path_jail = PathJail(self.config.artifacts_dir)
        auth_token = self.config.resolve_auth_token()
        self.bridge = (
            bridge_client
            if bridge_client is not None
            else BlenderBridgeClient(
                host=self.config.blender_host,
                port=self.config.blender_port,
                timeout_sec=self.config.bridge_timeout_sec,
                auth_token=auth_token,
            )
        )
        self.cli_runner = (
            cli_runner
            if cli_runner is not None
            else BlenderCLIRunner(
                blender_bin=self.config.blender_bin,
                repo_root=self.config.repo_root,
                default_timeout_sec=self.config.bridge_timeout_sec,
            )
        )
        self.audit = AuditLogger()
        if on_tool_call is not None:
            self.audit.add_listener(on_tool_call)

        self._http_initialized: bool = False

        self.mcp = MCPServer(
            name="neon-blender-mcp-lab",
            title="Neon Blender MCP Lab",
            description="Blender 5.2 LTS MCP server for the Gemini Elements 3D Lab Bench",
            version="0.1.0",
            instructions=(
                "Use structured lab tools first. All artifact exports and renders are "
                "path-jailed to artifacts/. execute_blender_code is AST-guarded when "
                "BLENDER_MCP_SAFE_MODE != 0."
            ),
            log_level=self.config.log_level,  # type: ignore[arg-type]
        )
        self._register_tools()
        self._register_resources()
        self._register_prompts()

    # --- 1. Dynamic Bridge Lifecycle Injection (for M4 workbench_api/supervisor.py) ---

    def set_bridge_endpoint(
        self,
        host: str,
        port: int,
        *,
        auth_token: str | None = None,
    ) -> None:
        self.config.blender_host = host
        self.config.blender_port = int(port)
        if auth_token is not None:
            self.config.auth_token = auth_token
        self.bridge.update_endpoint(host, port, auth_token=auth_token)

    def set_bridge_client(self, client: BlenderBridgeClient) -> None:
        self.bridge = client

    # --- 2. Programmatic Tool Introspection (backs GET /api/mcp/tools) ---

    async def list_tool_definitions(self) -> list[dict[str, Any]]:
        tools = await self.mcp.list_tools()
        return [tool.model_dump(by_alias=True, exclude_none=True) for tool in tools]

    # --- 3. Programmatic Tool Execution (backs POST /api/mcp/call, /api/scene/*, etc.) ---

    async def call_tool_direct(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        args = dict(arguments or {})
        t0 = time.monotonic()
        src_token = _CALL_SOURCE.set("direct_api")
        aud_token = _CALL_AUDITED.set(False)
        try:
            raw_res = await self.mcp.call_tool(name, args)
            duration_ms = int((time.monotonic() - t0) * 1000)
            if isinstance(raw_res, CallToolResult):
                dumped = raw_res.model_dump(by_alias=True, exclude_none=False)
                return {
                    "isError": bool(raw_res.is_error),
                    "content": dumped.get("content", []),
                    "structuredContent": dumped.get("structuredContent"),
                    "duration_ms": duration_ms,
                }
            # Fallback if SDK returns InputRequiredResult or another wrapper
            return {
                "isError": False,
                "content": [{"type": "text", "text": json.dumps(raw_res, default=str)}],
                "structuredContent": None,
                "duration_ms": duration_ms,
            }
        except Exception as exc:
            duration_ms = int((time.monotonic() - t0) * 1000)
            err_msg = str(exc)
            if not _CALL_AUDITED.get():
                await self.audit.record(
                    AuditEntry(
                        id=uuid.uuid4().hex[:12],
                        timestamp=_utc_now_iso(),
                        source="direct_api",
                        tool_name=name,
                        arguments=_sanitize_arguments(args),
                        is_error=True,
                        duration_ms=duration_ms,
                        error_message=err_msg,
                        summary=f"Tool call failed: {err_msg[:120]}",
                    )
                )
            return {
                "isError": True,
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {"error_code": "INVALID_PARAMS", "message": err_msg},
                            indent=2,
                        ),
                    }
                ],
                "structuredContent": None,
                "duration_ms": duration_ms,
            }
        finally:
            _CALL_AUDITED.reset(aud_token)
            _CALL_SOURCE.reset(src_token)

    # --- 4. Audit Log Access (backs GET /api/mcp/logs) ---

    def get_audit_logs(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.audit.recent(limit=limit)

    # --- 5. Streamable HTTP ASGI App & FastAPI Mounting ---

    def build_transport_security(
        self,
        *,
        allowed_origins: Sequence[str] | None = None,
        allowed_hosts: Sequence[str] | None = None,
    ) -> TransportSecuritySettings:
        eff_origins = (
            tuple(allowed_origins)
            if allowed_origins is not None
            else self.config.allowed_origins
        )
        eff_hosts = (
            tuple(allowed_hosts)
            if allowed_hosts is not None
            else self.config.allowed_hosts
        )
        return build_transport_security(
            extra_hosts=eff_hosts,
            extra_origins=eff_origins,
        )

    def create_streamable_http_app(
        self,
        *,
        path: str = "/mcp",
        host: str = "127.0.0.1",
        json_response: bool = False,
        stateless_http: bool = False,
        allowed_origins: Sequence[str] | None = None,
        allowed_hosts: Sequence[str] | None = None,
    ) -> Starlette:
        eff_origins = (
            tuple(allowed_origins)
            if allowed_origins is not None
            else self.config.allowed_origins
        )
        starlette_app = self.mcp.streamable_http_app(
            streamable_http_path=path,
            json_response=json_response,
            stateless_http=stateless_http,
            host=host,
            transport_security=self.build_transport_security(
                allowed_origins=eff_origins,
                allowed_hosts=allowed_hosts,
            ),
        )
        self._http_initialized = True
        # Add middleware on Starlette instance so lifespan stays intact for uvicorn!
        starlette_app.add_middleware(
            OriginValidationMiddleware,
            protected_paths=(path,),
            allowed_origins=eff_origins,
        )
        return starlette_app

    def mount_streamable_http(
        self,
        fastapi_app: Any,
        *,
        path: str = "/mcp",
        host: str = "127.0.0.1",
        json_response: bool = False,
        stateless_http: bool = False,
        allowed_origins: Sequence[str] | None = None,
        allowed_hosts: Sequence[str] | None = None,
    ) -> None:
        """Mount Streamable HTTP directly on a FastAPI/Starlette router (zero 307 redirect)."""
        eff_origins = (
            tuple(allowed_origins)
            if allowed_origins is not None
            else self.config.allowed_origins
        )
        # Initialize MCPServer.session_manager & its security_settings first.
        self.mcp.streamable_http_app(
            streamable_http_path=path,
            json_response=json_response,
            stateless_http=stateless_http,
            host=host,
            transport_security=self.build_transport_security(
                allowed_origins=eff_origins,
                allowed_hosts=allowed_hosts,
            ),
        )
        self._http_initialized = True
        endpoint = OriginValidationMiddleware(
            StreamableHTTPASGIApp(self.mcp.session_manager),
            protected_paths=(path,),
            allowed_origins=eff_origins,
        )
        fastapi_app.router.routes.append(Route(path, endpoint=endpoint))

    @contextlib.asynccontextmanager
    async def streamable_http_lifespan(self) -> AsyncIterator[None]:
        """Enter `self.mcp.session_manager.run()` inside a hosting FastAPI lifespan."""
        if not self._http_initialized:
            self.create_streamable_http_app()
        async with self.mcp.session_manager.run():
            yield

    # --- 6. CLI Runners ---

    def run_stdio(self) -> None:
        self.mcp.run(transport="stdio")

    def run_streamable_http(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8766,
        path: str = "/mcp",
        json_response: bool = False,
        stateless_http: bool = False,
    ) -> None:
        app = self.create_streamable_http_app(
            path=path,
            host=host,
            json_response=json_response,
            stateless_http=stateless_http,
        )
        uvicorn.run(
            app,
            host=host,
            port=int(port),
            log_level=self.config.log_level.lower(),
        )

    # --- Internal Bridge Execution + Audit Wrapper ---

    async def _invoke_bridge_command(
        self,
        command: str,
        params: dict[str, Any] | None = None,
        *,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        try:
            resp = await self.bridge.async_call_command(
                command, params or {}, timeout_sec=timeout_sec
            )
            result = resp.get("result")
            return result if isinstance(result, dict) else {"value": result}
        except BridgeConnectionError:
            if not self.config.cli_fallback:
                raise
            cli_res = await self.cli_runner.async_run_command(
                command, params or {}, timeout_sec=timeout_sec
            )
            if cli_res.status != "ok":
                raise BridgeError(
                    cli_res.error_code or "EXECUTION_ERROR",
                    cli_res.message or "CLI fallback failed",
                    traceback_str=cli_res.traceback or "",
                    stdout=cli_res.stdout,
                    stderr=cli_res.stderr,
                )
            return cli_res.result if isinstance(cli_res.result, dict) else {"value": cli_res.result}

    async def _audited_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        fn: Callable[[], Awaitable[CallToolResult]],
    ) -> CallToolResult:
        t0 = time.monotonic()
        source = _CALL_SOURCE.get()
        try:
            result = await fn()
        except PathViolation as exc:
            result = _error_result("PATH_VIOLATION", exc.message, details=exc.to_dict())
        except SandboxViolation as exc:
            result = _error_result("SANDBOX_VIOLATION", str(exc), details=exc.to_dict())
        except BridgeError as exc:
            details: dict[str, Any] = {}
            if exc.details:
                details.update(exc.details)
            if exc.stdout:
                details["stdout"] = exc.stdout[:4000]
            if exc.stderr:
                details["stderr"] = exc.stderr[:4000]
            if exc.traceback:
                details["traceback"] = exc.traceback[:4000]
            result = _error_result(exc.error_code, exc.message, details=details or None)
        except Exception as exc:
            logger.exception("Unexpected error in MCP tool %s", tool_name)
            result = _error_result("EXECUTION_ERROR", str(exc))

        duration_ms = int((time.monotonic() - t0) * 1000)
        err_msg = _extract_error_message(result)
        summary = (
            f"error: {err_msg[:120]}"
            if result.is_error and err_msg
            else f"ok ({duration_ms} ms)"
        )
        _CALL_AUDITED.set(True)
        await self.audit.record(
            AuditEntry(
                id=uuid.uuid4().hex[:12],
                timestamp=_utc_now_iso(),
                source=source,
                tool_name=tool_name,
                arguments=_sanitize_arguments(arguments),
                is_error=bool(result.is_error),
                duration_ms=duration_ms,
                error_message=err_msg,
                summary=summary,
            )
        )
        return result

    # --- Tool Registrations (13 Tools — PROJECT.md §3) ---

    def _register_tools(self) -> None:
        mcp = self.mcp

        @mcp.tool(
            name="blender_health",
            title="Blender Bridge Health",
            description="Check Blender 5.2 LTS bridge connectivity, version, OIDN support, active mode, and registered commands.",
            annotations=ToolAnnotations(
                read_only_hint=True,
                destructive_hint=False,
                idempotent_hint=True,
                open_world_hint=False,
            ),
        )
        async def blender_health() -> CallToolResult:
            async def _run() -> CallToolResult:
                try:
                    data = await self.bridge.async_call_command("blender_health", {}, timeout_sec=10.0)
                    payload = dict(data.get("result") or {})
                    payload["safe_mode"] = self.config.safe_mode
                    payload["artifacts_dir"] = str(self.path_jail.root)
                    return _ok_result(payload)
                except BridgeConnectionError as exc:
                    return _ok_result(
                        {
                            "pong": False,
                            "connected": False,
                            "mode": "disconnected",
                            "blender_version": "",
                            "background": True,
                            "render_engine": "",
                            "oidn_available": False,
                            "active_blend_path": None,
                            "commands": [],
                            "safe_mode": self.config.safe_mode,
                            "artifacts_dir": str(self.path_jail.root),
                            "error": exc.message,
                        }
                    )

            return await self._audited_tool("blender_health", {}, _run)

        @mcp.tool(
            name="get_scene_info",
            title="Get Scene Info",
            description="Inspect objects, collections, cameras, frame range, and optional materials in the active Blender scene.",
            annotations=ToolAnnotations(
                read_only_hint=True,
                destructive_hint=False,
                idempotent_hint=True,
                open_world_hint=False,
            ),
        )
        async def get_scene_info(
            query: str | None = None,
            collection: str | None = None,
            include_materials: bool = False,
            limit: StrictInt = 50,
        ) -> CallToolResult:
            clamped_limit = max(1, min(500, int(limit)))
            params = {
                "query": query,
                "collection": collection,
                "include_materials": include_materials,
                "limit": clamped_limit,
            }

            async def _run() -> CallToolResult:
                data = await self._invoke_bridge_command("get_scene_info", params)
                return _ok_result(data)

            return await self._audited_tool("get_scene_info", params, _run)

        @mcp.tool(
            name="get_object_info",
            title="Get Object Info",
            description="Return full transform, world bounding box, modifiers, materials, and mesh stats for a named Blender object.",
            annotations=ToolAnnotations(
                read_only_hint=True,
                destructive_hint=False,
                idempotent_hint=True,
                open_world_hint=False,
            ),
        )
        async def get_object_info(name: str) -> CallToolResult:
            params = {"name": name}

            async def _run() -> CallToolResult:
                if not name or not name.strip():
                    return _error_result("INVALID_PARAMS", "'name' must be a non-empty string")
                data = await self._invoke_bridge_command("get_object_info", params)
                return _ok_result(data)

            return await self._audited_tool("get_object_info", params, _run)

        @mcp.tool(
            name="build_elements_lab",
            title="Build Gemini Elements 3D Lab",
            description="Build the 4-station Gemini Elements 3D dark lab bench (Argon, Carbon CH4, Hydrogen, Neon) with optional station overrides and presets.",
            annotations=ToolAnnotations(
                read_only_hint=False,
                destructive_hint=True,
                idempotent_hint=False,
                open_world_hint=False,
            ),
        )
        async def build_elements_lab(
            stations: dict[str, Any] | None = None,
            preset: LabPresetLiteral = "full_lit",
            reset_scene: bool = True,
        ) -> CallToolResult:
            params: dict[str, Any] = {
                "stations": stations,
                "preset": preset,
                "reset_scene": reset_scene,
            }

            async def _run() -> CallToolResult:
                data = await self._invoke_bridge_command("build_elements_lab", params)
                return _ok_result(data)

            return await self._audited_tool("build_elements_lab", params, _run)

        @mcp.tool(
            name="configure_element_station",
            title="Configure Element Station",
            description="Toggle and tune an elemental station (argon, carbon, hydrogen, or neon) including intensity, flame turbulence, and HV voltage.",
            annotations=ToolAnnotations(
                read_only_hint=False,
                destructive_hint=False,
                idempotent_hint=True,
                open_world_hint=False,
            ),
        )
        async def configure_element_station(
            element: ElementLiteral,
            enabled: bool,
            intensity: StrictFloat = 1.0,
            flame_turbulence: StrictFloat = 1.0,
            voltage_kv: StrictFloat = 5.0,
        ) -> CallToolResult:
            params: dict[str, Any] = {
                "element": element,
                "enabled": enabled,
                "intensity": intensity,
                "flame_turbulence": flame_turbulence,
                "voltage_kv": voltage_kv,
            }

            async def _run() -> CallToolResult:
                if (
                    isinstance(intensity, bool)
                    or not math.isfinite(intensity)
                    or not (0.0 <= intensity <= 3.0)
                ):
                    return _error_result("INVALID_PARAMS", "intensity must be between 0.0 and 3.0")
                if (
                    isinstance(flame_turbulence, bool)
                    or not math.isfinite(flame_turbulence)
                    or not (0.0 <= flame_turbulence <= 5.0)
                ):
                    return _error_result(
                        "INVALID_PARAMS", "flame_turbulence must be between 0.0 and 5.0"
                    )
                if (
                    isinstance(voltage_kv, bool)
                    or not math.isfinite(voltage_kv)
                    or not (0.0 <= voltage_kv <= 20.0)
                ):
                    return _error_result("INVALID_PARAMS", "voltage_kv must be between 0.0 and 20.0")
                data = await self._invoke_bridge_command("configure_element_station", params)
                return _ok_result(data)

            return await self._audited_tool("configure_element_station", params, _run)

        @mcp.tool(
            name="set_camera_view",
            title="Set Camera View",
            description="Activate a named camera preset (hero_wide, triptych_maxres, station closeups, overhead, S01..S19) or position camera with explicit location/target/lens/DOF.",
            annotations=ToolAnnotations(
                read_only_hint=False,
                destructive_hint=False,
                idempotent_hint=True,
                open_world_hint=False,
            ),
        )
        async def set_camera_view(
            preset: CameraPresetLiteral | None = None,
            location: list[StrictFloat] | None = None,
            target: list[StrictFloat] | None = None,
            lens_mm: StrictFloat | None = None,
            dof_fstop: StrictFloat | None = None,
        ) -> CallToolResult:
            params: dict[str, Any] = {
                "preset": preset,
                "location": location,
                "target": target,
                "lens_mm": lens_mm,
                "dof_fstop": dof_fstop,
            }

            async def _run() -> CallToolResult:
                for vec, fname in ((location, "location"), (target, "target")):
                    err = _validate_vec3(vec, fname)
                    if err:
                        return _error_result("INVALID_PARAMS", err)
                if lens_mm is not None and (
                    isinstance(lens_mm, bool) or not math.isfinite(lens_mm) or lens_mm <= 0.0
                ):
                    return _error_result("INVALID_PARAMS", "'lens_mm' must be a positive finite number")
                if dof_fstop is not None and (
                    isinstance(dof_fstop, bool)
                    or not math.isfinite(dof_fstop)
                    or dof_fstop <= 0.0
                ):
                    return _error_result("INVALID_PARAMS", "'dof_fstop' must be a positive finite number")
                data = await self._invoke_bridge_command("set_camera_view", params)
                return _ok_result(data)

            return await self._audited_tool("set_camera_view", params, _run)

        @mcp.tool(
            name="create_or_update_object",
            title="Create or Update Object",
            description="Idempotently create or update a named Blender primitive (CUBE, SPHERE, CYLINDER, CONE, TORUS, PLANE, EMPTY) with transform and optional collection.",
            annotations=ToolAnnotations(
                read_only_hint=False,
                destructive_hint=False,
                idempotent_hint=True,
                open_world_hint=False,
            ),
        )
        async def create_or_update_object(
            name: str,
            primitive: PrimitiveLiteral,
            location: list[StrictFloat],
            rotation: list[StrictFloat] | None = None,
            scale: list[StrictFloat] | None = None,
            collection: str | None = None,
        ) -> CallToolResult:
            params: dict[str, Any] = {
                "name": name,
                "primitive": primitive,
                "location": location,
                "rotation": rotation,
                "scale": scale,
                "collection": collection,
            }

            async def _run() -> CallToolResult:
                if not name or not name.strip():
                    return _error_result("INVALID_PARAMS", "'name' must be a non-empty string")
                for vec, fname in ((location, "location"), (rotation, "rotation"), (scale, "scale")):
                    err = _validate_vec3(vec, fname)
                    if err:
                        return _error_result("INVALID_PARAMS", err)
                data = await self._invoke_bridge_command("create_or_update_object", params)
                return _ok_result(data)

            return await self._audited_tool("create_or_update_object", params, _run)

        @mcp.tool(
            name="set_material",
            title="Set Principled BSDF Material",
            description="Create or update a Blender 5.2 Principled BSDF material (Base Color, Metallic, Roughness, IOR, Transmission Weight, Emission Color/Strength) and assign it to an object.",
            annotations=ToolAnnotations(
                read_only_hint=False,
                destructive_hint=False,
                idempotent_hint=True,
                open_world_hint=False,
            ),
        )
        async def set_material(
            object_name: str,
            material_name: str,
            base_color: list[StrictFloat] | None = None,
            metallic: StrictFloat | None = None,
            roughness: StrictFloat | None = None,
            ior: StrictFloat | None = None,
            transmission: StrictFloat | None = None,
            emission_color: list[StrictFloat] | None = None,
            emission_strength: StrictFloat | None = None,
        ) -> CallToolResult:
            params: dict[str, Any] = {
                "object_name": object_name,
                "material_name": material_name,
                "base_color": base_color,
                "metallic": metallic,
                "roughness": roughness,
                "ior": ior,
                "transmission": transmission,
                "emission_color": emission_color,
                "emission_strength": emission_strength,
            }

            async def _run() -> CallToolResult:
                if not object_name or not object_name.strip():
                    return _error_result("INVALID_PARAMS", "'object_name' must be non-empty")
                if not material_name or not material_name.strip():
                    return _error_result("INVALID_PARAMS", "'material_name' must be non-empty")
                for col, fname in ((base_color, "base_color"), (emission_color, "emission_color")):
                    err = _validate_color(col, fname)
                    if err:
                        return _error_result("INVALID_PARAMS", err)
                for val, fname in (
                    (metallic, "metallic"),
                    (roughness, "roughness"),
                    (ior, "ior"),
                    (transmission, "transmission"),
                    (emission_strength, "emission_strength"),
                ):
                    if val is not None and (
                        isinstance(val, bool)
                        or not isinstance(val, (int, float))
                        or not math.isfinite(val)
                    ):
                        return _error_result("INVALID_PARAMS", f"'{fname}' must be a finite number")
                data = await self._invoke_bridge_command("set_material", params)
                return _ok_result(data)

            return await self._audited_tool("set_material", params, _run)

        def _validate_render_params(
            width: int,
            height: int,
            samples: int,
            frame: int | None,
        ) -> str | None:
            if isinstance(width, bool) or isinstance(height, bool) or not (16 <= width <= 8192 and 16 <= height <= 8192):
                return f"Invalid render resolution: {width}x{height} (must be 16..8192)"
            if isinstance(samples, bool) or not (1 <= samples <= 4096):
                return f"Invalid sample count: {samples} (must be 1..4096)"
            if frame is not None and (isinstance(frame, bool) or not (0 <= frame <= 1_048_574)):
                return f"Invalid render frame: {frame!r} (must be 0..1048574)"
            return None

        @mcp.tool(
            name="render_preview",
            title="Render Preview PNG",
            description="Render a fast preview PNG (Cycles CPU + OIDN + AgX - Punchy + Blender 5.2 Fog Glow) jailed to artifacts/ and optionally return inline PNG ImageContent.",
            annotations=ToolAnnotations(
                read_only_hint=True,
                destructive_hint=False,
                idempotent_hint=True,
                open_world_hint=False,
            ),
        )
        async def render_preview(
            camera: str | None = None,
            frame: StrictInt | None = None,
            width: StrictInt = 640,
            height: StrictInt = 360,
            samples: StrictInt = 24,
            engine: RenderEngineLiteral = "CYCLES",
            denoise: bool = True,
            glare: bool = True,
            output_name: str | None = None,
            return_image: bool = True,
        ) -> CallToolResult:
            raw_args = {
                "camera": camera,
                "frame": frame,
                "width": width,
                "height": height,
                "samples": samples,
                "engine": engine,
                "denoise": denoise,
                "glare": glare,
                "output_name": output_name,
                "return_image": return_image,
            }

            async def _run() -> CallToolResult:
                param_err = _validate_render_params(width, height, samples, frame)
                if param_err is not None:
                    return _error_result("INVALID_PARAMS", param_err)
                rel_name = output_name or f"renders/preview_{int(time.time() * 1000)}_{secrets.token_hex(3)}.png"
                resolved = self.path_jail.resolve(
                    rel_name,
                    allowed_extensions={".png"},
                    create_parents=True,
                )
                bridge_params = {
                    "camera": camera,
                    "frame": frame,
                    "width": width,
                    "height": height,
                    "samples": samples,
                    "engine": engine,
                    "denoise": denoise,
                    "glare": glare,
                    "output_path": str(resolved),
                }
                data = await self._invoke_bridge_command("render_preview", bridge_params)
                data["relative_path"] = self.path_jail.relative_posix(resolved)
                image_bytes = resolved.read_bytes() if return_image and resolved.is_file() else None
                return _ok_result(data, image_bytes=image_bytes, image_mime="image/png")

            return await self._audited_tool("render_preview", raw_args, _run)

        @mcp.tool(
            name="render_final",
            title="Render Final Hero PNG",
            description="Render a high-quality Cycles CPU hero PNG (OIDN + AgX - Punchy + Blender 5.2 Fog Glow) jailed to artifacts/ with SHA-256 and pixel statistics.",
            annotations=ToolAnnotations(
                read_only_hint=True,
                destructive_hint=False,
                idempotent_hint=True,
                open_world_hint=False,
            ),
        )
        async def render_final(
            camera: str | None = None,
            frame: StrictInt | None = None,
            width: StrictInt = 1280,
            height: StrictInt = 720,
            samples: StrictInt = 64,
            denoise: bool = True,
            glare: bool = True,
            output_name: str | None = None,
            return_image: bool = False,
        ) -> CallToolResult:
            raw_args = {
                "camera": camera,
                "frame": frame,
                "width": width,
                "height": height,
                "samples": samples,
                "denoise": denoise,
                "glare": glare,
                "output_name": output_name,
                "return_image": return_image,
            }

            async def _run() -> CallToolResult:
                param_err = _validate_render_params(width, height, samples, frame)
                if param_err is not None:
                    return _error_result("INVALID_PARAMS", param_err)
                rel_name = output_name or f"renders/final_{int(time.time() * 1000)}_{secrets.token_hex(3)}.png"
                resolved = self.path_jail.resolve(
                    rel_name,
                    allowed_extensions={".png"},
                    create_parents=True,
                )
                bridge_params = {
                    "camera": camera,
                    "frame": frame,
                    "width": width,
                    "height": height,
                    "samples": samples,
                    "engine": "CYCLES",
                    "denoise": denoise,
                    "glare": glare,
                    "output_path": str(resolved),
                }
                data = await self._invoke_bridge_command("render_final", bridge_params)
                data["relative_path"] = self.path_jail.relative_posix(resolved)
                stats = _compute_pixel_stats(resolved)
                if stats is not None:
                    data["pixel_stats"] = stats
                image_bytes = resolved.read_bytes() if return_image and resolved.is_file() else None
                return _ok_result(data, image_bytes=image_bytes, image_mime="image/png")

            return await self._audited_tool("render_final", raw_args, _run)

        @mcp.tool(
            name="export_scene",
            title="Export Scene Artifact",
            description="Export the active Blender scene as glb, gltf, blend, obj, or stl strictly inside the jailed artifacts/ directory with SHA-256 verification.",
            annotations=ToolAnnotations(
                read_only_hint=False,
                destructive_hint=False,
                idempotent_hint=True,
                open_world_hint=False,
            ),
        )
        async def export_scene(
            format: ExportFormatLiteral,
            output_name: str,
            apply_modifiers: bool = True,
            draco: bool = False,
        ) -> CallToolResult:
            raw_args = {
                "format": format,
                "output_name": output_name,
                "apply_modifiers": apply_modifiers,
                "draco": draco,
            }

            async def _run() -> CallToolResult:
                expected_ext = f".{format.lower()}"
                resolved = self.path_jail.resolve(
                    output_name,
                    allowed_extensions={expected_ext},
                    create_parents=True,
                )
                bridge_params = {
                    "format": format,
                    "output_path": str(resolved),
                    "apply_modifiers": apply_modifiers,
                    "draco": draco,
                }
                data = await self._invoke_bridge_command("export_scene", bridge_params)
                data["relative_path"] = self.path_jail.relative_posix(resolved)
                return _ok_result(data)

            return await self._audited_tool("export_scene", raw_args, _run)

        @mcp.tool(
            name="execute_blender_code",
            title="Execute Blender Python Code",
            description="Execute Python code inside Blender 5.2 guarded by deny-by-default AST safe_mode (when BLENDER_MCP_SAFE_MODE!=0) and runtime WeakSandboxForLLM.",
            annotations=ToolAnnotations(
                read_only_hint=False,
                destructive_hint=True,
                idempotent_hint=False,
                open_world_hint=False,
            ),
        )
        async def execute_blender_code(
            code: str,
            timeout_sec: StrictFloat = 60.0,
        ) -> CallToolResult:
            raw_args = {"code": code, "timeout_sec": timeout_sec}

            async def _run() -> CallToolResult:
                if (
                    isinstance(timeout_sec, bool)
                    or not math.isfinite(timeout_sec)
                    or timeout_sec <= 0.0
                    or timeout_sec > 3600.0
                ):
                    return _error_result(
                        "INVALID_PARAMS", "'timeout_sec' must be between 0 and 3600 seconds"
                    )
                # Enforce AST safe_mode BEFORE touching Blender!
                if self.config.safe_mode:
                    validate_code(code)

                try:
                    resp = await self.bridge.async_execute_code(
                        code,
                        strict_json=False,
                        timeout_sec=timeout_sec,
                    )
                    payload = {
                        "result": resp.get("result"),
                        "stdout": resp.get("stdout", ""),
                        "stderr": resp.get("stderr", ""),
                        "duration_ms": resp.get("duration_ms", 0),
                    }
                    return _ok_result(payload)
                except BridgeConnectionError:
                    if not self.config.cli_fallback:
                        raise
                    cli_res = await self.cli_runner.async_run_code(
                        code, strict_json=False, timeout_sec=timeout_sec
                    )
                    if cli_res.status != "ok":
                        raise BridgeError(
                            cli_res.error_code or "EXECUTION_ERROR",
                            cli_res.message or "CLI execution failed",
                            traceback_str=cli_res.traceback or "",
                            stdout=cli_res.stdout,
                            stderr=cli_res.stderr,
                        )
                    return _ok_result(
                        {
                            "result": cli_res.result,
                            "stdout": cli_res.stdout,
                            "stderr": cli_res.stderr,
                            "duration_ms": cli_res.duration_ms,
                        }
                    )

            return await self._audited_tool("execute_blender_code", raw_args, _run)

        @mcp.tool(
            name="inspect_bpy_api",
            title="Inspect Live Blender 5.2 bpy API",
            description="Introspect a live Blender 5.2 LTS symbol rooted in bpy, bmesh, mathutils, or gpu (returns RNA properties, enums, signature, docstring, and members).",
            annotations=ToolAnnotations(
                read_only_hint=True,
                destructive_hint=False,
                idempotent_hint=True,
                open_world_hint=False,
            ),
        )
        async def inspect_bpy_api(symbol: str) -> CallToolResult:
            raw_args = {"symbol": symbol}

            async def _run() -> CallToolResult:
                cleaned = symbol.strip()
                if not cleaned or not _SAFE_SYMBOL_RE.match(cleaned):
                    return _error_result(
                        "INVALID_PARAMS",
                        f"Symbol {symbol!r} is not a valid dotted Python identifier",
                    )
                parts = cleaned.split(".")
                if parts[0] not in _INSPECT_ROOTS:
                    return _error_result(
                        "INVALID_PARAMS",
                        f"Symbol root {parts[0]!r} must be one of {sorted(_INSPECT_ROOTS)}",
                    )
                if any(not seg or seg.startswith("__") or seg.endswith("__") for seg in parts):
                    return _error_result(
                        "INVALID_PARAMS",
                        f"Dunder or empty segments are forbidden in symbol {cleaned!r}",
                    )
                data = await self._invoke_bridge_command("inspect_bpy_api", {"symbol": cleaned})
                return _ok_result(data)

            return await self._audited_tool("inspect_bpy_api", raw_args, _run)

    # --- Resource Registrations (5 Resources — PROJECT.md §3) ---

    def _register_resources(self) -> None:
        mcp = self.mcp

        @mcp.resource(
            "blender://scene/summary",
            name="scene_summary",
            title="Live Blender Scene Summary",
            description="Live overview of objects, cameras, collections, and render settings in the active Blender scene.",
            mime_type="application/json",
        )
        async def resource_scene_summary() -> str:
            try:
                data = await self._invoke_bridge_command("get_scene_info", {"limit": 100})
                return json.dumps(data, indent=2, ensure_ascii=False)
            except BridgeError as exc:
                return json.dumps(
                    {
                        "connected": False,
                        "error_code": exc.error_code,
                        "message": exc.message,
                    },
                    indent=2,
                )

        @mcp.resource(
            "blender://scene/elements",
            name="scene_elements",
            title="Gemini Elements 3D Physical & Spectral Reference",
            description="Authoritative coordinates, spectral emission lines, pressures, and apparatus specs for Argon, Carbon (CH4), Hydrogen, and Neon.",
            mime_type="application/json",
        )
        def resource_scene_elements() -> str:
            return json.dumps(ELEMENTS_SPEC, indent=2, ensure_ascii=False)

        @mcp.resource(
            "blender://artifacts/list",
            name="artifacts_list",
            title="Jailed Artifacts Listing",
            description="List of generated .blend, .glb, .png, and .mp4 deliverables inside the jailed artifacts/ directory with byte sizes and SHA-256 digests.",
            mime_type="application/json",
        )
        def resource_artifacts_list() -> str:
            items = self.path_jail.list_artifacts(compute_sha256=True)
            return json.dumps(
                {"artifacts_dir": str(self.path_jail.root), "count": len(items), "artifacts": items},
                indent=2,
                ensure_ascii=False,
            )

        @mcp.resource(
            "blender://object/{name}",
            name="object_detail",
            title="Blender Object Detail",
            description="Full transform, bounding box, modifiers, materials, and mesh statistics for a named Blender object.",
            mime_type="application/json",
        )
        async def resource_object_detail(name: str) -> str:
            try:
                data = await self._invoke_bridge_command("get_object_info", {"name": name})
                return json.dumps(data, indent=2, ensure_ascii=False)
            except BridgeError as exc:
                raise ResourceError(exc.message) from exc

        @mcp.resource(
            "blender://material/{name}",
            name="material_detail",
            title="Blender Material Detail",
            description="Shader node tree and Principled BSDF socket summary for a named Blender material.",
            mime_type="application/json",
        )
        async def resource_material_detail(name: str) -> str:
            try:
                data = await self._invoke_bridge_command("get_material_info", {"name": name})
                return json.dumps(data, indent=2, ensure_ascii=False)
            except BridgeError as exc:
                raise ResourceError(exc.message) from exc

    # --- Prompt Registrations (3 Prompts — PROJECT.md §3) ---

    def _register_prompts(self) -> None:
        mcp = self.mcp

        @mcp.prompt(
            name="reconstruct_gemini_elements_lab",
            title="Reconstruct Gemini Elements 3D Lab Bench",
            description="End-to-end workflow to assemble, light, render, visually verify, and export the 4-station Argon/Carbon/Hydrogen/Neon lab bench.",
        )
        def prompt_reconstruct_gemini_elements_lab(
            preset: str = "full_lit",
            render_samples: str = "32",
        ) -> list[Message]:
            return [
                UserMessage(
                    f"Reconstruct the Gemini Elements 3D Lab Bench (preset={preset}, samples={render_samples}):\n"
                    "1. Call `blender_health` to verify Blender 5.2 LTS + OIDN connectivity.\n"
                    "2. Read `blender://scene/elements` for canonical metric coordinates (X = -0.54, -0.18, +0.18, +0.54 m).\n"
                    "3. Call `build_elements_lab(preset=..., reset_scene=True)`.\n"
                    "4. Call `set_camera_view` + `render_preview` across `hero_wide`, `triptych_maxres`, and closeups to visually verify all 4 stations.\n"
                    "5. Export `neon_elements_lab.blend` and `neon_elements_lab.glb` via `export_scene`, then render final Cycles CPU plates via `render_final`."
                )
            ]

        @mcp.prompt(
            name="visual_critique_loop",
            title="Visual Critique & Multi-Angle Verification Loop",
            description="Iterative visual critique loop rendering preview plates across hero_wide, triptych_maxres, and station closeups.",
        )
        def prompt_visual_critique_loop(target_shot: str = "hero_wide") -> list[Message]:
            return [
                UserMessage(
                    f"Execute a multi-angle visual critique loop starting from camera `{target_shot}`:\n"
                    "1. Render `render_preview(camera=target_shot, width=640, height=360, samples=24, glare=True, return_image=True)`.\n"
                    "2. Inspect silhouettes, color balance (Argon violet, Carbon cyan cone + golden soot plume, Hydrogen slender pale blue flame, Neon fiery crimson), bench reflections, and label legibility.\n"
                    "3. Adjust stations via `configure_element_station` or materials via `set_material` and re-render until physically grounded."
                )
            ]

        @mcp.prompt(
            name="blender_5_2_api_guardrails",
            title="Blender 5.2 LTS Python API Guardrails",
            description="Mandatory Blender 5.2 LTS API rules preventing 4.x regressions (Cycles CPU + OIDN, AgX - Punchy, 5.x compositing_node_group, BLENDER_EEVEE).",
        )
        def prompt_blender_5_2_api_guardrails() -> list[Message]:
            return [
                UserMessage(
                    "Mandatory Blender 5.2 LTS API Guardrails:\n"
                    "- Cycles CPU: `scene.render.engine = 'CYCLES'`, `scene.cycles.device = 'CPU'`, `use_adaptive_sampling = True`, guard OIDN via `_cycles.with_openimagedenoise`.\n"
                    "- Color Management: `view_transform = 'AgX'`, `look = 'AgX - Punchy'` (prefixed!).\n"
                    "- Compositor (5.x): `scene.render.compositor_device = 'CPU'`, use `scene.compositing_node_group` (`CompositorNodeTree`), expose `Image` output via `tree.interface.new_socket('Image', in_out='OUTPUT', socket_type='NodeSocketColor')` connected to `NodeGroupOutput`. NEVER use legacy `scene.node_tree` or `CompositorNodeComposite`.\n"
                    "- Glare Node (5.2): `glare.inputs['Type'].default_value = 'Fog Glow'`, `Quality = 'Medium'|'High'`, `Strength` (0..1), float `Size` (0..1).\n"
                    "- Principled BSDF: use `'Transmission Weight'`, `'Emission Color'`, `'Emission Strength'`.\n"
                    "- EEVEE ID: `'BLENDER_EEVEE'` (NEVER `'BLENDER_EEVEE_NEXT'`).\n"
                    "- Still render: ALWAYS pass `write_still=True` to `bpy.ops.render.render(write_still=True)`.\n"
                    "- Use `inspect_bpy_api` before guessing any unfamiliar RNA property."
                )
            ]


def create_mcp_server(
    config: ServerConfig | None = None,
    *,
    bridge_client: BlenderBridgeClient | None = None,
    cli_runner: BlenderCLIRunner | None = None,
    on_tool_call: ToolCallListener | None = None,
) -> BlenderMCPApp:
    """Create a configured `BlenderMCPApp` facade wrapping `MCPServer`."""
    return BlenderMCPApp(
        config=config,
        bridge_client=bridge_client,
        cli_runner=cli_runner,
        on_tool_call=on_tool_call,
    )


def create_streamable_http_app(
    mcp_app: BlenderMCPApp | None = None,
    *,
    path: str = "/mcp",
    host: str = "127.0.0.1",
    json_response: bool = False,
    stateless_http: bool = False,
    allowed_origins: Sequence[str] | None = None,
    allowed_hosts: Sequence[str] | None = None,
) -> Starlette:
    """Convenience factory returning a standalone Starlette Streamable HTTP ASGI app."""
    bundle = mcp_app if mcp_app is not None else create_mcp_server()
    return bundle.create_streamable_http_app(
        path=path,
        host=host,
        json_response=json_response,
        stateless_http=stateless_http,
        allowed_origins=allowed_origins,
        allowed_hosts=allowed_hosts,
    )
