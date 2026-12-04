"""FastAPI/Starlette Web Workbench Backend mounting `/mcp`, `/api/*`, `/ws/events`, `/artifacts/*`, and static UI."""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import logging
import mimetypes
import os
import re
import stat
import threading
import time
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any, overload
from urllib.parse import unquote

from fastapi import Body, FastAPI, HTTPException, Query, Request, WebSocket
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image
from starlette.routing import Match, Route
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette.websockets import WebSocket as StarletteWebSocket

from mcp_server.config import ServerConfig, _parse_bool, _parse_csv
from mcp_server.path_jail import PathJail, PathViolation, sha256_file
from mcp_server.server import (
    AuditEntry,
    BlenderMCPApp,
    OriginValidationMiddleware,
    create_mcp_server,
)
from workbench_api.models import (
    STORYBOARD_SHOTS,
    CameraRequest,
    CameraResponse,
    ElementName,
    ExportRequest,
    ExportResponse,
    HealthResponse,
    McpCallRequest,
    McpCallResponse,
    RenderPlate,
    RenderRequest,
    RenderResponse,
    SceneBuildRequest,
    SceneBuildResponse,
    SceneResponse,
    StationPatchRequest,
    StationPatchResponse,
    sanitize_for_json,
)
from workbench_api.supervisor import (
    _IN_SUPERVISED_REST,
    BlenderSupervisor,
    RenderConflictError,
    parse_mcp_tool_error,
)
from workbench_api.ws_hub import EventHub

logger = logging.getLogger(__name__)

_LOOPBACK_ORIGIN_REGEX = (
    r"(?i)^https?://(localhost|127\.0\.0\.1|\[::1\])"
    r"(:(?:[1-9][0-9]{0,3}|[1-5][0-9]{4}|6[0-4][0-9]{3}|65[0-4][0-9]{2}|655[0-2][0-9]|6553[0-5]))?$"
)

_FORBIDDEN_RAW_SEQUENCES: tuple[str, ...] = (
    "%00",
    "%0d",
    "%0a",
    "%2f",
    "%5c",
    "%252f",
    "%255c",
    "%2500",
    "%252e",
)

_RESERVED_STATIC_PREFIXES: tuple[str, ...] = ("/api", "/mcp", "/ws", "/artifacts")

_MCP_ERROR_STATUS_MAP: dict[str, int] = {
    "RENDER_IN_PROGRESS": 409,
    "SCENE_BUILDER_NOT_INSTALLED": 501,
    "BRIDGE_UNAVAILABLE": 503,
    "AUTH_FAILED": 502,
    "TIMEOUT": 504,
    "PATH_VIOLATION": 403,
    "SANDBOX_VIOLATION": 403,
    "INVALID_PARAMS": 400,
    "INVALID_JSON": 400,
    "UNKNOWN_COMMAND": 400,
    "REQUEST_TOO_LARGE": 413,
    "EXECUTION_ERROR": 500,
}

ARTIFACT_MEDIA_TYPES: dict[str, str] = {
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".blend": "application/octet-stream",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".json": "application/json",
    ".wav": "audio/wav",
    ".obj": "text/plain; charset=utf-8",
    ".stl": "model/stl",
}

STATIC_MEDIA_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json",
    ".webmanifest": "application/json",
    ".wasm": "application/wasm",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".ttf": "font/ttf",
    ".map": "application/json",
}

_KNOWN_CAMERA_TOKENS: tuple[str, ...] = (
    "hero_wide",
    "triptych_maxres",
    "argon_closeup",
    "carbon_closeup",
    "hydrogen_closeup",
    "neon_closeup",
    "overhead",
)
_SHOT_TOKEN_RE = re.compile(r"(?:^|[^A-Za-z0-9])(S(?:0[1-9]|1[0-9]|20))(?:[^A-Za-z0-9]|$)")


def media_type_for_artifact(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in ARTIFACT_MEDIA_TYPES:
        return ARTIFACT_MEDIA_TYPES[ext]
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


def media_type_for_static(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in STATIC_MEDIA_TYPES:
        return STATIC_MEDIA_TYPES[ext]
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


def _has_forbidden_raw_path(raw_path: str, path: str) -> bool:
    """Detect path traversal, encoded separators/dots, control chars, or double slashes."""
    raw_only = raw_path.split("?", 1)[0]
    for candidate in (raw_only, path):
        if "//" in candidate:
            return True
        if any(ch in candidate for ch in ("\x00", "\r", "\n", "\\")):
            return True

    raw_lower = raw_only.lower()
    if any(seq in raw_lower for seq in _FORBIDDEN_RAW_SEQUENCES):
        return True

    for candidate in (raw_only, path):
        if ".." in candidate.split("/"):
            return True
        current = candidate
        for _ in range(4):
            decoded = unquote(current)
            if any(ch in decoded for ch in ("\x00", "\r", "\n", "\\")):
                return True
            if ".." in re.split(r"[/\\]", decoded):
                return True
            if decoded == current:
                break
            current = decoded
    return False


class RawPathSecurityMiddleware:
    """Outermost ASGI middleware rejecting traversal, double-slash, and encoded separator payloads."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        scope_type = scope.get("type")
        if scope_type in ("http", "websocket"):
            raw_bytes = scope.get("raw_path") or b""
            raw_path = (
                raw_bytes.decode("latin-1")
                if isinstance(raw_bytes, (bytes, bytearray))
                else str(raw_bytes)
            )
            path = str(scope.get("path") or "")
            if _has_forbidden_raw_path(raw_path, path):
                if scope_type == "http":
                    resp = JSONResponse(
                        {"detail": "Forbidden: invalid path"},
                        status_code=403,
                    )
                    await resp(scope, receive, send)
                    return
                ws = StarletteWebSocket(scope, receive, send)
                with contextlib.suppress(Exception):
                    await ws.close(code=1008, reason="Forbidden: invalid path")
                return
        await self.app(scope, receive, send)


MAX_HTTP_BODY_BYTES: int = 16 * 1024 * 1024


class _BodyTooLargeError(Exception):
    """Internal sentinel raised when a streamed HTTP request body exceeds MAX_HTTP_BODY_BYTES."""


class MaxBodySizeMiddleware:
    """ASGI middleware enforcing a strict byte ceiling on HTTP request bodies (Content-Length & chunked)."""

    def __init__(self, app: ASGIApp, *, max_bytes: int = MAX_HTTP_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max(1, int(max_bytes))

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        # Fast-reject declared Content-Length exceeding max_bytes before reading body
        for raw_key, raw_val in scope.get("headers") or ():
            if raw_key.lower() == b"content-length":
                try:
                    declared = int(raw_val.decode("ascii").strip())
                except (UnicodeDecodeError, ValueError):
                    break
                if declared > self.max_bytes:
                    resp = JSONResponse(
                        {
                            "error_code": "REQUEST_TOO_LARGE",
                            "message": f"Request body exceeds maximum allowed size ({self.max_bytes} bytes)",
                            "detail": f"Request body exceeds maximum allowed size ({self.max_bytes} bytes)",
                        },
                        status_code=413,
                    )
                    await resp(scope, receive, send)
                    return
                break

        received_bytes = 0
        response_started = False

        async def _guarded_receive() -> dict[str, Any]:
            nonlocal received_bytes
            message = await receive()
            if message.get("type") == "http.request":
                chunk = message.get("body") or b""
                received_bytes += len(chunk)
                if received_bytes > self.max_bytes:
                    raise _BodyTooLargeError()
            return message

        async def _tracking_send(message: dict[str, Any]) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, _guarded_receive, _tracking_send)
        except _BodyTooLargeError:
            if not response_started:
                resp = JSONResponse(
                    {
                        "error_code": "REQUEST_TOO_LARGE",
                        "message": f"Request body exceeds maximum allowed size ({self.max_bytes} bytes)",
                        "detail": f"Request body exceeds maximum allowed size ({self.max_bytes} bytes)",
                    },
                    status_code=413,
                )
                await resp(scope, receive, send)


class JailedStaticRoute(Route):
    """Serves static frontend assets without ever matching or shadowing reserved API namespaces."""

    def matches(self, scope: Scope) -> tuple[Match, Scope]:
        if scope.get("type") == "http":
            path = str(scope.get("path") or "")
            for prefix in _RESERVED_STATIC_PREFIXES:
                if path == prefix or path.startswith(prefix + "/"):
                    return Match.NONE, {}
        return super().matches(scope)


def _infer_camera_from_filename(name: str) -> str:
    lower = name.lower()
    for token in _KNOWN_CAMERA_TOKENS:
        if token in lower:
            return token
    match = _SHOT_TOKEN_RE.search(name)
    if match:
        return match.group(1)
    return Path(name).stem


class _ArtifactStatCache:
    """Thread-safe bounded cache of `(sha256, width, height)` keyed by `(real_path, mtime_ns, size)`."""

    def __init__(self, max_entries: int = 512) -> None:
        self._max_entries = max_entries
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, int, int], tuple[str, int, int]] = {}

    def get_png_meta(self, real_path: str, mtime_ns: int, size: int) -> tuple[str, int, int]:
        key = (real_path, mtime_ns, size)
        with self._lock:
            cached = self._cache.get(key)
        if cached is not None:
            return cached

        width = 0
        height = 0
        try:
            with Image.open(real_path) as img:
                width, height = int(img.size[0]), int(img.size[1])
        except Exception:
            width, height = 0, 0
        digest = sha256_file(real_path)
        value = (digest, width, height)

        with self._lock:
            if len(self._cache) >= self._max_entries:
                oldest = next(iter(self._cache))
                self._cache.pop(oldest, None)
            self._cache[key] = value
        return value


def _scan_artifacts_sync(
    artifacts_root: Path,
    render_metadata: dict[str, dict[str, str]],
    stat_cache: _ArtifactStatCache,
) -> dict[str, Any]:
    """Dynamically scan jailed `artifacts/` for GLB, BLEND, MP4, and PNG render plates."""
    if not artifacts_root.is_dir():
        return {
            "glb_url": None,
            "blend_url": None,
            "film_url": None,
            "renders": [],
        }

    jail_real = os.path.realpath(artifacts_root)
    canonical_files: dict[str, str] = {
        ".glb": "neon_elements_lab.glb",
        ".blend": "neon_elements_lab.blend",
        ".mp4": "gemini_elements_3d_reproduction.mp4",
    }
    found_canonical: dict[str, str | None] = {".glb": None, ".blend": None, ".mp4": None}
    newest_by_ext: dict[str, tuple[int, str]] = {}
    raw_renders: list[tuple[int, str, RenderPlate]] = []
    seen_real: set[str] = set()

    for dirpath, dirnames, filenames in os.walk(jail_real, followlinks=False):
        dirnames[:] = sorted(
            d for d in dirnames if not os.path.islink(os.path.join(dirpath, d))
        )
        for fname in sorted(filenames):
            full_path = os.path.join(dirpath, fname)
            if os.path.islink(full_path):
                continue
            try:
                st = os.lstat(full_path)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            real_file = os.path.realpath(full_path)
            try:
                if os.path.commonpath([jail_real, real_file]) != jail_real:
                    continue
            except ValueError:
                continue
            if real_file in seen_real:
                continue
            seen_real.add(real_file)

            rel_posix = Path(real_file).relative_to(Path(jail_real)).as_posix()
            ext = Path(fname).suffix.lower()

            if ext in canonical_files:
                if rel_posix == canonical_files[ext]:
                    found_canonical[ext] = f"/artifacts/{rel_posix}"
                prev = newest_by_ext.get(ext)
                if prev is None or (st.st_mtime_ns, rel_posix) > prev:
                    newest_by_ext[ext] = (st.st_mtime_ns, rel_posix)

            if ext == ".png" and ("/" not in rel_posix or rel_posix.startswith("renders/")):
                try:
                    digest, width, height = stat_cache.get_png_meta(
                        real_file,
                        st.st_mtime_ns,
                        st.st_size,
                    )
                except OSError:
                    continue
                meta = render_metadata.get(rel_posix, {})
                created_at = meta.get("created_at") or (
                    datetime.datetime.fromtimestamp(st.st_mtime, tz=datetime.timezone.utc)
                    .isoformat()
                    .replace("+00:00", "Z")
                )
                camera = meta.get("camera") or _infer_camera_from_filename(fname)
                plate = RenderPlate(
                    name=fname,
                    url=f"/artifacts/{rel_posix}",
                    camera=camera,
                    width=width,
                    height=height,
                    sha256=digest,
                    created_at=created_at,
                )
                raw_renders.append((st.st_mtime_ns, fname, plate))

    raw_renders.sort(key=lambda item: (item[0], item[1]), reverse=True)

    def _pick_url(ext: str) -> str | None:
        if found_canonical[ext] is not None:
            return found_canonical[ext]
        newest = newest_by_ext.get(ext)
        if newest is not None:
            return f"/artifacts/{newest[1]}"
        return None

    return {
        "glb_url": _pick_url(".glb"),
        "blend_url": _pick_url(".blend"),
        "film_url": _pick_url(".mp4"),
        "renders": [plate for _, _, plate in raw_renders],
    }


def _http_error_from_mcp_result(tool_res: dict[str, Any]) -> JSONResponse:
    err_code, message, details = parse_mcp_tool_error(tool_res)
    status_code = _MCP_ERROR_STATUS_MAP.get(err_code, 500)
    payload: dict[str, Any] = {
        "error_code": err_code,
        "message": message,
        "detail": message,
    }
    if details:
        payload["details"] = details
    return JSONResponse(status_code=status_code, content=sanitize_for_json(payload))


@overload
def _env_str(name: str, default: str) -> str: ...


@overload
def _env_str(name: str, default: None = None) -> str | None: ...


def _env_str(name: str, default: str | None = None) -> str | None:
    """Return stripped non-empty env var value, or `default` if unset/empty/whitespace."""
    raw = os.environ.get(name)
    if raw is not None:
        stripped = raw.strip()
        if stripped:
            return stripped
    return default


def create_app(
    *,
    config: ServerConfig | None = None,
    blender_host: str | None = None,
    blender_port: int | None = None,
    artifacts_dir: str | Path | None = None,
    repo_root: str | Path | None = None,
    safe_mode: bool | None = None,
    auth_token: str | None = None,
    auth_token_file: str | Path | None = None,
    auto_spawn: bool | None = None,
    startup_timeout_sec: float | None = None,
    daemon_log: bool | None = None,
    allowed_origins: Sequence[str] | None = None,
    web_dist_dir: str | Path | None = None,
) -> FastAPI:
    """Create a fresh FastAPI Workbench app with its own `BlenderMCPApp` & `BlenderSupervisor`.

    A fresh `BlenderMCPApp` is instantiated per call because `mcp` v2's
    `StreamableHTTPSessionManager.run()` is strictly single-use.
    """
    if config is not None:
        cfg = config
    else:
        overrides: dict[str, Any] = {"cli_fallback": False}
        if blender_host is not None:
            overrides["blender_host"] = blender_host
        else:
            overrides["blender_host"] = _env_str("BLENDER_MCP_HOST", "127.0.0.1")
        if blender_port is not None:
            overrides["blender_port"] = int(blender_port)
        else:
            overrides["blender_port"] = int(_env_str("BLENDER_MCP_PORT", "9876"))
        overrides["bridge_timeout_sec"] = float(
            _env_str("BLENDER_MCP_TIMEOUT_SEC", "300.0")
        )
        overrides["log_level"] = _env_str("BLENDER_MCP_LOG_LEVEL", "WARNING").upper()
        if repo_root is not None:
            overrides["repo_root"] = Path(repo_root)
        else:
            env_repo_root = _env_str("BLENDER_MCP_REPO_ROOT")
            if env_repo_root is not None:
                overrides["repo_root"] = Path(env_repo_root)
        if artifacts_dir is not None:
            overrides["artifacts_dir"] = Path(artifacts_dir)
        else:
            env_artifacts = _env_str("BLENDER_MCP_ARTIFACTS_DIR")
            overrides["artifacts_dir"] = (
                Path(env_artifacts).expanduser()
                if env_artifacts is not None
                else Path("artifacts")
            )
        if safe_mode is not None:
            overrides["safe_mode"] = bool(safe_mode)
        if auth_token is not None:
            overrides["auth_token"] = auth_token
            if auth_token_file is None:
                overrides["auth_token_file"] = None
        if auth_token_file is not None:
            overrides["auth_token_file"] = Path(auth_token_file)
            if auth_token is None:
                overrides["auth_token"] = None
        elif auth_token is None:
            env_token_file = _env_str("BLENDER_MCP_TOKEN_FILE")
            overrides["auth_token_file"] = (
                Path(env_token_file) if env_token_file is not None else None
            )
        cfg = ServerConfig.from_env(**overrides)

    eff_auto_spawn = (
        bool(auto_spawn)
        if auto_spawn is not None
        else _parse_bool(os.environ.get("WORKBENCH_AUTO_SPAWN_BLENDER"), default=True)
    )
    eff_startup_timeout = (
        float(startup_timeout_sec)
        if startup_timeout_sec is not None
        else float(_env_str("WORKBENCH_BLENDER_STARTUP_TIMEOUT_SEC", "30.0"))
    )
    eff_daemon_log = (
        bool(daemon_log)
        if daemon_log is not None
        else _parse_bool(os.environ.get("WORKBENCH_DAEMON_LOG"), default=False)
    )

    env_wb_origins = _parse_csv(os.environ.get("WORKBENCH_ALLOWED_ORIGINS"))
    extra_origins = tuple(allowed_origins) if allowed_origins is not None else ()
    all_allowed_origins: tuple[str, ...] = tuple(
        dict.fromkeys((*cfg.allowed_origins, *env_wb_origins, *extra_origins))
    )

    resolved_web_dist = (
        Path(web_dist_dir).expanduser().resolve()
        if web_dist_dir is not None
        else (cfg.repo_root / "web" / "dist").resolve()
    )

    ws_hub = EventHub()
    mcp_app: BlenderMCPApp = create_mcp_server(cfg)
    supervisor = BlenderSupervisor(
        mcp_app=mcp_app,
        ws_hub=ws_hub,
        auto_spawn=eff_auto_spawn,
        startup_timeout_sec=eff_startup_timeout,
        daemon_log=eff_daemon_log,
    )
    stat_cache = _ArtifactStatCache()

    async def _broadcast_audit(entry: AuditEntry) -> None:
        await ws_hub.broadcast("mcp_call", entry.to_dict())

    unsub_audit = mcp_app.audit.add_listener(_broadcast_audit)

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            await supervisor.start()
            async with mcp_app.streamable_http_lifespan():
                yield
        finally:
            unsub_audit()
            try:
                await ws_hub.close_all()
            finally:
                await supervisor.stop()

    app = FastAPI(
        title="Neon Blender MCP Lab — Web Workbench API",
        version="0.1.0",
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------
    # Middleware Stack (LIFO: LAST added runs FIRST / outermost!)
    # 1. CORSMiddleware (inner)
    # 2. OriginValidationMiddleware (protects /mcp before CORS & 307 redirects)
    # 3. MaxBodySizeMiddleware (enforces 16 MiB HTTP 413 on Content-Length & chunked streams)
    # 4. RawPathSecurityMiddleware (outermost: blocks traversal/encoding before all routing)
    # ------------------------------------------------------------------
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(all_allowed_origins),
        allow_origin_regex=_LOOPBACK_ORIGIN_REGEX,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE", "OPTIONS", "HEAD"],
        allow_headers=["*"],
    )
    app.add_middleware(
        OriginValidationMiddleware,
        protected_paths=("/mcp",),
        allowed_origins=all_allowed_origins,
    )
    app.add_middleware(MaxBodySizeMiddleware, max_bytes=MAX_HTTP_BODY_BYTES)
    app.add_middleware(RawPathSecurityMiddleware)

    # ------------------------------------------------------------------
    # Custom Exception Handlers (Zero 500 on NaN/Inf Validation or PathViolation)
    # ------------------------------------------------------------------
    @app.exception_handler(RequestValidationError)
    async def _validation_exception_handler(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": sanitize_for_json(exc.errors())},
        )

    @app.exception_handler(PathViolation)
    async def _path_violation_handler(
        _request: Request,
        exc: PathViolation,
    ) -> JSONResponse:
        if exc.reason == "NOT_FOUND":
            return JSONResponse(status_code=404, content={"detail": "Not Found"})
        return JSONResponse(
            status_code=403,
            content={"detail": f"Forbidden: {exc.reason}"},
        )

    # ------------------------------------------------------------------
    # 1. Mounted MCP Streamable HTTP Endpoint (`/mcp`, called ONCE!)
    # ------------------------------------------------------------------
    mcp_app.mount_streamable_http(
        app,
        path="/mcp",
        allowed_origins=all_allowed_origins,
    )

    # ------------------------------------------------------------------
    # 2. REST API Endpoints (PROJECT.md § 5)
    # ------------------------------------------------------------------
    @app.get("/api/health", response_model=HealthResponse)
    async def api_health() -> dict[str, Any]:
        return await supervisor.get_health()

    @app.get("/api/scene", response_model=SceneResponse)
    async def api_scene() -> SceneResponse:
        await supervisor.get_live_scene_info()
        scanned = await asyncio.to_thread(
            _scan_artifacts_sync,
            mcp_app.path_jail.root,
            dict(supervisor.render_metadata),
            stat_cache,
        )
        built = bool(
            supervisor.scene_built
            or scanned["glb_url"] is not None
            or scanned["blend_url"] is not None
        )
        return SceneResponse(
            built=built,
            stations=supervisor.stations,
            active_camera=supervisor.active_camera,
            cameras=supervisor.merged_cameras(),
            glb_url=scanned["glb_url"],
            blend_url=scanned["blend_url"],
            film_url=scanned["film_url"],
            renders=scanned["renders"],
            storyboard_shots=list(STORYBOARD_SHOTS),
        )

    @app.post("/api/scene/build", response_model=SceneBuildResponse)
    async def api_scene_build(
        body: SceneBuildRequest = Body(default_factory=SceneBuildRequest),
    ) -> Any:
        try:
            build_job = supervisor.acquire_build_job(body.preset)
        except RenderConflictError as exc:
            return JSONResponse(
                status_code=409,
                content=sanitize_for_json(
                    {
                        "error_code": "RENDER_IN_PROGRESS",
                        "message": "Another render or scene build job is currently in progress",
                        "detail": "Another render or scene build job is currently in progress",
                        "active_job": exc.active_job,
                    }
                ),
            )
        t0 = time.monotonic()
        stations_payload = (
            {el: st.model_dump(exclude_none=True) for el, st in body.stations.items()}
            if body.stations is not None
            else None
        )
        cv = _IN_SUPERVISED_REST.set(True)
        try:
            build_res = await mcp_app.call_tool_direct(
                "build_elements_lab",
                {
                    "preset": body.preset,
                    "stations": stations_payload,
                    "reset_scene": body.reset_scene,
                },
            )
            if build_res.get("isError"):
                return _http_error_from_mcp_result(build_res)

            build_sc = build_res.get("structuredContent") or {}
            supervisor.apply_build_state(
                preset=body.preset,
                stations_override=stations_payload,
                result=build_sc if isinstance(build_sc, dict) else None,
            )

            glb_url: str | None = None
            glb_sha256: str | None = None
            glb_bytes: int | None = None
            if body.export_glb:
                export_res = await mcp_app.call_tool_direct(
                    "export_scene",
                    {
                        "format": "glb",
                        "output_name": "neon_elements_lab.glb",
                        "apply_modifiers": True,
                        "draco": False,
                    },
                )
                if export_res.get("isError"):
                    return _http_error_from_mcp_result(export_res)
                exp_sc = export_res.get("structuredContent") or {}
                rel = str(exp_sc.get("relative_path") or "neon_elements_lab.glb")
                glb_url = f"/artifacts/{rel}"
                glb_sha256 = str(exp_sc.get("sha256") or "") or None
                glb_bytes = int(exp_sc.get("bytes") or 0)
        finally:
            _IN_SUPERVISED_REST.reset(cv)
            supervisor.release_build_job(build_job)

        duration_ms = int((time.monotonic() - t0) * 1000)
        await ws_hub.broadcast(
            "scene_updated",
            {
                "action": "build",
                "preset": body.preset,
                "built": True,
                "glb_url": glb_url,
                "duration_ms": duration_ms,
            },
        )
        return SceneBuildResponse(
            status="ok",
            preset=body.preset,
            built=True,
            stations=supervisor.stations,
            glb_url=glb_url,
            glb_sha256=glb_sha256,
            glb_bytes=glb_bytes,
            duration_ms=duration_ms,
            details=build_sc if isinstance(build_sc, dict) else {},
        )

    @app.patch("/api/stations/{element}", response_model=StationPatchResponse)
    async def api_patch_station(
        element: ElementName,
        body: StationPatchRequest,
    ) -> Any:
        t0 = time.monotonic()
        current = supervisor.stations.get_station(element)
        eff_enabled = body.enabled if body.enabled is not None else current.enabled
        eff_intensity = body.intensity if body.intensity is not None else current.intensity
        eff_voltage = (
            body.voltage_kv
            if body.voltage_kv is not None
            else (current.voltage_kv if current.voltage_kv is not None else 5.0)
        )
        eff_turbulence = (
            body.flame_turbulence
            if body.flame_turbulence is not None
            else (current.flame_turbulence if current.flame_turbulence is not None else 1.0)
        )

        cv = _IN_SUPERVISED_REST.set(True)
        try:
            tool_res = await mcp_app.call_tool_direct(
                "configure_element_station",
                {
                    "element": element,
                    "enabled": eff_enabled,
                    "intensity": eff_intensity,
                    "flame_turbulence": eff_turbulence,
                    "voltage_kv": eff_voltage,
                },
            )
            if tool_res.get("isError"):
                return _http_error_from_mcp_result(tool_res)

            supervisor.update_station_state(
                element,
                enabled=eff_enabled,
                intensity=eff_intensity,
                voltage_kv=eff_voltage,
                flame_turbulence=eff_turbulence,
            )

            glb_url: str | None = None
            if body.refresh_glb:
                exp_res = await mcp_app.call_tool_direct(
                    "export_scene",
                    {
                        "format": "glb",
                        "output_name": "neon_elements_lab.glb",
                        "apply_modifiers": True,
                        "draco": False,
                    },
                )
                if exp_res.get("isError"):
                    return _http_error_from_mcp_result(exp_res)
                exp_sc = exp_res.get("structuredContent") or {}
                rel = str(exp_sc.get("relative_path") or "neon_elements_lab.glb")
                glb_url = f"/artifacts/{rel}"
        finally:
            _IN_SUPERVISED_REST.reset(cv)

        duration_ms = int((time.monotonic() - t0) * 1000)
        updated_station = supervisor.stations.get_station(element)
        await ws_hub.broadcast(
            "scene_updated",
            {
                "action": "station_updated",
                "element": element,
                "station": updated_station.model_dump(),
                "glb_url": glb_url,
                "duration_ms": duration_ms,
            },
        )
        sc = tool_res.get("structuredContent")
        return StationPatchResponse(
            element=element,
            station=updated_station,
            glb_url=glb_url,
            duration_ms=duration_ms,
            details=sc if isinstance(sc, dict) else {},
        )

    @app.post("/api/camera", response_model=CameraResponse)
    async def api_camera(body: CameraRequest) -> Any:
        t0 = time.monotonic()
        args: dict[str, Any] = {}
        if body.preset is not None:
            args["preset"] = body.preset
        if body.location is not None:
            args["location"] = list(body.location)
        if body.target is not None:
            args["target"] = list(body.target)
        if body.lens_mm is not None:
            args["lens_mm"] = float(body.lens_mm)
        if body.dof_fstop is not None:
            args["dof_fstop"] = float(body.dof_fstop)

        cv = _IN_SUPERVISED_REST.set(True)
        try:
            tool_res = await mcp_app.call_tool_direct("set_camera_view", args)
            if tool_res.get("isError"):
                return _http_error_from_mcp_result(tool_res)
        finally:
            _IN_SUPERVISED_REST.reset(cv)

        sc = tool_res.get("structuredContent") or {}
        cam_name = str(
            sc.get("camera") or sc.get("camera_name") or body.preset or supervisor.active_camera
        )
        duration_ms = int((time.monotonic() - t0) * 1000)
        await ws_hub.broadcast(
            "scene_updated",
            {
                "action": "camera_updated",
                "active_camera": cam_name,
                "preset": sc.get("preset", body.preset),
                "lens_mm": sc.get("lens_mm", body.lens_mm),
            },
        )
        return CameraResponse(
            active_camera=cam_name,
            camera=cam_name,
            preset=sc.get("preset", body.preset),
            location=sc.get("location", body.location),
            target=sc.get("target", body.target),
            lens_mm=sc.get("lens_mm", body.lens_mm),
            dof_fstop=sc.get("dof_fstop", body.dof_fstop),
            duration_ms=duration_ms,
        )

    @app.post("/api/render", response_model=RenderResponse)
    async def api_render(
        body: RenderRequest = Body(default_factory=RenderRequest),
    ) -> Any:
        try:
            render_id, tool_res = await supervisor.execute_render(body)
        except RenderConflictError as exc:
            return JSONResponse(
                status_code=409,
                content=sanitize_for_json(
                    {
                        "error_code": "RENDER_IN_PROGRESS",
                        "message": "Another render job is currently in progress",
                        "detail": "Another render job is currently in progress",
                        "active_job": exc.active_job,
                    }
                ),
            )

        if tool_res.get("isError"):
            return _http_error_from_mcp_result(tool_res)

        sc = tool_res.get("structuredContent") or {}
        rel_path = str(sc.get("relative_path") or "")
        if not rel_path and isinstance(sc.get("output_path"), str):
            with contextlib.suppress(Exception):
                rel_path = mcp_app.path_jail.relative_posix(sc["output_path"])
        eff_w, eff_h, eff_samples = body.effective_dimensions_and_samples()
        return RenderResponse(
            render_id=render_id,
            image_url=f"/artifacts/{rel_path}",
            duration_ms=int(sc.get("duration_ms") or tool_res.get("duration_ms") or 0),
            camera=str(sc.get("camera") or body.camera or supervisor.active_camera),
            width=int(sc.get("width") or eff_w),
            height=int(sc.get("height") or eff_h),
            samples=int(sc.get("samples") or eff_samples),
            sha256=str(sc.get("sha256") or ""),
            frame=sc.get("frame", body.frame),
            preset=body.preset,
            relative_path=rel_path,
            engine=str(sc.get("engine") or "CYCLES"),
            bytes=int(sc.get("bytes") or 0),
            denoise_used=sc.get("denoise_used"),
            glare_used=sc.get("glare_used", sc.get("glare")),
        )

    @app.post("/api/export", response_model=ExportResponse)
    async def api_export(body: ExportRequest) -> Any:
        t0 = time.monotonic()
        output_name = body.output_name or f"neon_elements_lab.{body.format}"
        # Defense-in-depth jail pre-check before touching Blender (without creating dirs on error)
        mcp_app.path_jail.resolve(
            output_name,
            allowed_extensions={f".{body.format}"},
            create_parents=False,
        )
        cv = _IN_SUPERVISED_REST.set(True)
        try:
            tool_res = await mcp_app.call_tool_direct(
                "export_scene",
                {
                    "format": body.format,
                    "output_name": output_name,
                    "apply_modifiers": body.apply_modifiers,
                    "draco": body.draco,
                },
            )
            if tool_res.get("isError"):
                return _http_error_from_mcp_result(tool_res)
        finally:
            _IN_SUPERVISED_REST.reset(cv)

        sc = tool_res.get("structuredContent") or {}
        rel_path = str(sc.get("relative_path") or output_name)
        duration_ms = int((time.monotonic() - t0) * 1000)
        download_url = f"/artifacts/{rel_path}"
        await ws_hub.broadcast(
            "scene_updated",
            {
                "action": "export",
                "format": body.format,
                "download_url": download_url,
                "sha256": str(sc.get("sha256") or ""),
            },
        )
        return ExportResponse(
            format=body.format,
            download_url=download_url,
            bytes=int(sc.get("bytes") or 0),
            sha256=str(sc.get("sha256") or ""),
            relative_path=rel_path,
            object_count=sc.get("object_count"),
            duration_ms=duration_ms,
        )

    @app.get("/api/mcp/tools")
    async def api_mcp_tools() -> list[dict[str, Any]]:
        return await mcp_app.list_tool_definitions()

    @app.post("/api/mcp/call", response_model=McpCallResponse)
    async def api_mcp_call(body: McpCallRequest) -> dict[str, Any]:
        return await mcp_app.call_tool_direct(body.name, body.arguments)

    @app.get("/api/mcp/logs")
    async def api_mcp_logs(
        limit: int = Query(default=100, ge=1, le=500),
    ) -> list[dict[str, Any]]:
        return mcp_app.get_audit_logs(limit=limit)

    # ------------------------------------------------------------------
    # 3. WebSocket Event Stream (`WS /ws/events`)
    # ------------------------------------------------------------------
    @app.websocket("/ws/events")
    async def ws_events(websocket: WebSocket) -> None:
        await ws_hub.serve_client(
            websocket,
            allowed_origins=all_allowed_origins,
            initial_bridge_status=supervisor.bridge_status_snapshot(),
        )

    # ------------------------------------------------------------------
    # 4. Jailed Artifacts Serving (`GET, HEAD /artifacts/{filepath:path}`)
    # ------------------------------------------------------------------
    @app.api_route("/artifacts", methods=["GET", "HEAD"])
    @app.api_route("/artifacts/", methods=["GET", "HEAD"])
    async def artifacts_root_not_found() -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": "Not Found"})

    @app.api_route("/artifacts/{filepath:path}", methods=["GET", "HEAD"])
    async def serve_artifact(filepath: str) -> FileResponse:
        if not filepath or filepath.startswith("/"):
            raise HTTPException(status_code=403, detail="Forbidden: invalid artifact path")
        try:
            resolved = mcp_app.path_jail.resolve(
                filepath,
                allow_dir=False,
                must_exist=True,
            )
        except PathViolation as exc:
            if exc.reason == "NOT_FOUND":
                raise HTTPException(status_code=404, detail="Artifact not found") from exc
            raise HTTPException(status_code=403, detail=f"Forbidden: {exc.reason}") from exc

        try:
            st = os.stat(resolved)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Artifact not found") from exc

        if not stat.S_ISREG(st.st_mode):
            raise HTTPException(status_code=403, detail="Forbidden: not a regular file")

        real_now = os.path.realpath(resolved)
        jail_real = os.path.realpath(mcp_app.path_jail.root)
        try:
            if os.path.commonpath([jail_real, real_now]) != jail_real:
                raise HTTPException(status_code=403, detail="Forbidden: symlink escape")
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Forbidden: outside jail") from exc

        return FileResponse(
            path=resolved,
            media_type=media_type_for_artifact(resolved),
            stat_result=st,
            headers={"Cache-Control": "no-cache"},
        )

    # ------------------------------------------------------------------
    # 5. Jailed Static Frontend Route (`web/dist/`, registered LAST!)
    # ------------------------------------------------------------------
    async def serve_static_ui(request: Request) -> Any:
        if not resolved_web_dist.is_dir():
            return JSONResponse(
                status_code=404,
                content={"detail": "Frontend bundle not built"},
            )
        filepath = str(request.path_params.get("filepath") or "")
        rel = "index.html" if filepath in ("", "/") else filepath
        if rel.startswith("/"):
            return JSONResponse(
                status_code=403,
                content={"detail": "Forbidden: invalid static path"},
            )
        static_jail = PathJail(resolved_web_dist)
        try:
            resolved = static_jail.resolve(rel, allow_dir=False, must_exist=True)
        except PathViolation as exc:
            if exc.reason == "NOT_FOUND":
                return JSONResponse(status_code=404, content={"detail": "Not Found"})
            return JSONResponse(
                status_code=403,
                content={"detail": f"Forbidden: {exc.reason}"},
            )

        try:
            st = os.stat(resolved)
        except FileNotFoundError:
            return JSONResponse(status_code=404, content={"detail": "Not Found"})

        if not stat.S_ISREG(st.st_mode):
            return JSONResponse(
                status_code=403,
                content={"detail": "Forbidden: not a regular file"},
            )
        real_now = os.path.realpath(resolved)
        dist_real = os.path.realpath(resolved_web_dist)
        try:
            if os.path.commonpath([dist_real, real_now]) != dist_real:
                return JSONResponse(
                    status_code=403,
                    content={"detail": "Forbidden: symlink escape"},
                )
        except ValueError:
            return JSONResponse(
                status_code=403,
                content={"detail": "Forbidden: outside static jail"},
            )

        return FileResponse(
            path=resolved,
            media_type=media_type_for_static(resolved),
            stat_result=st,
        )

    app.router.routes.append(
        JailedStaticRoute(
            "/{filepath:path}",
            endpoint=serve_static_ui,
            methods=["GET", "HEAD"],
            name="static_ui",
        )
    )

    # Expose components on app.state for programmatic callers & integration tests
    app.state.config = cfg
    app.state.mcp_app = mcp_app
    app.state.supervisor = supervisor
    app.state.ws_hub = ws_hub
    app.state.path_jail = mcp_app.path_jail
    app.state.web_dist_dir = resolved_web_dist

    return app


create_workbench_app = create_app
