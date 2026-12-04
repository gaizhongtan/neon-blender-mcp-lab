"""Pytest fixtures and marker registration for opaque-box E2E tests.

STRICT INVARIANTS:
- Top-level imports are strictly Python 3.12 stdlib + `pytest` + relative `.helpers`.
- Zero internal SUT imports (`blender_addon`, `mcp_server`, `scene_builder`, `workbench_api`).
- Zero SUT mocks/stubs and ZERO vacuous test skips on missing SUT components.
- Missing binaries, unstarted servers, or missing artifacts fail explicitly via
  `pytest.fail(diagnostic, pytrace=False)`.
"""

from __future__ import annotations

import dataclasses
import http.client
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

from .helpers import (
    BlenderDaemonHandle,
    BlenderTcpClient,
    BuiltLabSceneHandle,
    CanonicalArtifacts,
    McpHttpServerHandle,
    McpStdioClient,
    McpStreamableHttpClient,
    ProtocolError,
    StaticProxyServer,
    SubprocessStartError,
    TempArtifactManager,
    WebPreviewHandle,
    WorkbenchClient,
    WorkbenchServerHandle,
    allocate_free_port,
    extract_mcp_tool_json,
    extract_mcp_tool_text,
    is_mcp_error_result,
    resolve_blender_bin,
    resolve_sut_python,
    resolve_tool_bin,
    start_blender_daemon,
    start_mcp_http_server,
    start_mcp_stdio,
    start_workbench_server,
)


def pytest_configure(config: pytest.Config) -> None:
    """Register all 4 E2E tier markers programmatically for `--strict-markers`."""
    config.addinivalue_line(
        "markers",
        "tier1: Tier 1 isolated happy-path E2E feature coverage (F01-F21).",
    )
    config.addinivalue_line(
        "markers",
        "tier2: Tier 2 boundary, edge, negative, and security E2E coverage (F01-F21).",
    )
    config.addinivalue_line(
        "markers",
        "tier3: Tier 3 cross-feature pairwise combination E2E tests.",
    )
    config.addinivalue_line(
        "markers",
        "tier4: Tier 4 full real-world acceptance scenario E2E workloads.",
    )
    config.addinivalue_line(
        "markers",
        "tier5: Tier 5 adversarial security hardening & Survey-3 gap verification tests.",
    )


# =============================================================================
# 1. Workspace, Runtime Executables & Canonical Artifact Fixtures
# =============================================================================


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Absolute repository root path."""
    return Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def artifacts_dir(project_root: Path) -> Path:
    """Path to the project `artifacts/` directory (jailed output root)."""
    return project_root / "artifacts"


@pytest.fixture(scope="session")
def sut_python(project_root: Path) -> Path:
    """Resolved Python 3.12 interpreter for launching SUT subprocesses."""
    return resolve_sut_python(project_root)


@pytest.fixture(scope="session")
def blender_bin() -> Path:
    """Resolved real Blender 5.2 LTS executable; fails loudly if absent (M1/F01)."""
    found = resolve_blender_bin()
    if found is None:
        pytest.fail(
            "Real Blender 5.2.5 LTS binary not found (Milestone M1 / Feature F01).\n"
            "Checked BLENDER_BIN, PATH (`blender`), /usr/local/bin/blender, "
            "and /opt/blender-5.2.5/blender.\n"
            "Run `bash scripts/install_blender.sh` to install Blender 5.2.5 LTS.",
            pytrace=False,
        )
    return found


@pytest.fixture(scope="session")
def ffmpeg_bin() -> Path:
    """Resolved real `ffmpeg` executable; fails loudly if absent (M1/F01)."""
    found = resolve_tool_bin("ffmpeg", env_var="FFMPEG_BIN")
    if found is None:
        pytest.fail(
            "Real `ffmpeg` binary not found (Milestone M1 / Feature F01).\n"
            "Checked FFMPEG_BIN and PATH (`ffmpeg`).\n"
            "Run `bash scripts/install_blender.sh` to install ffmpeg.",
            pytrace=False,
        )
    return found


@pytest.fixture(scope="session")
def ffprobe_bin() -> Path:
    """Resolved real `ffprobe` executable; fails loudly if absent (M1/F01)."""
    found = resolve_tool_bin("ffprobe", env_var="FFPROBE_BIN")
    if found is None:
        pytest.fail(
            "Real `ffprobe` binary not found (Milestone M1 / Feature F01).\n"
            "Checked FFPROBE_BIN and PATH (`ffprobe`).\n"
            "Run `bash scripts/install_blender.sh` to install ffmpeg/ffprobe.",
            pytrace=False,
        )
    return found


@pytest.fixture(scope="session")
def canonical_artifacts(artifacts_dir: Path) -> CanonicalArtifacts:
    """Read-only descriptor for canonical production artifacts under `artifacts/`."""
    return CanonicalArtifacts(artifacts_dir=artifacts_dir)


@pytest.fixture(scope="function")
def free_tcp_port() -> int:
    """Allocate a fresh ephemeral loopback TCP port (`127.0.0.1:0`)."""
    return allocate_free_port("127.0.0.1")


@pytest.fixture(scope="function")
def temp_artifact_name(artifacts_dir: Path) -> Iterator[TempArtifactManager]:
    """Generate unique `_e2e_tmp_<uuid8>_*` artifact names and clean ONLY them on teardown."""
    mgr = TempArtifactManager(artifacts_dir)
    try:
        yield mgr
    finally:
        mgr.cleanup()


# =============================================================================
# 2. Headless Blender NUL-TCP Bridge Daemon Fixtures
# =============================================================================


@pytest.fixture(scope="session")
def blender_daemon(
    blender_bin: Path, project_root: Path
) -> Iterator[BlenderDaemonHandle]:
    """Session-scoped real headless Blender 5.2 NUL-TCP daemon on an ephemeral port."""
    try:
        handle = start_blender_daemon(blender_bin, project_root)
    except SubprocessStartError as exc:
        pytest.fail(str(exc), pytrace=False)
    try:
        yield handle
    finally:
        handle.stop()


@pytest.fixture(scope="function")
def blender_client(
    blender_daemon: BlenderDaemonHandle,
    _lab_scene_state: _LabSceneState,
    request: pytest.FixtureRequest,
) -> Iterator[BlenderTcpClient]:
    """Fresh opaque-box NUL-TCP client targeting the session `blender_daemon`."""
    client = blender_daemon.new_client()
    try:
        yield client
    finally:
        if (
            "built_lab_scene" not in request.fixturenames
            and "animated_lab_scene" not in request.fixturenames
        ):
            _lab_scene_state.dirty = True


@pytest.fixture(scope="function")
def spawn_blender_daemon(
    blender_bin: Path, project_root: Path
) -> Iterator[Callable[..., BlenderDaemonHandle]]:
    """Factory spawning isolated headless Blender daemon(s) with automatic teardown."""
    spawned: list[BlenderDaemonHandle] = []

    def _spawn(
        *,
        host: str = "127.0.0.1",
        port: int | None = None,
        token: str | None = None,
        token_file: Path | None = None,
        blend_file: Path | None = None,
        extra_env: Mapping[str, str] | None = None,
        ready_timeout: float = 30.0,
    ) -> BlenderDaemonHandle:
        try:
            handle = start_blender_daemon(
                blender_bin,
                project_root,
                host=host,
                port=port,
                token=token,
                token_file=token_file,
                blend_file=blend_file,
                extra_env=extra_env,
                ready_timeout=ready_timeout,
            )
        except SubprocessStartError as exc:
            pytest.fail(str(exc), pytrace=False)
        spawned.append(handle)
        return handle

    try:
        yield _spawn
    finally:
        for handle in reversed(spawned):
            handle.stop()


# =============================================================================
# 3. MCP Server Fixtures (`stdio` & Streamable HTTP `/mcp`)
# =============================================================================


@pytest.fixture(scope="function")
def spawn_mcp_stdio(
    sut_python: Path,
    project_root: Path,
    blender_daemon: BlenderDaemonHandle,
    _lab_scene_state: _LabSceneState,
    request: pytest.FixtureRequest,
) -> Iterator[Callable[..., McpStdioClient]]:
    """Factory spawning isolated `python -m mcp_server` stdio clients with auto-cleanup."""
    spawned: list[McpStdioClient] = []
    touched_session_daemon = False

    def _spawn(
        *,
        host: str | None = None,
        port: int | None = None,
        safe_mode: str = "1",
        token: str | None = None,
        token_file: Path | None = None,
        protocol_version: str = "2026-07-28",
        auto_initialize: bool = True,
        extra_env: Mapping[str, str] | None = None,
        init_timeout: float = 20.0,
    ) -> McpStdioClient:
        nonlocal touched_session_daemon
        target_host = blender_daemon.host if host is None else host
        target_port = blender_daemon.port if port is None else int(port)
        if target_port == blender_daemon.port:
            touched_session_daemon = True
        try:
            client = start_mcp_stdio(
                sut_python,
                project_root,
                blender_host=target_host,
                blender_port=target_port,
                safe_mode=safe_mode,
                token=token,
                token_file=token_file,
                protocol_version=protocol_version,
                auto_initialize=auto_initialize,
                extra_env=extra_env,
                init_timeout=init_timeout,
            )
        except SubprocessStartError as exc:
            pytest.fail(str(exc), pytrace=False)
        spawned.append(client)
        return client

    try:
        yield _spawn
    finally:
        for client in reversed(spawned):
            client.close()
        if (
            touched_session_daemon
            and "built_lab_scene" not in request.fixturenames
            and "animated_lab_scene" not in request.fixturenames
        ):
            _lab_scene_state.dirty = True


@pytest.fixture(scope="function")
def mcp_stdio_client(
    spawn_mcp_stdio: Callable[..., McpStdioClient],
    _lab_scene_state: _LabSceneState,
    request: pytest.FixtureRequest,
) -> Iterator[McpStdioClient]:
    """Initialized (`2026-07-28`) MCP `stdio` client connected to `blender_daemon`."""
    client = spawn_mcp_stdio(safe_mode="1", protocol_version="2026-07-28", auto_initialize=True)
    try:
        yield client
    finally:
        if (
            "built_lab_scene" not in request.fixturenames
            and "animated_lab_scene" not in request.fixturenames
        ):
            _lab_scene_state.dirty = True


@pytest.fixture(scope="session")
def mcp_http_server(
    sut_python: Path, project_root: Path, blender_daemon: BlenderDaemonHandle
) -> Iterator[McpHttpServerHandle]:
    """Session-scoped standalone MCP Streamable HTTP server (`/mcp`) on an ephemeral port."""
    try:
        handle = start_mcp_http_server(
            sut_python,
            project_root,
            blender_host=blender_daemon.host,
            blender_port=blender_daemon.port,
            safe_mode="1",
        )
    except SubprocessStartError as exc:
        pytest.fail(str(exc), pytrace=False)
    try:
        yield handle
    finally:
        handle.stop()


@pytest.fixture(scope="function")
def mcp_http_client(
    mcp_http_server: McpHttpServerHandle,
    _lab_scene_state: _LabSceneState,
    request: pytest.FixtureRequest,
) -> Iterator[McpStreamableHttpClient]:
    """Initialized (`2026-07-28`) Streamable HTTP MCP client targeting `mcp_http_server`."""
    client = mcp_http_server.new_client()
    resp = client.initialize(protocol_version="2026-07-28")
    if resp.status != 200 or not resp.json_rpc or "result" not in resp.json_rpc:
        pytest.fail(
            f"MCP Streamable HTTP initialize failed (M1/F04): status={resp.status}, "
            f"body={resp.raw_body[:1024]!r}",
            pytrace=False,
        )
    try:
        yield client
    finally:
        try:
            client.delete_session(timeout=5.0)
        except (OSError, http.client.HTTPException, ProtocolError):
            pass
        if (
            "built_lab_scene" not in request.fixturenames
            and "animated_lab_scene" not in request.fixturenames
        ):
            _lab_scene_state.dirty = True


@pytest.fixture(scope="function")
def spawn_mcp_http(
    sut_python: Path,
    project_root: Path,
    blender_daemon: BlenderDaemonHandle,
    _lab_scene_state: _LabSceneState,
    request: pytest.FixtureRequest,
) -> Iterator[Callable[..., McpHttpServerHandle]]:
    """Factory spawning isolated MCP Streamable HTTP server(s) with automatic teardown."""
    spawned: list[McpHttpServerHandle] = []
    touched_session_daemon = False

    def _spawn(
        *,
        blender_host: str | None = None,
        blender_port: int | None = None,
        host: str = "127.0.0.1",
        port: int | None = None,
        path: str = "/mcp",
        safe_mode: str = "1",
        token: str | None = None,
        token_file: Path | None = None,
        extra_env: Mapping[str, str] | None = None,
        ready_timeout: float = 20.0,
    ) -> McpHttpServerHandle:
        nonlocal touched_session_daemon
        target_host = blender_daemon.host if blender_host is None else blender_host
        target_port = blender_daemon.port if blender_port is None else int(blender_port)
        if target_port == blender_daemon.port:
            touched_session_daemon = True
        try:
            handle = start_mcp_http_server(
                sut_python,
                project_root,
                blender_host=target_host,
                blender_port=target_port,
                host=host,
                port=port,
                path=path,
                safe_mode=safe_mode,
                token=token,
                token_file=token_file,
                extra_env=extra_env,
                ready_timeout=ready_timeout,
            )
        except SubprocessStartError as exc:
            pytest.fail(str(exc), pytrace=False)
        spawned.append(handle)
        return handle

    try:
        yield _spawn
    finally:
        for handle in reversed(spawned):
            handle.stop()
        if (
            touched_session_daemon
            and "built_lab_scene" not in request.fixturenames
            and "animated_lab_scene" not in request.fixturenames
        ):
            _lab_scene_state.dirty = True


# =============================================================================
# 4. Web Workbench API & UI Preview Proxy Fixtures
# =============================================================================


@pytest.fixture(scope="session")
def workbench_server(
    sut_python: Path,
    project_root: Path,
    blender_daemon: BlenderDaemonHandle,
    blender_bin: Path,
) -> Iterator[WorkbenchServerHandle]:
    """Session-scoped `workbench_api` server on an ephemeral port connected to `blender_daemon`."""
    try:
        handle = start_workbench_server(
            sut_python,
            project_root,
            blender_host=blender_daemon.host,
            blender_port=blender_daemon.port,
            blender_bin=blender_bin,
            safe_mode="1",
        )
    except SubprocessStartError as exc:
        pytest.fail(str(exc), pytrace=False)
    try:
        yield handle
    finally:
        handle.stop()


@pytest.fixture(scope="function")
def workbench_client(
    workbench_server: WorkbenchServerHandle,
    _lab_scene_state: _LabSceneState,
    request: pytest.FixtureRequest,
) -> Iterator[WorkbenchClient]:
    """Thread-safe REST/WS client targeting the session `workbench_server`."""
    _ = request
    client = workbench_server.new_client()
    try:
        yield client
    finally:
        _lab_scene_state.dirty = True


@pytest.fixture(scope="function")
def spawn_workbench(
    sut_python: Path,
    project_root: Path,
    blender_daemon: BlenderDaemonHandle,
    blender_bin: Path,
    _lab_scene_state: _LabSceneState,
    request: pytest.FixtureRequest,
) -> Iterator[Callable[..., WorkbenchServerHandle]]:
    """Factory spawning isolated Web Workbench server(s) with automatic teardown."""
    _ = request
    spawned: list[WorkbenchServerHandle] = []
    touched_session_daemon = False

    def _spawn(
        *,
        blender_host: str | None = None,
        blender_port: int | None = None,
        host: str = "127.0.0.1",
        port: int | None = None,
        safe_mode: str = "1",
        token: str | None = None,
        token_file: Path | None = None,
        extra_env: Mapping[str, str] | None = None,
        ready_timeout: float = 25.0,
    ) -> WorkbenchServerHandle:
        nonlocal touched_session_daemon
        target_host = blender_daemon.host if blender_host is None else blender_host
        target_port = blender_daemon.port if blender_port is None else int(blender_port)
        if target_port == blender_daemon.port:
            touched_session_daemon = True
        try:
            handle = start_workbench_server(
                sut_python,
                project_root,
                blender_host=target_host,
                blender_port=target_port,
                blender_bin=blender_bin,
                host=host,
                port=port,
                safe_mode=safe_mode,
                token=token,
                token_file=token_file,
                extra_env=extra_env,
                ready_timeout=ready_timeout,
            )
        except SubprocessStartError as exc:
            pytest.fail(str(exc), pytrace=False)
        spawned.append(handle)
        return handle

    try:
        yield _spawn
    finally:
        for handle in reversed(spawned):
            handle.stop()
        if touched_session_daemon:
            _lab_scene_state.dirty = True


@pytest.fixture(scope="session")
def web_preview_server(
    project_root: Path, workbench_server: WorkbenchServerHandle
) -> Iterator[WebPreviewHandle]:
    """Serve built `web/dist` UI wired to the ephemeral `workbench_server`.

    Reuses `workbench_server` directly if `GET /` already serves HTML; otherwise
    starts a pure-stdlib `StaticProxyServer` over `web/dist` proxying `/api/*`,
    `/mcp`, `/artifacts/*`, and `/ws/*` to `workbench_server`.
    """
    client = workbench_server.new_client(timeout=10.0)
    try:
        root_resp = client.get("/")
        ctype = root_resp.headers.get("content-type", "").lower()
        if root_resp.status == 200 and "text/html" in ctype and "<html" in root_resp.text.lower():
            yield WebPreviewHandle(
                url=workbench_server.base_url,
                base_url=workbench_server.base_url,
                workbench=workbench_server,
                proxy=None,
            )
            return
    except (OSError, http.client.HTTPException, ProtocolError):
        pass

    dist_dir = project_root / "web" / "dist"
    index_html = dist_dir / "index.html"
    if not index_html.is_file():
        pytest.fail(
            f"Built web frontend bundle not found (Milestone M5 / Feature F21): {index_html}\n"
            "Run `npm run build` inside `web/` to produce `web/dist/`.",
            pytrace=False,
        )

    proxy = StaticProxyServer(
        dist_dir,
        workbench_server.host,
        workbench_server.port,
    ).start()
    try:
        yield WebPreviewHandle(
            url=proxy.base_url,
            base_url=proxy.base_url,
            workbench=workbench_server,
            proxy=proxy,
        )
    finally:
        proxy.stop()


# =============================================================================
# 5. Zero-Redundancy Cached Lab Scene Fixtures (`built_lab_scene` / `mutable_lab_scene`)
# =============================================================================


@dataclasses.dataclass
class _LabSceneState:
    preset: str | None = None
    dirty: bool = True
    build_result: dict[str, Any] = dataclasses.field(default_factory=dict)
    scene_info: dict[str, Any] = dataclasses.field(default_factory=dict)


@pytest.fixture(scope="session")
def _lab_scene_state() -> _LabSceneState:
    return _LabSceneState()


def _ensure_lab_preset(
    state: _LabSceneState,
    sut_python: Path,
    project_root: Path,
    blender_daemon: BlenderDaemonHandle,
    *,
    preset: str,
    force: bool = False,
    stations: dict[str, Any] | None = None,
) -> BuiltLabSceneHandle:
    needs_build = force or state.dirty or state.preset != preset or stations is not None

    def _run_build(
        target_preset: str = preset,
        *,
        reset_scene: bool = True,
        station_overrides: dict[str, Any] | None = stations,
    ) -> dict[str, Any]:
        # Invalidate cache immediately before invoking build_elements_lab so a mid-build
        # failure can never leave a mutated Blender scene falsely marked clean.
        state.dirty = True
        try:
            client = start_mcp_stdio(
                sut_python,
                project_root,
                blender_host=blender_daemon.host,
                blender_port=blender_daemon.port,
                safe_mode="1",
                auto_initialize=True,
            )
        except SubprocessStartError as exc:
            pytest.fail(str(exc), pytrace=False)

        try:
            args: dict[str, Any] = {"preset": target_preset, "reset_scene": reset_scene}
            if station_overrides is not None:
                args["stations"] = station_overrides
            res = client.call_tool("build_elements_lab", args, timeout=180.0)
            if is_mcp_error_result(res):
                pytest.fail(
                    f"build_elements_lab(preset={target_preset!r}) returned MCP error "
                    f"(M2/M3 scene builder): {extract_mcp_tool_text(res) or res!r}",
                    pytrace=False,
                )
            try:
                build_payload = extract_mcp_tool_json(res)
            except (ValueError, TypeError):
                build_payload = {"raw_text": extract_mcp_tool_text(res)}

            info_res = client.call_tool("get_scene_info", {"limit": 500}, timeout=60.0)
            if is_mcp_error_result(info_res):
                pytest.fail(
                    f"get_scene_info after build_elements_lab failed: "
                    f"{extract_mcp_tool_text(info_res) or info_res!r}",
                    pytrace=False,
                )
            try:
                info_payload = extract_mcp_tool_json(info_res)
            except (ValueError, TypeError):
                info_payload = {"raw_text": extract_mcp_tool_text(info_res)}

            state.preset = target_preset
            state.dirty = station_overrides is not None
            state.build_result = (
                build_payload if isinstance(build_payload, dict) else {"value": build_payload}
            )
            state.scene_info = (
                info_payload if isinstance(info_payload, dict) else {"value": info_payload}
            )
            return state.build_result
        finally:
            client.close()

    if needs_build:
        _run_build(preset, reset_scene=True, station_overrides=stations)

    def _mark_dirty() -> None:
        state.dirty = True

    def _rebuild(
        new_preset: str = "full_lit",
        *,
        reset_scene: bool = True,
        stations: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return _run_build(
            new_preset, reset_scene=reset_scene, station_overrides=stations
        )

    return BuiltLabSceneHandle(
        daemon=blender_daemon,
        preset=state.preset or preset,
        build_result=dict(state.build_result),
        scene_info=dict(state.scene_info),
        mark_dirty=_mark_dirty,
        rebuild=_rebuild,
    )


@pytest.fixture(scope="function")
def built_lab_scene(
    _lab_scene_state: _LabSceneState,
    sut_python: Path,
    project_root: Path,
    blender_daemon: BlenderDaemonHandle,
) -> BuiltLabSceneHandle:
    """Cached canonical `"full_lit"` scene on `blender_daemon`; rebuilds ONLY if dirty."""
    return _ensure_lab_preset(
        _lab_scene_state,
        sut_python,
        project_root,
        blender_daemon,
        preset="full_lit",
    )


@pytest.fixture(scope="function")
def animated_lab_scene(
    _lab_scene_state: _LabSceneState,
    sut_python: Path,
    project_root: Path,
    blender_daemon: BlenderDaemonHandle,
) -> BuiltLabSceneHandle:
    """Cached `"animated_20shot"` scene on `blender_daemon`; rebuilds ONLY if dirty/different."""
    return _ensure_lab_preset(
        _lab_scene_state,
        sut_python,
        project_root,
        blender_daemon,
        preset="animated_20shot",
    )


@pytest.fixture(scope="function")
def mutable_lab_scene(
    built_lab_scene: BuiltLabSceneHandle,
) -> Iterator[BuiltLabSceneHandle]:
    """Pristine `"full_lit"` scene handle that marks session cache dirty on teardown."""
    try:
        yield built_lab_scene
    finally:
        built_lab_scene.mark_dirty()
