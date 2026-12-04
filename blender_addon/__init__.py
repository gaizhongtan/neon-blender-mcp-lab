"""Neon Blender MCP Bridge — Blender 5.2 LTS Dual-Mode Extension.

Safe to import under plain Python 3.12 (without `bpy`) so `mcp_server/` and
unit tests can directly share `blender_addon.protocol`, `weak_sandbox`,
`command_registry`, and `execute_blocking`.
"""

import argparse
import json
import sys
from typing import Any

from blender_addon.command_registry import CommandRegistry, create_default_registry, handle_request
from blender_addon.execute_blocking import BridgeServer, run_blocking
from blender_addon.execute_interactive import get_active_driver, start_interactive, stop_interactive
from blender_addon.protocol import DEFAULT_HOST, DEFAULT_PORT, load_auth_token

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_SERVER: BridgeServer | None = None
_REGISTRY: CommandRegistry | None = None
_CLI_HANDLES: list[Any] = []
_REGISTERED_CLASSES: list[type] = []


def _get_registry() -> CommandRegistry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = create_default_registry()
    return _REGISTRY


def _start_gui_bridge(
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    active_interval: float = 0.05,
    idle_interval: float = 1.0,
    idle_delay: float = 5.0,
    use_log: bool = False,
) -> tuple[str, int]:
    global _SERVER
    if _SERVER is not None and _SERVER.is_running():
        return _SERVER.bound_host, _SERVER.bound_port

    registry = _get_registry()
    token = load_auth_token(require_mode_0600=True)
    server = BridgeServer(
        dispatcher=lambda req: handle_request(req, registry, use_log=use_log),
        auth_token=token,
        use_log=use_log,
    )
    bound_host, bound_port = server.start(host, port)
    _SERVER = server
    start_interactive(
        server,
        active_interval=active_interval,
        idle_interval=idle_interval,
        idle_delay=idle_delay,
    )
    return bound_host, bound_port


def _stop_gui_bridge() -> None:
    global _SERVER
    stop_interactive()
    if _SERVER is not None:
        _SERVER.stop()
        _SERVER = None


def _cli_command_handler(argv: list[str]) -> int:
    """Blender `--command neon_blender_mcp` CLI entrypoint."""
    import bpy  # type: ignore[import-not-found]

    parser = argparse.ArgumentParser(prog="neon_blender_mcp")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--token-file", default=None)
    parser.add_argument("--log", action="store_true")
    args = parser.parse_args(argv)

    bpy.context.preferences.filepaths.use_scripts_auto_execute = False
    registry = create_default_registry()
    token = load_auth_token(args.token_file, require_mode_0600=True)
    server = BridgeServer(
        dispatcher=lambda req: handle_request(req, registry, use_log=args.log),
        auth_token=token,
        use_log=args.log,
    )
    server.start(args.host, args.port)

    def _on_ready(host: str, port: int) -> None:
        payload = {
            "event": "ready",
            "host": host,
            "port": port,
            "blender_version": ".".join(str(x) for x in bpy.app.version[:3]),
            "auth_enabled": token is not None,
            "commands": registry.list_commands(),
        }
        print(json.dumps(payload), file=sys.stderr, flush=True)

    run_blocking(server, ready_callback=_on_ready)
    return 0


def _build_bpy_classes() -> list[type]:
    import bpy  # type: ignore[import-not-found]
    from bpy.props import BoolProperty, FloatProperty, IntProperty, StringProperty  # type: ignore[import-not-found]

    class _NeonMCPPreferences(bpy.types.AddonPreferences):
        bl_idname = __package__ or "blender_addon"

        host: StringProperty(
            name="Host",
            description="Loopback bind host for the TCP bridge",
            default=DEFAULT_HOST,
        )  # type: ignore[valid-type]
        port: IntProperty(
            name="Port",
            description="TCP port for the MCP bridge (0 for ephemeral)",
            default=DEFAULT_PORT,
            min=0,
            max=65535,
        )  # type: ignore[valid-type]
        use_autostart: BoolProperty(
            name="Auto-start in GUI",
            description="Automatically start the bridge server when opening Blender GUI",
            default=False,
        )  # type: ignore[valid-type]
        timer_active: FloatProperty(
            name="Active Poll Interval",
            default=0.05,
            min=0.01,
            max=1.0,
        )  # type: ignore[valid-type]
        timer_idle: FloatProperty(
            name="Idle Poll Interval",
            default=1.0,
            min=0.05,
            max=5.0,
        )  # type: ignore[valid-type]
        timer_idle_delay: FloatProperty(
            name="Idle Delay",
            default=5.0,
            min=0.5,
            max=60.0,
        )  # type: ignore[valid-type]
        use_log: BoolProperty(
            name="Verbose Stderr Logging",
            default=False,
        )  # type: ignore[valid-type]

        def draw(self, _context: Any) -> None:
            layout = self.layout
            layout.prop(self, "host")
            layout.prop(self, "port")
            layout.prop(self, "use_autostart")
            layout.prop(self, "use_log")

    class NEONMCP_OT_server_start(bpy.types.Operator):
        bl_idname = "neon_mcp.server_start"
        bl_label = "Start Neon MCP Bridge"
        bl_description = "Start the loopback TCP bridge in Blender GUI mode"

        def execute(self, context: Any) -> set[str]:
            if bpy.app.background:
                self.report(
                    {"ERROR"},
                    "Interactive timer bridge does not fire in --background; use blender_addon/headless_daemon.py",
                )
                return {"CANCELLED"}
            addon = context.preferences.addons.get(__package__ or "blender_addon")
            prefs = addon.preferences if addon is not None else None
            host = prefs.host if prefs else DEFAULT_HOST
            port = prefs.port if prefs else DEFAULT_PORT
            if host not in _LOOPBACK_HOSTS and not getattr(bpy.app, "online_access", False):
                self.report(
                    {"ERROR"},
                    f"Non-loopback host {host!r} requires Blender online_access enabled",
                )
                return {"CANCELLED"}
            bound_host, bound_port = _start_gui_bridge(
                host=host,
                port=port,
                active_interval=prefs.timer_active if prefs else 0.05,
                idle_interval=prefs.timer_idle if prefs else 1.0,
                idle_delay=prefs.timer_idle_delay if prefs else 5.0,
                use_log=prefs.use_log if prefs else False,
            )
            self.report({"INFO"}, f"Neon MCP Bridge listening on {bound_host}:{bound_port}")
            return {"FINISHED"}

    class NEONMCP_OT_server_stop(bpy.types.Operator):
        bl_idname = "neon_mcp.server_stop"
        bl_label = "Stop Neon MCP Bridge"
        bl_description = "Stop the loopback TCP bridge server"

        def execute(self, _context: Any) -> set[str]:
            _stop_gui_bridge()
            self.report({"INFO"}, "Neon MCP Bridge stopped")
            return {"FINISHED"}

    class NEONMCP_PT_bridge_panel(bpy.types.Panel):
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "Neon MCP"
        bl_label = "Neon Blender MCP Bridge"

        def draw(self, _context: Any) -> None:
            layout = self.layout
            driver = get_active_driver()
            running = driver is not None and driver.server.is_running()
            if running and driver is not None:
                layout.label(
                    text=f"Running on {driver.server.bound_host}:{driver.server.bound_port}"
                )
                layout.label(text=f"Commands: {len(_get_registry().list_commands())}")
                layout.operator("neon_mcp.server_stop", text="Stop Bridge")
            else:
                layout.label(text="Status: Stopped")
                layout.operator("neon_mcp.server_start", text="Start Bridge")

    return [
        _NeonMCPPreferences,
        NEONMCP_OT_server_start,
        NEONMCP_OT_server_stop,
        NEONMCP_PT_bridge_panel,
    ]


def register() -> None:
    import bpy  # type: ignore[import-not-found]

    global _REGISTERED_CLASSES
    _REGISTERED_CLASSES = _build_bpy_classes()
    for cls in _REGISTERED_CLASSES:
        bpy.utils.register_class(cls)

    if hasattr(bpy.utils, "register_cli_command"):
        handle = bpy.utils.register_cli_command("neon_blender_mcp", _cli_command_handler)
        _CLI_HANDLES.append(handle)


def unregister() -> None:
    import bpy  # type: ignore[import-not-found]

    _stop_gui_bridge()
    while _CLI_HANDLES:
        handle = _CLI_HANDLES.pop()
        if hasattr(bpy.utils, "unregister_cli_command"):
            try:
                bpy.utils.unregister_cli_command(handle)
            except Exception:
                pass
    for cls in reversed(_REGISTERED_CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
    _REGISTERED_CLASSES.clear()
