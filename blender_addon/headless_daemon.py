"""Headless `--background` Blender 5.2 LTS blocking TCP bridge daemon.

Canonical invocation:
    blender --background --factory-startup --disable-autoexec \
      --python blender_addon/headless_daemon.py -- \
      --host 127.0.0.1 --port 9876 [--token-file /path] [--ready-file /path] [--log]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _bootstrap_repo_path() -> Path:
    env_root = os.environ.get("BLENDER_MCP_REPO_ROOT")
    repo_root = Path(env_root).resolve() if env_root else Path(__file__).resolve().parent.parent
    root_str = str(repo_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return repo_root


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(
        prog="headless_daemon.py",
        description="Neon Blender MCP Lab headless blocking TCP bridge daemon",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("BLENDER_MCP_HOST", "127.0.0.1"),
        help="Loopback bind host (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("BLENDER_MCP_PORT", "9876")),
        help="TCP bind port (0 for OS-assigned ephemeral port, default: 9876)",
    )
    parser.add_argument(
        "--token-file",
        default=None,
        help="Optional HMAC-SHA256 shared secret token file path",
    )
    parser.add_argument(
        "--ready-file",
        default=None,
        help="Optional path to atomically write JSON readiness payload once bound",
    )
    parser.add_argument(
        "--log",
        action="store_true",
        help="Emit verbose bridge diagnostics to stderr",
    )
    return parser.parse_args(argv)


def _write_ready_file_atomic(path: str, payload: dict[str, object]) -> None:
    target = os.path.abspath(path)
    parent = os.path.dirname(target)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{target}.{os.getpid()}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=True)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, target)


def main() -> int:
    _bootstrap_repo_path()
    args = _parse_args()

    import bpy  # type: ignore[import-not-found]

    from blender_addon.command_registry import create_default_registry, handle_request
    from blender_addon.execute_blocking import BridgeServer, run_blocking
    from blender_addon.protocol import load_auth_token

    # Defense-in-depth: disable .blend script auto-execution immediately.
    try:
        bpy.context.preferences.filepaths.use_scripts_auto_execute = False
    except Exception:
        pass

    registry = create_default_registry()
    auth_token = load_auth_token(args.token_file, require_mode_0600=True)

    server = BridgeServer(
        dispatcher=lambda req: handle_request(req, registry, use_log=args.log),
        auth_token=auth_token,
        use_log=args.log,
    )
    server.start(args.host, args.port)

    def _on_ready(bound_host: str, bound_port: int) -> None:
        ready_payload = {
            "event": "ready",
            "host": bound_host,
            "port": bound_port,
            "pid": os.getpid(),
            "blender_version": ".".join(str(x) for x in bpy.app.version[:3]),
            "auth_enabled": auth_token is not None,
            "commands": registry.list_commands(),
        }
        if args.ready_file:
            _write_ready_file_atomic(args.ready_file, ready_payload)
        print(json.dumps(ready_payload, ensure_ascii=True), file=sys.stderr, flush=True)

    run_blocking(server, ready_callback=_on_ready)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
