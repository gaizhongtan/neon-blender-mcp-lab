"""CLI entrypoint (`python -m workbench_api`) for the Neon Blender MCP Lab Web Workbench."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence, overload

import uvicorn

from mcp_server.config import _parse_bool
from workbench_api.app import create_app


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m workbench_api",
        description=(
            "Run the Neon Blender MCP Lab Web Workbench API server "
            "(/mcp, /api/*, /ws/events, /artifacts/*, and optional web/dist/ UI)."
        ),
    )
    parser.add_argument(
        "--host",
        default=_env_str("WORKBENCH_HOST", "127.0.0.1"),
        help="Bind host for the FastAPI/Uvicorn server (default: WORKBENCH_HOST or 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(_env_str("WORKBENCH_PORT", "8765")),
        help="Bind port for the FastAPI/Uvicorn server (default: WORKBENCH_PORT or 8765).",
    )
    parser.add_argument(
        "--blender-host",
        default=_env_str("BLENDER_MCP_HOST", "127.0.0.1"),
        help="Blender TCP bridge host (default: BLENDER_MCP_HOST or 127.0.0.1).",
    )
    parser.add_argument(
        "--blender-port",
        type=int,
        default=int(_env_str("BLENDER_MCP_PORT", "9876")),
        help="Blender TCP bridge port (0 = ephemeral when auto-spawning; default: BLENDER_MCP_PORT or 9876).",
    )
    parser.add_argument(
        "--artifacts-dir",
        default=_env_str("BLENDER_MCP_ARTIFACTS_DIR", None),
        help="Canonical artifacts jail directory (default: BLENDER_MCP_ARTIFACTS_DIR or <repo>/artifacts).",
    )
    parser.add_argument(
        "--auto-spawn",
        action=argparse.BooleanOptionalAction,
        default=_parse_bool(os.environ.get("WORKBENCH_AUTO_SPAWN_BLENDER"), default=True),
        help="Auto-spawn a managed headless Blender 5.2 daemon if none is reachable (default: enabled).",
    )
    parser.add_argument(
        "--safe-mode",
        action=argparse.BooleanOptionalAction,
        default=_parse_bool(os.environ.get("BLENDER_MCP_SAFE_MODE"), default=True),
        help="Enforce deny-by-default AST safe_mode on execute_blender_code (default: enabled).",
    )
    parser.add_argument(
        "--daemon-log",
        action=argparse.BooleanOptionalAction,
        default=_parse_bool(os.environ.get("WORKBENCH_DAEMON_LOG"), default=False),
        help="Pass --log to any managed headless Blender daemon (default: disabled).",
    )
    parser.add_argument(
        "--log-level",
        default=_env_str("WORKBENCH_LOG_LEVEL", "INFO"),
        choices=["CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "critical", "error", "warning", "info", "debug"],
        help="Uvicorn log level (default: WORKBENCH_LOG_LEVEL or INFO).",
    )
    parser.add_argument(
        "--web-dist-dir",
        default=None,
        help="Optional override path for static frontend web/dist/ bundle.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    host = (args.host or "").strip() or "127.0.0.1"
    blender_host = (args.blender_host or "").strip() or "127.0.0.1"
    artifacts_dir_str = (args.artifacts_dir or "").strip()
    web_dist_dir_str = (args.web_dist_dir or "").strip()
    log_level = ((args.log_level or "").strip() or "INFO").lower()

    app = create_app(
        blender_host=blender_host,
        blender_port=args.blender_port,
        artifacts_dir=Path(artifacts_dir_str) if artifacts_dir_str else None,
        safe_mode=args.safe_mode,
        auto_spawn=args.auto_spawn,
        daemon_log=args.daemon_log,
        web_dist_dir=Path(web_dist_dir_str) if web_dist_dir_str else None,
    )
    uvicorn.run(
        app,
        host=host,
        port=args.port,
        log_level=log_level,
        lifespan="on",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
