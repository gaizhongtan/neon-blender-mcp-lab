"""CLI entrypoint for `python -m mcp_server` and `neon-blender-mcp`.

Configures ALL Python logging strictly to `sys.stderr` BEFORE instantiating
`MCPServer` so `stdio` transport emits strictly zero non-JSON-RPC bytes on
`stdout`.
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Sequence

from mcp_server.config import ServerConfig
from mcp_server.server import create_mcp_server


def _configure_stderr_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.WARNING)
    logging.basicConfig(
        level=level,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        force=True,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neon-blender-mcp",
        description="Neon Blender MCP Lab Server (Blender 5.2 LTS, MCP SDK v2)",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport mode (default: stdio)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host for streamable-http transport (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8766,
        help="Bind port for streamable-http transport (default: 8766)",
    )
    parser.add_argument(
        "--path",
        default="/mcp",
        help="HTTP mount path for streamable-http transport (default: /mcp)",
    )
    parser.add_argument(
        "--json-response",
        action="store_true",
        help="Return direct application/json responses instead of SSE streams where supported",
    )
    parser.add_argument(
        "--stateless-http",
        action="store_true",
        help="Run Streamable HTTP transport in stateless mode",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        help="Logging verbosity sent strictly to stderr (DEBUG, INFO, WARNING, ERROR)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    overrides = {}
    if args.log_level:
        overrides["log_level"] = args.log_level.upper()
    config = ServerConfig.from_env(**overrides)

    # Configure stderr logging strictly before instantiating MCPServer.
    _configure_stderr_logging(config.log_level)

    bundle = create_mcp_server(config)
    if args.transport == "stdio":
        bundle.run_stdio()
    else:
        bundle.run_streamable_http(
            host=args.host,
            port=args.port,
            path=args.path,
            json_response=args.json_response,
            stateless_http=args.stateless_http,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
