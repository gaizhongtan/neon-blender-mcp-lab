"""Environment-driven configuration for the Neon Blender MCP server."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from blender_addon.protocol import load_auth_token


def _default_repo_root() -> Path:
    env_root = os.environ.get("BLENDER_MCP_REPO_ROOT")
    if env_root and env_root.strip():
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parent.parent


def _resolve_blender_bin(override: str | None = None) -> str:
    if override and override.strip():
        return override.strip()
    env_bin = os.environ.get("BLENDER_BIN")
    if env_bin and env_bin.strip():
        return env_bin.strip()
    return shutil.which("blender") or "/usr/local/bin/blender"


def _parse_bool(raw: str | None, *, default: bool) -> bool:
    if raw is None:
        return default
    cleaned = raw.strip().lower()
    if cleaned == "":
        return default
    return cleaned not in ("0", "false", "no", "off")


def _parse_csv(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(item.strip() for item in raw.split(",") if item.strip())


@dataclass(slots=True)
class ServerConfig:
    """Configuration for `BlenderMCPApp`, TCP bridge client, and security guards."""

    blender_host: str = "127.0.0.1"
    blender_port: int = 9876
    blender_bin: str = ""
    artifacts_dir: Path = Path("artifacts")
    repo_root: Path = Path(".")
    safe_mode: bool = True
    auth_token: str | None = None
    auth_token_file: Path | None = None
    bridge_timeout_sec: float = 300.0
    allowed_origins: tuple[str, ...] = ()
    allowed_hosts: tuple[str, ...] = ()
    cli_fallback: bool = False
    log_level: str = "WARNING"

    def __post_init__(self) -> None:
        self.repo_root = Path(self.repo_root).expanduser().resolve()
        if not self.artifacts_dir.is_absolute():
            self.artifacts_dir = (self.repo_root / self.artifacts_dir).resolve()
        else:
            self.artifacts_dir = self.artifacts_dir.expanduser().resolve()
        if not self.blender_bin:
            self.blender_bin = _resolve_blender_bin()
        if self.auth_token_file is not None and not isinstance(self.auth_token_file, Path):
            self.auth_token_file = Path(self.auth_token_file)

    def resolve_auth_token(self) -> str | None:
        """Return effective HMAC-SHA256 auth token (or None if disabled)."""
        if self.auth_token is not None and self.auth_token.strip():
            return self.auth_token.strip()
        if self.auth_token_file is not None:
            return load_auth_token(self.auth_token_file, require_mode_0600=True)
        return None

    @classmethod
    def from_env(cls, **overrides: Any) -> ServerConfig:
        """Construct ServerConfig from environment variables with optional overrides."""
        repo_root = Path(overrides.pop("repo_root", _default_repo_root())).expanduser().resolve()

        raw_artifacts = overrides.pop(
            "artifacts_dir",
            os.environ.get("BLENDER_MCP_ARTIFACTS_DIR") or (repo_root / "artifacts"),
        )
        artifacts_dir = Path(raw_artifacts)
        if not artifacts_dir.is_absolute():
            artifacts_dir = (repo_root / artifacts_dir).resolve()
        else:
            artifacts_dir = artifacts_dir.expanduser().resolve()

        host = str(overrides.pop("blender_host", os.environ.get("BLENDER_MCP_HOST", "127.0.0.1")))
        port = int(overrides.pop("blender_port", os.environ.get("BLENDER_MCP_PORT", "9876")))
        blender_bin = _resolve_blender_bin(overrides.pop("blender_bin", None))
        safe_mode = bool(
            overrides.pop(
                "safe_mode",
                _parse_bool(os.environ.get("BLENDER_MCP_SAFE_MODE"), default=True),
            )
        )

        auth_token = overrides.pop("auth_token", os.environ.get("BLENDER_MCP_TOKEN") or None)
        if isinstance(auth_token, str):
            auth_token = auth_token.strip() or None

        raw_token_file = overrides.pop(
            "auth_token_file",
            os.environ.get("BLENDER_MCP_TOKEN_FILE") or None,
        )
        auth_token_file = Path(raw_token_file).expanduser().resolve() if raw_token_file else None

        bridge_timeout_sec = float(
            overrides.pop(
                "bridge_timeout_sec",
                os.environ.get("BLENDER_MCP_TIMEOUT_SEC", "300.0"),
            )
        )

        allowed_origins = tuple(
            overrides.pop(
                "allowed_origins",
                _parse_csv(os.environ.get("BLENDER_MCP_ALLOWED_ORIGINS")),
            )
        )
        allowed_hosts = tuple(
            overrides.pop(
                "allowed_hosts",
                _parse_csv(os.environ.get("BLENDER_MCP_ALLOWED_HOSTS")),
            )
        )
        cli_fallback = bool(
            overrides.pop(
                "cli_fallback",
                _parse_bool(os.environ.get("BLENDER_MCP_CLI_FALLBACK"), default=False),
            )
        )
        log_level = str(
            overrides.pop("log_level", os.environ.get("BLENDER_MCP_LOG_LEVEL", "WARNING"))
        ).upper()

        if overrides:
            unknown = ", ".join(sorted(overrides.keys()))
            raise TypeError(f"Unexpected ServerConfig override(s): {unknown}")

        return cls(
            blender_host=host,
            blender_port=port,
            blender_bin=blender_bin,
            artifacts_dir=artifacts_dir,
            repo_root=repo_root,
            safe_mode=safe_mode,
            auth_token=auth_token,
            auth_token_file=auth_token_file,
            bridge_timeout_sec=bridge_timeout_sec,
            allowed_origins=allowed_origins,
            allowed_hosts=allowed_hosts,
            cli_fallback=cli_fallback,
            log_level=log_level,
        )
