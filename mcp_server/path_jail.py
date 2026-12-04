"""Canonical `realpath` + `commonpath` artifact path jail (`artifacts/`)."""

from __future__ import annotations

import datetime
import errno
import hashlib
import os
from pathlib import Path
from typing import Any


class PathViolation(ValueError):
    """Raised whenever a user-supplied path escapes or violates the artifacts jail."""

    def __init__(
        self,
        message: str,
        *,
        requested_path: str = "",
        reason: str = "PATH_VIOLATION",
    ) -> None:
        self.message = message
        self.requested_path = requested_path
        self.reason = reason
        super().__init__(message)

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_code": "PATH_VIOLATION",
            "reason": self.reason,
            "requested_path": self.requested_path,
            "message": self.message,
        }


PathJailViolation = PathViolation


def get_artifacts_dir() -> Path:
    """Resolve default artifacts directory from BLENDER_MCP_ARTIFACTS_DIR or repo root."""
    env_dir = os.environ.get("BLENDER_MCP_ARTIFACTS_DIR")
    if env_dir and env_dir.strip():
        return Path(os.path.realpath(os.path.expanduser(env_dir.strip())))
    repo_root = Path(__file__).resolve().parent.parent
    return Path(os.path.realpath(repo_root / "artifacts"))


def _has_symlink_component(jail_real: str, candidate: str) -> bool:
    """Detect whether any path component strictly below jail_real is a symlink."""
    cur = os.path.normpath(candidate)
    seen: set[str] = set()
    while cur and cur not in seen:
        seen.add(cur)
        if cur == jail_real:
            break
        if os.path.islink(cur):
            return True
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return False


def _has_symlink_loop(jail_real: str, candidate: str) -> bool:
    """Detect symlink cycles (ELOOP) along any component strictly below jail_real."""
    cur = os.path.normpath(candidate)
    seen: set[str] = set()
    while cur and cur not in seen:
        seen.add(cur)
        if cur == jail_real:
            break
        if os.path.islink(cur):
            try:
                os.stat(cur)
            except OSError as exc:
                if exc.errno == errno.ELOOP:
                    return True
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return False


def resolve_jailed_path(
    user_path: str | Path,
    *,
    root: str | Path | None = None,
    allow_dir: bool = False,
    must_exist: bool = False,
    allowed_extensions: set[str] | frozenset[str] | None = None,
    create_parents: bool = False,
) -> Path:
    """Resolve and strictly confine `user_path` within the canonical `artifacts/` jail.

    Rejects:
      - empty/whitespace paths,
      - NUL bytes or CR/LF control characters,
      - any `..` traversal segment,
      - Windows drive prefixes or UNC paths,
      - absolute paths outside the canonical jail,
      - existing, dangling, or parent-directory symlink escapes,
      - sibling prefix collisions (e.g., `/tmp/artifacts_evil` vs `/tmp/artifacts`),
      - disallowed file extensions (when `allowed_extensions` is given).
    """
    if not isinstance(user_path, (str, Path)):
        raise PathViolation(
            "Path must be a string or Path",
            requested_path=repr(user_path),
            reason="EMPTY_PATH",
        )
    raw = os.fspath(user_path)
    if not raw or not raw.strip():
        raise PathViolation(
            "Path must be a non-empty string",
            requested_path=raw,
            reason="EMPTY_PATH",
        )
    if any(ch in raw for ch in ("\x00", "\r", "\n")):
        raise PathViolation(
            "Path contains forbidden NUL or control characters",
            requested_path=raw,
            reason="NULL_BYTE",
        )

    if "\\" in raw:
        raise PathViolation(
            f"Backslash path separators are forbidden: {raw!r}",
            requested_path=raw,
            reason="BACKSLASH_SEPARATOR",
        )
    if len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha():
        raise PathViolation(
            f"Windows drive path is forbidden: {raw!r}",
            requested_path=raw,
            reason="ABSOLUTE_OUTSIDE_JAIL",
        )
    if raw.startswith("//"):
        raise PathViolation(
            f"UNC network path is forbidden: {raw!r}",
            requested_path=raw,
            reason="ABSOLUTE_OUTSIDE_JAIL",
        )

    segments = [seg for seg in raw.split("/") if seg != ""]
    if ".." in segments:
        raise PathViolation(
            f"Path traversal ('..') is forbidden: {raw!r}",
            requested_path=raw,
            reason="PATH_TRAVERSAL",
        )

    jail_path = Path(os.path.realpath(root if root is not None else get_artifacts_dir()))
    jail_real = os.path.realpath(jail_path)

    if raw.startswith("/"):
        candidate = raw
    else:
        candidate = os.path.join(jail_real, raw)

    if _has_symlink_loop(jail_real, candidate):
        raise PathViolation(
            f"Symlink loop detected in path: {raw!r}",
            requested_path=raw,
            reason="SYMLINK_LOOP",
        )

    try:
        resolved_real = os.path.realpath(candidate)
    except OSError as exc:
        raise PathViolation(
            f"Failed to canonicalize path {raw!r}: {exc}",
            requested_path=raw,
            reason="RESOLVE_ERROR",
        ) from exc

    try:
        common = os.path.commonpath([jail_real, resolved_real])
    except ValueError as exc:
        raise PathViolation(
            f"Path {raw!r} resolves outside artifacts jail",
            requested_path=raw,
            reason="OUTSIDE_JAIL",
        ) from exc

    if common != jail_real:
        if _has_symlink_component(jail_real, candidate):
            raise PathViolation(
                f"Symlink escape outside artifacts jail rejected: {raw!r}",
                requested_path=raw,
                reason="SYMLINK_ESCAPE",
            )
        reason = "ABSOLUTE_OUTSIDE_JAIL" if raw.startswith("/") else "OUTSIDE_JAIL"
        raise PathViolation(
            f"Path resolves outside artifacts jail: {raw!r}",
            requested_path=raw,
            reason=reason,
        )

    if create_parents and _has_symlink_component(jail_real, candidate):
        raise PathViolation(
            f"Refusing to write through symlink component inside jail: {raw!r}",
            requested_path=raw,
            reason="SYMLINK_TARGET",
        )

    if not allow_dir:
        if resolved_real == jail_real:
            raise PathViolation(
                f"Path must reference a file inside the artifacts jail, not the jail root: {raw!r}",
                requested_path=raw,
                reason="JAIL_ROOT",
            )
        if raw.endswith("/") or raw == "." or raw.endswith("/.") or os.path.isdir(resolved_real):
            raise PathViolation(
                f"Path must reference a file inside the artifacts jail, not a directory: {raw!r}",
                requested_path=raw,
                reason="DIRECTORY_NOT_ALLOWED",
            )

    resolved_path = Path(resolved_real)
    if allowed_extensions is not None:
        norm_exts = {
            ext.lower() if ext.startswith(".") else f".{ext.lower()}"
            for ext in allowed_extensions
        }
        if resolved_path.suffix.lower() not in norm_exts:
            raise PathViolation(
                f"Extension {resolved_path.suffix!r} is not allowed; expected one of {sorted(norm_exts)}",
                requested_path=raw,
                reason="DISALLOWED_EXTENSION",
            )

    if must_exist and not resolved_path.exists():
        raise PathViolation(
            f"Jailed artifact does not exist: {raw!r}",
            requested_path=raw,
            reason="NOT_FOUND",
        )

    if create_parents:
        try:
            jail_path.mkdir(parents=True, exist_ok=True)
            jail_real_after = os.path.realpath(jail_path)
            parent = resolved_path.parent
            parent.mkdir(parents=True, exist_ok=True)
            parent_real = os.path.realpath(parent)
        except OSError as exc:
            raise PathViolation(
                f"Failed to create jailed parent directory for {raw!r}: {exc}",
                requested_path=raw,
                reason="CREATE_PARENT_ERROR",
            ) from exc
        if os.path.commonpath([jail_real_after, parent_real]) != jail_real_after:
            raise PathViolation(
                f"Resolved parent escaped artifacts jail: {raw!r}",
                requested_path=raw,
                reason="SYMLINK_ESCAPE",
            )

    return resolved_path


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file using streaming reads."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class PathJail:
    """Stateful wrapper bound to a canonical `artifacts/` root directory."""

    def __init__(self, root: str | Path | None = None) -> None:
        self._root = Path(os.path.realpath(root if root is not None else get_artifacts_dir()))

    @property
    def root(self) -> Path:
        return self._root

    def ensure_root(self) -> Path:
        self._root.mkdir(parents=True, exist_ok=True)
        self._root = Path(os.path.realpath(self._root))
        return self._root

    def resolve(
        self,
        user_path: str | Path,
        *,
        allow_dir: bool = False,
        must_exist: bool = False,
        allowed_extensions: set[str] | frozenset[str] | None = None,
        create_parents: bool = False,
    ) -> Path:
        return resolve_jailed_path(
            user_path,
            root=self._root,
            allow_dir=allow_dir,
            must_exist=must_exist,
            allowed_extensions=allowed_extensions,
            create_parents=create_parents,
        )

    def relative_posix(self, resolved_path: str | Path) -> str:
        real = Path(os.path.realpath(resolved_path))
        return real.relative_to(self._root).as_posix()

    def list_artifacts(self, *, compute_sha256: bool = True) -> list[dict[str, Any]]:
        """Walk jailed root, skipping any symlink that escapes the jail."""
        if not self._root.is_dir():
            return []
        jail_real = os.path.realpath(self._root)
        items: list[dict[str, Any]] = []
        seen_real: set[str] = set()
        for dirpath, dirnames, filenames in os.walk(jail_real, followlinks=False):
            # Prune symlinked directories so we never escape the jail.
            dirnames[:] = sorted(
                d for d in dirnames if not os.path.islink(os.path.join(dirpath, d))
            )
            for fname in sorted(filenames):
                full_path = os.path.join(dirpath, fname)
                # Skip all symlinks (both escaping and internal aliases/loops)
                if os.path.islink(full_path):
                    continue
                if not os.path.isfile(full_path):
                    continue
                real_file = os.path.realpath(full_path)
                if real_file in seen_real:
                    continue
                seen_real.add(real_file)
                rel = Path(real_file).relative_to(Path(jail_real)).as_posix()
                st = os.stat(real_file)
                mtime = datetime.datetime.fromtimestamp(
                    st.st_mtime, tz=datetime.timezone.utc
                ).isoformat().replace("+00:00", "Z")
                entry: dict[str, Any] = {
                    "name": fname,
                    "relative_path": rel,
                    "url": f"/artifacts/{rel}",
                    "bytes": int(st.st_size),
                    "modified_at": mtime,
                }
                if compute_sha256:
                    entry["sha256"] = sha256_file(real_file)
                items.append(entry)
        return items
