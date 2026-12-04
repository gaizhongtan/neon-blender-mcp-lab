"""Runtime execution guardrails (`WeakSandboxForLLM`) and stream capture.

Pure Python stdlib with lazy `bpy` import so unit tests can exercise all
sandbox guarantees outside Blender using lightweight mock `bpy` objects.
"""

from __future__ import annotations

import builtins
import io
import os
import signal
import sys
from typing import Any

from blender_addon.protocol import ERROR_SANDBOX_VIOLATION

BLOCKED_WM_OPERATORS: dict[str, str] = {
    "wm.quit_blender": "Quitting the Blender process from executed code is forbidden",
    "wm.read_factory_settings": "Resetting factory settings destroys bridge state and is forbidden",
    "wm.read_factory_userpref": "Resetting factory user preferences is forbidden",
    "wm.read_userpref": "Reloading user preferences is forbidden",
    "wm.read_homefile": "Reloading the startup homefile destroys bridge scene state and is forbidden",
    "wm.revert_mainfile": "Reverting the .blend file destroys bridge scene state and may execute scripts",
    "wm.recover_last_session": "Recovering a previous session destroys bridge scene state and may execute scripts",
    "wm.recover_auto_save": "Recovering an auto-save file destroys bridge scene state and may execute scripts",
}

_MOCK_BLOCKED_SCRIPT_OPS: tuple[str, ...] = (
    "python_file_run",
    "execute_preset",
    "reload",
    "autoexec_warn_clear",
)


class SandboxViolationError(RuntimeError):
    """Raised when executed code invokes a blocked runtime operation."""

    error_code: str = ERROR_SANDBOX_VIOLATION


class WeakSandboxForLLM:
    """Context manager protecting Blender's process during `execute` calls.

    Protections enforced:
      1. Blocks `sys.exit(...)`, `builtins.exit(...)`, `builtins.quit(...)`,
         `os._exit(...)`, `os.kill(...)`, and `signal.raise_signal(...)`.
      2. Blocks destructive `bpy.ops.wm.*` operators (`quit_blender`,
         `read_factory_settings`, `read_factory_userpref`, `read_userpref`,
         `read_homefile`, `revert_mainfile`, `recover_last_session`,
         `recover_auto_save`) and ALL `bpy.ops.script.*` operators.
      3. Intercepts `bpy.ops.wm.open_mainfile`: rejects explicit `use_scripts=True`
         and forces `use_scripts=False` otherwise.
      4. Temporarily sets `bpy.context.preferences.filepaths.use_scripts_auto_execute = False`.
      5. Guarantees restoration of all patched hooks in `__exit__`, even on errors.
    """

    def __init__(self, *, bpy_module: Any | None = None) -> None:
        self._explicit_bpy = bpy_module
        self._bpy: Any | None = None
        self._orig_sys_exit: Any = None
        self._orig_os_exit: Any = None
        self._orig_os_kill: tuple[bool, Any] = (False, None)
        self._orig_raise_signal: tuple[bool, Any] = (False, None)
        self._orig_builtin_exit: tuple[bool, Any] = (False, None)
        self._orig_builtin_quit: tuple[bool, Any] = (False, None)
        self._orig_op_create_function: Any = None
        self._patched_op_create: bool = False
        self._patched_wm_attrs: dict[str, tuple[bool, Any]] = {}
        self._patched_script_attrs: dict[str, tuple[bool, Any]] = {}
        self._orig_auto_exec: tuple[bool, Any] = (False, None)

    def _resolve_bpy(self) -> Any | None:
        if self._explicit_bpy is not None:
            return self._explicit_bpy
        try:
            import bpy  # type: ignore[import-not-found]

            return bpy
        except ImportError:
            return None

    def __enter__(self) -> WeakSandboxForLLM:
        self._bpy = self._resolve_bpy()

        def _blocked_exit(*args: Any, **kwargs: Any) -> Any:
            raise SandboxViolationError("sys.exit() is not allowed in executed Blender code")

        def _blocked_os_exit(*args: Any, **kwargs: Any) -> Any:
            raise SandboxViolationError("os._exit() is not allowed in executed Blender code")

        def _blocked_os_kill(*args: Any, **kwargs: Any) -> Any:
            raise SandboxViolationError("os.kill() is not allowed in executed Blender code")

        def _blocked_raise_signal(*args: Any, **kwargs: Any) -> Any:
            raise SandboxViolationError("signal.raise_signal() is not allowed in executed Blender code")

        # 1. Patch sys.exit, builtins.exit/quit, os._exit, os.kill, signal.raise_signal
        self._orig_sys_exit = sys.exit
        sys.exit = _blocked_exit  # type: ignore[assignment]

        self._orig_os_exit = os._exit
        os._exit = _blocked_os_exit  # type: ignore[assignment]

        if hasattr(os, "kill"):
            self._orig_os_kill = (True, os.kill)
            os.kill = _blocked_os_kill  # type: ignore[assignment]
        if hasattr(signal, "raise_signal"):
            self._orig_raise_signal = (True, signal.raise_signal)
            signal.raise_signal = _blocked_raise_signal  # type: ignore[assignment]

        if hasattr(builtins, "exit"):
            self._orig_builtin_exit = (True, getattr(builtins, "exit"))
            setattr(builtins, "exit", _blocked_exit)
        if hasattr(builtins, "quit"):
            self._orig_builtin_quit = (True, getattr(builtins, "quit"))
            setattr(builtins, "quit", _blocked_exit)

        if self._bpy is None:
            return self

        # 2. Disable script auto-execution preference while sandbox is active
        try:
            filepaths = self._bpy.context.preferences.filepaths
            if hasattr(filepaths, "use_scripts_auto_execute"):
                self._orig_auto_exec = (True, filepaths.use_scripts_auto_execute)
                filepaths.use_scripts_auto_execute = False
        except Exception:
            self._orig_auto_exec = (False, None)

        # 3. Patch Blender 5.2 dynamic operator factory `bpy.ops._op_create_function`
        ops = getattr(self._bpy, "ops", None)
        if ops is not None and hasattr(ops, "_op_create_function"):
            original_factory = ops._op_create_function
            self._orig_op_create_function = original_factory

            def _filtered_op_create_function(module: str, func: str) -> Any:
                key = f"{module}.{func}"
                if module == "script":
                    def _blocked_script_op(*args: Any, **kwargs: Any) -> Any:
                        raise SandboxViolationError(
                            f"Operator 'bpy.ops.{key}(...)' is not allowed: running arbitrary Blender script operators is forbidden"
                        )

                    return _blocked_script_op

                if key in BLOCKED_WM_OPERATORS:
                    reason = BLOCKED_WM_OPERATORS[key]

                    def _blocked_op(*args: Any, **kwargs: Any) -> Any:
                        raise SandboxViolationError(
                            f"Operator 'bpy.ops.{key}(...)' is not allowed: {reason}"
                        )

                    return _blocked_op

                if key == "wm.open_mainfile":
                    real_open = original_factory(module, func)

                    def _safe_open_mainfile(*args: Any, **kwargs: Any) -> Any:
                        if bool(kwargs.get("use_scripts")):
                            raise SandboxViolationError(
                                "Opening .blend files with use_scripts enabled is forbidden"
                            )
                        kwargs["use_scripts"] = False
                        return real_open(*args, **kwargs)

                    return _safe_open_mainfile

                return original_factory(module, func)

            ops._op_create_function = _filtered_op_create_function
            self._patched_op_create = True

        # 4. Also guard direct `bpy.ops.wm.<op>` and `bpy.ops.script.<op>` attributes (used by stub/mock bpy objects)
        wm = getattr(ops, "wm", None) if ops is not None else None
        if wm is not None and not self._patched_op_create:
            for full_key, reason in BLOCKED_WM_OPERATORS.items():
                op_name = full_key.split(".", 1)[1]
                had_attr = hasattr(wm, op_name)
                orig_val = getattr(wm, op_name, None)
                self._patched_wm_attrs[op_name] = (had_attr, orig_val)

                def _make_blocker(k: str, r: str) -> Any:
                    def _blocked(*args: Any, **kwargs: Any) -> Any:
                        raise SandboxViolationError(
                            f"Operator 'bpy.ops.{k}(...)' is not allowed: {r}"
                        )

                    return _blocked

                setattr(wm, op_name, _make_blocker(full_key, reason))

            if hasattr(wm, "open_mainfile"):
                orig_open = getattr(wm, "open_mainfile")
                self._patched_wm_attrs["open_mainfile"] = (True, orig_open)

                def _safe_mock_open(*args: Any, **kwargs: Any) -> Any:
                    if bool(kwargs.get("use_scripts")):
                        raise SandboxViolationError(
                            "Opening .blend files with use_scripts enabled is forbidden"
                        )
                    kwargs["use_scripts"] = False
                    return orig_open(*args, **kwargs)

                setattr(wm, "open_mainfile", _safe_mock_open)

        script_ns = getattr(ops, "script", None) if ops is not None else None
        if script_ns is not None and not self._patched_op_create:
            script_ops = set(_MOCK_BLOCKED_SCRIPT_OPS) | {
                name
                for name in dir(script_ns)
                if not name.startswith("_") and callable(getattr(script_ns, name, None))
            }
            for op_name in sorted(script_ops):
                had_attr = hasattr(script_ns, op_name)
                orig_val = getattr(script_ns, op_name, None)
                self._patched_script_attrs[op_name] = (had_attr, orig_val)

                def _make_script_blocker(opn: str) -> Any:
                    def _blocked(*args: Any, **kwargs: Any) -> Any:
                        raise SandboxViolationError(
                            f"Operator 'bpy.ops.script.{opn}(...)' is not allowed: running arbitrary Blender script operators is forbidden"
                        )

                    return _blocked

                setattr(script_ns, op_name, _make_script_blocker(op_name))

        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        # Chained try/finally guarantees every patch is undone regardless of errors.
        try:
            if self._orig_auto_exec[0] and self._bpy is not None:
                try:
                    self._bpy.context.preferences.filepaths.use_scripts_auto_execute = (
                        self._orig_auto_exec[1]
                    )
                except Exception:
                    pass
        finally:
            try:
                if self._patched_op_create and self._bpy is not None:
                    self._bpy.ops._op_create_function = self._orig_op_create_function
                    self._patched_op_create = False
                if self._patched_wm_attrs and self._bpy is not None:
                    wm = getattr(getattr(self._bpy, "ops", None), "wm", None)
                    if wm is not None:
                        for op_name, (had_attr, orig_val) in self._patched_wm_attrs.items():
                            if had_attr:
                                setattr(wm, op_name, orig_val)
                            elif hasattr(wm, op_name):
                                delattr(wm, op_name)
                    self._patched_wm_attrs.clear()
                if self._patched_script_attrs and self._bpy is not None:
                    script_ns = getattr(getattr(self._bpy, "ops", None), "script", None)
                    if script_ns is not None:
                        for op_name, (had_attr, orig_val) in self._patched_script_attrs.items():
                            if had_attr:
                                setattr(script_ns, op_name, orig_val)
                            elif hasattr(script_ns, op_name):
                                delattr(script_ns, op_name)
                    self._patched_script_attrs.clear()
            finally:
                try:
                    if self._orig_builtin_exit[0]:
                        setattr(builtins, "exit", self._orig_builtin_exit[1])
                    if self._orig_builtin_quit[0]:
                        setattr(builtins, "quit", self._orig_builtin_quit[1])
                finally:
                    try:
                        if self._orig_raise_signal[0]:
                            signal.raise_signal = self._orig_raise_signal[1]  # type: ignore[assignment]
                        if self._orig_os_kill[0]:
                            os.kill = self._orig_os_kill[1]  # type: ignore[assignment]
                        if self._orig_os_exit is not None:
                            os._exit = self._orig_os_exit  # type: ignore[assignment]
                    finally:
                        if self._orig_sys_exit is not None:
                            sys.exit = self._orig_sys_exit


class CaptureOutput:
    """Capture sys.stdout and sys.stderr without leaking to real stdout."""

    def __init__(self, *, forward_to_stderr: bool = False) -> None:
        self.forward_to_stderr = forward_to_stderr
        self._stdout_buf = io.StringIO()
        self._stderr_buf = io.StringIO()
        self._orig_stdout: Any = None
        self._orig_stderr: Any = None

    @property
    def stdout(self) -> str:
        return self._stdout_buf.getvalue()

    @property
    def stderr(self) -> str:
        return self._stderr_buf.getvalue()

    def __enter__(self) -> CaptureOutput:
        self._orig_stdout = sys.stdout
        self._orig_stderr = sys.stderr
        if self.forward_to_stderr:
            sys.stdout = _TeeWriter(self._stdout_buf, self._orig_stderr)  # type: ignore[assignment]
            sys.stderr = _TeeWriter(self._stderr_buf, self._orig_stderr)  # type: ignore[assignment]
        else:
            sys.stdout = self._stdout_buf  # type: ignore[assignment]
            sys.stderr = self._stderr_buf  # type: ignore[assignment]
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._orig_stdout is not None:
            sys.stdout = self._orig_stdout
        if self._orig_stderr is not None:
            sys.stderr = self._orig_stderr


class _TeeWriter:
    """Write captured output both to an in-memory buffer and stderr."""

    def __init__(self, primary: io.StringIO, secondary: Any) -> None:
        self._primary = primary
        self._secondary = secondary

    def write(self, data: str) -> int:
        n = self._primary.write(data)
        try:
            self._secondary.write(data)
        except Exception:
            pass
        return n

    def flush(self) -> None:
        self._primary.flush()
        try:
            self._secondary.flush()
        except Exception:
            pass
