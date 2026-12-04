"""Interactive GUI Blender mode polling `BridgeServer` via `bpy.app.timers`.

Uses adaptive polling intervals (`0.05s` active / `1.0s` idle after `5.0s` of
inactivity) and catches unexpected polling exceptions so Blender never
unregisters the persistent bridge timer.
"""

from __future__ import annotations

import sys
import time
import traceback
from typing import Any

from blender_addon.execute_blocking import BridgeServer

TIMER_INTERVAL_ACTIVE: float = 0.05
TIMER_INTERVAL_IDLE: float = 1.0
TIMER_IDLE_DELAY: float = 5.0


class InteractiveBridgeDriver:
    """Drives a `BridgeServer` from Blender's GUI main thread via `bpy.app.timers`."""

    def __init__(
        self,
        server: BridgeServer,
        *,
        active_interval: float = TIMER_INTERVAL_ACTIVE,
        idle_interval: float = TIMER_INTERVAL_IDLE,
        idle_delay: float = TIMER_IDLE_DELAY,
    ) -> None:
        self.server = server
        self.active_interval = active_interval
        self.idle_interval = idle_interval
        self.idle_delay = idle_delay
        self._last_activity = time.monotonic()
        # Cache exact bound-method object identity for Blender's C-level bpy.app.timers registry.
        self._timer_cb = self.tick

    def tick(self) -> float | None:
        """Timer callback returning next interval in seconds, or None to unregister."""
        if not self.server.is_running():
            return None

        try:
            did_work = self.server.poll_once(timeout=0.0)
        except Exception:
            traceback.print_exc(file=sys.stderr)
            self._last_activity = time.monotonic()
            return self.active_interval

        now = time.monotonic()
        if did_work:
            self._last_activity = now
            return self.active_interval
        if (now - self._last_activity) < self.idle_delay:
            return self.active_interval
        return self.idle_interval


_ACTIVE_DRIVER: InteractiveBridgeDriver | None = None


def start_interactive(
    server: BridgeServer,
    *,
    active_interval: float = TIMER_INTERVAL_ACTIVE,
    idle_interval: float = TIMER_INTERVAL_IDLE,
    idle_delay: float = TIMER_IDLE_DELAY,
) -> InteractiveBridgeDriver:
    """Register the persistent `bpy.app.timers` polling callback for `server`."""
    import bpy  # type: ignore[import-not-found]

    global _ACTIVE_DRIVER
    stop_interactive()
    driver = InteractiveBridgeDriver(
        server,
        active_interval=active_interval,
        idle_interval=idle_interval,
        idle_delay=idle_delay,
    )
    _ACTIVE_DRIVER = driver
    bpy.app.timers.register(driver._timer_cb, first_interval=active_interval, persistent=True)
    return driver


def stop_interactive() -> None:
    """Unregister any active `bpy.app.timers` callback cleanly."""
    global _ACTIVE_DRIVER
    driver = _ACTIVE_DRIVER
    _ACTIVE_DRIVER = None
    if driver is None:
        return
    try:
        import bpy  # type: ignore[import-not-found]

        if bpy.app.timers.is_registered(driver._timer_cb):
            bpy.app.timers.unregister(driver._timer_cb)
    except Exception:
        pass


def get_active_driver() -> InteractiveBridgeDriver | None:
    return _ACTIVE_DRIVER


def is_running() -> bool:
    return _ACTIVE_DRIVER is not None and _ACTIVE_DRIVER.server.is_running()


def _unused_typing_anchor(_x: Any = None) -> None:
    return None
