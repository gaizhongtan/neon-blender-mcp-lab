"""Non-blocking, leak-free WebSocket broadcast hub for `WS /ws/events`."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState

from mcp_server.server import is_allowed_origin
from workbench_api.models import (
    WS_EVENT_TYPES,
    WsEventType,
    sanitize_for_json,
    utc_now_iso,
)

logger = logging.getLogger(__name__)

MAX_SUBSCRIBERS: int = 64
PER_CLIENT_QUEUE_SIZE: int = 128
SEND_TIMEOUT_SEC: float = 5.0
CLOSE_TIMEOUT_SEC: float = 2.0
MAX_CONSECUTIVE_DROPS: int = 32
MAX_INBOUND_FRAME_BYTES: int = 65_536


@dataclass(eq=False)
class _Subscriber:
    """Single WebSocket subscriber with bounded outbound queue and dedicated writer task."""

    websocket: WebSocket
    queue: asyncio.Queue[str | None]
    writer_task: asyncio.Task[None] | None = None
    consecutive_drops: int = 0
    closed: bool = False
    evict_close_task: asyncio.Task[None] | None = field(default=None, repr=False)


class EventHub:
    """Non-blocking WebSocket event hub emitting strict `{type, timestamp, payload}` JSON frames."""

    def __init__(
        self,
        *,
        max_subscribers: int = MAX_SUBSCRIBERS,
        queue_size: int = PER_CLIENT_QUEUE_SIZE,
        send_timeout_sec: float = SEND_TIMEOUT_SEC,
        close_timeout_sec: float = CLOSE_TIMEOUT_SEC,
        max_consecutive_drops: int = MAX_CONSECUTIVE_DROPS,
        max_inbound_bytes: int = MAX_INBOUND_FRAME_BYTES,
    ) -> None:
        self.max_subscribers = max(1, int(max_subscribers))
        self.queue_size = max(1, int(queue_size))
        self.send_timeout_sec = float(send_timeout_sec)
        self.close_timeout_sec = max(0.05, float(close_timeout_sec))
        self.max_consecutive_drops = max(1, int(max_consecutive_drops))
        self.max_inbound_bytes = max(1, int(max_inbound_bytes))
        self._subscribers: set[_Subscriber] = set()
        self._pending_connects: int = 0
        self._bg_tasks: set[asyncio.Task[None]] = set()

    @property
    def active_count(self) -> int:
        return len(self._subscribers)

    @staticmethod
    def _serialize_envelope(event_type: WsEventType, payload: dict[str, Any]) -> str:
        if event_type not in WS_EVENT_TYPES:
            raise ValueError(f"Unsupported WebSocket event type: {event_type!r}")
        envelope = {
            "type": event_type,
            "timestamp": utc_now_iso(),
            "payload": sanitize_for_json(payload),
        }
        return json.dumps(envelope, ensure_ascii=False, allow_nan=False, default=str)

    def _track_bg_task(self, coro: Any) -> asyncio.Task[None]:
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    async def _safe_close_ws(
        self,
        websocket: WebSocket,
        *,
        code: int = 1000,
        reason: str = "",
    ) -> None:
        if (
            websocket.client_state != WebSocketState.DISCONNECTED
            and websocket.application_state != WebSocketState.DISCONNECTED
        ):
            with contextlib.suppress(asyncio.TimeoutError, Exception):
                await asyncio.wait_for(
                    websocket.close(code=code, reason=reason),
                    timeout=self.close_timeout_sec,
                )

    async def connect(
        self,
        websocket: WebSocket,
        *,
        allowed_origins: Sequence[str] = (),
        initial_bridge_status: dict[str, Any] | None = None,
    ) -> _Subscriber | None:
        """Validate Origin/capacity, accept socket, start writer task, and enqueue initial snapshot."""
        origins = websocket.headers.getlist("origin")
        extra_allowed = frozenset(allowed_origins)
        if len(origins) > 1 or (
            len(origins) == 1 and not is_allowed_origin(origins[0], extra_allowed)
        ):
            await self._safe_close_ws(websocket, code=1008, reason="Forbidden Origin")
            return None

        # Atomic zero-await check-and-reserve before awaiting websocket.accept()
        if len(self._subscribers) + self._pending_connects >= self.max_subscribers:
            await self._safe_close_ws(websocket, code=1013, reason="Too many subscribers")
            return None

        self._pending_connects += 1
        try:
            await websocket.accept()
            sub = _Subscriber(
                websocket=websocket,
                queue=asyncio.Queue(maxsize=self.queue_size),
            )
            self._subscribers.add(sub)
        finally:
            self._pending_connects -= 1

        if initial_bridge_status is not None:
            init_frame = self._serialize_envelope("bridge_status", initial_bridge_status)
            with contextlib.suppress(asyncio.QueueFull):
                sub.queue.put_nowait(init_frame)
        sub.writer_task = asyncio.create_task(
            self._writer_loop(sub),
            name="ws-event-writer",
        )
        return sub

    async def _writer_loop(self, sub: _Subscriber) -> None:
        try:
            while not sub.closed:
                frame = await sub.queue.get()
                if frame is None:
                    break
                try:
                    await asyncio.wait_for(
                        sub.websocket.send_text(frame),
                        timeout=self.send_timeout_sec,
                    )
                    sub.consecutive_drops = 0
                except (
                    asyncio.TimeoutError,
                    WebSocketDisconnect,
                    RuntimeError,
                    ConnectionError,
                    OSError,
                    Exception,
                ) as exc:
                    logger.debug("Evicting WebSocket subscriber on send error: %s", exc)
                    sub.closed = True
                    self._subscribers.discard(sub)
                    await self._safe_close_ws(
                        sub.websocket,
                        code=1008,
                        reason="Send failed or timed out",
                    )
                    break
        except asyncio.CancelledError:
            pass
        finally:
            sub.closed = True
            self._subscribers.discard(sub)

    async def _evict_slow_consumer(self, sub: _Subscriber) -> None:
        """Cancel and await writer_task to completion BEFORE closing the WebSocket."""
        writer = sub.writer_task
        if writer is not None and not writer.done():
            writer.cancel()
            with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError, Exception):
                await asyncio.wait_for(writer, timeout=2.0)
        elif writer is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await writer
        await self._safe_close_ws(
            sub.websocket,
            code=1008,
            reason="Slow consumer",
        )

    async def broadcast(self, event_type: WsEventType, payload: dict[str, Any]) -> int:
        """Non-blocking broadcast of a single validated envelope to all active subscribers."""
        try:
            frame = self._serialize_envelope(event_type, payload)
        except Exception as exc:
            logger.warning("Failed to serialize WS event %r: %s", event_type, exc)
            return 0

        delivered = 0
        for sub in list(self._subscribers):
            if sub.closed:
                self._subscribers.discard(sub)
                continue
            try:
                sub.queue.put_nowait(frame)
                delivered += 1
            except asyncio.QueueFull:
                with contextlib.suppress(asyncio.QueueEmpty):
                    sub.queue.get_nowait()
                sub.consecutive_drops += 1
                if sub.consecutive_drops >= self.max_consecutive_drops:
                    sub.closed = True
                    self._subscribers.discard(sub)
                    if sub.evict_close_task is None:
                        sub.evict_close_task = self._track_bg_task(
                            self._evict_slow_consumer(sub)
                        )
                else:
                    with contextlib.suppress(asyncio.QueueFull):
                        sub.queue.put_nowait(frame)
                        delivered += 1
        return delivered

    async def disconnect(
        self,
        sub: _Subscriber,
        *,
        code: int = 1000,
        reason: str = "",
    ) -> None:
        """Idempotently tear down a subscriber and await its writer task."""
        sub.closed = True
        self._subscribers.discard(sub)
        writer = sub.writer_task
        if writer is not None and not writer.done():
            try:
                sub.queue.put_nowait(None)
            except asyncio.QueueFull:
                writer.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(writer), timeout=1.0)
            except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                writer.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await writer
        elif writer is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await writer

        if sub.evict_close_task is not None and not sub.evict_close_task.done():
            with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError, Exception):
                await asyncio.wait_for(
                    asyncio.shield(sub.evict_close_task),
                    timeout=self.close_timeout_sec + 2.0,
                )

        await self._safe_close_ws(sub.websocket, code=code, reason=reason)

    async def serve_client(
        self,
        websocket: WebSocket,
        *,
        allowed_origins: Sequence[str] = (),
        initial_bridge_status: dict[str, Any] | None = None,
    ) -> None:
        """Full lifecycle handler for `@app.websocket('/ws/events')`."""
        sub = await self.connect(
            websocket,
            allowed_origins=allowed_origins,
            initial_bridge_status=initial_bridge_status,
        )
        if sub is None:
            return
        close_code = 1000
        close_reason = ""
        try:
            while not sub.closed:
                try:
                    msg = await websocket.receive()
                except (WebSocketDisconnect, RuntimeError, ConnectionResetError, OSError):
                    break
                msg_type = msg.get("type")
                if msg_type == "websocket.disconnect":
                    break
                if msg_type != "websocket.receive":
                    continue
                text = msg.get("text")
                raw_bytes = msg.get("bytes")
                if text is not None and len(text.encode("utf-8")) > self.max_inbound_bytes:
                    close_code = 1009
                    close_reason = "Frame too large"
                    break
                if raw_bytes is not None and len(raw_bytes) > self.max_inbound_bytes:
                    close_code = 1009
                    close_reason = "Frame too large"
                    break
                # Safely absorb arbitrary text, malformed JSON, or binary frames without
                # crashing or emitting non-schema envelope types.
        finally:
            await self.disconnect(sub, code=close_code, reason=close_reason)

    async def close_all(self) -> None:
        """Close all subscribers, cancel/await all writer and cleanup tasks."""
        subs = list(self._subscribers)
        self._subscribers.clear()
        tasks: list[asyncio.Task[Any]] = []
        for sub in subs:
            sub.closed = True
            if sub.writer_task is not None and not sub.writer_task.done():
                sub.writer_task.cancel()
                tasks.append(sub.writer_task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        await asyncio.gather(
            *(
                self._safe_close_ws(sub.websocket, code=1001, reason="Server shutting down")
                for sub in subs
            ),
            return_exceptions=True,
        )

        bg = list(self._bg_tasks)
        if bg:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*bg, return_exceptions=True),
                    timeout=self.close_timeout_sec + 2.5,
                )
            except asyncio.TimeoutError:
                for t in bg:
                    if not t.done():
                        t.cancel()
                await asyncio.gather(*bg, return_exceptions=True)
            self._bg_tasks.clear()
