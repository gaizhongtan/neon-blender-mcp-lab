"""Unified non-blocking `select`-multiplexed TCP bridge server & blocking loop.

Used in BOTH headless `--background` daemon mode (`run_blocking`) AND GUI
interactive timer mode (`execute_interactive.py`) on Blender's main thread so
zero background threads ever touch `bpy`. Pure Python stdlib only.
"""

from __future__ import annotations

import collections
import select
import signal
import socket
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from blender_addon.protocol import (
    CLIENT_READ_TIMEOUT,
    DEFAULT_HOST,
    DEFAULT_PORT,
    ERROR_AUTH_FAILED,
    ERROR_EXECUTION_ERROR,
    ERROR_INVALID_JSON,
    ERROR_REQUEST_TOO_LARGE,
    ERROR_SANDBOX_VIOLATION,
    ERROR_TIMEOUT,
    MAX_FRAME_BYTES,
    WRITE_DRAIN_TIMEOUT,
    FrameDecoder,
    FrameTooLargeError,
    InvalidJsonError,
    decode_frame,
    encode_frame,
    error_response,
    verify_request,
)

_READ_CHUNK_SIZE: int = 65_536
_MAX_READ_BYTES_PER_TICK: int = 1_048_576

RequestDispatcher = Callable[[dict[str, Any]], dict[str, Any]]
ReadyCallback = Callable[[str, int], None]


@dataclass
class _ClientState:
    conn: socket.socket
    decoder: FrameDecoder
    read_deadline: float
    out_queue: collections.deque[tuple[memoryview, float]] = field(
        default_factory=collections.deque
    )
    close_after_write: bool = False
    requests_handled: int = 0


class BridgeServer:
    """Non-blocking loopback TCP bridge speaking NUL-delimited JSON frames."""

    def __init__(
        self,
        dispatcher: RequestDispatcher,
        *,
        auth_token: str | None = None,
        max_frame_bytes: int = MAX_FRAME_BYTES,
        client_read_timeout: float = CLIENT_READ_TIMEOUT,
        write_drain_timeout: float = WRITE_DRAIN_TIMEOUT,
        max_clients: int = 64,
        use_log: bool = False,
    ) -> None:
        self._dispatcher = dispatcher
        self._auth_token = auth_token
        self._max_frame_bytes = max_frame_bytes
        self._client_read_timeout = client_read_timeout
        self._write_drain_timeout = write_drain_timeout
        self._max_clients = max(1, int(max_clients))
        self._use_log = use_log

        self._sock: socket.socket | None = None
        self._clients: dict[socket.socket, _ClientState] = {}
        self.bound_host: str = ""
        self.bound_port: int = 0

    def is_running(self) -> bool:
        return self._sock is not None

    @property
    def client_count(self) -> int:
        return len(self._clients)

    def start(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> tuple[str, int]:
        """Bind and listen on `(host, port)`. Supports `port=0` for ephemeral port."""
        if self._sock is not None:
            return self.bound_host, self.bound_port

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.setblocking(False)
            sock.bind((host, port))
            sock.listen(16)
            addr = sock.getsockname()
            self._sock = sock
            self.bound_host = str(addr[0])
            self.bound_port = int(addr[1])
            return self.bound_host, self.bound_port
        except Exception:
            try:
                sock.close()
            except OSError:
                pass
            raise

    def stop(self) -> None:
        """Close all connected clients and the listening socket."""
        for conn in list(self._clients):
            self._drop_client(conn)
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        self.bound_host = ""
        self.bound_port = 0

    def poll_once(self, timeout: float = 0.0) -> bool:
        """Run one `select` tick servicing accepts, reads, writes, and deadlines.

        Returns True when work was performed or outbound writes are still pending.
        """
        if self._sock is None:
            return False

        read_fds: list[socket.socket] = [self._sock]
        write_fds: list[socket.socket] = []
        for conn, state in list(self._clients.items()):
            if conn.fileno() < 0:
                self._drop_client(conn)
                continue
            if not state.close_after_write:
                read_fds.append(conn)
            if state.out_queue:
                write_fds.append(conn)

        try:
            rlist, wlist, _ = select.select(read_fds, write_fds, [], max(0.0, timeout))
        except (OSError, ValueError):
            # Clean any closed sockets if a concurrent shutdown occurred.
            for conn in list(self._clients):
                if conn.fileno() < 0:
                    self._drop_client(conn)
            return False

        did_work = False

        # 1. Accept incoming clients
        if self._sock is not None and self._sock in rlist:
            did_work = self._accept_clients() or did_work

        # 2. Drain writable clients
        for conn in wlist:
            state = self._clients.get(conn)
            if state is not None:
                did_work = self._flush_client(state) or did_work

        # 3. Service readable clients
        for conn in rlist:
            if conn is self._sock:
                continue
            state = self._clients.get(conn)
            if state is not None:
                did_work = self._read_client(state) or did_work

        # 4. Enforce read and write-drain monotonic deadlines
        now = time.monotonic()
        for conn, state in list(self._clients.items()):
            if state.out_queue:
                if now >= state.out_queue[0][1]:
                    self._log("Closing client: write drain deadline exceeded")
                    self._drop_client(conn)
                    did_work = True
                continue

            if state.close_after_write:
                self._drop_client(conn)
                did_work = True
                continue

            if now >= state.read_deadline:
                if state.requests_handled == 0 or state.decoder.has_incomplete():
                    self._log("Client timed out waiting for complete request frame")
                    resp = error_response(
                        ERROR_TIMEOUT,
                        "Client timed out waiting for complete request",
                    )
                    self._queue_response(state, resp, strict_json=False)
                    state.close_after_write = True
                    self._flush_client(state)
                else:
                    self._drop_client(conn)
                did_work = True

        if any(s.out_queue for s in self._clients.values()):
            did_work = True
        return did_work

    def _accept_clients(self) -> bool:
        assert self._sock is not None
        accepted = False
        while True:
            try:
                conn, _addr = self._sock.accept()
            except BlockingIOError:
                break
            except OSError:
                break
            if len(self._clients) >= self._max_clients:
                self._log(
                    f"Rejecting incoming client: max_clients={self._max_clients} limit reached"
                )
                try:
                    conn.close()
                except OSError:
                    pass
                continue
            try:
                conn.setblocking(False)
                self._clients[conn] = _ClientState(
                    conn=conn,
                    decoder=FrameDecoder(max_bytes=self._max_frame_bytes),
                    read_deadline=time.monotonic() + self._client_read_timeout,
                )
                accepted = True
            except OSError:
                try:
                    conn.close()
                except OSError:
                    pass
        return accepted

    def _read_client(self, state: _ClientState) -> bool:
        did_read = False
        bytes_read = 0
        eof = False
        frames: list[bytes] = []

        while bytes_read < _MAX_READ_BYTES_PER_TICK:
            try:
                chunk = state.conn.recv(_READ_CHUNK_SIZE)
            except BlockingIOError:
                break
            except OSError:
                self._drop_client(state.conn)
                return True

            if not chunk:
                eof = True
                break

            did_read = True
            bytes_read += len(chunk)

            try:
                new_frames = state.decoder.feed(chunk)
            except FrameTooLargeError as exc:
                resp = error_response(ERROR_REQUEST_TOO_LARGE, exc.message)
                self._queue_response(state, resp, strict_json=False)
                state.close_after_write = True
                self._flush_client(state)
                return True

            if new_frames:
                frames.extend(new_frames)
                # Process ready frames immediately before draining further pipelined bytes
                # so auth or close-after-write decisions take effect promptly.
                break

        if frames:
            for raw_frame in frames:
                exec_t0 = time.monotonic()
                try:
                    response, strict_json, close_now = self._process_frame(raw_frame)
                finally:
                    exec_end = time.monotonic()
                    exec_elapsed = max(0.0, exec_end - exec_t0)
                    # Exclude synchronous main-thread handler execution time (e.g. Cycles renders)
                    # from peer read deadlines and all pre-existing queued write-drain deadlines
                    # so poll_once() never falsely times out or TCP-RSTs waiting clients.
                    if exec_elapsed > 0.0:
                        self._shift_client_deadlines(exec_elapsed, exclude_read_for=state)
                    state.read_deadline = exec_end + self._client_read_timeout
                if state.conn not in self._clients:
                    return True
                self._queue_response(state, response, strict_json=strict_json)
                state.requests_handled += 1
                if close_now:
                    state.close_after_write = True
                    self._flush_client(state)
                    return True
                self._flush_client(state)
                if state.conn not in self._clients:
                    return True

        if eof:
            # Clean peer EOF
            if state.decoder.has_incomplete() and not state.out_queue:
                self._drop_client(state.conn)
            else:
                state.close_after_write = True
                if not state.out_queue:
                    self._drop_client(state.conn)
            return True

        return did_read

    def _process_frame(self, raw_frame: bytes) -> tuple[dict[str, Any], bool, bool]:
        """Decode, authenticate, and dispatch a single request frame.

        Returns `(response_dict, strict_json, close_connection_after_write)`.
        """
        try:
            request = decode_frame(raw_frame, max_bytes=self._max_frame_bytes)
        except FrameTooLargeError as exc:
            return error_response(ERROR_REQUEST_TOO_LARGE, exc.message), False, True
        except InvalidJsonError as exc:
            return error_response(ERROR_INVALID_JSON, exc.message), False, False

        if not verify_request(request, self._auth_token):
            self._log("Rejecting unauthenticated request (AUTH_FAILED)")
            return (
                error_response(
                    ERROR_AUTH_FAILED,
                    "Authentication failed: invalid or missing HMAC signature",
                ),
                False,
                True,
            )

        strict_json_raw = request.get("strict_json", False)
        if not isinstance(strict_json_raw, bool):
            return (
                error_response(
                    ERROR_INVALID_JSON,
                    "'strict_json' must be a boolean if provided",
                ),
                False,
                False,
            )

        try:
            response = self._dispatcher(request)
        except (SystemExit, KeyboardInterrupt) as exc:
            response = error_response(
                ERROR_SANDBOX_VIOLATION,
                f"Blocked termination signal ({type(exc).__name__}) from request dispatcher: {exc}",
            )
            return response, False, False
        except BaseException as exc:
            response = error_response(
                ERROR_EXECUTION_ERROR,
                f"Unhandled bridge dispatcher error: {exc}",
            )
            return response, False, False

        return response, strict_json_raw, False

    def _queue_response(
        self,
        state: _ClientState,
        response: dict[str, Any],
        *,
        strict_json: bool,
    ) -> None:
        try:
            encoded = encode_frame(
                response,
                strict_json=strict_json,
                max_bytes=self._max_frame_bytes,
            )
        except (TypeError, ValueError) as exc:
            fallback = error_response(
                ERROR_EXECUTION_ERROR,
                f"Result is not JSON-serializable with strict_json=True: {exc}",
            )
            encoded = encode_frame(fallback, strict_json=False, max_bytes=self._max_frame_bytes)
        except FrameTooLargeError as exc:
            fallback = error_response(ERROR_REQUEST_TOO_LARGE, exc.message)
            encoded = encode_frame(fallback, strict_json=False, max_bytes=self._max_frame_bytes)
        deadline = time.monotonic() + self._write_drain_timeout
        state.out_queue.append((memoryview(encoded), deadline))

    def _shift_client_deadlines(
        self,
        delta: float,
        *,
        exclude_read_for: _ClientState | None = None,
    ) -> None:
        """Advance peer read deadlines and all pre-existing write-drain deadlines by `delta`."""
        if delta <= 0.0:
            return
        for client in self._clients.values():
            if client is not exclude_read_for:
                client.read_deadline += delta
            if client.out_queue:
                client.out_queue = collections.deque(
                    (mv, dl + delta) for mv, dl in client.out_queue
                )

    def _flush_client(self, state: _ClientState) -> bool:
        flushed = False
        while state.out_queue:
            mv, deadline = state.out_queue[0]
            try:
                sent = state.conn.send(mv)
            except BlockingIOError:
                break
            except OSError:
                self._drop_client(state.conn)
                return True
            if sent == 0:
                self._drop_client(state.conn)
                return True
            flushed = True
            if sent >= len(mv):
                state.out_queue.popleft()
            else:
                state.out_queue[0] = (mv[sent:], deadline)
                break

        if not state.out_queue:
            if state.close_after_write:
                self._drop_client(state.conn)
                return True
            if flushed:
                # Start the next idle read window once a slow-draining response finishes sending.
                state.read_deadline = max(
                    state.read_deadline,
                    time.monotonic() + self._client_read_timeout,
                )
        return flushed

    def _drop_client(self, conn: socket.socket) -> None:
        state = self._clients.pop(conn, None)
        if state is not None:
            state.out_queue.clear()
        try:
            conn.close()
        except OSError:
            pass

    def _log(self, msg: str) -> None:
        if self._use_log:
            print(f"[blender_addon.bridge] {msg}", file=sys.stderr, flush=True)


def run_blocking(
    server: BridgeServer,
    *,
    poll_timeout: float = 0.25,
    ready_callback: ReadyCallback | None = None,
) -> None:
    """Run `BridgeServer` in a blocking main-thread loop until SIGINT/SIGTERM or stop()."""
    if not server.is_running():
        raise RuntimeError("BridgeServer must be started before calling run_blocking()")

    stop_requested = False

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        if ready_callback is not None:
            ready_callback(server.bound_host, server.bound_port)
        while server.is_running() and not stop_requested:
            server.poll_once(timeout=poll_timeout)
    finally:
        try:
            if prev_sigint is not None:
                try:
                    signal.signal(signal.SIGINT, prev_sigint)
                except (TypeError, ValueError):
                    pass
            if prev_sigterm is not None:
                try:
                    signal.signal(signal.SIGTERM, prev_sigterm)
                except (TypeError, ValueError):
                    pass
        finally:
            server.stop()
