"""Pure-Python unit tests for blender_addon protocol, HMAC, WeakSandbox, BridgeServer & CommandRegistry."""

from __future__ import annotations

import os
import socket
import stat
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import pytest

from blender_addon.command_registry import (
    CommandError,
    CommandRegistry,
    SceneBuilderNotInstalledError,
    UnknownCommandError,
    handle_request,
    register_builtin_commands,
)
from blender_addon.execute_blocking import BridgeServer
from blender_addon.protocol import (
    ERROR_AUTH_FAILED,
    ERROR_INVALID_JSON,
    ERROR_REQUEST_TOO_LARGE,
    ERROR_TIMEOUT,
    ERROR_UNKNOWN_COMMAND,
    AuthError,
    FrameDecoder,
    FrameTooLargeError,
    InvalidJsonError,
    decode_frame,
    encode_frame,
    load_auth_token,
    ok_response,
    require_valid_auth,
    sign_request,
    verify_request,
    write_token_file,
)
from blender_addon.weak_sandbox import CaptureOutput, SandboxViolationError, WeakSandboxForLLM


class TestProtocolFraming:
    def test_encode_decode_roundtrip_and_unicode(self) -> None:
        payload = {
            "type": "command",
            "command": "set_label",
            "params": {"text": "Carbon (CH\u2084) \u2014 Blender MCP \u5b9e\u9a8c\u53f0", "nul": "a\x00b"},
        }
        wire = encode_frame(payload)
        assert wire.endswith(b"\x00")
        assert wire.count(b"\x00") == 1  # embedded \x00 escaped as \u0000
        decoded = decode_frame(wire[:-1])
        assert decoded == payload

    def test_frame_decoder_byte_by_byte_and_pipelined(self) -> None:
        f1 = encode_frame({"type": "ping", "seq": 1})
        f2 = encode_frame({"type": "ping", "seq": 2, "note": "CH\u2084"})
        dec = FrameDecoder()

        # Feed first frame 1 byte at a time
        collected: list[bytes] = []
        for b in f1:
            collected.extend(dec.feed(bytes([b])))
        assert len(collected) == 1
        assert not dec.has_incomplete()
        assert decode_frame(collected[0])["seq"] == 1

        # Feed two pipelined frames + partial third in one chunk
        partial = b'{"type":"ping"'
        out = dec.feed(f1 + f2 + partial)
        assert len(out) == 2
        assert decode_frame(out[0])["seq"] == 1
        assert decode_frame(out[1])["seq"] == 2
        assert dec.has_incomplete()

        # Finish third frame
        out2 = dec.feed(b',"seq":3}\x00')
        assert len(out2) == 1
        assert decode_frame(out2[0])["seq"] == 3
        assert not dec.has_incomplete()

    def test_frame_size_limit_enforced_before_delimiter(self) -> None:
        dec = FrameDecoder(max_bytes=64)
        # Exact limit passes
        exact = b"{" + b" " * 62 + b"}"
        assert len(exact) == 64
        frames = dec.feed(exact + b"\x00")
        assert len(frames) == 1
        assert decode_frame(frames[0], max_bytes=64) == {}

        # Limit + 1 rejected BEFORE receiving NUL delimiter
        with pytest.raises(FrameTooLargeError) as exc_info:
            dec.feed(b"x" * 65)
        assert exc_info.value.error_code == ERROR_REQUEST_TOO_LARGE
        assert dec.buffered_bytes() == 0  # buffer cleared to prevent memory blowup

    def test_malformed_json_and_non_dict_rejected(self) -> None:
        with pytest.raises(InvalidJsonError) as e1:
            decode_frame(b"{not valid json")
        assert e1.value.error_code == ERROR_INVALID_JSON

        with pytest.raises(InvalidJsonError) as e2:
            decode_frame(b"[1, 2, 3]")
        assert e2.value.error_code == ERROR_INVALID_JSON

        with pytest.raises(InvalidJsonError):
            decode_frame(b"\xff\xfe\xfd")

    def test_strict_json_vs_repr_fallback(self) -> None:
        payload = {"status": "ok", "result": {"opaque": object()}}
        with pytest.raises(TypeError):
            encode_frame(payload, strict_json=True)
        wire = encode_frame(payload, strict_json=False)
        decoded = decode_frame(wire[:-1])
        assert decoded["status"] == "ok"
        assert "object object at" in decoded["result"]["opaque"]


class TestProtocolHmacAuth:
    def test_sign_verify_and_tamper_detection(self) -> None:
        token = "super-secret-lab-token"
        original = {"type": "command", "command": "set_material", "params": {"label": "CH\u2084"}}
        signed = sign_request(original, token)
        assert "auth" not in original  # input dict not mutated
        assert "auth" in signed
        assert verify_request(signed, token) is True
        require_valid_auth(signed, token)

        # Tampering fails
        tampered = dict(signed)
        tampered["command"] = "export_scene"
        assert verify_request(tampered, token) is False
        with pytest.raises(AuthError) as exc_info:
            require_valid_auth(tampered, token)
        assert exc_info.value.error_code == ERROR_AUTH_FAILED

        # Wrong token, missing auth, empty nonce, non-str hmac all fail
        assert verify_request(signed, "wrong-token") is False
        assert verify_request(original, token) is False
        bad_nonce = {**signed, "auth": {"nonce": "", "hmac": signed["auth"]["hmac"]}}
        assert verify_request(bad_nonce, token) is False
        bad_hmac = {**signed, "auth": {"nonce": "abc", "hmac": 12345}}
        assert verify_request(bad_hmac, token) is False

        # Unsigned passes when token is None
        assert verify_request(original, None) is True

    def test_token_file_0600_and_loader(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("BLENDER_MCP_TOKEN", raising=False)
        monkeypatch.delenv("BLENDER_MCP_TOKEN_FILE", raising=False)
        assert load_auth_token() is None

        tok_path = tmp_path / "secrets" / "bridge.token"
        write_token_file(tok_path, "secret-xyz-123")
        mode = stat.S_IMODE(os.stat(tok_path).st_mode)
        assert mode == 0o600
        assert load_auth_token(tok_path, require_mode_0600=True) == "secret-xyz-123"

        # Loose permissions rejected when strict check requested
        os.chmod(tok_path, 0o644)
        with pytest.raises(PermissionError):
            load_auth_token(tok_path, require_mode_0600=True)

        # Missing configured file fails closed
        monkeypatch.setenv("BLENDER_MCP_TOKEN_FILE", str(tmp_path / "does_not_exist.token"))
        with pytest.raises(FileNotFoundError):
            load_auth_token()

        # Env token takes precedence over BLENDER_MCP_TOKEN_FILE
        monkeypatch.setenv("BLENDER_MCP_TOKEN", "env-token-wins")
        assert load_auth_token() == "env-token-wins"


class TestWeakSandboxForLLM:
    def _make_dynamic_bpy_mock(self) -> tuple[Any, dict[str, Any]]:
        recorded: dict[str, Any] = {}

        def _orig_factory(module: str, func: str) -> Any:
            def _op(*args: Any, **kwargs: Any) -> str:
                recorded["last_call"] = (f"{module}.{func}", args, kwargs)
                return "OK"

            return _op

        class _Ops:
            def __init__(self) -> None:
                self._op_create_function = _orig_factory

            @property
            def wm(self) -> Any:
                ops_self = self

                class _WmSub:
                    def __getattr__(self, item: str) -> Any:
                        return ops_self._op_create_function("wm", item)

                return _WmSub()

        filepaths = types.SimpleNamespace(use_scripts_auto_execute=True)
        bpy_mock = types.SimpleNamespace(
            ops=_Ops(),
            context=types.SimpleNamespace(
                preferences=types.SimpleNamespace(filepaths=filepaths)
            ),
        )
        return bpy_mock, recorded

    def test_blocks_sys_exit_and_wm_ops_and_restores_on_exception(self) -> None:
        bpy_mock, recorded = self._make_dynamic_bpy_mock()
        orig_sys_exit = sys.exit
        orig_factory = bpy_mock.ops._op_create_function

        with pytest.raises(RuntimeError, match="boom"):
            with WeakSandboxForLLM(bpy_module=bpy_mock):
                assert bpy_mock.context.preferences.filepaths.use_scripts_auto_execute is False

                with pytest.raises(SandboxViolationError):
                    sys.exit(0)

                for op_name in (
                    "quit_blender",
                    "read_factory_settings",
                    "read_factory_userpref",
                    "read_userpref",
                ):
                    with pytest.raises(SandboxViolationError):
                        getattr(bpy_mock.ops.wm, op_name)()

                # open_mainfile rejects use_scripts=True
                with pytest.raises(SandboxViolationError):
                    bpy_mock.ops.wm.open_mainfile(filepath="/tmp/x.blend", use_scripts=True)

                # open_mainfile forces use_scripts=False
                bpy_mock.ops.wm.open_mainfile(filepath="/tmp/x.blend")
                assert recorded["last_call"][0] == "wm.open_mainfile"
                assert recorded["last_call"][2]["use_scripts"] is False

                raise RuntimeError("boom")

        # Guaranteed restoration even after exception
        assert sys.exit is orig_sys_exit
        assert bpy_mock.ops._op_create_function is orig_factory
        assert bpy_mock.context.preferences.filepaths.use_scripts_auto_execute is True

    def test_blocks_direct_wm_stub_and_restores(self) -> None:
        calls: list[dict[str, Any]] = []

        def orig_quit() -> str:
            return "quit"

        def orig_open(**kwargs: Any) -> str:
            calls.append(kwargs)
            return "opened"

        wm_stub = types.SimpleNamespace(
            quit_blender=orig_quit,
            read_factory_settings=orig_quit,
            read_factory_userpref=orig_quit,
            read_userpref=orig_quit,
            open_mainfile=orig_open,
        )
        bpy_stub = types.SimpleNamespace(ops=types.SimpleNamespace(wm=wm_stub))

        with WeakSandboxForLLM(bpy_module=bpy_stub):
            with pytest.raises(SandboxViolationError):
                bpy_stub.ops.wm.quit_blender()
            with pytest.raises(SandboxViolationError):
                bpy_stub.ops.wm.open_mainfile(filepath="a.blend", use_scripts=True)
            bpy_stub.ops.wm.open_mainfile(filepath="a.blend")
            assert calls[-1]["use_scripts"] is False

        assert bpy_stub.ops.wm.quit_blender is orig_quit
        assert bpy_stub.ops.wm.open_mainfile is orig_open

    def test_capture_output_does_not_leak_to_stdout(self, capsys: pytest.CaptureFixture[str]) -> None:
        with CaptureOutput() as cap:
            print("hello captured stdout")
            print("hello captured stderr", file=sys.stderr)
        captured_outer = capsys.readouterr()
        assert captured_outer.out == ""
        assert "hello captured stdout" in cap.stdout
        assert "hello captured stderr" in cap.stderr


class TestCommandRegistry:
    def test_register_dispatch_overwrite_and_unknown(self) -> None:
        reg = CommandRegistry()
        reg.register("beta", lambda p: {"v": p.get("x", 1)})
        reg.register("alpha", lambda _p: {"ok": True})
        assert reg.has("alpha")
        assert reg.list_commands() == ["alpha", "beta"]
        assert reg.dispatch("beta", {"x": 9}) == {"v": 9}

        with pytest.raises(ValueError):
            reg.register("alpha", lambda _p: {}, overwrite=False)

        reg.register("alpha", lambda _p: {"v": 2}, overwrite=True)
        assert reg.dispatch("alpha") == {"v": 2}

        with pytest.raises(UnknownCommandError) as exc_info:
            reg.dispatch("missing_cmd", {})
        assert exc_info.value.error_code == ERROR_UNKNOWN_COMMAND

    def test_dynamic_m3_plugin_hook_and_stub(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Before plugin exists, M3 stub raises SCENE_BUILDER_NOT_INSTALLED
        monkeypatch.setitem(sys.modules, "scene_builder.assemble", None)
        reg = CommandRegistry()
        register_builtin_commands(reg)
        with pytest.raises(SceneBuilderNotInstalledError) as exc_info:
            reg.dispatch("build_elements_lab", {"preset": "full_lit"})
        assert exc_info.value.error_code == "SCENE_BUILDER_NOT_INSTALLED"

        # Dynamically create synthetic scene_builder/assemble.py and verify lazy bind
        pkg_dir = tmp_path / "scene_builder"
        pkg_dir.mkdir()
        (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
        (pkg_dir / "assemble.py").write_text(
            "def register_commands(registry):\n"
            "    registry.register('build_elements_lab', lambda p: {'built': True, 'preset': p.get('preset')})\n"
            "    registry.register('render_sequence', lambda p: {'frames': 840})\n",
            encoding="utf-8",
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.delitem(sys.modules, "scene_builder", raising=False)
        monkeypatch.delitem(sys.modules, "scene_builder.assemble", raising=False)

        try:
            res = reg.dispatch("build_elements_lab", {"preset": "animated_20shot"})
            assert res == {"built": True, "preset": "animated_20shot"}
            assert reg.has("render_sequence")
            assert reg.dispatch("render_sequence", {}) == {"frames": 840}
        finally:
            sys.modules.pop("scene_builder.assemble", None)
            sys.modules.pop("scene_builder", None)


class TestBridgeServerLoopback:
    def _run_server_in_thread(
        self, server: BridgeServer
    ) -> tuple[threading.Event, threading.Thread]:
        stop_evt = threading.Event()

        def _loop() -> None:
            while not stop_evt.is_set() and server.is_running():
                server.poll_once(timeout=0.02)

        t = threading.Thread(target=_loop, daemon=True)
        t.start()
        return stop_evt, t

    def test_pipelined_requests_oversize_and_timeout(self) -> None:
        reg = CommandRegistry()
        reg.register("echo", lambda p: {"echo": p})
        server = BridgeServer(
            dispatcher=lambda req: handle_request(req, reg),
            max_frame_bytes=512,
            client_read_timeout=0.25,
        )
        host, port = server.start("127.0.0.1", 0)
        assert port > 0
        stop_evt, thread = self._run_server_in_thread(server)

        try:
            # 1. Pipelined two frames in a single sendall
            with socket.create_connection((host, port), timeout=3.0) as sock:
                sock.settimeout(3.0)
                f1 = encode_frame({"type": "command", "command": "echo", "params": {"n": 1}})
                f2 = encode_frame({"type": "command", "command": "echo", "params": {"n": 2}})
                sock.sendall(f1 + f2)
                dec = FrameDecoder()
                got: list[dict[str, Any]] = []
                while len(got) < 2:
                    chunk = sock.recv(4096)
                    assert chunk
                    for raw in dec.feed(chunk):
                        got.append(decode_frame(raw))
                assert got[0]["status"] == "ok" and got[0]["result"] == {"echo": {"n": 1}}
                assert got[1]["status"] == "ok" and got[1]["result"] == {"echo": {"n": 2}}

            # 2. Oversized request rejected with REQUEST_TOO_LARGE
            with socket.create_connection((host, port), timeout=3.0) as sock:
                sock.settimeout(3.0)
                sock.sendall(b"{" + b"a" * 600 + b"}\x00")
                data = sock.recv(4096)
                resp = decode_frame(data.split(b"\x00", 1)[0])
                assert resp["status"] == "error"
                assert resp["error_code"] == ERROR_REQUEST_TOO_LARGE

            # 3. Idle client with incomplete frame receives TIMEOUT error
            with socket.create_connection((host, port), timeout=3.0) as sock:
                sock.settimeout(3.0)
                sock.sendall(b'{"type":"ping"')  # no NUL terminator
                data = sock.recv(4096)
                resp = decode_frame(data.split(b"\x00", 1)[0])
                assert resp["status"] == "error"
                assert resp["error_code"] == ERROR_TIMEOUT
        finally:
            stop_evt.set()
            thread.join(timeout=3.0)
            server.stop()

    def test_auth_failed_disconnects_immediately(self) -> None:
        executed: list[int] = []
        reg = CommandRegistry()
        reg.register("record", lambda p: executed.append(p["n"]) or {"ok": True})
        token = "bridge-secret-01"
        server = BridgeServer(
            dispatcher=lambda req: handle_request(req, reg),
            auth_token=token,
        )
        host, port = server.start("127.0.0.1", 0)
        stop_evt, thread = self._run_server_in_thread(server)

        try:
            # Send unsigned bad frame followed by a valid signed frame on same TCP stream:
            # server MUST reject first with AUTH_FAILED and close BEFORE executing second!
            bad_frame = encode_frame({"type": "command", "command": "record", "params": {"n": 1}})
            good_frame = encode_frame(
                sign_request(
                    {"type": "command", "command": "record", "params": {"n": 2}},
                    token,
                )
            )
            with socket.create_connection((host, port), timeout=3.0) as sock:
                sock.settimeout(3.0)
                sock.sendall(bad_frame + good_frame)
                buf = b""
                while True:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
                resp = decode_frame(buf.split(b"\x00", 1)[0])
                assert resp["status"] == "error"
                assert resp["error_code"] == ERROR_AUTH_FAILED
            time.sleep(0.05)
            assert executed == []

            # Valid signed frame on fresh connection succeeds
            with socket.create_connection((host, port), timeout=3.0) as sock:
                sock.settimeout(3.0)
                sock.sendall(good_frame)
                data = sock.recv(4096)
                resp = decode_frame(data.split(b"\x00", 1)[0])
                assert resp["status"] == "ok"
                assert executed == [2]
        finally:
            stop_evt.set()
            thread.join(timeout=3.0)
            server.stop()

    def test_slow_command_refreshes_read_deadline_and_900k_drains_in_interactive_ticks(self) -> None:
        def _slow_handler(p: dict[str, Any]) -> dict[str, Any]:
            if p.get("sleep"):
                time.sleep(float(p["sleep"]))
            return {"size": len(str(p.get("blob", "")))}

        reg = CommandRegistry()
        reg.register("work", _slow_handler)
        server = BridgeServer(
            dispatcher=lambda req: handle_request(req, reg),
            client_read_timeout=0.15,
        )
        host, port = server.start("127.0.0.1", 0)
        try:
            # 1. Synchronous slow command (> client_read_timeout) must NOT drop connection
            with socket.create_connection((host, port), timeout=3.0) as sock:
                sock.settimeout(3.0)
                f1 = encode_frame({"type": "command", "command": "work", "params": {"sleep": 0.25}})
                sock.sendall(f1)
                # Tick 1 accepts client; tick 2 executes the 0.25s (>0.15s) command.
                # Without post-execution read_deadline refresh, step 4 of tick 2 drops the client!
                server.poll_once(timeout=0.05)
                server.poll_once(timeout=0.05)
                assert server.client_count == 1, "Slow command should NOT drop the client connection"
                raw1 = sock.recv(4096)
                r1 = decode_frame(raw1.split(b"\x00", 1)[0])
                assert r1["status"] == "ok"

                # Second request on the SAME socket MUST still succeed!
                f2 = encode_frame({"type": "command", "command": "work", "params": {"blob": "ok"}})
                sock.sendall(f2)
                server.poll_once(timeout=0.05)
                raw2 = sock.recv(4096)
                r2 = decode_frame(raw2.split(b"\x00", 1)[0])
                assert r2["status"] == "ok" and r2["result"] == {"size": 2}

            # 2. 900 KiB valid frame drains in a single/few interactive poll_once(0.0) ticks!
            big_blob = "A" * 900_000
            big_frame = encode_frame({"type": "command", "command": "work", "params": {"blob": big_blob}})
            with socket.create_connection((host, port), timeout=5.0) as sock:
                sock.settimeout(5.0)
                sender = threading.Thread(target=sock.sendall, args=(big_frame,), daemon=True)
                sender.start()
                ticks = 0
                got_buf = bytearray()
                while b"\x00" not in got_buf and ticks < 40:
                    server.poll_once(timeout=0.01)
                    ticks += 1
                    sock.setblocking(False)
                    try:
                        chunk = sock.recv(65536)
                        if chunk:
                            got_buf.extend(chunk)
                    except BlockingIOError:
                        pass
                    finally:
                        sock.setblocking(True)
                sender.join(timeout=3.0)
                assert b"\x00" in got_buf
                resp = decode_frame(bytes(got_buf).split(b"\x00", 1)[0])
                assert resp["status"] == "ok"
                assert resp["result"] == {"size": 900_000}
                assert ticks < 20, f"Expected fast interactive drain, took {ticks} ticks"
        finally:
            server.stop()


def _recv_one_frame(sock: socket.socket, timeout: float = 3.0) -> dict[str, Any]:
    """Read and decode exactly one NUL-delimited JSON frame from `sock`."""
    sock.settimeout(timeout)
    dec = FrameDecoder()
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise TimeoutError("Timed out waiting for NUL-delimited response frame")
        sock.settimeout(remaining)
        chunk = sock.recv(65536)
        if not chunk:
            raise EOFError("Peer closed socket before sending a complete frame")
        frames = dec.feed(chunk)
        if frames:
            return decode_frame(frames[0])


class TestBridgeServerMultiClientDeadlines:
    """Deterministic unit coverage for multi-client active-server-time deadline accounting."""

    @staticmethod
    def _make_dispatcher() -> Any:
        def _dispatch(req: dict[str, Any]) -> dict[str, Any]:
            if req.get("type") == "ping":
                return ok_response({"pong": True})
            cmd = req.get("command")
            params = req.get("params") or {}
            if cmd == "slow":
                time.sleep(float(params.get("duration", 0.35)))
                return ok_response({"slow": True})
            if cmd == "big":
                size = int(params.get("size", 256_000))
                return ok_response({"blob": "X" * size})
            return ok_response({"cmd": cmd})

        return _dispatch

    def test_fresh_and_persistent_peers_and_fragmented_client_survive_slow_command(self) -> None:
        server = BridgeServer(
            dispatcher=self._make_dispatcher(),
            client_read_timeout=0.25,
            write_drain_timeout=0.50,
        )
        host, port = server.start("127.0.0.1", 0)
        stop_evt = threading.Event()

        def _poll_loop() -> None:
            while not stop_evt.is_set() and server.is_running():
                server.poll_once(timeout=0.01)

        thread = threading.Thread(target=_poll_loop, daemon=True)
        thread.start()
        try:
            with (
                socket.create_connection((host, port), timeout=3.0) as sock_a,
                socket.create_connection((host, port), timeout=3.0) as sock_b1,
                socket.create_connection((host, port), timeout=3.0) as sock_b2,
                socket.create_connection((host, port), timeout=3.0) as sock_b3,
            ):
                # Persistent B2 completes 1st ping -> requests_handled == 1
                sock_b2.sendall(encode_frame({"type": "ping"}))
                r_b2_init = _recv_one_frame(sock_b2, timeout=3.0)
                assert r_b2_init["status"] == "ok" and r_b2_init["result"]["pong"] is True

                # Fragmented B3 sends partial frame without NUL
                sock_b3.sendall(b'{"type":"pi')
                time.sleep(0.05)

                # Client A runs slow command (0.45s > client_read_timeout 0.25s)
                sock_a.sendall(
                    encode_frame(
                        {"type": "command", "command": "slow", "params": {"duration": 0.45}}
                    )
                )
                time.sleep(0.05)

                # While A is executing synchronously, fresh B1 and persistent B2 send ping,
                # and fresh B4 connects mid-sleep and sends ping.
                sock_b1.sendall(encode_frame({"type": "ping"}))
                sock_b2.sendall(encode_frame({"type": "ping"}))
                with socket.create_connection((host, port), timeout=3.0) as sock_b4:
                    sock_b4.sendall(encode_frame({"type": "ping"}))

                    resp_a = _recv_one_frame(sock_a, timeout=5.0)
                    assert resp_a["status"] == "ok"
                    assert resp_a["result"] == {"slow": True}

                    resp_b1 = _recv_one_frame(sock_b1, timeout=3.0)
                    assert resp_b1["status"] == "ok"
                    assert resp_b1["result"]["pong"] is True

                    resp_b2 = _recv_one_frame(sock_b2, timeout=3.0)
                    assert resp_b2["status"] == "ok"
                    assert resp_b2["result"]["pong"] is True

                    # Finish fragmented B3 after A completed
                    sock_b3.sendall(b'ng"}\x00')
                    resp_b3 = _recv_one_frame(sock_b3, timeout=3.0)
                    assert resp_b3["status"] == "ok"
                    assert resp_b3["result"]["pong"] is True

                    resp_b4 = _recv_one_frame(sock_b4, timeout=3.0)
                    assert resp_b4["status"] == "ok"
                    assert resp_b4["result"]["pong"] is True
        finally:
            stop_evt.set()
            thread.join(timeout=3.0)
            server.stop()

    def test_same_select_batch_slow_client_preserves_peer_read_and_partial_frame(self) -> None:
        server = BridgeServer(
            dispatcher=self._make_dispatcher(),
            client_read_timeout=0.20,
        )
        host, port = server.start("127.0.0.1", 0)
        try:
            with (
                socket.create_connection((host, port), timeout=3.0) as sock_a,
                socket.create_connection((host, port), timeout=3.0) as sock_b_fast,
                socket.create_connection((host, port), timeout=3.0) as sock_b_partial,
            ):
                # Accept all 3 initial sockets
                for _ in range(5):
                    server.poll_once(timeout=0.02)
                    if server.client_count == 3:
                        break
                assert server.client_count == 3

                # Queue slow A, fast B, partial B, AND new connection C all before one poll_once
                sock_a.sendall(
                    encode_frame(
                        {"type": "command", "command": "slow", "params": {"duration": 0.35}}
                    )
                )
                sock_b_fast.sendall(encode_frame({"type": "ping"}))
                sock_b_partial.sendall(b'{"type":"pi')
                with socket.create_connection((host, port), timeout=3.0) as sock_c:
                    time.sleep(0.03)
                    server.poll_once(timeout=0.05)

                    resp_a = _recv_one_frame(sock_a, timeout=3.0)
                    resp_bf = _recv_one_frame(sock_b_fast, timeout=3.0)
                    assert resp_a["status"] == "ok" and resp_a["result"] == {"slow": True}
                    assert resp_bf["status"] == "ok" and resp_bf["result"]["pong"] is True
                    assert server.client_count == 4

                    # Finish B_partial and send ping on C
                    sock_b_partial.sendall(b'ng"}\x00')
                    sock_c.sendall(encode_frame({"type": "ping"}))
                    time.sleep(0.02)
                    server.poll_once(timeout=0.05)

                    resp_bp = _recv_one_frame(sock_b_partial, timeout=3.0)
                    resp_c = _recv_one_frame(sock_c, timeout=3.0)
                    assert resp_bp["status"] == "ok" and resp_bp["result"]["pong"] is True
                    assert resp_c["status"] == "ok" and resp_c["result"]["pong"] is True
        finally:
            server.stop()

    def test_peer_and_self_partial_write_drain_survive_slow_command_and_pipelined_slow_frames(
        self,
    ) -> None:
        server = BridgeServer(
            dispatcher=self._make_dispatcher(),
            client_read_timeout=0.20,
            write_drain_timeout=0.22,
        )
        host, port = server.start("127.0.0.1", 0)
        try:
            # Part 1: Peer B has partially drained out_queue while A runs slow (> write_drain_timeout)
            sock_b = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock_b.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
            sock_b.settimeout(3.0)
            sock_b.connect((host, port))
            sock_a = socket.create_connection((host, port), timeout=3.0)
            try:
                for _ in range(5):
                    server.poll_once(timeout=0.02)
                    if server.client_count == 2:
                        break
                assert server.client_count == 2

                # Clamp accepted server-side send buffer for deterministic backpressure
                for conn in server._clients:
                    conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)

                sock_b.sendall(
                    encode_frame({"type": "command", "command": "big", "params": {"size": 256_000}})
                )
                time.sleep(0.02)
                server.poll_once(timeout=0.05)

                queued_clients = [st for st in server._clients.values() if st.out_queue]
                assert len(queued_clients) == 1, "Expected deterministic partial-write backlog on B"

                # A executes slow command exceeding write_drain_timeout (0.32s > 0.22s)
                sock_a.sendall(
                    encode_frame(
                        {"type": "command", "command": "slow", "params": {"duration": 0.32}}
                    )
                )
                time.sleep(0.02)
                server.poll_once(timeout=0.05)

                assert server.client_count == 2, "Peer B with out_queue must NOT be dropped"
                resp_a = _recv_one_frame(sock_a, timeout=3.0)
                assert resp_a["status"] == "ok" and resp_a["result"] == {"slow": True}

                # Drain B's full 256_000-byte response while pumping poll_once
                dec_b = FrameDecoder()
                frames_b: list[bytes] = []
                sock_b.setblocking(False)
                t_end = time.monotonic() + 5.0
                while not frames_b and time.monotonic() < t_end:
                    server.poll_once(timeout=0.01)
                    try:
                        chunk = sock_b.recv(65536)
                        if chunk:
                            frames_b.extend(dec_b.feed(chunk))
                    except BlockingIOError:
                        pass
                sock_b.setblocking(True)
                assert len(frames_b) == 1
                resp_b = decode_frame(frames_b[0])
                assert resp_b["status"] == "ok"
                assert len(resp_b["result"]["blob"]) == 256_000

                # Case (j): B remains alive after slow drain finishes and handles follow-up ping
                assert server.client_count == 2
                sock_b.sendall(encode_frame({"type": "ping"}))
                time.sleep(0.02)
                server.poll_once(timeout=0.05)
                resp_b_ping = _recv_one_frame(sock_b, timeout=3.0)
                assert resp_b_ping["status"] == "ok" and resp_b_ping["result"]["pong"] is True
            finally:
                sock_b.close()
                sock_a.close()
            for _ in range(4):
                server.poll_once(timeout=0.01)

            # Part 2: Self pre-existing out_queue + pipelined slow frames (Case g)
            sock_a2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock_a2.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
            sock_a2.settimeout(3.0)
            sock_a2.connect((host, port))
            sock_b2 = socket.create_connection((host, port), timeout=3.0)
            try:
                for _ in range(5):
                    server.poll_once(timeout=0.02)
                    if server.client_count == 2:
                        break
                assert server.client_count == 2
                for conn in server._clients:
                    conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)

                pipelined = (
                    encode_frame({"type": "command", "command": "big", "params": {"size": 256_000}})
                    + encode_frame(
                        {"type": "command", "command": "slow", "params": {"duration": 0.30}}
                    )
                    + encode_frame(
                        {"type": "command", "command": "slow", "params": {"duration": 0.10}}
                    )
                )
                sock_a2.sendall(pipelined)
                time.sleep(0.02)
                server.poll_once(timeout=0.05)

                assert server.client_count == 2, "Pipelined slow frames must not drop A2 or peer B2"

                # Drain all 3 responses from A2
                dec_a2 = FrameDecoder()
                frames_a2: list[bytes] = []
                sock_a2.setblocking(False)
                t_end = time.monotonic() + 5.0
                while len(frames_a2) < 3 and time.monotonic() < t_end:
                    server.poll_once(timeout=0.01)
                    try:
                        chunk = sock_a2.recv(65536)
                        if chunk:
                            frames_a2.extend(dec_a2.feed(chunk))
                    except BlockingIOError:
                        pass
                sock_a2.setblocking(True)
                assert len(frames_a2) == 3
                r0, r1, r2 = (decode_frame(f) for f in frames_a2[:3])
                assert r0["status"] == "ok" and len(r0["result"]["blob"]) == 256_000
                assert r1["status"] == "ok" and r1["result"] == {"slow": True}
                assert r2["status"] == "ok" and r2["result"] == {"slow": True}

                # Peer B2 survived cumulative ~0.40s (> 0.20s read timeout)
                sock_b2.sendall(encode_frame({"type": "ping"}))
                time.sleep(0.02)
                server.poll_once(timeout=0.05)
                resp_b2 = _recv_one_frame(sock_b2, timeout=3.0)
                assert resp_b2["status"] == "ok" and resp_b2["result"]["pong"] is True
            finally:
                sock_a2.close()
                sock_b2.close()
        finally:
            server.stop()

    def test_genuinely_stalled_read_and_write_clients_still_expire_accurately(self) -> None:
        server = BridgeServer(
            dispatcher=self._make_dispatcher(),
            client_read_timeout=0.22,
            write_drain_timeout=0.22,
        )
        host, port = server.start("127.0.0.1", 0)
        stop_evt = threading.Event()

        def _poll_loop() -> None:
            while not stop_evt.is_set() and server.is_running():
                server.poll_once(timeout=0.01)

        thread = threading.Thread(target=_poll_loop, daemon=True)
        thread.start()
        try:
            with (
                socket.create_connection((host, port), timeout=3.0) as sock_c1,
                socket.create_connection((host, port), timeout=3.0) as sock_c2,
                socket.create_connection((host, port), timeout=3.0) as sock_c3,
                socket.create_connection((host, port), timeout=3.0) as sock_h,
            ):
                t0 = time.monotonic()
                # C2 sends incomplete frame; C3 completes 1 ping then goes idle
                sock_c2.sendall(b'{"type":"pi')
                sock_c3.sendall(encode_frame({"type": "ping"}))
                assert _recv_one_frame(sock_c3, timeout=3.0)["status"] == "ok"

                # Healthy peer H sends 5 fast pings spaced 30ms apart (must NOT reset stalled deadlines)
                for _ in range(5):
                    sock_h.sendall(encode_frame({"type": "ping"}))
                    assert _recv_one_frame(sock_h, timeout=3.0)["status"] == "ok"
                    time.sleep(0.03)

                r_c1 = _recv_one_frame(sock_c1, timeout=1.5)
                r_c2 = _recv_one_frame(sock_c2, timeout=1.5)
                elapsed_read = time.monotonic() - t0
                assert r_c1["status"] == "error" and r_c1["error_code"] == ERROR_TIMEOUT
                assert r_c2["status"] == "error" and r_c2["error_code"] == ERROR_TIMEOUT
                assert 0.18 <= elapsed_read <= 1.2

                # Persistent idle C3 should be dropped cleanly (EOF on recv)
                sock_c3.settimeout(1.5)
                assert sock_c3.recv(4096) == b""
                elapsed_c3 = time.monotonic() - t0
                assert 0.18 <= elapsed_c3 <= 1.2

            # Stalled write-drain receiver C4 (never reads big response)
            stop_evt.set()
            thread.join(timeout=3.0)
            for _ in range(4):
                server.poll_once(timeout=0.01)

            sock_c4 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock_c4.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
            sock_c4.settimeout(3.0)
            sock_c4.connect((host, port))
            try:
                for _ in range(5):
                    server.poll_once(timeout=0.02)
                    if server.client_count == 1:
                        break
                assert server.client_count == 1
                for conn in server._clients:
                    conn.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)

                sock_c4.sendall(
                    encode_frame({"type": "command", "command": "big", "params": {"size": 256_000}})
                )
                time.sleep(0.02)
                server.poll_once(timeout=0.05)
                assert any(st.out_queue for st in server._clients.values())

                t_drain_start = time.monotonic()
                while server.client_count > 0 and (time.monotonic() - t_drain_start) < 1.5:
                    server.poll_once(timeout=0.02)
                elapsed_drain = time.monotonic() - t_drain_start
                assert server.client_count == 0
                assert 0.18 <= elapsed_drain <= 1.2
            finally:
                sock_c4.close()
        finally:
            stop_evt.set()
            if thread.is_alive():
                thread.join(timeout=3.0)
            server.stop()

    def test_interactive_bridge_driver_inherits_multi_client_deadline_shift(self) -> None:
        from blender_addon.execute_interactive import InteractiveBridgeDriver

        server = BridgeServer(
            dispatcher=self._make_dispatcher(),
            client_read_timeout=0.20,
        )
        host, port = server.start("127.0.0.1", 0)
        drv = InteractiveBridgeDriver(
            server,
            active_interval=0.05,
            idle_interval=1.0,
            idle_delay=5.0,
        )
        try:
            with (
                socket.create_connection((host, port), timeout=3.0) as sock_a,
                socket.create_connection((host, port), timeout=3.0) as sock_b,
            ):
                time.sleep(0.02)
                drv.tick()
                assert server.client_count == 2

                sock_a.sendall(
                    encode_frame(
                        {"type": "command", "command": "slow", "params": {"duration": 0.32}}
                    )
                )
                time.sleep(0.02)
                interval = drv.tick()
                assert interval == 0.05
                resp_a = _recv_one_frame(sock_a, timeout=3.0)
                assert resp_a["status"] == "ok" and resp_a["result"] == {"slow": True}
                assert server.client_count == 2

                sock_b.sendall(encode_frame({"type": "ping"}))
                time.sleep(0.02)
                drv.tick()
                resp_b = _recv_one_frame(sock_b, timeout=3.0)
                assert resp_b["status"] == "ok" and resp_b["result"]["pong"] is True
        finally:
            server.stop()

    def test_bridge_client_monotonic_deadline_validation_and_no_post_send_retry(self) -> None:
        from mcp_server.bridge_client import (
            BlenderBridgeClient,
            BridgeConnectionError,
            BridgeTimeoutError,
        )

        # 1. Reject zero, negative, and NaN/Inf timeouts cleanly
        bad_client = BlenderBridgeClient("127.0.0.1", 9, max_retries=0)
        for bad_timeout in (0.0, -1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                bad_client.send_request({"type": "ping"}, timeout_sec=bad_timeout)

        # 2. Enforce monotonic total deadline across slow-trickle chunks
        trickle_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        trickle_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        trickle_srv.bind(("127.0.0.1", 0))
        trickle_srv.listen(4)
        t_host, t_port = trickle_srv.getsockname()

        def _trickle_accept() -> None:
            try:
                conn, _ = trickle_srv.accept()
                with conn:
                    conn.recv(4096)
                    # Drip 1 byte every 50ms (each recv finishes < 0.25s, total exceeds 0.25s)
                    for _ in range(20):
                        time.sleep(0.05)
                        conn.sendall(b" ")
            except OSError:
                pass

        t_th = threading.Thread(target=_trickle_accept, daemon=True)
        t_th.start()
        try:
            client = BlenderBridgeClient(t_host, t_port, max_retries=0)
            t0 = time.monotonic()
            with pytest.raises(BridgeTimeoutError):
                client.send_request({"type": "ping"}, timeout_sec=0.25)
            elapsed = time.monotonic() - t0
            assert 0.20 <= elapsed <= 0.70
        finally:
            trickle_srv.close()
            t_th.join(timeout=2.0)

        # 3. Post-send ConnectionResetError must NOT retry a non-idempotent command
        import struct

        rst_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        rst_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        rst_srv.bind(("127.0.0.1", 0))
        rst_srv.listen(4)
        r_host, r_port = rst_srv.getsockname()
        accept_count = 0

        def _rst_accept() -> None:
            nonlocal accept_count
            rst_srv.settimeout(1.0)
            while True:
                try:
                    conn, _ = rst_srv.accept()
                except OSError:
                    break
                accept_count += 1
                try:
                    conn.recv(4096)
                    # Force immediate TCP RST (SO_LINGER l_onoff=1, l_linger=0)
                    conn.setsockopt(
                        socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
                    )
                except OSError:
                    pass
                finally:
                    conn.close()

        r_th = threading.Thread(target=_rst_accept, daemon=True)
        r_th.start()
        try:
            client = BlenderBridgeClient(r_host, r_port, max_retries=3, retry_backoff_sec=0.01)
            with pytest.raises(BridgeConnectionError):
                client.call_command("mutating_op", {"x": 1}, timeout_sec=2.0)
            assert accept_count == 1, f"Post-send RST must NOT retry (accepted {accept_count} times)"
        finally:
            rst_srv.close()
            r_th.join(timeout=2.0)


class TestIter2ProtocolSandboxAndOriginRegressions:
    def test_v12_allow_nan_and_empty_hmac_token_fail_closed(self) -> None:
        with pytest.raises(ValueError):
            encode_frame({"v": float("nan")}, strict_json=True)
        with pytest.raises(ValueError):
            encode_frame({"v": float("inf")}, strict_json=True)

        # Even a payload carrying a computed empty-key HMAC MUST fail closed when token == ""
        from blender_addon.protocol import compute_hmac

        payload: dict[str, Any] = {"type": "ping"}
        forged_hmac = compute_hmac(payload, "", "nonce1")
        forged = {**payload, "auth": {"nonce": "nonce1", "hmac": forged_hmac}}
        assert verify_request(forged, "") is False

    def test_v11_0600_default_enforced_in_load_auth_token_and_server_config(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from mcp_server.config import ServerConfig

        tok_file = tmp_path / "insecure.token"
        tok_file.write_text("my-secret-token\n", encoding="utf-8")
        os.chmod(tok_file, 0o644)

        # Default load_auth_token() rejects 0644
        with pytest.raises(PermissionError):
            load_auth_token(tok_file)

        # Explicit opt-out warns on stderr and returns token
        assert load_auth_token(tok_file, require_mode_0600=False) == "my-secret-token"
        assert "0o644" in capsys.readouterr().err

        # ServerConfig.resolve_auth_token() also rejects 0644
        cfg = ServerConfig(auth_token_file=tok_file)
        with pytest.raises(PermissionError):
            cfg.resolve_auth_token()

        # Tightening to 0600 succeeds in both
        os.chmod(tok_file, 0o600)
        assert load_auth_token(tok_file) == "my-secret-token"
        assert cfg.resolve_auth_token() == "my-secret-token"

    def test_weak_sandbox_read_homefile_and_truthy_use_scripts(self) -> None:
        helper = TestWeakSandboxForLLM()
        bpy_mock, _recorded = helper._make_dynamic_bpy_mock()
        with WeakSandboxForLLM(bpy_module=bpy_mock):
            with pytest.raises(SandboxViolationError):
                bpy_mock.ops.wm.read_homefile(use_empty=True)
            with pytest.raises(SandboxViolationError):
                bpy_mock.ops.wm.open_mainfile(filepath="/tmp/x.blend", use_scripts=1)

        # Also verify direct wm stub fallback
        wm_stub = types.SimpleNamespace(
            quit_blender=lambda: None,
            read_factory_settings=lambda: None,
            read_factory_userpref=lambda: None,
            read_userpref=lambda: None,
            read_homefile=lambda **kw: None,
            open_mainfile=lambda **kw: None,
        )
        bpy_stub = types.SimpleNamespace(ops=types.SimpleNamespace(wm=wm_stub))
        with WeakSandboxForLLM(bpy_module=bpy_stub):
            with pytest.raises(SandboxViolationError):
                bpy_stub.ops.wm.read_homefile()
            with pytest.raises(SandboxViolationError):
                bpy_stub.ops.wm.open_mainfile(filepath="a.blend", use_scripts=1)

    def test_handle_request_and_bridge_server_survive_system_exit_and_base_exception(self) -> None:
        reg = CommandRegistry()
        for code, expected_code in (
            ("raise SystemExit", "SANDBOX_VIOLATION"),
            ("raise SystemExit(0)", "SANDBOX_VIOLATION"),
            ("raise KeyboardInterrupt", "SANDBOX_VIOLATION"),
            ("raise BaseException('fatal')", "EXECUTION_ERROR"),
        ):
            resp = handle_request({"type": "execute", "code": code}, reg)
            assert resp["status"] == "error"
            assert resp["error_code"] == expected_code

        # BridgeServer._process_frame defense-in-depth catches BaseException from dispatcher
        def _bad_dispatcher(_req: dict[str, Any]) -> dict[str, Any]:
            raise SystemExit(99)

        srv = BridgeServer(dispatcher=_bad_dispatcher)
        resp, _strict, _close = srv._process_frame(b'{"type":"ping"}')
        assert resp["status"] == "error"
        assert resp["error_code"] == "SANDBOX_VIOLATION"

    def test_origin_validation_empty_port_mixed_case_and_duplicates(self) -> None:
        import asyncio

        from mcp_server.server import OriginValidationMiddleware, is_allowed_origin

        # Reject empty-port trailing colon
        for bad in ("http://localhost:", "http://127.0.0.1:", "http://[::1]:", "http://localhost:08766"):
            assert is_allowed_origin(bad) is False, f"Should reject {bad!r}"

        # Accept valid mixed-case loopback & mixed-case extra_allowed
        for good in (
            "HTTP://LOCALHOST:8766",
            "HTTPS://127.0.0.1:8765",
            "Http://LocalHost",
            "HTTP://[::1]:8766",
        ):
            assert is_allowed_origin(good) is True, f"Should allow {good!r}"
        assert is_allowed_origin(
            "HTTPS://TRUSTED.EXAMPLE:8443",
            extra_allowed=frozenset({"https://trusted.example:8443"}),
        ) is True

        # Middleware rejects duplicate Origin headers and canonicalizes mixed-case valid Origin
        captured_headers: list[tuple[bytes, bytes]] = []

        async def _inner(scope: Any, _recv: Any, send: Any) -> None:
            captured_headers.clear()
            captured_headers.extend(scope["headers"])
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        mw = OriginValidationMiddleware(_inner, protected_paths=("/mcp",))

        async def _invoke(raw_headers: list[tuple[bytes, bytes]]) -> int:
            status_holder: list[int] = []

            async def _recv() -> dict[str, Any]:
                return {"type": "http.request", "body": b"", "more_body": False}

            async def _send(msg: dict[str, Any]) -> None:
                if msg["type"] == "http.response.start":
                    status_holder.append(int(msg["status"]))

            scope = {"type": "http", "method": "POST", "path": "/mcp", "headers": raw_headers}
            await mw(scope, _recv, _send)
            return status_holder[0]

        async def _run() -> None:
            # Duplicate [valid, evil] -> 403
            st_dup1 = await _invoke(
                [(b"origin", b"http://localhost:8766"), (b"origin", b"https://evil.example")]
            )
            assert st_dup1 == 403
            # Duplicate [valid, valid] -> 403
            st_dup2 = await _invoke(
                [(b"origin", b"http://localhost:8766"), (b"origin", b"http://localhost:8766")]
            )
            assert st_dup2 == 403
            # Empty port -> 403
            st_empty = await _invoke([(b"origin", b"http://localhost:")])
            assert st_empty == 403
            # Mixed-case valid -> 200 and canonicalized to lowercase before reaching inner app
            st_mixed = await _invoke([(b"origin", b"HTTP://LOCALHOST:8766")])
            assert st_mixed == 200
            assert (b"origin", b"http://localhost:8766") in captured_headers

        asyncio.run(_run())

    def test_origin_canonicalization_rejects_empty_query_fragment_control_ws_and_allows_default_ports(
        self,
    ) -> None:
        import asyncio

        from mcp_server.config import ServerConfig
        from mcp_server.server import (
            OriginValidationMiddleware,
            _canonicalize_origin,
            create_mcp_server,
            is_allowed_origin,
        )

        bad_origins = (
            "http://localhost:8766?",
            "http://localhost:8766#",
            "http://localhost:8766?#",
            "http://[::1]:8766?",
            "http://[::1]:8766#",
            "http://[::1]?",
            "http://[::1]#",
            "http://localhost:8766/",
            "http://localhost:",
            "http://127.0.0.1:",
            "http://[::1]:",
            "http://localhost:080",
            "http://localhost:08766",
            "http://loc\talhost:8766",
            "http://localhost:87\t66",
            "http://localhost\n:8766",
            "http://localhost\r:8766",
            " http://localhost:8766",
            "http://localhost:8766 ",
            " http://localhost:8766 ",
        )
        for bad in bad_origins:
            assert _canonicalize_origin(bad) is None, f"Should fail canonicalize: {bad!r}"
            assert is_allowed_origin(bad) is False, f"Should reject: {bad!r}"

        good_origins = (
            ("http://localhost", "http://localhost"),
            ("https://localhost", "https://localhost"),
            ("http://localhost:80", "http://localhost:80"),
            ("https://localhost:443", "https://localhost:443"),
            ("http://[::1]", "http://[::1]"),
            ("HTTP://[::1]", "http://[::1]"),
            ("HTTP://LOCALHOST:8766", "http://localhost:8766"),
            ("Http://127.0.0.1:8765", "http://127.0.0.1:8765"),
            ("HTTP://[::1]:8766", "http://[::1]:8766"),
        )
        for raw, expected in good_origins:
            assert _canonicalize_origin(raw) == expected, f"Unexpected canonical for {raw!r}"
            assert is_allowed_origin(raw) is True, f"Should allow: {raw!r}"

        # Wildcard ':*' alignment in extra_allowed
        assert is_allowed_origin(
            "https://trusted.example:8443",
            extra_allowed=frozenset({"https://trusted.example:*"}),
        ) is True
        assert is_allowed_origin(
            "https://trusted.example:8443.evil.com",
            extra_allowed=frozenset({"https://trusted.example:*"}),
        ) is False
        assert is_allowed_origin(
            "https://trusted.example",
            extra_allowed=frozenset({"https://trusted.example:*"}),
        ) is False

        # ASGI middleware end-to-end check
        captured_headers: list[tuple[bytes, bytes]] = []

        async def _inner(scope: Any, _recv: Any, send: Any) -> None:
            captured_headers.clear()
            captured_headers.extend(scope["headers"])
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        mw = OriginValidationMiddleware(_inner, protected_paths=("/mcp",))

        async def _invoke(origin_bytes: bytes) -> int:
            status_holder: list[int] = []

            async def _recv() -> dict[str, Any]:
                return {"type": "http.request", "body": b"", "more_body": False}

            async def _send(msg: dict[str, Any]) -> None:
                if msg["type"] == "http.response.start":
                    status_holder.append(int(msg["status"]))

            scope = {
                "type": "http",
                "method": "POST",
                "path": "/mcp",
                "headers": [(b"origin", origin_bytes)],
            }
            await mw(scope, _recv, _send)
            return status_holder[0]

        async def _run() -> None:
            for bad_b in (
                b"http://localhost:8766?",
                b"http://localhost:8766#",
                b" http://localhost:8766 ",
                b"http://loc\talhost:8766",
            ):
                assert await _invoke(bad_b) == 403
            assert await _invoke(b"HTTP://[::1]") == 200
            assert (b"origin", b"http://[::1]") in captured_headers

            # Finite numeric guards on direct Python call_tool_direct()
            app = create_mcp_server(ServerConfig(blender_host="127.0.0.1", blender_port=1))
            r_nan_lens = await app.call_tool_direct("set_camera_view", {"lens_mm": float("nan")})
            assert r_nan_lens["isError"] is True
            r_inf_fstop = await app.call_tool_direct(
                "set_camera_view", {"dof_fstop": float("inf")}
            )
            assert r_inf_fstop["isError"] is True
            r_nan_to = await app.call_tool_direct(
                "execute_blender_code", {"code": "x = 1", "timeout_sec": float("nan")}
            )
            assert r_nan_to["isError"] is True

        asyncio.run(_run())

    def test_weak_sandbox_blocks_revert_and_recover_wm_operators(self) -> None:
        helper = TestWeakSandboxForLLM()
        bpy_mock, _recorded = helper._make_dynamic_bpy_mock()
        with WeakSandboxForLLM(bpy_module=bpy_mock):
            with pytest.raises(SandboxViolationError):
                bpy_mock.ops.wm.revert_mainfile(use_scripts=True)
            with pytest.raises(SandboxViolationError):
                bpy_mock.ops.wm.recover_last_session(use_scripts=True)
            with pytest.raises(SandboxViolationError):
                bpy_mock.ops.wm.recover_auto_save(filepath="/tmp/a.blend", use_scripts=True)

        wm_stub = types.SimpleNamespace(
            quit_blender=lambda: None,
            read_factory_settings=lambda: None,
            read_factory_userpref=lambda: None,
            read_userpref=lambda: None,
            read_homefile=lambda **kw: None,
            revert_mainfile=lambda **kw: None,
            recover_last_session=lambda **kw: None,
            recover_auto_save=lambda **kw: None,
            open_mainfile=lambda **kw: None,
        )
        bpy_stub = types.SimpleNamespace(ops=types.SimpleNamespace(wm=wm_stub))
        with WeakSandboxForLLM(bpy_module=bpy_stub):
            with pytest.raises(SandboxViolationError):
                bpy_stub.ops.wm.revert_mainfile(use_scripts=True)
            with pytest.raises(SandboxViolationError):
                bpy_stub.ops.wm.recover_last_session(use_scripts=True)
            with pytest.raises(SandboxViolationError):
                bpy_stub.ops.wm.recover_auto_save(filepath="/tmp/a.blend", use_scripts=True)


