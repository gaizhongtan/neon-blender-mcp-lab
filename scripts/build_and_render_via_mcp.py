#!/usr/bin/env python3
"""End-to-end live MCP driver: builds the 4-station dark lab, exports .blend/.glb,
renders all 9 HD Cycles CPU hero stills, renders all 715 3D film frames via MCP,
synthesizes S20 end card + 48 kHz stereo audio, and muxes the 35.0s MP4 via ffmpeg.

Usage examples:
    .venv/bin/python scripts/build_and_render_via_mcp.py --all
    .venv/bin/python scripts/build_and_render_via_mcp.py --stills-only
    .venv/bin/python scripts/build_and_render_via_mcp.py --stills-only --shots S02,S04,S08
    .venv/bin/python scripts/build_and_render_via_mcp.py --film-only
    .venv/bin/python scripts/build_and_render_via_mcp.py --film-only --frames-dir _m3_frames --frame-start 0 --frame-end 119 --no-mux
    .venv/bin/python scripts/build_and_render_via_mcp.py --mux-only --frames-dir _m3_frames --cleanup-frames-dir
    .venv/bin/python scripts/build_and_render_via_mcp.py --profile 1080p-cycles --all
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mcp import Client, StdioServerParameters  # noqa: E402

from scene_builder.animation import (  # noqa: E402
    END_CARD_START_FRAME,
    FILM_3D_END_FRAME,
    FPS,
    FRAME_END,
    FRAME_START,
    HERO_STILL_SPECS,
)
from scene_builder.audio_synth import DURATION_SEC, SAMPLE_RATE, write_soundtrack_wav  # noqa: E402
from scene_builder.end_card import (  # noqa: E402
    END_CARD_HERO_FRAME,
    render_end_card_sequence,
    save_end_card_png,
)

PROFILES: dict[str, dict[str, Any]] = {
    "balanced": {
        "hero_width": 1280,
        "hero_height": 720,
        "hero_samples": 32,
        "film_width": 640,
        "film_height": 360,
        "film_samples": 2,
        "film_step": 1,
        "film_frame_end": FILM_3D_END_FRAME,
        "end_card_end": FRAME_END,
        "crf": 18,
    },
    "1080p-cycles": {
        "hero_width": 1920,
        "hero_height": 1080,
        "hero_samples": 96,
        "film_width": 1920,
        "film_height": 1080,
        "film_samples": 48,
        "film_step": 1,
        "film_frame_end": FILM_3D_END_FRAME,
        "end_card_end": FRAME_END,
        "crf": 16,
    },
    "fast-smoke": {
        "hero_width": 640,
        "hero_height": 360,
        "hero_samples": 8,
        "film_width": 320,
        "film_height": 180,
        "film_samples": 2,
        "film_step": 1,
        "film_frame_end": 5,
        "end_card_end": END_CARD_START_FRAME + 3,
        "crf": 22,
    },
}

_ACTIVE_DAEMON_PROC: subprocess.Popen[bytes] | None = None


def _utc_ts() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    print(f"[{_utc_ts()}] {msg}", flush=True)


def _resolve_blender_bin(explicit: str | None) -> str:
    if explicit:
        return explicit
    env_b = os.environ.get("BLENDER_BIN")
    if env_b and os.path.isfile(env_b):
        return env_b
    which_b = shutil.which("blender")
    if which_b:
        return which_b
    return "/usr/local/bin/blender"


def _spawn_ephemeral_blender_daemon(
    blender_bin: str,
    ready_file: Path,
    artifacts_dir: Path,
    startup_timeout: float = 45.0,
) -> tuple[subprocess.Popen[bytes], int]:
    """Spawn headless Blender 5.2 daemon on ephemeral loopback 127.0.0.1:0 with stdin=DEVNULL."""
    daemon_script = REPO_ROOT / "blender_addon" / "headless_daemon.py"
    cmd = [
        blender_bin,
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--python",
        str(daemon_script),
        "--",
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--ready-file",
        str(ready_file),
    ]
    env = dict(os.environ)
    env["BLENDER_MCP_REPO_ROOT"] = str(REPO_ROOT)
    env["BLENDER_MCP_ARTIFACTS_DIR"] = str(artifacts_dir)
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(REPO_ROOT)
    )

    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    deadline = time.monotonic() + startup_timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out_b, err_b = proc.communicate(timeout=5)
            raise RuntimeError(
                f"Headless Blender daemon exited early (rc={proc.returncode}):\n"
                f"STDOUT:\n{out_b.decode('utf-8', errors='replace')[-2000:]}\n"
                f"STDERR:\n{err_b.decode('utf-8', errors='replace')[-2000:]}"
            )
        if ready_file.is_file():
            try:
                raw = ready_file.read_text(encoding="utf-8").strip()
                if raw:
                    info = json.loads(raw)
                    port = int(info["port"])
                    if port > 0:
                        return proc, port
            except (json.JSONDecodeError, KeyError, ValueError, OSError):
                pass
        time.sleep(0.15)

    _terminate_process(proc)
    raise TimeoutError(f"Timed out waiting {startup_timeout:.0f}s for Blender daemon ready file")


def _terminate_process(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=10.0)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=5.0)
            except Exception:
                pass
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass


def _install_signal_cleanup() -> None:
    def _handler(signum: int, _frame: Any) -> None:
        _terminate_process(_ACTIVE_DAEMON_PROC)
        raise SystemExit(128 + signum)

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _handler)
        except Exception:
            pass


def _parse_tool_result(tool_name: str, res: Any) -> dict[str, Any]:
    if getattr(res, "is_error", False) or getattr(res, "isError", False):
        texts = [
            getattr(item, "text", str(item))
            for item in (getattr(res, "content", None) or ())
        ]
        raise RuntimeError(f"MCP tool '{tool_name}' failed: {' | '.join(texts)}")

    structured = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)
    if isinstance(structured, dict):
        return structured

    for item in getattr(res, "content", None) or ():
        txt = getattr(item, "text", None)
        if isinstance(txt, str) and txt.strip():
            try:
                parsed = json.loads(txt)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
    return {}


async def _call_mcp(
    client: Client,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    *,
    timeout_sec: float = 600.0,
) -> dict[str, Any]:
    res = await client.call_tool(
        tool_name,
        arguments or {},
        read_timeout_seconds=timeout_sec,
    )
    return _parse_tool_result(tool_name, res)


def _mux_mp4_with_ffmpeg(
    frames_dir: Path,
    audio_wav: Path,
    output_mp4: Path,
    *,
    fps: int = FPS,
    crf: int = 18,
) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found on PATH")
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-thread_queue_size",
        "1024",
        "-framerate",
        str(int(fps)),
        "-start_number",
        "0",
        "-i",
        str(frames_dir / "frame_%04d.png"),
        "-thread_queue_size",
        "1024",
        "-channel_layout",
        "stereo",
        "-i",
        str(audio_wav),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(int(crf)),
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(int(fps)),
        "-c:a",
        "aac",
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        "2",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(output_mp4),
    ]
    _log(f"Muxing MP4 via ffmpeg -> {output_mp4}")
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"ffmpeg mux failed (rc={proc.returncode}):\n"
            f"{proc.stderr.decode('utf-8', errors='replace')}"
        )


def _resolve_frames_staging_dir(artifacts_dir: Path, frames_dir_arg: str) -> tuple[Path, str]:
    """Resolve a staging frames subdirectory strictly inside ``artifacts_dir``."""
    raw = Path(frames_dir_arg)
    if raw.is_absolute():
        resolved = raw.resolve()
        rel = resolved.relative_to(artifacts_dir.resolve())
        return resolved, rel.as_posix()
    resolved = (artifacts_dir / raw).resolve()
    rel = resolved.relative_to(artifacts_dir.resolve())
    return resolved, rel.as_posix()


def _finalize_end_card_and_mux(
    *,
    frames_dir: Path,
    artifacts_dir: Path,
    work_tmp: Path,
    fw: int,
    fh: int,
    f_step: int,
    total_3d: int,
    f_3d_end: int,
    ec_end: int,
    crf: int,
) -> dict[str, Any]:
    ec_frames = list(range(END_CARD_START_FRAME, ec_end + 1))
    _log(
        f"Rendering {len(ec_frames)} S20 end-card frames "
        f"({END_CARD_START_FRAME}..{ec_end}) at {fw}x{fh}..."
    )
    if f_step == 1 and f_3d_end == FILM_3D_END_FRAME:
        render_end_card_sequence(
            frames_dir,
            width=fw,
            height=fh,
            frame_start=END_CARD_START_FRAME,
            frame_end=ec_end,
            filename_pattern="frame_{frame:04d}.png",
        )
    else:
        base_idx = total_3d
        for offset, ec_f in enumerate(ec_frames):
            save_end_card_png(
                ec_f,
                frames_dir / f"frame_{base_idx + offset:04d}.png",
                width=fw,
                height=fh,
            )

    total_video_frames = total_3d + len(ec_frames)
    audio_dur = (
        DURATION_SEC
        if total_video_frames == (FRAME_END - FRAME_START + 1)
        else (total_video_frames / float(FPS))
    )
    audio_wav = work_tmp / "soundtrack_48k_stereo.wav"
    _log(f"Synthesizing {audio_dur:.2f}s 48 kHz stereo soundtrack...")
    audio_info = write_soundtrack_wav(
        audio_wav,
        duration_sec=audio_dur,
        sample_rate=SAMPLE_RATE,
    )
    _log(
        f"Audio synthesized: {audio_info['total_frames']} frames, "
        f"peak={audio_info['peak_abs']}, rms={audio_info['rms_dbfs']} dBFS"
    )

    output_mp4 = artifacts_dir / "gemini_elements_3d_reproduction.mp4"
    _mux_mp4_with_ffmpeg(frames_dir, audio_wav, output_mp4, fps=FPS, crf=crf)
    return {
        "output_path": str(output_mp4),
        "bytes": output_mp4.stat().st_size,
        "frames_3d": total_3d,
        "frames_end_card": len(ec_frames),
        "total_frames": total_video_frames,
        "width": fw,
        "height": fh,
        "audio": audio_info,
    }


async def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    global _ACTIVE_DAEMON_PROC
    _install_signal_cleanup()

    profile = dict(PROFILES[args.profile])
    if args.hero_width is not None:
        profile["hero_width"] = args.hero_width
    if args.hero_height is not None:
        profile["hero_height"] = args.hero_height
    if args.hero_samples is not None:
        profile["hero_samples"] = args.hero_samples
    if args.film_width is not None:
        profile["film_width"] = args.film_width
    if args.film_height is not None:
        profile["film_height"] = args.film_height
    if args.film_samples is not None:
        profile["film_samples"] = args.film_samples
    if args.film_step is not None:
        profile["film_step"] = args.film_step

    artifacts_dir = Path(args.output_dir).resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()

    # Fast path: --mux-only skips spawning Blender, renders S20 end card + audio + ffmpeg mux
    if args.mux_only:
        if not args.frames_dir:
            raise ValueError("--mux-only requires --frames-dir pointing to rendered 3D frames")
        frames_dir, _ = _resolve_frames_staging_dir(artifacts_dir, args.frames_dir)
        fw = int(profile["film_width"])
        fh = int(profile["film_height"])
        f_3d_end = int(profile["film_frame_end"])
        ec_end = int(profile["end_card_end"])
        expected_3d = f_3d_end - FRAME_START + 1
        missing = [
            f for f in range(FRAME_START, f_3d_end + 1)
            if not (frames_dir / f"frame_{f:04d}.png").is_file()
        ]
        if missing:
            raise RuntimeError(
                f"Cannot mux: missing {len(missing)} 3D frames in {frames_dir} "
                f"(first missing: {missing[:10]})"
            )
        with tempfile.TemporaryDirectory(prefix="m3_mux_audio_") as work_tmp_str:
            film_info = _finalize_end_card_and_mux(
                frames_dir=frames_dir,
                artifacts_dir=artifacts_dir,
                work_tmp=Path(work_tmp_str),
                fw=fw,
                fh=fh,
                f_step=1,
                total_3d=expected_3d,
                f_3d_end=f_3d_end,
                ec_end=ec_end,
                crf=int(profile["crf"]),
            )
        if args.cleanup_frames_dir:
            shutil.rmtree(frames_dir, ignore_errors=True)
            _log(f"Removed staging frames directory: {frames_dir}")
        elapsed = round(time.monotonic() - t_start, 2)
        _log(f"Mux-only completed cleanly in {elapsed:.1f}s -> {film_info['output_path']}")
        return {"film": film_info, "total_elapsed_sec": elapsed}

    do_scene = True
    do_stills = args.all or args.stills_only
    do_film = args.all or args.film_only
    if args.scene_only:
        do_stills = False
        do_film = False
    if not (args.all or args.stills_only or args.film_only or args.scene_only):
        do_stills = True
        do_film = True

    selected_shots: set[str] | None = None
    if args.shots:
        selected_shots = {s.strip().upper() for s in args.shots.split(",") if s.strip()}

    renders_dir = artifacts_dir / "renders"
    if do_stills:
        renders_dir.mkdir(parents=True, exist_ok=True)

    blender_bin = _resolve_blender_bin(args.blender_bin)
    summary: dict[str, Any] = {
        "profile": args.profile,
        "artifacts_dir": str(artifacts_dir),
        "blender_bin": blender_bin,
        "stills": [],
        "exports": {},
        "film": None,
    }

    with tempfile.TemporaryDirectory(prefix="m3_mcp_work_") as work_tmp_str:
        work_tmp = Path(work_tmp_str)
        ready_file = work_tmp / "daemon_ready.json"
        _log(f"Spawning ephemeral headless Blender daemon ({blender_bin}, 127.0.0.1:0)...")
        daemon_proc, port = _spawn_ephemeral_blender_daemon(
            blender_bin=blender_bin,
            ready_file=ready_file,
            artifacts_dir=artifacts_dir,
        )
        _ACTIVE_DAEMON_PROC = daemon_proc
        _log(f"Headless Blender daemon listening on 127.0.0.1:{port} (pid={daemon_proc.pid})")

        try:
            mcp_env = dict(os.environ)
            mcp_env.update(
                {
                    "BLENDER_MCP_HOST": "127.0.0.1",
                    "BLENDER_MCP_PORT": str(port),
                    "BLENDER_MCP_ARTIFACTS_DIR": str(artifacts_dir),
                    "BLENDER_MCP_SAFE_MODE": "1",
                    "BLENDER_MCP_TIMEOUT_SEC": "600",
                    "BLENDER_BIN": blender_bin,
                }
            )
            server_params = StdioServerParameters(
                command=sys.executable,
                args=["-m", "mcp_server", "--transport", "stdio"],
                env=mcp_env,
                cwd=str(REPO_ROOT),
            )

            async with Client(server_params, read_timeout_seconds=600.0) as client:
                health = await _call_mcp(client, "blender_health")
                _log(
                    f"MCP connected: Blender {health.get('blender_version')} | "
                    f"OIDN={health.get('oidn_available')} | background={health.get('background')}"
                )
                summary["health"] = health
                elements_res = await client.read_resource("blender://scene/elements")
                if not getattr(elements_res, "contents", None):
                    raise RuntimeError("Failed to read MCP resource blender://scene/elements")

                _log("Building animated_20shot 4-station dark laboratory scene via MCP...")
                build_res = await _call_mcp(
                    client,
                    "build_elements_lab",
                    {"preset": "animated_20shot", "reset_scene": True},
                )
                _log(
                    f"Scene built: objects={build_res.get('object_count')}, "
                    f"vfx={len(build_res.get('vfx_objects', []))}, "
                    f"cameras={len(build_res.get('cameras', []))}, "
                    f"compositor={build_res.get('compositor')}"
                )
                summary["build"] = {
                    "object_count": build_res.get("object_count"),
                    "vfx_objects": build_res.get("vfx_objects"),
                    "cameras_count": len(build_res.get("cameras", [])),
                    "compositor": build_res.get("compositor"),
                }

                # Export canonical animated .blend archive via MCP
                if do_scene and not args.film_only and not args.skip_blend:
                    _log("Exporting artifacts/neon_elements_lab.blend via MCP...")
                    blend_res = await _call_mcp(
                        client,
                        "export_scene",
                        {"format": "blend", "output_name": "neon_elements_lab.blend"},
                    )
                    _log(
                        f"Exported .blend: {blend_res.get('bytes')} bytes "
                        f"(sha256={str(blend_res.get('sha256', ''))[:16]}...)"
                    )
                    summary["exports"]["blend"] = blend_res

                # Render hero stills (all 9 or --shots subset)
                if do_stills:
                    hw = int(profile["hero_width"])
                    hh = int(profile["hero_height"])
                    hs = int(profile["hero_samples"])
                    specs_to_render = [
                        s for s in HERO_STILL_SPECS
                        if selected_shots is None or s["shot_id"] in selected_shots
                    ]
                    _log(
                        f"Rendering {len(specs_to_render)} hero stills at {hw}x{hh} "
                        f"(Cycles CPU samples={hs})..."
                    )
                    for spec in specs_to_render:
                        shot_id = spec["shot_id"]
                        fname = spec["filename"]
                        frame = int(spec["frame"])
                        if spec["source"] == "end_card":
                            out_p = renders_dir / fname
                            ec_res = save_end_card_png(
                                END_CARD_HERO_FRAME,
                                out_p,
                                width=hw,
                                height=hh,
                            )
                            _log(
                                f"  [{shot_id}] {fname} (end_card f{frame}) -> "
                                f"{ec_res['bytes']} B, mean_rgb={ec_res['mean_rgb']}"
                            )
                            summary["stills"].append(
                                {"shot_id": shot_id, "filename": fname, **ec_res}
                            )
                        else:
                            t_still = time.monotonic()
                            rel_out = f"renders/{fname}"
                            r_res = await _call_mcp(
                                client,
                                "render_final",
                                {
                                    "camera": spec["camera"],
                                    "frame": frame,
                                    "width": hw,
                                    "height": hh,
                                    "samples": hs,
                                    "denoise": True,
                                    "glare": True,
                                    "output_name": rel_out,
                                    "return_image": False,
                                },
                                timeout_sec=600.0,
                            )
                            dt = time.monotonic() - t_still
                            _log(
                                f"  [{shot_id}] {fname} (f{frame:03d}, {spec['camera']}) -> "
                                f"{r_res.get('bytes')} B in {dt:.1f}s "
                                f"(OIDN={r_res.get('denoise_used')}, glare={r_res.get('glare_used')})"
                            )
                            summary["stills"].append(
                                {"shot_id": shot_id, "filename": fname, **r_res}
                            )

                # Render 3D film frames via live MCP (+ optional S20 end card & ffmpeg mux)
                if do_film:
                    fw = int(profile["film_width"])
                    fh = int(profile["film_height"])
                    fs = int(profile["film_samples"])
                    f_step = int(profile["film_step"])
                    f_start = FRAME_START if args.frame_start is None else int(args.frame_start)
                    f_end = int(profile["film_frame_end"]) if args.frame_end is None else int(args.frame_end)
                    ec_end = int(profile["end_card_end"])

                    async def _render_film_into(frames_dir: Path, frames_rel_prefix: str) -> None:
                        frames_dir.mkdir(parents=True, exist_ok=True)
                        frame_indices = list(range(f_start, f_end + 1, f_step))
                        total_3d = len(frame_indices)
                        _log(
                            f"Rendering {total_3d} 3D film frames ({f_start}..{f_end}, "
                            f"step={f_step}) at {fw}x{fh} samples={fs} via live MCP..."
                        )
                        t_film0 = time.monotonic()
                        rendered_now = 0
                        for idx, f_num in enumerate(frame_indices, start=1):
                            out_idx = (idx - 1) if f_step > 1 else f_num
                            target_file = frames_dir / f"frame_{out_idx:04d}.png"
                            if args.resume and target_file.is_file() and target_file.stat().st_size > 1000:
                                continue
                            rel_frame = f"{frames_rel_prefix}/frame_{out_idx:04d}.png"
                            await _call_mcp(
                                client,
                                "render_preview",
                                {
                                    "frame": f_num,
                                    "width": fw,
                                    "height": fh,
                                    "samples": fs,
                                    "engine": "CYCLES",
                                    "denoise": True,
                                    "glare": True,
                                    "output_name": rel_frame,
                                    "return_image": False,
                                },
                                timeout_sec=300.0,
                            )
                            rendered_now += 1
                            if rendered_now == 1 or idx % 20 == 0 or idx == total_3d:
                                elapsed = time.monotonic() - t_film0
                                avg = elapsed / max(rendered_now, 1)
                                eta = avg * (total_3d - idx)
                                _log(
                                    f"  Film 3D progress: {idx}/{total_3d} (f{f_num:03d}) | "
                                    f"avg={avg:.2f}s/f | elapsed={elapsed/60:.1f}m | eta={eta/60:.1f}m"
                                )

                        if not args.no_mux:
                            summary["film"] = _finalize_end_card_and_mux(
                                frames_dir=frames_dir,
                                artifacts_dir=artifacts_dir,
                                work_tmp=work_tmp,
                                fw=fw,
                                fh=fh,
                                f_step=f_step,
                                total_3d=total_3d,
                                f_3d_end=f_end,
                                ec_end=ec_end,
                                crf=int(profile["crf"]),
                            )

                    if args.frames_dir:
                        staging_dir, staging_rel = _resolve_frames_staging_dir(
                            artifacts_dir, args.frames_dir
                        )
                        await _render_film_into(staging_dir, staging_rel)
                        if not args.no_mux and args.cleanup_frames_dir:
                            shutil.rmtree(staging_dir, ignore_errors=True)
                            _log(f"Removed staging frames directory: {staging_dir}")
                    else:
                        with tempfile.TemporaryDirectory(
                            prefix="tmp_frames_",
                            dir=str(artifacts_dir),
                        ) as frames_tmp_str:
                            frames_dir = Path(frames_tmp_str)
                            await _render_film_into(frames_dir, frames_dir.name)
                            _log("Cleaned up isolated temporary frames directory.")

                # Export canonical animated glTF 2.0 .glb via MCP (at f640 full-lit steady state with animations preserved)
                if do_scene and not args.film_only and not args.skip_glb:
                    _log("Setting frame 640 steady state (4 stations lit + animations intact) for Three.js .glb export...")
                    await _call_mcp(
                        client,
                        "execute_blender_code",
                        {
                            "code": (
                                "import bpy\n"
                                "bpy.context.scene.frame_set(640)\n"
                                "bpy.context.view_layer.update()\n"
                                "result = {'frame': int(bpy.context.scene.frame_current)}\n"
                            )
                        },
                    )
                    await _call_mcp(
                        client,
                        "set_camera_view",
                        {"preset": "hero_wide"},
                    )
                    _log("Exporting artifacts/neon_elements_lab.glb via MCP...")
                    glb_res = await _call_mcp(
                        client,
                        "export_scene",
                        {
                            "format": "glb",
                            "output_name": "neon_elements_lab.glb",
                            "apply_modifiers": True,
                            "draco": False,
                        },
                    )
                    _log(
                        f"Exported .glb: {glb_res.get('bytes')} bytes "
                        f"(sha256={str(glb_res.get('sha256', ''))[:16]}...)"
                    )
                    summary["exports"]["glb"] = glb_res
        finally:
            _log(f"Terminating ephemeral Blender daemon (pid={daemon_proc.pid})...")
            _terminate_process(daemon_proc)
            _ACTIVE_DAEMON_PROC = None

    summary["total_elapsed_sec"] = round(time.monotonic() - t_start, 2)
    _log(f"Pipeline finished cleanly in {summary['total_elapsed_sec']:.1f}s!")
    return summary


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and render Gemini Elements 3D Lab via live Blender MCP."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true", help="Build scene, export .blend/.glb, render 9 hero stills, and render/mux 35s MP4.")
    mode.add_argument("--stills-only", action="store_true", help="Build scene, export .blend/.glb, and render hero stills.")
    mode.add_argument("--film-only", action="store_true", help="Build animated scene, render 3D + S20 frames, and mux 35s MP4.")
    mode.add_argument("--scene-only", action="store_true", help="Build scene and export .blend and .glb only.")
    mode.add_argument("--mux-only", action="store_true", help="Render S20 end card + 48 kHz stereo WAV and mux existing 3D frames via ffmpeg.")

    parser.add_argument("--profile", choices=sorted(PROFILES.keys()), default="balanced")
    parser.add_argument(
        "--device",
        choices=("auto", "OPTIX", "CUDA", "CPU"),
        default="auto",
        help="Cycles compute backend preference (auto selects OPTIX/CUDA if available, else CPU).",
    )
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "artifacts"))
    parser.add_argument("--blender-bin", default=None)
    parser.add_argument("--shots", default=None, help="Comma-separated hero shot IDs (e.g. S02,S04,S08).")
    parser.add_argument("--skip-blend", action="store_true", help="Skip exporting neon_elements_lab.blend.")
    parser.add_argument("--skip-glb", action="store_true", help="Skip exporting neon_elements_lab.glb.")
    parser.add_argument("--frames-dir", default=None, help="Staging subdirectory inside artifacts/ for chunked film rendering.")
    parser.add_argument("--frame-start", type=int, default=None)
    parser.add_argument("--frame-end", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="Skip already-rendered non-empty frames in --frames-dir.")
    parser.add_argument("--no-mux", action="store_true", help="Skip end-card/audio/ffmpeg mux (use with chunked --frame-start/--frame-end).")
    parser.add_argument("--cleanup-frames-dir", action="store_true", help="Delete --frames-dir after successful MP4 mux.")
    parser.add_argument("--hero-width", type=int, default=None)
    parser.add_argument("--hero-height", type=int, default=None)
    parser.add_argument("--hero-samples", type=int, default=None)
    parser.add_argument("--film-width", type=int, default=None)
    parser.add_argument("--film-height", type=int, default=None)
    parser.add_argument("--film-samples", type=int, default=None)
    parser.add_argument("--film-step", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    asyncio.run(run_pipeline(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
