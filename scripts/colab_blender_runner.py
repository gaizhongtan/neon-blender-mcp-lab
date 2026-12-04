#!/usr/bin/env python3
"""Blender 5.2.5 LTS headless GPU/CPU Cycles runner executed on Google Colab (or locally).

Invoked by ``scripts/colab_gpu_worker.py`` inside Blender's bundled Python 3.13:
    blender --background --factory-startup --disable-autoexec --python-exit-code 1 \
        --python scripts/colab_blender_runner.py -- \
        --job <job.json> --out-dir <dir> --cache-dir <dir> [--progress-file <path>]

Design invariants:
- Prefers Cycles ``OPTIX`` -> ``CUDA`` -> ``CPU`` automatically (disabling CPU tiles when
  a GPU is active so slow CPU threads do not bottleneck GPU rendering).
- Keeps ``scene.render.compositor_device = 'CPU'`` so headless Colab (without X11/EGL)
  never crashes on Blender 5.2 Fog Glow compositing.
- Honors ``scene_builder.assemble._suppress_timeline_marker_cameras`` when rendering
  explicit still cameras.
- Validates cached PNG resolution before resuming so lower-res cached frames are never
  mixed into higher-res renders.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import runpy
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any

import bpy

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _png_dimensions(path: Path) -> tuple[int, int] | None:
    try:
        with path.open("rb") as f:
            hdr = f.read(24)
        if len(hdr) < 24 or hdr[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        w, h = struct.unpack(">II", hdr[16:24])
        return int(w), int(h)
    except OSError:
        return None


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def configure_cycles_device(
    scene: Any,
    requested_device: str = "auto",
    requested_denoiser: str = "auto",
    *,
    use_denoising: bool = True,
) -> dict[str, Any]:
    """Configure Cycles GPU (OPTIX -> CUDA) or CPU cleanly in headless Blender 5.2.5 LTS."""
    scene.render.engine = "CYCLES"
    # Keep compositor on CPU for 100% headless stability (no EGL/X11 required on Colab)
    scene.render.compositor_device = "CPU"

    prefs = bpy.context.preferences.addons["cycles"].preferences
    req = str(requested_device or "auto").strip().upper()
    if req == "AUTO":
        candidates = ("OPTIX", "CUDA")
    elif req in ("OPTIX", "CUDA", "HIP", "ONEAPI"):
        candidates = (req,)
    elif req == "CPU":
        candidates = ()
    else:
        candidates = ("OPTIX", "CUDA")

    chosen_backend = "CPU"
    enabled_devices: list[dict[str, str]] = []

    for backend in candidates:
        try:
            devs = prefs.get_devices_for_type(backend)
        except Exception:
            devs = []
        gpu_devs = [d for d in devs if getattr(d, "type", "") == backend]
        if gpu_devs:
            prefs.compute_device_type = backend
            prefs.refresh_devices()
            for d in prefs.devices:
                use_it = getattr(d, "type", "") == backend
                d.use = use_it
                if use_it:
                    enabled_devices.append({"name": str(d.name), "type": str(d.type)})
            scene.cycles.device = "GPU"
            chosen_backend = backend
            break

    if chosen_backend == "CPU":
        try:
            prefs.compute_device_type = "NONE"
            prefs.refresh_devices()
        except Exception:
            pass
        scene.cycles.device = "CPU"
        for d in prefs.devices:
            if getattr(d, "type", "") == "CPU":
                d.use = True
                enabled_devices.append({"name": str(d.name), "type": "CPU"})

    has_oidn_gpu = False
    has_optix_denoise = False
    try:
        has_oidn_gpu = bool(prefs.has_oidn_gpu_devices())
    except Exception:
        pass
    try:
        has_optix_denoise = bool(prefs.has_optixdenoiser_gpu_devices())
    except Exception:
        pass

    scene.cycles.use_denoising = bool(use_denoising)
    chosen_denoiser = "NONE"
    denoise_gpu_used = False
    if use_denoising:
        d_req = str(requested_denoiser or "auto").strip().upper()
        if d_req == "OPTIX" and has_optix_denoise and chosen_backend in ("OPTIX", "CUDA"):
            scene.cycles.denoiser = "OPTIX"
            chosen_denoiser = "OPTIX"
            denoise_gpu_used = True
        else:
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
            chosen_denoiser = "OPENIMAGEDENOISE"
            if hasattr(scene.cycles, "denoising_use_gpu"):
                scene.cycles.denoising_use_gpu = bool(has_oidn_gpu and chosen_backend != "CPU")
                denoise_gpu_used = bool(scene.cycles.denoising_use_gpu)
            if hasattr(scene.cycles, "denoising_input_passes"):
                try:
                    scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
                except Exception:
                    pass
            if hasattr(scene.cycles, "denoising_prefilter"):
                try:
                    scene.cycles.denoising_prefilter = "ACCURATE"
                except Exception:
                    pass

    return {
        "requested_device": req,
        "cycles_device": str(scene.cycles.device),
        "compute_backend": chosen_backend,
        "enabled_devices": enabled_devices,
        "denoiser": chosen_denoiser,
        "denoising_use_gpu": denoise_gpu_used,
        "has_oidn_gpu": has_oidn_gpu,
        "has_optix_denoiser": has_optix_denoise,
        "blender_version": bpy.app.version_string,
        "python_version": ".".join(map(str, sys.version_info[:3])),
    }


def apply_render_quality(scene: Any, job: dict[str, Any]) -> None:
    """Apply resolution, sampling, bounce, volume, and compositor settings from job spec."""
    from scene_builder.compositor import configure_color_management, set_glare_state

    width = int(job.get("width", 1920))
    height = int(job.get("height", 1080))
    samples = int(job.get("samples", 64))

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.use_persistent_data = bool(job.get("persistent_data", True))
    scene.render.dither_intensity = 0.0

    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = bool(job.get("use_adaptive_sampling", True))
    if "adaptive_threshold" in job:
        scene.cycles.adaptive_threshold = float(job["adaptive_threshold"])
    if "adaptive_min_samples" in job:
        scene.cycles.adaptive_min_samples = int(job["adaptive_min_samples"])

    # Bounce and volume budgets (override defaults when high-fidelity GPU quality is requested)
    for key in (
        "max_bounces",
        "diffuse_bounces",
        "glossy_bounces",
        "transmission_bounces",
        "transparent_max_bounces",
        "volume_bounces",
        "volume_max_steps",
    ):
        if key in job and hasattr(scene.cycles, key):
            setattr(scene.cycles, key, int(job[key]))
    for key in ("volume_step_rate", "sample_clamp_direct", "sample_clamp_indirect"):
        if key in job and hasattr(scene.cycles, key):
            setattr(scene.cycles, key, float(job[key]))

    configure_color_management(scene)
    if "glare" in job:
        set_glare_state(scene, enabled=bool(job["glare"]))


def load_or_build_scene(job: dict[str, Any]) -> dict[str, Any]:
    """Load an explicit .blend file or build the canonical scene via scene_builder."""
    blend_rel = job.get("blend_path")
    if blend_rel:
        blend_path = (REPO_ROOT / str(blend_rel)).resolve()
        if not blend_path.is_file():
            raise FileNotFoundError(f"Requested blend_path not found: {blend_path}")
        bpy.ops.wm.open_mainfile(filepath=str(blend_path), use_scripts=False)
        return {"source": "blend_file", "blend_path": str(blend_path)}

    from scene_builder.assemble import _cmd_build_elements_lab

    preset = str(job.get("preset", "animated_20shot"))
    build_params: dict[str, Any] = {
        "preset": preset,
        "reset_scene": True,
    }
    if isinstance(job.get("stations"), dict):
        build_params["stations"] = job["stations"]
    res = _cmd_build_elements_lab(build_params)
    return {
        "source": "scene_builder",
        "preset": preset,
        "object_count": res.get("object_count"),
        "active_camera": res.get("active_camera"),
    }


def run_probe(job: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    scene = bpy.context.scene
    dev = configure_cycles_device(
        scene,
        requested_device=str(job.get("device", "auto")),
        requested_denoiser=str(job.get("denoiser", "auto")),
    )
    return {
        "status": "ok",
        "action": "probe",
        "completed_at": _utc_now(),
        "device_info": dev,
    }


def run_render_stills(
    job: dict[str, Any],
    out_dir: Path,
    progress_file: Path | None,
) -> dict[str, Any]:
    from scene_builder.animation import HERO_STILL_SPECS
    from scene_builder.assemble import _find_lab_camera_object, _suppress_timeline_marker_cameras
    from scene_builder.end_card import END_CARD_HERO_FRAME, save_end_card_png

    t0 = time.monotonic()
    build_info = load_or_build_scene(job)
    scene = bpy.context.scene
    dev = configure_cycles_device(
        scene,
        requested_device=str(job.get("device", "auto")),
        requested_denoiser=str(job.get("denoiser", "auto")),
        use_denoising=bool(job.get("denoise", True)),
    )
    apply_render_quality(scene, job)

    width = int(scene.render.resolution_x)
    height = int(scene.render.resolution_y)
    samples = int(scene.cycles.samples)

    raw_shots = job.get("shots")
    if not raw_shots:
        shots = [dict(s) for s in HERO_STILL_SPECS]
    else:
        by_id = {s["shot_id"]: dict(s) for s in HERO_STILL_SPECS}
        shots = []
        for entry in raw_shots:
            if isinstance(entry, str):
                key = entry.strip().upper()
                if key not in by_id:
                    raise ValueError(f"Unknown hero shot id: {entry!r}")
                shots.append(by_id[key])
            elif isinstance(entry, dict):
                shots.append(dict(entry))
            else:
                raise ValueError(f"Invalid shot entry: {entry!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[dict[str, Any]] = []

    for idx, spec in enumerate(shots, start=1):
        shot_id = str(spec.get("shot_id", f"shot_{idx:02d}"))
        fname = str(spec.get("filename") or f"{shot_id}.png")
        frame = int(spec.get("frame", scene.frame_current))
        target_path = out_dir / fname
        t_shot = time.monotonic()

        if spec.get("source") == "end_card":
            ec_frame = int(spec.get("frame", END_CARD_HERO_FRAME))
            ec_res = save_end_card_png(ec_frame, target_path, width=width, height=height)
            dt = round(time.monotonic() - t_shot, 2)
            rec = {
                "shot_id": shot_id,
                "filename": fname,
                "frame": ec_frame,
                "width": width,
                "height": height,
                "samples": 0,
                "seconds": dt,
                "bytes": target_path.stat().st_size,
                "sha256": ec_res["sha256"],
                "source": "end_card",
            }
        else:
            cam_name = spec.get("camera")
            with _suppress_timeline_marker_cameras(scene):
                if cam_name:
                    cam_obj = _find_lab_camera_object(bpy, str(cam_name))
                    if cam_obj is None:
                        raise RuntimeError(f"Camera {cam_name!r} not found for shot {shot_id}")
                    scene.camera = cam_obj
                scene.frame_set(frame)
                if cam_name:
                    # Re-assert explicit camera after frame_set
                    cam_obj = _find_lab_camera_object(bpy, str(cam_name))
                    if cam_obj is not None:
                        scene.camera = cam_obj
                bpy.context.view_layer.update()
                scene.render.filepath = str(target_path)
                bpy.ops.render.render(write_still=True)

            dt = round(time.monotonic() - t_shot, 2)
            rec = {
                "shot_id": shot_id,
                "filename": fname,
                "camera": scene.camera.name if scene.camera is not None else None,
                "frame": frame,
                "width": width,
                "height": height,
                "samples": samples,
                "seconds": dt,
                "bytes": target_path.stat().st_size,
                "sha256": _sha256_file(target_path),
                "source": "blender_cycles",
            }

        rendered.append(rec)
        print(
            f"[colab_runner] [{idx}/{len(shots)}] {shot_id} -> {fname} "
            f"({width}x{height}, {rec['samples']} spp) in {dt:.1f}s "
            f"[{dev['compute_backend']}]",
            flush=True,
        )
        if progress_file is not None:
            _write_json_atomic(
                progress_file,
                {
                    "updated_at": _utc_now(),
                    "action": "render_stills",
                    "done": idx,
                    "total": len(shots),
                    "last_shot": shot_id,
                    "last_seconds": dt,
                    "compute_backend": dev["compute_backend"],
                },
            )

    exports: dict[str, Any] = {}
    if job.get("export_blend"):
        blend_out = out_dir / str(job.get("blend_output_name", "neon_elements_lab.blend"))
        prev_dev = scene.cycles.device
        if job.get("blend_keep_cpu_default", True):
            scene.cycles.device = "CPU"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
        scene.cycles.device = prev_dev
        exports["blend"] = {
            "filename": blend_out.name,
            "bytes": blend_out.stat().st_size,
            "sha256": _sha256_file(blend_out),
        }

    if job.get("export_glb"):
        from scene_builder.assemble import _cmd_build_elements_lab
        from scene_builder.vfx import temporary_gltf_vfx_proxies

        glb_out = out_dir / str(job.get("glb_output_name", "neon_elements_lab.glb"))
        if job.get("glb_animated", True) and build_info.get("preset") == "animated_20shot":
            scene.frame_set(int(job.get("glb_frame", 640)))
            bpy.context.view_layer.update()
        else:
            _cmd_build_elements_lab({"preset": "full_lit", "reset_scene": False})
        with temporary_gltf_vfx_proxies(bpy):
            bpy.ops.export_scene.gltf(
                filepath=str(glb_out),
                export_format="GLB",
                export_apply=True,
                export_draco_mesh_compression_enable=False,
                export_lights=True,
                export_cameras=True,
                export_animations=True,
            )
        exports["glb"] = {
            "filename": glb_out.name,
            "bytes": glb_out.stat().st_size,
            "sha256": _sha256_file(glb_out),
        }

    return {
        "status": "ok",
        "action": "render_stills",
        "completed_at": _utc_now(),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "build_info": build_info,
        "device_info": dev,
        "stills": rendered,
        "exports": exports,
    }


def run_render_film(
    job: dict[str, Any],
    out_dir: Path,
    cache_dir: Path,
    progress_file: Path | None,
) -> dict[str, Any]:
    from scene_builder.animation import (
        END_CARD_START_FRAME,
        FILM_3D_END_FRAME,
        FPS,
        FRAME_END,
        FRAME_START,
    )
    from scene_builder.audio_synth import DURATION_SEC, SAMPLE_RATE, write_soundtrack_wav
    from scene_builder.end_card import render_end_card_sequence, save_end_card_png

    t0 = time.monotonic()
    job_with_preset = dict(job)
    job_with_preset.setdefault("preset", "animated_20shot")
    build_info = load_or_build_scene(job_with_preset)

    scene = bpy.context.scene
    dev = configure_cycles_device(
        scene,
        requested_device=str(job.get("device", "auto")),
        requested_denoiser=str(job.get("denoiser", "auto")),
        use_denoising=bool(job.get("denoise", True)),
    )
    apply_render_quality(scene, job)

    width = int(scene.render.resolution_x)
    height = int(scene.render.resolution_y)
    samples = int(scene.cycles.samples)

    frame_start = int(job.get("frame_start", FRAME_START))
    frame_end = int(job.get("frame_end", FILM_3D_END_FRAME))
    frame_step = max(1, int(job.get("frame_step", 1)))
    resume = bool(job.get("resume", True))
    include_end_card = bool(
        job.get("include_end_card", frame_start == FRAME_START and frame_end >= FILM_3D_END_FRAME)
    )
    end_card_end = int(job.get("end_card_end", FRAME_END))
    include_audio = bool(job.get("include_audio", True))

    frames_dir = cache_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_indices = list(range(frame_start, frame_end + 1, frame_step))
    force_ranges: list[tuple[int, int]] = []
    for rng in job.get("force_rerender_ranges") or []:
        if isinstance(rng, (list, tuple)) and len(rng) == 2:
            force_ranges.append((int(rng[0]), int(rng[1])))
    total_3d = len(frame_indices)
    rendered_now = 0
    skipped_cached = 0
    t_loop = time.monotonic()

    for seq_idx, f_num in enumerate(frame_indices):
        out_idx = seq_idx if (frame_step > 1 or frame_start != 0) else f_num
        target = frames_dir / f"frame_{out_idx:04d}.png"
        force_rerender = any(lo <= f_num <= hi for lo, hi in force_ranges)
        if resume and not force_rerender and target.is_file() and target.stat().st_size > 1024:
            dims = _png_dimensions(target)
            if dims == (width, height):
                skipped_cached += 1
                continue

        scene.frame_set(f_num)
        bpy.context.view_layer.update()
        scene.render.filepath = str(target)
        bpy.ops.render.render(write_still=True)
        rendered_now += 1

        done = seq_idx + 1
        elapsed = time.monotonic() - t_loop
        avg = elapsed / max(rendered_now, 1)
        remaining = max(0, total_3d - done)
        eta = avg * remaining

        if rendered_now == 1 or done % 10 == 0 or done == total_3d:
            print(
                f"[colab_runner] Film 3D: {done}/{total_3d} (f{f_num:03d}) | "
                f"cached={skipped_cached} | avg={avg:.2f}s/f | eta={eta/60.0:.1f}m "
                f"[{dev['compute_backend']}]",
                flush=True,
            )
        if progress_file is not None and (rendered_now == 1 or done % 5 == 0 or done == total_3d):
            _write_json_atomic(
                progress_file,
                {
                    "updated_at": _utc_now(),
                    "action": "render_film",
                    "phase": "3d_frames",
                    "done": done,
                    "total": total_3d,
                    "last_frame": f_num,
                    "cached": skipped_cached,
                    "avg_sec_per_frame": round(avg, 2),
                    "eta_sec": round(eta, 1),
                    "compute_backend": dev["compute_backend"],
                },
            )

    ec_count = 0
    if include_end_card:
        ec_frames = list(range(END_CARD_START_FRAME, end_card_end + 1))
        ec_count = len(ec_frames)
        print(
            f"[colab_runner] Rendering {ec_count} S20 end-card frames at {width}x{height}...",
            flush=True,
        )
        if frame_step == 1 and frame_start == 0 and frame_end == FILM_3D_END_FRAME:
            render_end_card_sequence(
                frames_dir,
                width=width,
                height=height,
                frame_start=END_CARD_START_FRAME,
                frame_end=end_card_end,
                filename_pattern="frame_{frame:04d}.png",
            )
        else:
            for offset, ec_f in enumerate(ec_frames):
                save_end_card_png(
                    ec_f,
                    frames_dir / f"frame_{total_3d + offset:04d}.png",
                    width=width,
                    height=height,
                )

    total_frames = total_3d + ec_count
    audio_wav_path: Path | None = None
    if include_audio:
        audio_wav_path = cache_dir / "soundtrack_48k_stereo.wav"
        full_dur = DURATION_SEC if total_frames == (FRAME_END - FRAME_START + 1) else max(
            DURATION_SEC, (frame_end + 2) / float(FPS)
        )
        write_soundtrack_wav(audio_wav_path, duration_sec=full_dur, sample_rate=SAMPLE_RATE)

    exports: dict[str, Any] = {}
    if job.get("export_blend"):
        blend_out = out_dir / str(job.get("blend_output_name", "neon_elements_lab.blend"))
        prev_dev = scene.cycles.device
        if job.get("blend_keep_cpu_default", True):
            scene.cycles.device = "CPU"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
        scene.cycles.device = prev_dev
        exports["blend"] = {
            "filename": blend_out.name,
            "bytes": blend_out.stat().st_size,
            "sha256": _sha256_file(blend_out),
        }

    # Optional preview keyframe copies into out_dir for immediate agent inspection
    preview_frames = job.get("copy_preview_frames") or []
    copied_previews: list[str] = []
    for pf in preview_frames:
        pf_i = int(pf)
        src_idx = (pf_i - frame_start) // frame_step if (frame_step > 1 or frame_start != 0) else pf_i
        src = frames_dir / f"frame_{src_idx:04d}.png"
        if src.is_file():
            dst_name = f"preview_f{pf_i:04d}.png"
            shutil.copy2(src, out_dir / dst_name)
            copied_previews.append(dst_name)

    return {
        "status": "ok",
        "action": "render_film",
        "completed_at": _utc_now(),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "build_info": build_info,
        "device_info": dev,
        "frames_dir": str(frames_dir),
        "audio_wav": str(audio_wav_path) if audio_wav_path else None,
        "audio_offset_sec": round(frame_start / float(FPS), 4),
        "fps": FPS,
        "frame_start": frame_start,
        "frame_end": frame_end,
        "frame_step": frame_step,
        "frames_3d": total_3d,
        "frames_end_card": ec_count,
        "total_frames": total_frames,
        "rendered_now": rendered_now,
        "skipped_cached": skipped_cached,
        "width": width,
        "height": height,
        "samples": samples,
        "copied_previews": copied_previews,
        "exports": exports,
    }


def run_repo_script(job: dict[str, Any], out_dir: Path, cache_dir: Path) -> dict[str, Any]:
    t0 = time.monotonic()
    rel = str(job.get("script_path", "")).strip()
    if not rel or rel.startswith("/") or ".." in Path(rel).parts:
        raise ValueError(f"Unsafe script_path: {rel!r}")
    script_path = (REPO_ROOT / rel).resolve()
    if REPO_ROOT not in script_path.parents or not script_path.is_file():
        raise FileNotFoundError(f"Script not found inside repo: {rel!r}")

    scene = bpy.context.scene
    dev = configure_cycles_device(
        scene,
        requested_device=str(job.get("device", "auto")),
        requested_denoiser=str(job.get("denoiser", "auto")),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    ns = runpy.run_path(
        str(script_path),
        init_globals={
            "COLAB_JOB": job,
            "COLAB_OUT_DIR": str(out_dir),
            "COLAB_CACHE_DIR": str(cache_dir),
            "COLAB_DEVICE_INFO": dev,
        },
        run_name="__main__",
    )
    script_result = ns.get("COLAB_RESULT")
    return {
        "status": "ok",
        "action": "run_script",
        "script_path": rel,
        "completed_at": _utc_now(),
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "device_info": dev,
        "script_result": script_result if isinstance(script_result, (dict, list, str, int, float, bool)) else None,
    }


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Colab Blender 5.2 GPU Cycles Runner")
    parser.add_argument("--job", required=True, help="Path to job JSON file")
    parser.add_argument("--out-dir", required=True, help="Output directory for job deliverables")
    parser.add_argument("--cache-dir", required=True, help="Persistent cache directory for frames")
    parser.add_argument("--progress-file", default=None, help="Optional live progress JSON file")
    return parser.parse_args(argv)


def main() -> int:
    args = _parse_args()
    job_path = Path(args.job).resolve()
    out_dir = Path(args.out_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    progress_file = Path(args.progress_file).resolve() if args.progress_file else None

    job = json.loads(job_path.read_text(encoding="utf-8"))
    action = str(job.get("action", "probe")).strip().lower()

    if action == "probe":
        result = run_probe(job, out_dir)
    elif action == "render_stills":
        result = run_render_stills(job, out_dir, progress_file)
    elif action == "render_film":
        result = run_render_film(job, out_dir, cache_dir, progress_file)
    elif action == "run_script":
        result = run_repo_script(job, out_dir, cache_dir)
    else:
        raise ValueError(f"Unsupported job action: {action!r}")

    _write_json_atomic(out_dir / "runner_result.json", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
