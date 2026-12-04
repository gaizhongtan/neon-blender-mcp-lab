#!/usr/bin/env python3
"""GitHub-backed Google Colab GPU Render Worker for neon-blender-mcp-lab.

Runs inside a Google Colab GPU runtime (T4 / L4 / A100), polls the ``gpu-render``
branch for JSON job manifests under ``colab_gpu/jobs/<job_id>.json``, executes
headless Blender 5.2.5 LTS Cycles GPU (OPTIX -> CUDA -> CPU) via
``scripts/colab_blender_runner.py``, muxes MP4 films via ``ffmpeg``, and pushes
rendered stills / MP4s / status heartbeats back to ``gpu-render``.

Security:
- Reads ``GH_TOKEN`` strictly from ``os.environ`` and passes it to ``git`` via an
  ephemeral mode-0700 ``GIT_ASKPASS`` helper; never writes credentials into
  ``.git/config``, URLs, logs, or pushed JSON files.
"""

from __future__ import annotations

import argparse
import atexit
import datetime
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
COLAB_DIR = REPO_ROOT / "colab_gpu"
JOBS_DIR = COLAB_DIR / "jobs"
RESULTS_DIR = COLAB_DIR / "results"
STATUS_FILE = COLAB_DIR / "worker_status.json"
DEFAULT_BRANCH = "gpu-render"
DEFAULT_REPO_URL = "https://github.com/gaizhongtan/neon-blender-mcp-lab.git"


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _redact(text: str) -> str:
    tok = os.environ.get("GH_TOKEN", "")
    if tok and tok in text:
        return text.replace(tok, "***REDACTED***")
    return text


def _log(msg: str) -> None:
    print(f"[{_utc_now()}] [colab-worker] {_redact(msg)}", flush=True)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


class GitClient:
    """Conflict-free Git sync helper using ephemeral 0700 GIT_ASKPASS."""

    def __init__(self, repo_root: Path, branch: str, *, enabled: bool = True) -> None:
        self.repo_root = repo_root
        self.branch = branch
        self.enabled = enabled
        self._askpass_path: Path | None = None
        self._env = dict(os.environ)
        self._env["GIT_TERMINAL_PROMPT"] = "0"

        if self.enabled:
            self._setup_askpass()
            self._configure_identity_and_remote()

    def _setup_askpass(self) -> None:
        token = os.environ.get("GH_TOKEN", "").strip()
        if not token:
            return
        fd, raw_path = tempfile.mkstemp(prefix="colab_git_askpass_", suffix=".sh")
        p = Path(raw_path)
        script = (
            "#!/bin/sh\n"
            "case \"$1\" in\n"
            "  *Username*|*username*) printf '%s\\n' 'x-access-token' ;;\n"
            "  *) printf '%s\\n' \"$GH_TOKEN\" ;;\n"
            "esac\n"
        )
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(script)
        os.chmod(p, stat.S_IRWXU)
        self._askpass_path = p
        self._env["GIT_ASKPASS"] = str(p)
        atexit.register(self.cleanup)

    def cleanup(self) -> None:
        if self._askpass_path and self._askpass_path.exists():
            try:
                self._askpass_path.unlink()
            except OSError:
                pass

    def run(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(self.repo_root),
            env=self._env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if check and proc.returncode != 0:
            raise RuntimeError(
                _redact(
                    f"git {' '.join(args)} failed (rc={proc.returncode}):\n"
                    f"{proc.stdout}\n{proc.stderr}"
                )
            )
        return proc

    def _configure_identity_and_remote(self) -> None:
        self.run("config", "user.name", "Colab GPU Worker", check=False)
        self.run("config", "user.email", "colab-gpu-worker@users.noreply.github.com", check=False)
        # Ensure clean HTTPS remote with zero embedded credentials
        cur = self.run("remote", "get-url", "origin", check=False).stdout.strip()
        if "@" in cur and "github.com" in cur:
            self.run("remote", "set-url", "origin", DEFAULT_REPO_URL, check=False)

    def sync_pull(self) -> bool:
        """Fetch origin/<branch> and fast-forward / rebase local branch cleanly."""
        if not self.enabled:
            return False
        before = self.run("rev-parse", "HEAD", check=False).stdout.strip()
        self.run("fetch", "origin", self.branch)
        # Ensure we are on self.branch
        cur_branch = self.run("rev-parse", "--abbrev-ref", "HEAD", check=False).stdout.strip()
        if cur_branch != self.branch:
            self.run("checkout", "-B", self.branch, f"origin/{self.branch}")
        else:
            # Clean working tree expected between jobs; rebase onto origin/<branch>
            res = self.run("rebase", f"origin/{self.branch}", check=False)
            if res.returncode != 0:
                self.run("rebase", "--abort", check=False)
                self.run("reset", "--hard", f"origin/{self.branch}")
        after = self.run("rev-parse", "HEAD", check=False).stdout.strip()
        return before != after

    def commit_and_push(self, paths: list[Path], message: str) -> None:
        """Stage specific files, commit, rebase if needed, and push to origin/<branch>."""
        if not self.enabled:
            return
        rel_paths: list[str] = []
        for p in paths:
            rp = p.resolve().relative_to(self.repo_root.resolve()).as_posix()
            rel_paths.append(rp)

        for attempt in range(1, 6):
            self.run("add", "-f", "--", *rel_paths)
            diff = self.run("diff", "--cached", "--quiet", check=False)
            if diff.returncode != 0:
                self.run("commit", "-m", message)
            self.run("fetch", "origin", self.branch)
            rb = self.run("rebase", f"origin/{self.branch}", check=False)
            if rb.returncode != 0:
                self.run("rebase", "--abort", check=False)
                _log(f"Rebase conflict on attempt {attempt}; retrying after hard sync...")
                time.sleep(2.0)
                continue
            push = self.run("push", "origin", f"HEAD:{self.branch}", check=False)
            if push.returncode == 0:
                return
            _log(f"git push attempt {attempt}/5 failed: {push.stderr.strip()[:200]}")
            time.sleep(2.0 * attempt)
        raise RuntimeError(f"Failed to push commit {message!r} after 5 attempts")


def detect_nvidia_smi() -> dict[str, Any]:
    """Query nvidia-smi for GPU model, VRAM, and driver version."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"available": False, "gpus": []}
    proc = subprocess.run(
        [
            smi,
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"available": False, "gpus": [], "stderr": proc.stderr.strip()[:300]}
    gpus: list[dict[str, Any]] = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            gpus.append(
                {
                    "name": parts[0],
                    "vram_mb": int(float(parts[1])) if parts[1].replace(".", "", 1).isdigit() else parts[1],
                    "driver": parts[2],
                }
            )
    return {"available": bool(gpus), "gpus": gpus}


def ensure_runtime_tools() -> str:
    """Ensure Blender 5.2.5 LTS, ffmpeg, and Linux fonts are installed on Colab."""
    blender_bin = shutil.which("blender")
    need_blender = True
    if blender_bin:
        ver = subprocess.run(
            [blender_bin, "--version"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        ).stdout
        if "Blender 5.2.5" in ver:
            need_blender = False

    if need_blender:
        _log("Installing Blender 5.2.5 LTS & ffmpeg via scripts/install_blender.sh --skip-verify...")
        proc = subprocess.run(
            ["bash", str(REPO_ROOT / "scripts" / "install_blender.sh"), "--skip-verify"],
            cwd=str(REPO_ROOT),
            stdin=subprocess.DEVNULL,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"install_blender.sh failed with rc={proc.returncode}")
        blender_bin = shutil.which("blender") or "/usr/local/bin/blender"

    # Ensure matching Linux TrueType fonts & X11/GL runtime libs (e.g. libxkbcommon0 on Colab) are present
    required_fonts = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf",
        "/usr/share/fonts/truetype/manrope/Manrope-Regular.ttf",
        "/usr/share/fonts/truetype/montserrat/Montserrat-Medium.ttf",
    )
    missing_shared_libs = False
    if blender_bin and os.path.isfile(blender_bin) and shutil.which("ldd"):
        ldd_out = subprocess.run(
            ["ldd", blender_bin],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        ).stdout
        missing_shared_libs = "not found" in ldd_out

    need_fonts = any(not os.path.isfile(fp) for fp in required_fonts)
    if (need_fonts or missing_shared_libs) and shutil.which("apt-get"):
        sudo = [] if os.geteuid() == 0 else (["sudo"] if shutil.which("sudo") else [])
        pkgs: list[str] = []
        if need_fonts:
            pkgs.extend(
                [
                    "fonts-dejavu-core",
                    "fonts-liberation",
                    "fonts-liberation-sans-narrow",
                    "fonts-freefont-ttf",
                    "fonts-opendin",
                    "fonts-yusei-magic",
                    "fonts-dkg-handwriting",
                    "fonts-montserrat",
                    "fonts-manrope",
                    "fonts-inter",
                ]
            )
        if missing_shared_libs:
            pkgs.extend(["libxkbcommon0", "libxi6", "libxfixes3", "libxrender1", "libsm6", "libice6", "libgl1"])
        _log(f"Installing runtime apt packages: {', '.join(pkgs)}...")
        subprocess.run(
            [*sudo, "apt-get", "update", "-qq"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        subprocess.run(
            [
                *sudo,
                "env",
                "DEBIAN_FRONTEND=noninteractive",
                "apt-get",
                "install",
                "-y",
                "-qq",
                "--no-install-recommends",
                *pkgs,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )

    assert blender_bin and os.path.isfile(blender_bin), "Blender binary missing after bootstrap"
    return blender_bin


def resolve_cache_root(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p
    gdrive = Path("/content/drive/MyDrive")
    if gdrive.is_dir():
        p = gdrive / "neon_blender_gpu_cache"
        p.mkdir(parents=True, exist_ok=True)
        return p
    content = Path("/content")
    if content.is_dir():
        p = content / "neon_blender_gpu_cache"
        p.mkdir(parents=True, exist_ok=True)
        return p
    p = Path(tempfile.gettempdir()) / "neon_blender_gpu_cache"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _mux_film_and_contact_sheet(
    job: dict[str, Any],
    runner_res: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary not found on PATH")

    frames_dir = Path(runner_res["frames_dir"])
    fps = int(runner_res.get("fps", 24))
    crf = int(job.get("crf", 17))
    mp4_name = str(job.get("mp4_output_name", "gemini_elements_3d_reproduction.mp4"))
    output_mp4 = out_dir / mp4_name

    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-thread_queue_size",
        "1024",
        "-framerate",
        str(fps),
        "-start_number",
        "0",
        "-i",
        str(frames_dir / "frame_%04d.png"),
    ]

    audio_wav = runner_res.get("audio_wav")
    audio_offset = float(runner_res.get("audio_offset_sec", 0.0))
    if audio_wav and os.path.isfile(audio_wav):
        if audio_offset > 0.0:
            cmd.extend(["-ss", f"{audio_offset:.4f}"])
        cmd.extend(["-thread_queue_size", "1024", "-i", str(audio_wav)])

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            str(job.get("x264_preset", "slow")),
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(fps),
        ]
    )
    if audio_wav and os.path.isfile(audio_wav):
        cmd.extend(["-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k", "-shortest"])
    cmd.extend(["-movflags", "+faststart", str(output_mp4)])

    _log(f"Muxing MP4 -> {output_mp4.name} (crf={crf}, fps={fps})...")
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg mux failed (rc={proc.returncode}): {proc.stderr}")

    extra: dict[str, Any] = {
        "mp4_filename": output_mp4.name,
        "mp4_bytes": output_mp4.stat().st_size,
        "mp4_sha256": _file_sha256(output_mp4),
    }

    # Generate a 4x5 contact sheet PNG for rapid visual review of all shots
    if bool(job.get("make_contact_sheet", True)):
        total_f = max(1, int(runner_res.get("total_frames", 1)))
        step = max(1, total_f // 20)
        sheet_path = out_dir / "contact_sheet.png"
        cs_cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(output_mp4),
            "-vf",
            f"select='not(mod(n\\,{step}))',scale=480:270,tile=4x5",
            "-frames:v",
            "1",
            str(sheet_path),
        ]
        cs_proc = subprocess.run(
            cs_cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if cs_proc.returncode == 0 and sheet_path.is_file():
            extra["contact_sheet"] = sheet_path.name

    return extra


def run_blender_job(
    blender_bin: str,
    job_id: str,
    job: dict[str, Any],
    out_dir: Path,
    cache_dir: Path,
    *,
    on_progress: Any | None = None,
    progress_push_interval_sec: float = 90.0,
) -> dict[str, Any]:
    """Execute one job in headless Blender 5.2.5 LTS with live log streaming."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    job_tmp = cache_dir / f"job_{job_id}.json"
    _write_json(job_tmp, job)
    progress_file = cache_dir / f"progress_{job_id}.json"
    if progress_file.exists():
        progress_file.unlink()

    cmd = [
        blender_bin,
        "--background",
        "--factory-startup",
        "--disable-autoexec",
        "--python-exit-code",
        "1",
        "--python",
        str(REPO_ROOT / "scripts" / "colab_blender_runner.py"),
        "--",
        "--job",
        str(job_tmp),
        "--out-dir",
        str(out_dir),
        "--cache-dir",
        str(cache_dir),
        "--progress-file",
        str(progress_file),
    ]

    stop_evt = threading.Event()
    tail_lines: list[str] = []

    def _progress_watcher() -> None:
        last_push = time.monotonic()
        last_seen_mtime = 0.0
        while not stop_evt.wait(5.0):
            if on_progress is None or not progress_file.is_file():
                continue
            try:
                st = progress_file.stat()
                now = time.monotonic()
                if st.st_mtime > last_seen_mtime and (now - last_push) >= progress_push_interval_sec:
                    prog = json.loads(progress_file.read_text(encoding="utf-8"))
                    on_progress(prog)
                    last_seen_mtime = st.st_mtime
                    last_push = now
            except Exception:
                pass

    watcher = threading.Thread(target=_progress_watcher, daemon=True)
    watcher.start()

    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            clean = _redact(line.rstrip())
            # Keep Colab console informative without spamming noisy Cycles tile lines
            if (
                "[colab_runner]" in clean
                or "Error" in clean
                or "Traceback" in clean
                or "WARNING" in clean
                or "Saved:" in clean
            ):
                print(clean, flush=True)
            tail_lines.append(clean)
            if len(tail_lines) > 120:
                tail_lines.pop(0)
        rc = proc.wait()
    finally:
        stop_evt.set()
        watcher.join(timeout=5.0)

    if rc != 0:
        raise RuntimeError(
            f"Blender runner exited with rc={rc} for job {job_id}:\n"
            + "\n".join(tail_lines[-40:])
        )

    runner_res_path = out_dir / "runner_result.json"
    if not runner_res_path.is_file():
        raise RuntimeError(f"Missing runner_result.json for job {job_id}")
    result = json.loads(runner_res_path.read_text(encoding="utf-8"))

    if result.get("action") == "render_film" and not job.get("no_mux"):
        mux_info = _mux_film_and_contact_sheet(job, result, out_dir)
        result["mux"] = mux_info

    return result


def publish_outputs_to_artifacts(job: dict[str, Any], result: dict[str, Any], out_dir: Path) -> list[Path]:
    """Optionally copy final renders/MP4/.blend/.glb from job out_dir into artifacts/."""
    published: list[Path] = []
    if not job.get("publish_to_artifacts"):
        return published

    art_dir = REPO_ROOT / "artifacts"
    renders_dir = art_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)

    for st in result.get("stills") or []:
        src = out_dir / st["filename"]
        if src.is_file():
            dst = renders_dir / st["filename"]
            shutil.copy2(src, dst)
            published.append(dst)

    mux = result.get("mux") or {}
    mp4_name = mux.get("mp4_filename")
    if mp4_name:
        src = out_dir / mp4_name
        if src.is_file():
            dst = art_dir / mp4_name
            shutil.copy2(src, dst)
            published.append(dst)

    for key in ("blend", "glb"):
        exp = (result.get("exports") or {}).get(key)
        if exp and exp.get("filename"):
            src = out_dir / exp["filename"]
            if src.is_file():
                dst = art_dir / exp["filename"]
                shutil.copy2(src, dst)
                published.append(dst)

    return published


def find_pending_jobs() -> list[Path]:
    if not JOBS_DIR.is_dir():
        return []
    pending: list[Path] = []
    for p in sorted(JOBS_DIR.glob("*.json")):
        job_id = p.stem
        done_marker = RESULTS_DIR / job_id / "result.json"
        if not done_marker.is_file():
            pending.append(p)
    return pending


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GitHub-synced Google Colab GPU Render Worker")
    parser.add_argument("--branch", default=DEFAULT_BRANCH)
    parser.add_argument("--poll-sec", type=float, default=6.0)
    parser.add_argument("--progress-push-sec", type=float, default=90.0)
    parser.add_argument("--cache-root", default=None)
    parser.add_argument("--once", action="store_true", help="Run startup probe + pending jobs once then exit")
    parser.add_argument("--no-git", action="store_true", help="Disable git pull/push (local test mode)")
    args = parser.parse_args(argv)

    worker_file = Path(__file__).resolve()
    initial_worker_hash = _file_sha256(worker_file)

    cache_root = resolve_cache_root(args.cache_root)
    git = GitClient(REPO_ROOT, args.branch, enabled=not args.no_git)

    _log(f"Starting Colab GPU Worker | branch={args.branch} | cache={cache_root}")
    blender_bin = ensure_runtime_tools()
    nvidia_info = detect_nvidia_smi()
    _log(f"Blender={blender_bin} | NVIDIA={nvidia_info}")

    if git.enabled:
        git.sync_pull()

    # Run startup probe so the coordinating agent immediately sees exact GPU & OptiX capabilities
    probe_dir = cache_root / "_startup_probe"
    probe_res = run_blender_job(
        blender_bin,
        "_startup_probe",
        {"action": "probe", "device": "auto"},
        probe_dir,
        probe_dir,
    )
    device_info = probe_res.get("device_info", {})
    _log(
        f"Cycles probe OK: device={device_info.get('cycles_device')} "
        f"backend={device_info.get('compute_backend')} "
        f"enabled={device_info.get('enabled_devices')}"
    )

    def _publish_status(
        state: str,
        *,
        current_job: str | None = None,
        progress: dict[str, Any] | None = None,
        last_completed_job: str | None = None,
        error: str | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "state": state,
            "updated_at": _utc_now(),
            "branch": args.branch,
            "cache_root": str(cache_root),
            "cpu_count": os.cpu_count(),
            "nvidia": nvidia_info,
            "cycles": device_info,
            "current_job": current_job,
            "progress": progress,
            "last_completed_job": last_completed_job,
            "error": _redact(error) if error else None,
        }
        _write_json(STATUS_FILE, payload)
        if git.enabled:
            git.commit_and_push([STATUS_FILE], f"chore(colab): status={state}" + (f" ({current_job})" if current_job else ""))

    last_completed: str | None = None
    _publish_status("idle")
    _log("Worker ONLINE and waiting for jobs in colab_gpu/jobs/*.json ...")

    while True:
        try:
            if git.enabled:
                changed = git.sync_pull()
                if changed:
                    new_hash = _file_sha256(worker_file)
                    if new_hash != initial_worker_hash:
                        _log("Detected update to colab_gpu_worker.py -> reloading worker...")
                        git.cleanup()
                        os.execv(sys.executable, [sys.executable, *sys.argv])

            pending = find_pending_jobs()
            for job_path in pending:
                job_id = job_path.stem
                job = json.loads(job_path.read_text(encoding="utf-8"))
                _log(f"Picked up job '{job_id}' (action={job.get('action')})")

                _publish_status("running", current_job=job_id, last_completed_job=last_completed)

                out_dir = RESULTS_DIR / job_id
                job_cache = cache_root / str(job.get("cache_key") or job_id)
                t_job = time.monotonic()

                def _on_prog(prog: dict[str, Any]) -> None:
                    _publish_status(
                        "running",
                        current_job=job_id,
                        progress=prog,
                        last_completed_job=last_completed,
                    )

                try:
                    res = run_blender_job(
                        blender_bin,
                        job_id,
                        job,
                        out_dir,
                        job_cache,
                        on_progress=_on_prog,
                        progress_push_interval_sec=args.progress_push_sec,
                    )
                    res["job_id"] = job_id
                    res["total_wall_sec"] = round(time.monotonic() - t_job, 2)
                    published_art = publish_outputs_to_artifacts(job, res, out_dir)
                    res["published_artifacts"] = [
                        p.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
                        for p in published_art
                    ]
                    result_json_path = out_dir / "result.json"
                    _write_json(result_json_path, res)

                    # Collect result files to push (skip huge raw frame caches since those live in cache_root)
                    files_to_push: list[Path] = [STATUS_FILE]
                    for item in sorted(out_dir.iterdir()):
                        if item.is_file() and item.name != "runner_result.json":
                            # Guard against GitHub 100 MiB file limit
                            if item.stat().st_size < 95 * 1024 * 1024:
                                files_to_push.append(item)
                            else:
                                _log(f"Skipping push of >95 MiB file {item.name}")
                    files_to_push.extend(published_art)

                    last_completed = job_id
                    _write_json(
                        STATUS_FILE,
                        {
                            "state": "idle",
                            "updated_at": _utc_now(),
                            "branch": args.branch,
                            "cache_root": str(cache_root),
                            "cpu_count": os.cpu_count(),
                            "nvidia": nvidia_info,
                            "cycles": device_info,
                            "current_job": None,
                            "progress": None,
                            "last_completed_job": last_completed,
                            "error": None,
                        },
                    )
                    if git.enabled:
                        git.commit_and_push(
                            files_to_push,
                            f"render(colab): complete job {job_id} [{device_info.get('compute_backend')}]",
                        )
                    _log(f"Job '{job_id}' COMPLETED in {res['total_wall_sec']:.1f}s!")
                except Exception as exc:
                    err_text = _redact(f"{exc}\n{traceback.format_exc()}")
                    _log(f"Job '{job_id}' FAILED: {exc}")
                    fail_json = out_dir / "result.json"
                    _write_json(
                        fail_json,
                        {
                            "status": "error",
                            "job_id": job_id,
                            "completed_at": _utc_now(),
                            "error": err_text[-4000:],
                        },
                    )
                    _write_json(
                        STATUS_FILE,
                        {
                            "state": "idle",
                            "updated_at": _utc_now(),
                            "branch": args.branch,
                            "cache_root": str(cache_root),
                            "cpu_count": os.cpu_count(),
                            "nvidia": nvidia_info,
                            "cycles": device_info,
                            "current_job": None,
                            "progress": None,
                            "last_completed_job": last_completed,
                            "error": str(exc)[:500],
                        },
                    )
                    if git.enabled:
                        git.commit_and_push([fail_json, STATUS_FILE], f"render(colab): error on job {job_id}")

            if args.once:
                break
            time.sleep(max(2.0, float(args.poll_sec)))
        except KeyboardInterrupt:
            _log("Received KeyboardInterrupt; shutting down worker cleanly.")
            break
        except Exception as loop_exc:
            _log(f"Poll loop warning: {loop_exc}")
            if args.once:
                return 1
            time.sleep(max(5.0, float(args.poll_sec)))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
