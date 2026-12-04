"""Procedural 48 kHz 16-bit stereo physics-synced soundtrack synthesis (Feature F19).

Design guarantees:
- 100% pure-NumPy + Python stdlib ``wave`` (ZERO ``bpy``, ``scipy``, ``av``, or external
  audio files; works identically in host ``.venv`` Py 3.12 and Blender 5.2.5 Py 3.13).
- Exact 35.0000 s duration (``1,680,000`` stereo frames at 48,000 Hz) synchronized to the
  20-shot 24 fps storyboard (``S01..S20``) and constant-power stereo bench panning.
- Mastering invariants: zero DC offset (``|mean| < 1e-5``), soft-knee limiter with peak
  ceiling ``<= 0.89`` (zero hard clipping), stereo imaging verified (L > R in Act 1 Argon,
  R > L in Act 4 Neon), and exact digital silence across ``34.80..35.00 s``.
"""

from __future__ import annotations

import hashlib
import math
import wave
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE: int = 48_000
CHANNELS: int = 2
SAMPLE_WIDTH_BYTES: int = 2
DURATION_SEC: float = 35.0
TOTAL_SAMPLES: int = int(round(DURATION_SEC * SAMPLE_RATE))  # 1,680,000
DEFAULT_SEED: int = 20261118
FPS: float = 24.0

# Constant-power stereo panning matching benchtop X layout
PAN_LEFT_PSU: float = -0.78
PAN_ARGON: float = -0.62
PAN_CARBON: float = -0.22
PAN_HYDROGEN: float = 0.22
PAN_NEON: float = 0.62
PAN_RIGHT_PSU: float = 0.78


def _pan_gains(pan: float) -> tuple[float, float]:
    """Constant-power stereo law mapping ``pan in [-1, +1]`` to ``(gain_L, gain_R)``."""
    p = max(-1.0, min(1.0, float(pan)))
    theta = (p + 1.0) * (math.pi * 0.25)
    return math.cos(theta), math.sin(theta)


def _fft_bandpass(
    signal: np.ndarray,
    sr: int,
    f_lo: float | None = None,
    f_hi: float | None = None,
    *,
    rolloff_frac: float = 0.15,
) -> np.ndarray:
    """Zero-phase smooth cosine-tapered FFT bandpass/lowpass/highpass filter (pure NumPy)."""
    n = len(signal)
    if n < 4:
        return signal.copy()
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
    spec = np.fft.rfft(signal)
    mask = np.ones_like(freqs, dtype=np.float64)

    if f_lo is not None and f_lo > 0.0:
        w = max(4.0, f_lo * rolloff_frac)
        lo0 = max(0.0, f_lo - w)
        lo1 = f_lo + w
        t = np.clip((freqs - lo0) / max(lo1 - lo0, 1e-6), 0.0, 1.0)
        mask *= 0.5 * (1.0 - np.cos(math.pi * t))
        mask[freqs < lo0] = 0.0

    if f_hi is not None and f_hi > 0.0:
        w = max(10.0, f_hi * rolloff_frac)
        hi0 = max(0.0, f_hi - w)
        hi1 = f_hi + w
        t = np.clip((freqs - hi0) / max(hi1 - hi0, 1e-6), 0.0, 1.0)
        mask *= 0.5 * (1.0 + np.cos(math.pi * t))
        mask[freqs > hi1] = 0.0

    return np.fft.irfft(spec * mask, n=n)


def _pink_noise(n: int, rng: np.random.Generator, sr: int) -> np.ndarray:
    """Deterministic 1/sqrt(f) pink-shaped noise normalized to unit RMS."""
    white = rng.standard_normal(n)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
    spec = np.fft.rfft(white)
    scale = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
    scale[0] = 0.0
    pink = np.fft.irfft(spec * scale, n=n)
    rms = float(np.sqrt(np.mean(pink * pink)))
    return pink / max(rms, 1e-9)


def _raised_cosine_envelope(
    n: int,
    sr: int,
    fade_in_s: float = 0.02,
    fade_out_s: float = 0.05,
) -> np.ndarray:
    env = np.ones(n, dtype=np.float64)
    fi = min(n, max(0, int(round(fade_in_s * sr))))
    fo = min(n, max(0, int(round(fade_out_s * sr))))
    if fi > 1:
        t = np.linspace(0.0, 1.0, fi, dtype=np.float64)
        env[:fi] *= 0.5 * (1.0 - np.cos(math.pi * t))
    if fo > 1:
        t = np.linspace(0.0, 1.0, fo, dtype=np.float64)
        env[-fo:] *= 0.5 * (1.0 + np.cos(math.pi * t))
    return env


def _add_mono_stem(
    buf: np.ndarray,
    start_s: float,
    mono: np.ndarray,
    pan: float,
    sr: int,
    gain: float = 1.0,
) -> None:
    """Mix a mono stem into stereo buffer ``buf`` at ``start_s`` with constant-power panning."""
    n_total = buf.shape[0]
    i0 = int(round(start_s * sr))
    if i0 >= n_total or len(mono) == 0:
        return
    src_start = 0
    if i0 < 0:
        src_start = -i0
        i0 = 0
    avail = min(n_total - i0, len(mono) - src_start)
    if avail <= 0:
        return
    gl, gr = _pan_gains(pan)
    seg = mono[src_start : src_start + avail] * float(gain)
    buf[i0 : i0 + avail, 0] += seg * gl
    buf[i0 : i0 + avail, 1] += seg * gr


def _add_stereo_stem(
    buf: np.ndarray,
    start_s: float,
    left: np.ndarray,
    right: np.ndarray,
    sr: int,
    gain: float = 1.0,
) -> None:
    n_total = buf.shape[0]
    i0 = int(round(start_s * sr))
    if i0 >= n_total or len(left) == 0:
        return
    src_start = 0
    if i0 < 0:
        src_start = -i0
        i0 = 0
    avail = min(n_total - i0, len(left) - src_start, len(right) - src_start)
    if avail <= 0:
        return
    buf[i0 : i0 + avail, 0] += left[src_start : src_start + avail] * float(gain)
    buf[i0 : i0 + avail, 1] += right[src_start : src_start + avail] * float(gain)


def _stochastic_envelope(
    n: int,
    sr: int,
    rng: np.random.Generator,
    *,
    f_lo: float,
    f_hi: float,
    depth: float = 0.25,
) -> np.ndarray:
    """Smooth physical stochastic turbulence modulation envelope (mean 1.0, strictly positive)."""
    raw = _fft_bandpass(rng.standard_normal(n), sr, f_lo=f_lo, f_hi=f_hi, rolloff_frac=0.35)
    rms = float(np.sqrt(np.mean(raw * raw)))
    norm = raw / max(rms, 1e-9)
    return np.clip(1.0 + float(depth) * norm, 0.35, 1.85)


def _synth_lab_room_ir(sr: int, rng: np.random.Generator, dur_s: float = 0.40) -> np.ndarray:
    """Deterministic stereo early-reflection + frequency-damped dark-lab room impulse response."""
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    ir = np.zeros((n, 2), dtype=np.float64)

    # Distinct early bench/wall reflections (asymmetric L/R for natural 3D lab width)
    early_taps = (
        (0.0085, 0.42, 0.31),
        (0.0142, 0.28, 0.38),
        (0.0215, 0.24, 0.19),
        (0.0310, 0.17, 0.22),
        (0.0445, 0.12, 0.14),
        (0.0610, 0.09, 0.08),
    )
    for delay_s, gl, gr in early_taps:
        idx = int(round(delay_s * sr))
        if 0 <= idx < n:
            ir[idx, 0] += gl
            ir[idx, 1] += gr

    # Decorrelated exponential diffuse tail with progressive air/wall high-frequency damping
    for ch in range(2):
        noise = rng.standard_normal(n)
        tail_lo = _fft_bandpass(noise, sr, f_lo=90.0, f_hi=1800.0) * np.exp(-t / 0.095)
        tail_hi = _fft_bandpass(rng.standard_normal(n), sr, f_lo=1800.0, f_hi=5200.0) * np.exp(-t / 0.042)
        fade_in = np.clip((t - 0.008) / 0.020, 0.0, 1.0)
        ir[:, ch] += 0.22 * (tail_lo + 0.45 * tail_hi) * fade_in
        ir[:, ch] *= _raised_cosine_envelope(n, sr, fade_in_s=0.002, fade_out_s=0.06)

    # Normalize IR energy so wet blend ratio is predictable and level-safe
    energy = float(np.sqrt(0.5 * (np.sum(ir[:, 0] ** 2) + np.sum(ir[:, 1] ** 2))))
    ir /= max(energy, 1e-6)
    return ir


def _fft_convolve_stereo(signal: np.ndarray, ir: np.ndarray) -> np.ndarray:
    """Fast pure-NumPy linear FFT convolution returning same length as ``signal``."""
    n = signal.shape[0]
    m = ir.shape[0]
    n_fft = 1 << int(math.ceil(math.log2(max(8, n + m - 1))))
    out = np.empty_like(signal, dtype=np.float64)
    for ch in range(signal.shape[1]):
        conv = np.fft.irfft(
            np.fft.rfft(signal[:, ch], n=n_fft) * np.fft.rfft(ir[:, ch], n=n_fft),
            n=n_fft,
        )
        out[:, ch] = conv[:n]
    return out


def _synth_toggle_clack(
    sr: int,
    rng: np.random.Generator,
    modes_hz: tuple[float, float, float],
) -> np.ndarray:
    """Two-stage metallic SPST bat-handle toggle detent + spring snap + lamination inrush (~0.30 s)."""
    dur = 0.30
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Stage 1 (t = 0..10 ms): spring-detent preload scrape before over-center throw
    preload_raw = _fft_bandpass(rng.standard_normal(n), sr, f_lo=1800.0, f_hi=6200.0)
    preload_env = np.clip(t / 0.004, 0.0, 1.0) * np.exp(-np.maximum(0.0, t - 0.004) / 0.0045)
    preload = 0.32 * preload_raw * preload_env

    # Stage 2 (t0 = 11 ms): crisp high-velocity metallic contact snap
    t_snap = np.maximum(0.0, t - 0.011)
    snap_mask = t >= 0.011
    click_raw = _fft_bandpass(rng.standard_normal(n), sr, f_lo=2600.0, f_hi=9400.0)
    click = snap_mask * click_raw * np.exp(-t_snap / 0.0024) * 1.45

    # Damped steel faceplate & brass toggle nut modal ring
    metal = np.zeros(n, dtype=np.float64)
    for idx, f_hz in enumerate(modes_hz):
        amp = 0.44 / (idx + 1)
        tau = 0.0095 / (1.0 + 0.25 * idx)
        metal += snap_mask * amp * np.sin(2.0 * math.pi * f_hz * t_snap) * np.exp(-t_snap / tau)

    # Transformer lamination magnetic inrush thump (60/120 Hz + brief 240 Hz surge)
    t_in = np.maximum(0.0, t - 0.014)
    in_mask = t >= 0.014
    thump = in_mask * (
        0.34 * np.sin(2.0 * math.pi * 120.0 * t_in) * np.exp(-t_in / 0.038)
        + 0.22 * np.sin(2.0 * math.pi * 60.0 * t_in) * np.exp(-t_in / 0.065)
        + 0.12 * np.sin(2.0 * math.pi * 240.0 * t_in) * np.exp(-t_in / 0.020)
    )
    onset = in_mask * 0.15 * (
        np.sin(2.0 * math.pi * 60.0 * t_in) + 0.55 * np.sin(2.0 * math.pi * 120.0 * t_in)
    ) * np.clip(t_in / 0.055, 0.0, 1.0) * _raised_cosine_envelope(n, sr, 0.002, 0.06)

    sig = preload + click + metal + thump + onset
    peak = float(np.max(np.abs(sig)))
    return sig / max(peak, 1e-6)


def _synth_hv_breakdown_zap(
    dur_s: float,
    sr: int,
    rng: np.random.Generator,
    *,
    num_spikes: int = 10,
    ping_hz: float = 4200.0,
    tube_ping_hz: float | None = None,
) -> np.ndarray:
    """Stochastic high-voltage dielectric breakdown lightning snaps + glass capillary ping."""
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    out = np.zeros(n, dtype=np.float64)

    # Underlying ionized ozone crackle bed
    crackle = _fft_bandpass(rng.standard_normal(n), sr, f_lo=1600.0, f_hi=13500.0)
    bed_env = np.sin(math.pi * np.clip(t / dur_s, 0.0, 1.0)) ** 0.72
    out += 0.24 * crackle * bed_env

    # Multi-stroke stepped-leader plasma discharge spikes
    spike_times = np.sort(rng.uniform(0.018, dur_s - 0.045, size=num_spikes))
    for idx, st in enumerate(spike_times):
        dt = t - st
        active = dt >= 0.0
        amp = 0.62 + 0.58 * math.exp(-(((st / dur_s) - 0.50) / 0.24) ** 2)
        env = np.zeros(n, dtype=np.float64)
        env[active] = np.exp(-dt[active] / rng.uniform(0.0032, 0.0095))
        burst_noise = _fft_bandpass(rng.standard_normal(n), sr, f_lo=1800.0, f_hi=14200.0)
        snap_f = ping_hz * rng.uniform(0.86, 1.18)
        snap = np.sin(2.0 * math.pi * snap_f * np.maximum(dt, 0.0))
        # Subtle 120 Hz plasma current surge body
        body = 0.16 * np.sin(2.0 * math.pi * 180.0 * np.maximum(dt, 0.0)) * np.exp(-np.maximum(dt, 0.0) / 0.018)
        out += amp * env * (0.72 * burst_noise + 0.30 * snap) + active * amp * body
        if tube_ping_hz is not None and idx == num_spikes // 2:
            ping_env = np.zeros(n, dtype=np.float64)
            ping_env[active] = np.exp(-dt[active] / 0.050)
            out += (
                0.48
                * ping_env
                * (
                    np.sin(2.0 * math.pi * tube_ping_hz * np.maximum(dt, 0.0))
                    + 0.35 * np.sin(2.0 * math.pi * (tube_ping_hz * 2.94) * np.maximum(dt, 0.0))
                )
            )

    out *= _raised_cosine_envelope(n, sr, 0.004, 0.04)
    peak = float(np.max(np.abs(out)))
    return out / max(peak, 1e-6)


def _synth_hv_hum(
    dur_s: float,
    sr: int,
    rng: np.random.Generator,
    *,
    harmonics: tuple[tuple[int, float], ...],
    corona_hz: tuple[float, float] = (1500.0, 3200.0),
    corona_level: float = 0.06,
    fade_in_s: float = 0.18,
    fade_out_s: float = 0.75,
) -> np.ndarray:
    """60 Hz HV transformer core magnetostriction hum + delicate stochastic micro-corona ticks."""
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    hum = np.zeros(n, dtype=np.float64)
    for idx, (mult, weight) in enumerate(harmonics):
        # Tiny deterministic phase offsets prevent artificial sawtooth peak alignment
        hum += weight * np.sin(2.0 * math.pi * (60.0 * mult) * t + 0.37 * idx)
    # 120 Hz discharge ripple + gentle thermal drift
    ac_mod = 0.91 + 0.07 * np.sin(2.0 * math.pi * 120.0 * t) + 0.02 * np.sin(2.0 * math.pi * 0.45 * t)

    # Continuous corona hiss + sparse organic micro-corona ticks
    corona = _fft_bandpass(rng.standard_normal(n), sr, f_lo=corona_hz[0], f_hi=corona_hz[1])
    corona /= max(float(np.sqrt(np.mean(corona * corona))), 1e-6)
    corona_env = _stochastic_envelope(n, sr, rng, f_lo=1.5, f_hi=14.0, depth=0.30)

    n_ticks = max(4, int(round(dur_s * 3.5)))
    tick_times = rng.uniform(0.25, max(0.3, dur_s - 0.3), size=n_ticks)
    ticks = np.zeros(n, dtype=np.float64)
    for tt in tick_times:
        i0 = int(round(tt * sr))
        span = min(int(round(0.012 * sr)), n - i0)
        if span > 16:
            lt = np.arange(span, dtype=np.float64) / float(sr)
            pulse = rng.standard_normal(span) * np.exp(-lt / 0.0016)
            ticks[i0 : i0 + span] += rng.uniform(0.25, 0.65) * pulse
    ticks = _fft_bandpass(ticks, sr, f_lo=3200.0, f_hi=10500.0)
    ticks_rms = float(np.sqrt(np.mean(ticks * ticks)))
    if ticks_rms > 1e-8:
        ticks = ticks * (0.045 / ticks_rms)

    sig = hum * ac_mod + corona_level * corona * corona_env + ticks
    sig *= _raised_cosine_envelope(n, sr, fade_in_s=fade_in_s, fade_out_s=fade_out_s)
    rms = float(np.sqrt(np.mean(sig * sig)))
    return sig / max(rms, 1e-6)


def _synth_valve_turn_and_hiss(
    turn_dur_s: float,
    hiss_dur_s: float,
    sr: int,
    rng: np.random.Generator,
    *,
    brass_band: tuple[float, float],
    hiss_band: tuple[float, float],
) -> np.ndarray:
    """Brass-on-brass tapered turret valve turn + pressurized orifice gas flow hiss."""
    total_s = max(turn_dur_s, hiss_dur_s)
    n = int(round(total_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    out = np.zeros(n, dtype=np.float64)

    n_turn = min(n, int(round(turn_dur_s * sr)))
    if n_turn > 8:
        tt = t[:n_turn]
        fric = _fft_bandpass(rng.standard_normal(n_turn), sr, f_lo=brass_band[0], f_hi=brass_band[1])
        fric /= max(float(np.sqrt(np.mean(fric * fric))), 1e-6)
        slip = 0.72 + 0.28 * np.sin(2.0 * math.pi * 10.5 * tt + 0.4 * np.sin(2.0 * math.pi * 3.1 * tt))
        turn_env = np.sin(math.pi * (tt / turn_dur_s)) ** 0.75
        out[:n_turn] += 0.62 * fric * slip * turn_env
        stop_dt = np.maximum(0.0, tt - (turn_dur_s - 0.04))
        stop_mask = tt >= (turn_dur_s - 0.04)
        out[:n_turn] += (
            0.34
            * stop_mask
            * (
                np.sin(2.0 * math.pi * 1850.0 * stop_dt)
                + 0.40 * np.sin(2.0 * math.pi * 3120.0 * stop_dt)
            )
            * np.exp(-stop_dt / 0.0075)
        )

    hiss = _fft_bandpass(rng.standard_normal(n), sr, f_lo=hiss_band[0], f_hi=hiss_band[1])
    hiss /= max(float(np.sqrt(np.mean(hiss * hiss))), 1e-6)
    hiss_turb = _stochastic_envelope(n, sr, rng, f_lo=2.0, f_hi=12.0, depth=0.14)
    ramp = np.clip((t - 0.25 * turn_dur_s) / max(0.55 * turn_dur_s, 0.05), 0.0, 1.0)
    hiss_env = (ramp ** 1.2) * _raised_cosine_envelope(n, sr, fade_in_s=0.01, fade_out_s=0.08)
    out += 0.44 * hiss * hiss_turb * hiss_env
    return out


def _synth_needle_ticks(dur_s: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Fine knurled brass needle-valve micro-thread clicks during S07."""
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    out = np.zeros(n, dtype=np.float64)
    tick_times = np.linspace(0.06, dur_s - 0.08, 7)
    for st in tick_times:
        dt = t - st
        mask = dt >= 0.0
        env = np.zeros(n, dtype=np.float64)
        env[mask] = np.exp(-dt[mask] / 0.0036)
        tick = _fft_bandpass(rng.standard_normal(n), sr, f_lo=3100.0, f_hi=7200.0)
        ring = 0.28 * np.sin(2.0 * math.pi * 4150.0 * np.maximum(dt, 0.0)) * env
        out += 0.62 * env * tick + ring
    return out


def _synth_flame_whoosh_and_roar(
    dur_s: float,
    sr: int,
    rng: np.random.Generator,
    *,
    whoosh_dur_s: float,
    whoosh_band: tuple[float, float],
    roar_band: tuple[float, float],
    whoosh_gain: float,
    roar_gain: float,
    turbulence_freqs: tuple[float, float] = (3.2, 6.7),
    formant_hz: float | None = None,
    fade_out_s: float = 0.75,
) -> np.ndarray:
    """Physical combustion ignition pressure-wave WHOOSH + 3-band stochastic Brownian flame turbulence."""
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    out = np.zeros(n, dtype=np.float64)

    # 1. Explosive thermal expansion WHOOSH burst + sub-pressure wave
    n_w = min(n, int(round((whoosh_dur_s + 0.16) * sr)))
    tw = t[:n_w]
    w_src = _pink_noise(n_w, rng, sr)
    w_filt = _fft_bandpass(w_src, sr, f_lo=whoosh_band[0], f_hi=whoosh_band[1])
    w_filt /= max(float(np.sqrt(np.mean(w_filt * w_filt))), 1e-6)
    attack = np.clip(tw / max(0.20 * whoosh_dur_s, 0.02), 0.0, 1.0) ** 1.45
    decay = np.exp(-np.maximum(0.0, tw - 0.20 * whoosh_dur_s) / (0.33 * whoosh_dur_s))
    w_env = attack * decay
    sub_f = 0.5 * (whoosh_band[0] + min(whoosh_band[1], 170.0))
    # Frequency-gliding pressure pop mimicking expanding gas kernel
    sub_phase = 2.0 * math.pi * sub_f * (tw + 0.18 * np.exp(-tw / 0.09) * 0.09)
    sub_thump = 0.36 * np.sin(sub_phase) * np.exp(-tw / (0.26 * whoosh_dur_s))
    out[:n_w] += whoosh_gain * (w_filt * w_env + sub_thump * attack)

    # 2. 3-band stochastic Brownian turbulence (zero robotic periodic sine flutter!)
    f_lo, f_hi = roar_band
    f_mid1 = min(f_hi * 0.60, max(f_lo * 2.4, 260.0))
    f_mid2 = min(f_hi * 0.90, max(f_mid1 * 2.2, 1100.0))

    # Band A: Low buoyancy flutter (modulated by 1.5..5.5 Hz stochastic envelope)
    b_low = _fft_bandpass(_pink_noise(n, rng, sr), sr, f_lo=f_lo, f_hi=f_mid1)
    b_low /= max(float(np.sqrt(np.mean(b_low * b_low))), 1e-6)
    env_low = _stochastic_envelope(n, sr, rng, f_lo=1.2, f_hi=max(4.5, turbulence_freqs[0] * 1.4), depth=0.34)

    # Band B: Turbulent combustion mid-roar (modulated by 4..14 Hz eddy envelope)
    b_mid = _fft_bandpass(_pink_noise(n, rng, sr), sr, f_lo=f_mid1 * 0.85, f_hi=f_mid2)
    b_mid /= max(float(np.sqrt(np.mean(b_mid * b_mid))), 1e-6)
    env_mid = _stochastic_envelope(n, sr, rng, f_lo=3.5, f_hi=max(10.0, turbulence_freqs[1] * 1.6), depth=0.26)

    # Band C: Fine premix jet hiss
    b_hi = _fft_bandpass(rng.standard_normal(n), sr, f_lo=f_mid2 * 0.85, f_hi=max(f_hi, f_mid2 * 1.6))
    b_hi /= max(float(np.sqrt(np.mean(b_hi * b_hi))), 1e-6)
    env_hi = _stochastic_envelope(n, sr, rng, f_lo=6.0, f_hi=18.0, depth=0.16)

    if f_lo < 300.0:
        # Rich luminous CH4 diffusion flame: deep warm rumble + billowing mid roar + subtle hiss
        roar_mix = 0.56 * b_low * env_low + 0.34 * b_mid * env_mid + 0.14 * b_hi * env_hi
    else:
        # Clean lean premixed H2 jet: airy mid-high laminar hiss + nozzle formant
        roar_mix = 0.22 * b_low * env_low + 0.44 * b_mid * env_mid + 0.42 * b_hi * env_hi

    if formant_hz is not None:
        formant = _fft_bandpass(
            rng.standard_normal(n),
            sr,
            f_lo=formant_hz * 0.78,
            f_hi=formant_hz * 1.26,
        )
        formant /= max(float(np.sqrt(np.mean(formant * formant))), 1e-6)
        roar_mix = 0.76 * roar_mix + 0.24 * formant * env_mid

    roar_mix /= max(float(np.sqrt(np.mean(roar_mix * roar_mix))), 1e-6)
    roar_env = np.clip(t / max(0.45 * whoosh_dur_s, 0.05), 0.0, 1.0) * _raised_cosine_envelope(
        n, sr, fade_in_s=0.01, fade_out_s=fade_out_s
    )
    out += roar_gain * roar_mix * roar_env
    return out


def _synth_end_card_chord(dur_s: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Lush harmonic-bloom Dmaj9 glass-pad swell + lock-up bell shimmer for S20 (f715..f835)."""
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)

    notes_hz = (
        (73.42, 0.24),   # D2
        (110.00, 0.28),  # A2
        (146.83, 0.34),  # D3
        (185.00, 0.26),  # F#3
        (220.00, 0.30),  # A3
        (329.63, 0.22),  # E4 (major 9th)
        (440.00, 0.18),  # A4
        (587.33, 0.10),  # D5 (shimmer)
    )
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    # Progressive harmonic filter bloom: higher partials swell cleanly as the sparkle locks up
    bloom = np.clip((t - 0.15) / 1.15, 0.0, 1.0)
    bloom = bloom * bloom * (3.0 - 2.0 * bloom)

    for idx, (freq, amp) in enumerate(notes_hz):
        detune = 0.34 if (idx % 2 == 0) else -0.27
        ot_gain = 0.08 + 0.16 * bloom
        l_wave = (
            np.sin(2.0 * math.pi * (freq + detune) * t)
            + ot_gain * np.sin(2.0 * math.pi * 2.0 * (freq + detune) * t + 0.3)
            + (0.04 * bloom) * np.sin(2.0 * math.pi * 3.0 * (freq + detune) * t + 0.9)
        )
        r_wave = (
            np.sin(2.0 * math.pi * (freq - detune) * t + 0.2)
            + ot_gain * np.sin(2.0 * math.pi * 2.0 * (freq - detune) * t + 0.7)
            + (0.04 * bloom) * np.sin(2.0 * math.pi * 3.0 * (freq - detune) * t + 1.3)
        )
        breath = 0.92 + 0.08 * np.sin(2.0 * math.pi * (0.26 + 0.045 * idx) * t)
        left += amp * l_wave * breath
        right += amp * r_wave * breath

    # Subtle crystalline chime harmonic at logo lock-up (~1.18 s into S20 = f744)
    t_ch = t - 1.18
    ch_mask = t_ch >= 0.0
    dt_ch = np.maximum(0.0, t_ch)
    chime_env = ch_mask * np.clip(dt_ch / 0.018, 0.0, 1.0) * np.exp(-dt_ch / 0.85)
    left += 0.085 * chime_env * (
        np.sin(2.0 * math.pi * 1174.66 * dt_ch) + 0.35 * np.sin(2.0 * math.pi * 1760.00 * dt_ch)
    )
    right += 0.085 * chime_env * (
        np.sin(2.0 * math.pi * 1175.40 * dt_ch + 0.4) + 0.35 * np.sin(2.0 * math.pi * 1760.80 * dt_ch + 0.6)
    )

    # Smooth 0.72 s attack peaking at ~30.5 s, sustained hold, raised-cosine decay to 34.78 s
    env = np.ones(n, dtype=np.float64)
    att_n = min(n, int(round(0.72 * sr)))
    if att_n > 1:
        u = np.linspace(0.0, 1.0, att_n, dtype=np.float64)
        env[:att_n] = 0.5 * (1.0 - np.cos(math.pi * u))
    dec_start = int(round(max(0.75, dur_s - 1.58) * sr))
    dec_n = max(1, n - dec_start)
    if dec_n > 1:
        u = np.linspace(0.0, 1.0, dec_n, dtype=np.float64)
        env[dec_start:] *= 0.5 * (1.0 + np.cos(math.pi * u))

    left *= env
    right *= env
    rms = float(np.sqrt(0.5 * (np.mean(left * left) + np.mean(right * right))))
    scale = 1.0 / max(rms, 1e-6)
    return left * scale, right * scale


def synthesize_soundtrack(
    *,
    duration_sec: float = DURATION_SEC,
    sample_rate: int = SAMPLE_RATE,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Synthesize the complete 35.0 s, 48 kHz stereo float64 physics-synced soundtrack."""
    sr = int(sample_rate)
    n_total = int(round(float(duration_sec) * sr))
    rng = np.random.default_rng(int(seed))
    lab_buf = np.zeros((n_total, CHANNELS), dtype=np.float64)

    # 1. Dark-Lab Ambient Harmonic Bed (0.00 - 29.75 s)
    bed_dur = min(29.75, duration_sec)
    n_bed = int(round(bed_dur * sr))
    t_bed = np.arange(n_bed, dtype=np.float64) / float(sr)
    bed_l = np.zeros(n_bed, dtype=np.float64)
    bed_r = np.zeros(n_bed, dtype=np.float64)
    for freq, amp in ((55.0, 0.42), (110.0, 0.30), (164.81, 0.16), (246.94, 0.08)):
        bed_l += amp * np.sin(2.0 * math.pi * (freq - 0.18) * t_bed)
        bed_r += amp * np.sin(2.0 * math.pi * (freq + 0.18) * t_bed + 0.4)
    room_air = _fft_bandpass(_pink_noise(n_bed, rng, sr), sr, f_lo=28.0, f_hi=260.0)
    room_air /= max(float(np.sqrt(np.mean(room_air * room_air))), 1e-6)
    bed_env = _raised_cosine_envelope(n_bed, sr, fade_in_s=0.80, fade_out_s=0.75)
    _add_stereo_stem(
        lab_buf,
        0.0,
        (bed_l + 0.22 * room_air) * bed_env,
        (bed_r + 0.22 * room_air) * bed_env,
        sr,
        gain=0.030,
    )

    # 2. Left PSU Toggle CLACK + Inrush Buzz (S02 f064 = 2.667 s)
    clack_l = _synth_toggle_clack(sr, rng, (1920.0, 3410.0, 5820.0))
    _add_mono_stem(lab_buf, 64.0 / FPS, clack_l, PAN_LEFT_PSU, sr, gain=0.22)

    # 3. Argon HV Breakdown Forked-Arc ZAP/CRACKLE (S03 f078..f088 = 3.25..3.67 s)
    zap_ar = _synth_hv_breakdown_zap(0.44, sr, rng, num_spikes=10, ping_hz=4200.0, tube_ping_hz=640.0)
    _add_mono_stem(lab_buf, 78.0 / FPS, zap_ar, PAN_ARGON, sr, gain=0.38)

    # Camera-proximity perspective attenuation during Act 4 Neon macro (S15..S18)
    def _neon_act_duck(start_s: float, n_len: int) -> np.ndarray:
        t_abs = start_s + np.arange(n_len, dtype=np.float64) / float(sr)
        duck = np.ones(n_len, dtype=np.float64)
        m1 = (t_abs >= 19.2) & (t_abs < 20.0)
        duck[m1] = 1.0 - 0.50 * (0.5 * (1.0 - np.cos(math.pi * (t_abs[m1] - 19.2) / 0.8)))
        m2 = (t_abs >= 20.0) & (t_abs <= 25.0)
        duck[m2] = 0.50
        m3 = (t_abs > 25.0) & (t_abs < 25.5)
        duck[m3] = 0.50 + 0.50 * (0.5 * (1.0 - np.cos(math.pi * (t_abs[m3] - 25.0) / 0.5)))
        return duck

    # 4. Argon 60 Hz HV Transformer Magnetostriction Hum (3.30..29.75 s)
    hum_ar = _synth_hv_hum(
        max(0.1, bed_dur - 3.30),
        sr,
        rng,
        harmonics=((1, 1.0), (2, 0.65), (3, 0.42), (4, 0.20), (5, 0.14)),
        corona_hz=(1600.0, 3400.0),
        corona_level=0.06,
    )
    hum_ar *= _neon_act_duck(3.30, len(hum_ar))
    _add_mono_stem(lab_buf, 3.30, hum_ar, PAN_ARGON, sr, gain=0.062)

    # 5. Carbon Brass Valve Turn + CH4 Gas Hiss (S06 f190..f247 = 7.917..10.292 s)
    c_valve = _synth_valve_turn_and_hiss(
        turn_dur_s=0.72,
        hiss_dur_s=2.40,
        sr=sr,
        rng=rng,
        brass_band=(950.0, 2300.0),
        hiss_band=(2200.0, 8500.0),
    )
    _add_mono_stem(lab_buf, 190.0 / FPS, c_valve, PAN_CARBON, sr, gain=0.068)

    # 6. Carbon Needle-Valve Knurl Ticks (S07 f217..f237 = 9.042..9.875 s)
    c_needle = _synth_needle_ticks(0.84, sr, rng)
    _add_mono_stem(lab_buf, 217.0 / FPS, c_needle, PAN_CARBON, sr, gain=0.075)

    # 7. Carbon Ignition WHOOSH + 3-Band Turbulent Soot Roar (S08 f247 = 10.292..29.75 s)
    c_start = 247.0 / FPS
    c_flame = _synth_flame_whoosh_and_roar(
        max(0.1, bed_dur - c_start),
        sr,
        rng,
        whoosh_dur_s=0.56,
        whoosh_band=(75.0, 480.0),
        roar_band=(80.0, 760.0),
        whoosh_gain=0.36,
        roar_gain=0.095,
        turbulence_freqs=(3.2, 6.7),
    )
    c_flame *= _neon_act_duck(c_start, len(c_flame))
    _add_mono_stem(lab_buf, c_start, c_flame, PAN_CARBON, sr, gain=1.0)

    # 8. Hydrogen Brass Valve Turn + High-Freq H2 Hiss (S11 f348..f402 = 14.500..16.750 s)
    h_valve = _synth_valve_turn_and_hiss(
        turn_dur_s=0.72,
        hiss_dur_s=2.26,
        sr=sr,
        rng=rng,
        brass_band=(1050.0, 2500.0),
        hiss_band=(3800.0, 12500.0),
    )
    _add_mono_stem(lab_buf, 348.0 / FPS, h_valve, PAN_HYDROGEN, sr, gain=0.062)

    # 9. Hydrogen Crisp Starting-Vortex WHOOSH + Clean Jet Hiss (S13 f401 = 16.708..29.75 s)
    h_start = 401.0 / FPS
    h_flame = _synth_flame_whoosh_and_roar(
        max(0.1, bed_dur - h_start),
        sr,
        rng,
        whoosh_dur_s=0.38,
        whoosh_band=(180.0, 1600.0),
        roar_band=(550.0, 5200.0),
        whoosh_gain=0.23,
        roar_gain=0.062,
        turbulence_freqs=(4.5, 8.9),
        formant_hz=1200.0,
    )
    _add_mono_stem(lab_buf, h_start, h_flame, PAN_HYDROGEN, sr, gain=1.0)

    # 10. Right PSU Toggle CLACK + Inrush Buzz (S16 f520 = 21.667 s)
    clack_r = _synth_toggle_clack(sr, rng, (2050.0, 3580.0, 6010.0))
    _add_mono_stem(lab_buf, 520.0 / FPS, clack_r, PAN_RIGHT_PSU, sr, gain=0.24)

    # 11. Neon HV Breakdown Forked-Arc ZAP (S17 f536..f547 = 22.333..22.792 s)
    zap_ne = _synth_hv_breakdown_zap(
        0.46,
        sr,
        rng,
        num_spikes=12,
        ping_hz=4800.0,
        tube_ping_hz=600.0,
    )
    _add_mono_stem(lab_buf, 536.0 / FPS, zap_ne, PAN_NEON, sr, gain=0.45)

    # 12. Neon 60 Hz HV Hum + Sizzle (22.38..29.75 s)
    hum_ne = _synth_hv_hum(
        max(0.1, bed_dur - 22.38),
        sr,
        rng,
        harmonics=((1, 1.0), (2, 0.70), (3, 0.48), (5, 0.24), (7, 0.12)),
        corona_hz=(2100.0, 4800.0),
        corona_level=0.085,
    )
    _add_mono_stem(lab_buf, 22.38, hum_ne, PAN_NEON, sr, gain=0.095)

    # Apply subtle physical small dark-lab room acoustics (14% wet stereo RIR convolution)
    # on physical laboratory stems BEFORE S20 musical end-card lockup!
    lab_ir = _synth_lab_room_ir(sr, rng, dur_s=0.40)
    lab_wet = _fft_convolve_stereo(lab_buf, lab_ir)
    buf = 0.90 * lab_buf + 0.14 * lab_wet

    # 13. S20 Gemini Major-9th Glass-Pad Musical Chord Swell (29.79..34.78 s)
    if duration_sec > 29.85:
        chord_start = 715.0 / FPS  # 29.7917 s
        chord_end = min(34.78, duration_sec - 0.05)
        if chord_end > chord_start + 0.1:
            cl, cr = _synth_end_card_chord(chord_end - chord_start, sr)
            _add_stereo_stem(buf, chord_start, cl, cr, sr, gain=0.088)

    # ------------------------------------------------------------------
    # Mastering: Zero-Phase DC Removal (<18 Hz) + Soft-Knee Limiter (<=0.85) + Clean Tail Silence
    # ------------------------------------------------------------------
    for ch in range(CHANNELS):
        col = _fft_bandpass(buf[:, ch], sr, f_lo=18.0, f_hi=None, rolloff_frac=0.25)
        col -= float(np.mean(col))
        buf[:, ch] = col

    # Exact digital silence across terminal 200 ms (34.80..35.00 s) with 15 ms micro-fade
    silence_idx = min(n_total, int(round(34.80 * sr)))
    if silence_idx < n_total:
        fade_len = min(silence_idx, int(round(0.015 * sr)))
        if fade_len > 1:
            t_f = np.linspace(0.0, 1.0, fade_len, dtype=np.float64)
            ramp = 0.5 * (1.0 + np.cos(math.pi * t_f))
            buf[silence_idx - fade_len : silence_idx, :] *= ramp[:, None]
        buf[silence_idx:, :] = 0.0

    # Soft-knee tanh limiter above 0.80 + strict <= 0.85 (-1.4 dBFS) ceiling so AAC never clips > 1.0
    knee = 0.80
    abs_val = np.abs(buf)
    over = abs_val > knee
    if np.any(over):
        excess = (abs_val[over] - knee) / (0.85 - knee)
        limited = knee + (0.85 - knee) * np.tanh(excess)
        buf[over] = np.sign(buf[over]) * limited

    peak_abs = float(np.max(np.abs(buf)))
    if peak_abs > 0.85:
        buf *= 0.85 / peak_abs

    # Re-zero tiny residual DC outside silent tail
    if silence_idx > 0:
        for ch in range(CHANNELS):
            mean_v = float(np.mean(buf[:silence_idx, ch]))
            if abs(mean_v) > 1e-6:
                buf[:silence_idx, ch] -= mean_v
        buf[silence_idx:, :] = 0.0

    return buf


def _rms_dbfs(arr: np.ndarray) -> float:
    if arr.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(arr * arr)))
    if rms <= 1e-10:
        return -120.0
    return 20.0 * math.log10(rms)


def analyze_stereo_metrics(stereo: np.ndarray, sample_rate: int = SAMPLE_RATE) -> dict[str, Any]:
    """Compute verification metrics (RMS, peaks, stereo balance, DC offset, silent tail)."""
    sr = int(sample_rate)
    n = stereo.shape[0]

    def _window_rms(t0: float, t1: float, ch: int) -> float:
        i0 = max(0, min(n, int(round(t0 * sr))))
        i1 = max(i0, min(n, int(round(t1 * sr))))
        seg = stereo[i0:i1, ch]
        if seg.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(seg * seg)))

    tail_start = int(round(34.80 * sr))
    tail_rms = _rms_dbfs(stereo[tail_start:, :]) if tail_start < n else -120.0
    peak_abs = float(np.max(np.abs(stereo))) if stereo.size > 0 else 0.0
    dc_left = float(np.mean(stereo[:, 0])) if n > 0 else 0.0
    dc_right = float(np.mean(stereo[:, 1])) if n > 0 else 0.0

    return {
        "total_frames": int(n),
        "sample_rate": sr,
        "channels": int(stereo.shape[1]),
        "duration_sec": round(n / float(sr), 6),
        "peak_abs": round(peak_abs, 6),
        "rms_dbfs": round(_rms_dbfs(stereo), 2),
        "dc_offset_left": round(dc_left, 8),
        "dc_offset_right": round(dc_right, 8),
        "argon_window_rms_l": round(_window_rms(2.65, 6.15, 0), 6),
        "argon_window_rms_r": round(_window_rms(2.65, 6.15, 1), 6),
        "neon_window_rms_l": round(_window_rms(21.65, 25.10, 0), 6),
        "neon_window_rms_r": round(_window_rms(21.65, 25.10, 1), 6),
        "carbon_peak_dbfs": round(_rms_dbfs(stereo[int(10.25 * sr) : int(10.85 * sr), :]), 2),
        "end_card_peak_dbfs": round(_rms_dbfs(stereo[int(30.2 * sr) : int(31.2 * sr), :]), 2),
        "tail_rms_dbfs": round(tail_rms, 2),
    }


def write_soundtrack_wav(
    output_path: str | Path,
    *,
    duration_sec: float = DURATION_SEC,
    sample_rate: int = SAMPLE_RATE,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Synthesize and save 48 kHz 16-bit stereo PCM WAV soundtrack."""
    stereo = synthesize_soundtrack(
        duration_sec=duration_sec,
        sample_rate=sample_rate,
        seed=seed,
    )
    pcm16 = np.clip(np.rint(stereo * 32767.0), -32767, 32767).astype("<i2")
    raw_bytes = pcm16.tobytes()

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_p), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH_BYTES)
        wf.setframerate(int(sample_rate))
        wf.writeframes(raw_bytes)

    wav_bytes = out_p.read_bytes()
    metrics = analyze_stereo_metrics(stereo, sample_rate=sample_rate)
    metrics["output_path"] = str(out_p)
    metrics["bytes"] = len(wav_bytes)
    metrics["sha256"] = hashlib.sha256(wav_bytes).hexdigest()
    return metrics
