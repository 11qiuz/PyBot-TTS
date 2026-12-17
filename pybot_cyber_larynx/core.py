"""Unified Physical Cyber Larynx Core (Zero Neural Networks, 24 kHz / 5 ms / 513-bin).

Unifies the three independently perfected vocal-cord engines of PyBotTTS behind ONE
shared `LarynxControl` bus:
- `"harmonic"` (default): Singer P19's phase-continuous sinusoidal harmonic oscillator bank
  + `±14.5 dB` wide-dynamic Fant-LF glottal table + `closure_micro` + continuous sliding-window
  turbulence (`pybot_singer.performance.source`). Eliminates high-F0 pulse aliasing and lifted
  Clone `exp30` by `+0.018 ind_ECAPA / +0.010 CAM++ / -6.6% ssb0073 CER` on identical controls!
- `"pulse"`: Expressive E25's cycle-by-cycle physical glottal pulse renderer
  (`exp_20_pybot_larynx.expressive.acting.pulse`) with `1.85-5 kHz` presence micro-jitter
  de-coherence, continuous-noise turbulence, and explicit `ExcitationState(pressure, leak,
  constrict, irregular, excess)` for non-modal vocal fry/creak, sobs, laughs, and whispers.
- `"auto"`: Selects `"pulse"` when active expressive non-modal excitation (creak/sob/whisper/
  paralinguistic event) is supplied, and `"harmonic"` for clean modal speech, cloning, and singing.
- `"lf"`: Legacy Clone Clean Physical LF (`parametric_lf` via `synth_v2`) for A/B reference.

Strictly zero neural networks, zero raw waveform/residual/frame-phase splicing.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.fft import irfft, rfft
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, lfilter, sosfiltfilt

# Ensure both PyBot-TTS and sibling pybot_singer are importable without mutating global env
_THIS_DIR = Path(__file__).resolve().parent
_PYBOT_TTS_ROOT = _THIS_DIR.parent
_WORKSPACE_ROOT = _PYBOT_TTS_ROOT.parent
for _p in (str(_PYBOT_TTS_ROOT), str(_PYBOT_TTS_ROOT / "legacy"), str(_WORKSPACE_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.larynx.synth import LarynxControl

_HZ = np.fft.rfftfreq(N_FFT, d=1.0 / SR)
_DB = math.log(10.0) / 20.0
_MP = np.r_[1.0, np.full(N_FFT // 2 - 1, 2.0), 1.0, np.zeros(N_FFT // 2 - 1)]


@dataclass(frozen=True)
class NaturalV3Config:
    """Zero-NN Natural-v3 physical vocoder naturalness parameters (`W3_sv_safe_sweet`)."""

    d4c_blend_lo: float = 0.35
    d4c_blend_hi: float = 0.88
    xover_hz: float = 2380.0
    xover_width: float = 900.0
    hi_target: float = 0.76
    ultra_hi: float = 0.85
    hf_lift_db: float = 4.8
    low_demud_db: float = 1.8
    f0_aware_demud: bool = True
    relief_boost: float = 0.28
    smooth_uv_sigma: float = 2.4
    smooth_env_jumps: bool = True
    smooth_f0: bool = True
    harm_bw_rad: float = 0.42
    offset_ramp_ms: float = 8.5
    aperture_gate: bool = True
    room_air_dbfs: float | None = -54.0


@dataclass(frozen=True)
class NaturalV4Config:
    """Zero-NN Natural-v4 physical vocoder configuration (sub-F0 hygiene + high-xover D4C/HF lift)."""

    d4c_blend_lo: float = 0.08
    d4c_blend_hi: float = 0.50
    xover_hz: float = 2650.0
    xover_width: float = 900.0
    hi_target: float = 0.76
    ultra_hi: float = 0.85
    hf_lift_db: float = 3.6
    hf_lift_start_hz: float = 2650.0
    low_demud_db: float = 0.8
    f0_aware_demud: bool = True
    relief_boost: float = 0.25
    smooth_uv_sigma: float = 1.2
    smooth_env_jumps: bool = True
    smooth_f0: bool = True
    harm_bw_rad: float = 0.42
    offset_ramp_ms: float = 8.5
    aperture_gate: bool = True
    extra_hf_air_db: float = 1.8
    f0_adaptive_hpf: bool = True
    hpf_f0_ratio: float = 0.74
    hpf_min_hz: float = 52.0
    hpf_max_hz: float = 195.0
    clean_uv_noise_cut: bool = True
    dc_clean_mp: bool = True
    room_air_dbfs: float | None = -54.0
    room_air_hpf_hz: float = 48.0

    def to_v3_compat(self) -> NaturalV3Config:
        return NaturalV3Config(
            d4c_blend_lo=self.d4c_blend_lo,
            d4c_blend_hi=self.d4c_blend_hi,
            xover_hz=self.xover_hz,
            xover_width=self.xover_width,
            hi_target=self.hi_target,
            ultra_hi=self.ultra_hi,
            hf_lift_db=self.hf_lift_db,
            low_demud_db=self.low_demud_db,
            f0_aware_demud=self.f0_aware_demud,
            relief_boost=self.relief_boost,
            smooth_uv_sigma=self.smooth_uv_sigma,
            smooth_env_jumps=self.smooth_env_jumps,
            smooth_f0=self.smooth_f0,
            harm_bw_rad=self.harm_bw_rad,
            offset_ramp_ms=self.offset_ramp_ms,
            aperture_gate=self.aperture_gate,
            room_air_dbfs=self.room_air_dbfs,
        )

    @classmethod
    def for_speech(cls) -> "NaturalV4Config":
        """Calibrated for CyberLarynx v4 Clone/Speak (preserves CohD4C & <2.5kHz speaker identity)."""
        return cls()

    @classmethod
    def for_acting(cls) -> "NaturalV4Config":
        """Acting-safe Natural-v4 config (non-stacked hf_lift_db=2.8, utterance HPF applied in ActingEngine)."""
        return cls(
            d4c_blend_lo=0.14,
            d4c_blend_hi=0.55,
            xover_hz=2380.0,
            hf_lift_db=2.8,
            hf_lift_start_hz=2550.0,
            low_demud_db=0.8,
            f0_aware_demud=True,
            relief_boost=0.20,
            smooth_uv_sigma=1.0,
            smooth_env_jumps=True,
            smooth_f0=True,
            harm_bw_rad=0.42,
            offset_ramp_ms=8.5,
            aperture_gate=True,
            extra_hf_air_db=0.0,
            f0_adaptive_hpf=False,
            clean_uv_noise_cut=True,
            dc_clean_mp=True,
            room_air_dbfs=-54.0,
            room_air_hpf_hz=48.0,
        )


@dataclass
class ExcitationState:
    """Optional expressive non-modal glottal excitation tracks (frame-aligned to LarynxControl)."""

    pressure: np.ndarray
    leak: np.ndarray
    constrict: np.ndarray
    irregular: np.ndarray
    excess: np.ndarray

    @classmethod
    def neutral(cls, n_frames: int, rd: np.ndarray | None = None, voiced: np.ndarray | None = None) -> "ExcitationState":
        z = np.zeros(n_frames, dtype=np.float64)
        if rd is None:
            return cls(z.copy(), z.copy(), z.copy(), z.copy(), z.copy())
        v = np.ones(n_frames, dtype=np.float64) if voiced is None else voiced.astype(np.float64)
        rd_a = np.asarray(rd, dtype=np.float64).ravel()
        return cls(
            pressure=np.clip((1.0 - rd_a) * 0.45, -0.25, 0.30) * v,
            leak=np.clip((rd_a - 1.0) * 0.55, 0.0, 0.65) * v,
            constrict=z.copy(),
            irregular=z.copy(),
            excess=z.copy(),
        )

    def has_nonmodal(self) -> bool:
        return bool(
            np.any(self.constrict > 0.08)
            or np.any(self.irregular > 0.08)
            or np.any(self.leak > 0.42)
            or np.any(self.excess > 0.10)
        )


@dataclass(frozen=True)
class RenderConfig:
    """Configuration for the Unified Cyber Larynx synthesizer."""

    mode: str = "auto"               # "auto" | "harmonic" | "pulse" | "lf"
    seed: int = 2026
    wide_glottal: bool = True        # ±14.5 dB Fant-LF glottal table in harmonic mode
    natural_v3: bool = True          # CyberLarynx Natural vocoder enable (bypassed on singing carrier / pulse / lf)
    nat_cfg: NaturalV3Config | None = None
    natural_v4: bool = True          # CyberLarynx Natural-v4 physical vocoder (used when natural_v3=True and no explicit NaturalV3Config)
    nat_v4_cfg: NaturalV4Config | None = None
    auto_poles: bool = True          # 5-formant + 3D cross-mode vocal-tract dispersion (eliminates HF electric-mic buzz!)
    dispersion_weight: float = 1.08  # Strength of automatic 3D cross-mode vocal-tract dispersion
    anti_overpress: bool = True      # One-sided guard preventing pressed med_rd<0.96 from double-tilting in wide_glottal
    source_shape: bool = True
    partial_motion: bool = True
    closure_micro: bool = True
    expressive_v2: bool = False
    fry: float = 0.0
    target_rms: float = 0.10
    peak_limit: float = 0.95
    normalize: bool = True

    def __post_init__(self) -> None:
        if self.mode not in ("auto", "harmonic", "pulse", "lf"):
            raise ValueError(f"Unsupported CyberLarynx mode: {self.mode!r}")


@dataclass
class RenderResult:
    """Unified output container returned by speak / act / sing / render_control."""

    wav: np.ndarray                  # float32 mono 24 kHz
    sr: int
    ctrl: LarynxControl
    engine_mode: str
    meta: dict

    @property
    def duration_s(self) -> float:
        return float(len(self.wav) / self.sr)


def _normalize_mono(y: np.ndarray, *, target_rms: float = 0.10, peak_limit: float = 0.95) -> np.ndarray:
    y = np.nan_to_num(np.asarray(y, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak < 1e-7:
        return np.zeros(len(y), dtype=np.float32)
    rms = float(np.sqrt(np.mean(y * y))) + 1e-9
    gain = min(peak_limit / peak, target_rms / rms)
    return (y * gain).astype(np.float32)


def _to_singer_ctrl(ctrl: LarynxControl) -> LarynxControl:
    """Ensure LarynxControl meets Singer's strict 24 kHz / 5 ms / [60..1200 Hz] contract."""
    c = ctrl.copy()
    c.f0_hz = np.where(c.voiced, np.clip(c.f0_hz, 60.5, 1190.0), 0.0)
    if c.n_samples is None:
        c.n_samples = len(c.voiced) * c.hop
    return c


def _track_formant_band(
    env_ix: np.ndarray,
    hz_grid: np.ndarray,
    scale: float,
    lo: float,
    hi: float,
    prior_hz: float,
    prior_sd: float,
    floor_hz,
) -> np.ndarray:
    band = (hz_grid >= lo * scale) & (hz_grid < hi * scale)
    x = hz_grid[band] / scale
    env = env_ix[:, band]
    prior = np.exp(-0.5 * ((x - prior_hz) / prior_sd) ** 2)
    w = np.exp((env - env.max(axis=1, keepdims=True)) * 1.22) * prior
    return np.maximum(floor_hz, (w @ x) / np.maximum(w.sum(axis=1), 1e-12))


def build_auto_poles(ctrl: LarynxControl, *, weight_gain: float = 1.08) -> np.ndarray | None:
    """Estimate smooth 12-column formant + 3D cross-mode vocal-tract dispersion poles from any LarynxControl.

    Unit-gain all-pass dispersion (zero magnitude distortion): eliminates phase-locked HF glottal-closure
    spikes (`HF_K 10.2 -> 4.0` on deep male, `5.4 -> 3.2` on high female) matching real human speech.
    """
    from pybot_singer.performance.melody import curve
    from pybot_singer.performance.source import HZ as SINGER_HZ, voiced_runs

    n = len(ctrl.voiced)
    active = ctrl.voiced & (ctrl.f0_hz > 55.0)
    ix = np.flatnonzero(active)
    if not len(ix):
        return None
    med_f0 = float(np.median(ctrl.f0_hz[ix]))
    scale = float(np.clip(0.92 + 0.24 * np.clip((med_f0 - 105.0) / 180.0, 0.0, 1.0), 0.90, 1.18))
    env_ix = ctrl.log_env[ix]
    f1 = _track_formant_band(env_ix, SINGER_HZ, scale, 220.0, 920.0, 520.0, 190.0, 220.0)
    f2 = _track_formant_band(env_ix, SINGER_HZ, scale, 780.0, 2450.0, 1480.0, 420.0, f1 + 260.0)
    f3 = _track_formant_band(env_ix, SINGER_HZ, scale, 2010.0, 3650.0, 2820.0, 390.0, f2 + 294.0)
    f4 = _track_formant_band(env_ix, SINGER_HZ, scale, 3150.0, 4450.0, 3720.0, 380.0, f3 + 420.0)
    f5 = _track_formant_band(env_ix, SINGER_HZ, scale, 4250.0, 5650.0, 4850.0, 440.0, f4 + 480.0)
    b1 = np.full_like(f1, 75.0)
    b2 = np.full_like(f2, 110.0)
    centers = scale * np.stack([f1, f2, f3, f4, f5], axis=1)
    widths = scale * np.stack([0.47 * b1, 0.45 * b2, 115.0 + 0.08 * b2, 140.0 + 0.07 * b2, 165.0 + 0.08 * b2], axis=1)
    poles = np.zeros((n, 12), dtype=np.float64)
    poles[ix, :5] = centers
    poles[ix, 5:10] = widths
    poles[ix, 10] = float(weight_gain)
    poles[ix, 11] = scale
    for a, b in voiced_runs(active):
        poles[a:b, :10] = gaussian_filter1d(poles[a:b, :10], 1.5, axis=0, mode="nearest")
        x = np.arange(b - a) + 0.5
        poles[a:b, 10] *= curve(np.minimum(x, (b - a) - x) / 5.0)
    return poles


def build_dispersed_phase(scale: float = 1.0) -> np.ndarray:
    """Unit-modulus 513-bin 3D cross-mode vocal-tract dispersion phasor for pulse mode."""
    from pybot_singer.performance.dispersion import _CROSS_MODES
    from pybot_singer.performance.source import HZ as SINGER_HZ

    fn = SINGER_HZ / max(0.7, scale)
    u = np.clip((fn - 1400.0) / 2200.0, 0.0, 1.0)
    w = u * u * (3.0 - 2.0 * u)
    cross = np.zeros_like(SINGER_HZ)
    for tau, amp, phi0 in _CROSS_MODES:
        cross += amp * np.sin(math.tau * tau * fn + phi0)
    return np.exp(1j * (0.90 * w * cross))


def build_blended_d4c_ap_513(
    ctrl: LarynxControl,
    ap_orig: np.ndarray,
    cfg: NaturalV3Config,
) -> np.ndarray:
    """Zero-NN speaker-preserving D4C-shaped 513-bin aperiodicity curve."""
    n_fr = len(ctrl.voiced)
    ap_d4c = np.ones((n_fr, len(_HZ)), dtype=np.float64)
    v = ctrl.voiced & (ctrl.f0_hz > 55.0)
    if not v.any():
        return ap_d4c

    b_lo = np.clip(ctrl.bap[v, 0], 0.005, 0.75)
    b_mid = np.clip(ctrl.bap[v, 1:3].mean(axis=1), 0.02, 0.85)
    b_hi = np.clip(ctrl.bap[v, 3:6].mean(axis=1), 0.05, 0.90)
    f0_v = ctrl.f0_hz[v]

    x_f = cfg.xover_hz + 550.0 * np.clip((f0_v - 135.0) / 150.0, 0.0, 1.0)
    sig = 1.0 / (1.0 + np.exp(-(_HZ[None, :] - x_f[:, None]) / (cfg.xover_width * 0.38)))
    u_uhf = np.clip((_HZ[None, :] - 7200.0) / 3800.0, 0.0, 1.0)
    s_uhf = u_uhf * u_uhf * (3.0 - 2.0 * u_uhf)

    f_low_ramp = np.clip((_HZ[None, :] - 300.0) / 2000.0, 0.0, 1.0) ** 1.6
    spk_low_floor = 0.004 + 0.16 * b_lo[:, None] * 0.25 + 0.16 * b_mid[:, None] * f_low_ramp
    hi_mod = cfg.hi_target * (1.0 + 0.35 * np.clip((b_hi - 0.48) / 0.25, -0.55, 0.55))[:, None]
    hi_curve = np.clip(hi_mod + (cfg.ultra_hi - hi_mod) * s_uhf, 0.20, 0.94)

    ap_v = spk_low_floor * (1.0 - sig) + hi_curve * sig
    breathy_guard = np.clip((b_lo - 0.35) / 0.35, 0.0, 1.0)[:, None]
    if breathy_guard.any():
        ap_v = (1.0 - 0.65 * breathy_guard) * ap_v + (0.65 * breathy_guard) * ap_orig[v]
    ap_d4c[v] = np.clip(ap_v, 0.003, 0.96)

    u = np.clip((_HZ - 1800.0) / 1400.0, 0.0, 1.0)
    w = cfg.d4c_blend_lo + (cfg.d4c_blend_hi - cfg.d4c_blend_lo) * (u * u * (3.0 - 2.0 * u))
    out = (1.0 - w[None, :]) * ap_orig + w[None, :] * ap_d4c
    out[~ctrl.voiced] = 1.0
    return np.clip(out, 0.003, 0.96)


def _polish_control(ctrl: LarynxControl, cfg: NaturalV3Config, *, lock_pitch: bool = False) -> LarynxControl:
    from pybot_singer.performance import source as singer_src

    c = ctrl.copy()
    c.log_env = c.log_env.copy()
    v = c.voiced & (c.f0_hz > 55.0)
    uv = ~v

    if v.any():
        ev = c.log_env[v]
        med_f0 = float(np.median(c.f0_hz[v]))
        eff_demud = cfg.low_demud_db * float(np.clip((med_f0 - 130.0) / 55.0, 0.15, 1.0)) if cfg.f0_aware_demud else cfg.low_demud_db
        if cfg.hf_lift_db != 0.0 or eff_demud != 0.0:
            u_hi = np.clip((_HZ - 2200.0) / 4800.0, 0.0, 1.0)
            s_hi = u_hi * u_hi * (3.0 - 2.0 * u_hi)
            taper_nyq = np.clip((11800.0 - _HZ) / 2300.0, 0.0, 1.0)
            u_lo = np.clip((420.0 - _HZ) / 320.0, 0.0, 1.0)
            s_lo = u_lo * u_lo * (3.0 - 2.0 * u_lo)
            tilt_db = cfg.hf_lift_db * s_hi * taper_nyq - eff_demud * s_lo
            ev = ev + (tilt_db * _DB)[None, :]
        if cfg.relief_boost > 0.0:
            fine = gaussian_filter1d(ev, sigma=3.0, axis=1)
            coarse = gaussian_filter1d(ev, sigma=18.0, axis=1)
            f_band = np.clip((_HZ - 280.0) / 300.0, 0.0, 1.0) * np.clip((8800.0 - _HZ) / 1400.0, 0.0, 1.0)
            ev = ev + cfg.relief_boost * (fine - coarse) * f_band[None, :]
        c.log_env[v] = ev

    if cfg.smooth_uv_sigma > 0.0 and uv.any():
        c.log_env[uv] = gaussian_filter1d(c.log_env[uv], sigma=cfg.smooth_uv_sigma, axis=1, mode="nearest")

    if cfg.smooth_env_jumps and v.any():
        for a, b in singer_src.voiced_runs(v):
            if b - a < 5:
                continue
            seg = c.log_env[a:b]
            d = np.sqrt(np.mean(np.diff(seg, axis=0) ** 2, axis=1)) * 8.686
            jumps = np.r_[False, d > 4.2] | np.r_[d > 4.2, False]
            if jumps.any():
                sm = gaussian_filter1d(seg, sigma=0.85, axis=0, mode="nearest")
                w = gaussian_filter1d(jumps.astype(float), sigma=0.75).clip(0.0, 1.0)[:, None] * 0.60
                c.log_env[a:b] = (1.0 - w) * seg + w * sm

    if cfg.smooth_f0 and (not lock_pitch) and v.any():
        c.f0_hz = c.f0_hz.copy()
        for a, b in singer_src.voiced_runs(v):
            if b - a < 5:
                continue
            logf = np.log(np.maximum(c.f0_hz[a:b], 55.0))
            c.f0_hz[a:b] = np.exp(gaussian_filter1d(logf, sigma=0.70, mode="nearest"))
    return c


def _add_room_air(wav: np.ndarray, floor_dbfs: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed) + 991)
    w = rng.standard_normal(len(wav))
    pink = lfilter(
        [0.049922035, -0.095993537, 0.050612699, -0.004408786],
        [1.0, -2.494956002, 2.017265875, -0.522189400],
        w,
    )
    pink /= math.sqrt(float(np.mean(pink * pink)) + 1e-18)
    rms_sig = math.sqrt(float(np.mean(wav * wav)) + 1e-18)
    return wav + (rms_sig * (10.0 ** (floor_dbfs / 20.0))) * pink


def _render_natural_v3_harmonic(
    c_use: LarynxControl,
    cfg: RenderConfig,
    nat_cfg: NaturalV3Config,
    *,
    lead_ms: dict[int, float] | None = None,
    poles=None,
) -> np.ndarray:
    """Zero-NN Natural-v3 harmonic synthesizer (D4C blend, CheapTrick HF lift, relief, aperture gate, phase diffusion)."""
    from pybot_singer.performance import source as singer_src
    from pybot_singer.performance.aspiration import flow_gate
    from pybot_singer.performance.dispersion import differential

    c_use = _polish_control(c_use, nat_cfg, lock_pitch=False)
    poles_use = poles if poles is not None else (
        build_auto_poles(c_use, weight_gain=cfg.dispersion_weight) if cfg.auto_poles else None
    )

    n_fr = len(c_use.voiced)
    n_tot = n_fr * HOP
    rng = np.random.default_rng(int(cfg.seed) + 1228)
    micro_rng = np.random.default_rng(int(cfg.seed) + 41923)
    bw_rng = np.random.default_rng(int(cfg.seed) + 77113)
    noise_rng = np.random.default_rng(int(cfg.seed) + 2782)
    deviations = (
        singer_src._modulation(c_use, np.random.default_rng(int(cfg.seed) + 9265), singing_body_v2=False)
        if cfg.partial_motion
        else None
    )

    amp_all, ap_orig = singer_src.spectrum(c_use, slice(0, n_fr))
    ap_all = build_blended_d4c_ap_513(c_use, ap_orig, nat_cfg)

    signal = np.zeros(n_tot, dtype=np.float64)
    gate = np.ones(n_tot, dtype=np.float64)
    lead_map = lead_ms or {}

    for a, b in singer_src.voiced_runs(c_use.voiced):
        ix = slice(a, b)
        f = c_use.f0_hz[ix]
        n = (b - a) * HOP
        times = (np.arange(n) + 0.5) / HOP - 0.5
        frames = np.arange(b - a)

        f_inst = np.interp(times, frames, f)
        clock = np.cumsum(f_inst / SR)
        cycles = np.arange(int(clock[-1]) + 2)
        jitter = np.interp(clock, cycles, singer_src._smoothed_random(rng, len(cycles), 0.36))
        jitter *= np.interp(times, frames, c_use.jitter_frac[ix])
        phi = math.tau * np.cumsum(f_inst * (1.0 + np.clip(jitter, -0.035, 0.035)) / SR)
        phi += rng.uniform(-math.pi, math.pi)
        shimmer = np.interp(clock, cycles, singer_src._smoothed_random(rng, len(cycles), 0.48))
        shimmer *= np.interp(times, frames, c_use.shimmer_frac[ix])

        amp = amp_all[ix]
        ap = ap_all[ix]
        rd = c_use.rd[ix] if c_use.rd is not None else np.ones_like(f)
        hz, volume, extra = singer_src._partials(amp, ap, f, rd, cfg.source_shape, wide_glottal=cfg.wide_glottal)
        if deviations is not None:
            singer_src._partial_motion(volume, hz, deviations[ix], singing_body_v2=False)

        mp = rfft(irfft(amp, axis=1) * _MP, axis=1).imag
        ph_h = singer_src._sample(mp, hz) + extra
        if poles_use is not None:
            ph_h += differential(poles_use[ix], hz)

        if nat_cfg.harm_bw_rad > 0.0 and (b - a) >= 2:
            n_h = hz.shape[1]
            raw_p = bw_rng.standard_normal((b - a + 12, n_h))
            wand = lfilter([math.sqrt(1.0 - 0.72 ** 2)], [1.0, -0.72], raw_p, axis=0)[12:]
            u_bw = np.clip((hz - 1200.0) / 3000.0, 0.0, 1.0)
            w_bw = u_bw * u_bw * (3.0 - 2.0 * u_bw)
            ph_h += nat_cfg.harm_bw_rad * w_bw * wand

        tau_micro = None
        if cfg.closure_micro:
            raw_m = np.interp(clock, cycles, singer_src._smoothed_random(micro_rng, len(cycles), 0.68))
            if b - a > 1:
                st = 12.0 * np.log2(f / 220.0)
                vel = abs(np.gradient(gaussian_filter1d(st, 3.0, mode="nearest")))
                slide = np.clip(vel / 0.055, 0.0, 1.0)
                adduct = abs(np.gradient(gaussian_filter1d(rd, 3.0, mode="nearest")))
                slide = np.maximum(slide, 0.55 * np.clip(adduct / 0.014, 0.0, 1.0))
            else:
                slide = np.zeros(b - a)
            f_scale = np.clip(210.0 / np.maximum(f, 180.0), 0.25, 1.0)
            sigma_us = f_scale * (10.0 + 16.5 * slide + 8.0 * np.clip(rd - 0.86, 0.0, 1.2))
            sigma_s = np.interp(times, frames, sigma_us) * 1.0e-6
            tau_micro = 50.0e-6 * np.tanh(raw_m * sigma_s / 50.0e-6)

        y = singer_src._oscillate(volume, ph_h, phi, (0, n), HOP, f_inst=f_inst, tau_micro=tau_micro)
        edge_on = min(n // 2, round(0.0045 * SR))
        edge_off = min(n // 2, round(nat_cfg.offset_ramp_ms * 0.001 * SR))
        ramp_on = np.sin(np.linspace(0.0, math.pi * 0.5, edge_on)) ** 2
        ramp_off = np.sin(np.linspace(0.0, math.pi * 0.5, edge_off)) ** 2
        ahead = min(a * HOP, round(lead_map.get(int(a), 0.0) * 0.001 * SR))
        if ahead > 0:
            k = np.arange(1.0, volume.shape[1] + 1)
            times0 = np.arange(-ahead, 0)
            angle = phi[0] + math.tau * f_inst[0] * times0 / SR
            contact = (times0 + ahead) / ahead
            pole = np.maximum(f[0] * 1.25, 650.0) * (1.0 + 16.0 * contact ** 12)
            lowpass = (1.0 + (hz[0] / pole[:, None]) ** 4) ** -0.5
            before = np.cos(angle[:, None] * k + ph_h[0]) * volume[0] * lowpass
            gain0 = (0.5 - 0.5 * np.cos(math.pi * contact)) ** 1.5
            signal[a * HOP - ahead : a * HOP] = before.sum(axis=1) * gain0 * (1.0 + shimmer[0])
        else:
            y[:edge_on] *= ramp_on
        y[-edge_off:] *= ramp_off[::-1]
        signal[a * HOP : b * HOP] = y * (1.0 + np.clip(shimmer, -0.25, 0.25))

        depth = np.clip(0.31 + 0.16 * (np.interp(times, frames, rd) - 1.0), 0.16, 0.54)
        overlap = np.minimum(1.0, np.minimum(np.arange(n), np.arange(n)[::-1]) / HOP)
        if nat_cfg.aperture_gate:
            gate[a * HOP : b * HOP] = flow_gate(phi, np.interp(times, frames, rd), overlap)
        else:
            depth *= overlap
            gate[a * HOP : b * HOP] = (1.0 + depth * np.cos(phi + 2.06)) / np.sqrt(1.0 + 0.5 * depth ** 2)

    pad = N_FFT // 2
    white = noise_rng.standard_normal(n_tot + 2 * pad)
    white[pad : pad + n_tot] *= gate
    result = np.zeros(n_tot + HOP, dtype=np.float64)
    windows = np.lib.stride_tricks.sliding_window_view(white, N_FFT)[HOP // 2 : n_tot : HOP]
    window = 0.5 - 0.5 * np.cos(math.tau * (np.arange(HOP * 2) + 0.5) / (HOP * 2))
    for start in range(0, n_fr, 384):
        ix = slice(start, start + 384)
        gain = singer_src._noise_gain(amp_all[ix], ap_all[ix], c_use.f0_hz[ix])
        log_gain = np.log(np.maximum(gain, 1e-10))
        log_gain[:, 0] = log_gain[:, 1]
        log_gain[:, _HZ > 11750] = log_gain[:, np.searchsorted(_HZ, 11750) - 1, None]
        ph_n = rfft(irfft(log_gain, axis=1) * _MP, axis=1).imag
        y_n = irfft(rfft(windows[ix], axis=1) * gain * np.exp(1j * ph_n), axis=1)
        out = window * y_n[:, pad - HOP : pad + HOP]
        lo = start * HOP
        hi = lo + len(y_n) * HOP
        result[lo:hi] += out[:, :HOP].ravel()
        result[lo + HOP : hi + HOP] += out[:, HOP:].ravel()
    noise = result[HOP // 2 : n_tot + HOP // 2]

    raw = (signal + noise)[: c_use.n_samples]
    if nat_cfg.room_air_dbfs is not None:
        raw = _add_room_air(raw, nat_cfg.room_air_dbfs, cfg.seed)
    return raw


def apply_f0_adaptive_hpf(
    wav: np.ndarray,
    *,
    f0_hz: np.ndarray | None = None,
    voiced: np.ndarray | None = None,
    fallback_hz: float = 130.0,
    factor: float = 0.68,
    percentile: float = 10.0,
    sr: int = SR,
) -> np.ndarray:
    """Zero-phase 4th-order F0-adaptive Butterworth HPF removing unphysical sub-F0 rumble."""
    if factor <= 0.0:
        return np.asarray(wav, dtype=np.float32)
    if f0_hz is not None and voiced is not None:
        v = np.asarray(voiced, dtype=bool) & (np.asarray(f0_hz) > 55.0)
        f_ref = float(np.percentile(np.asarray(f0_hz)[v], percentile)) if v.any() else float(fallback_hz)
    else:
        f_ref = float(fallback_hz)
    fc = float(np.clip(factor * f_ref, 48.0, 175.0))
    sos = butter(4, fc, btype="highpass", fs=sr, output="sos")
    y = sosfiltfilt(sos, np.asarray(wav, dtype=np.float64))
    return _normalize_mono(y, target_rms=0.14, peak_limit=0.96)


def _polish_control_v4(ctrl: LarynxControl, cfg: NaturalV4Config, *, lock_pitch: bool = False) -> LarynxControl:
    from pybot_singer.performance import source as singer_src

    c = ctrl.copy()
    c.log_env = c.log_env.copy()
    v = c.voiced & (c.f0_hz > 55.0)
    uv = ~v

    if v.any():
        ev = c.log_env[v]
        med_f0 = float(np.median(c.f0_hz[v]))
        eff_demud = cfg.low_demud_db * float(np.clip((med_f0 - 130.0) / 55.0, 0.15, 1.0)) if cfg.f0_aware_demud else cfg.low_demud_db
        if cfg.hf_lift_db != 0.0 or eff_demud != 0.0:
            span = max(2400.0, 7000.0 - cfg.hf_lift_start_hz)
            u_hi = np.clip((_HZ - cfg.hf_lift_start_hz) / span, 0.0, 1.0)
            s_hi = u_hi * u_hi * (3.0 - 2.0 * u_hi)
            taper_nyq = np.clip((11800.0 - _HZ) / 2300.0, 0.0, 1.0)
            u_lo = np.clip((420.0 - _HZ) / 320.0, 0.0, 1.0)
            s_lo = u_lo * u_lo * (3.0 - 2.0 * u_lo)
            tilt_db = cfg.hf_lift_db * s_hi * taper_nyq - eff_demud * s_lo
            ev = ev + (tilt_db * _DB)[None, :]
        if cfg.relief_boost > 0.0:
            fine = gaussian_filter1d(ev, sigma=3.0, axis=1)
            coarse = gaussian_filter1d(ev, sigma=18.0, axis=1)
            f_band = np.clip((_HZ - 280.0) / 300.0, 0.0, 1.0) * np.clip((8800.0 - _HZ) / 1400.0, 0.0, 1.0)
            ev = ev + cfg.relief_boost * (fine - coarse) * f_band[None, :]
        c.log_env[v] = ev

    if cfg.smooth_uv_sigma > 0.0 and uv.any():
        c.log_env[uv] = gaussian_filter1d(c.log_env[uv], sigma=cfg.smooth_uv_sigma, axis=1, mode="nearest")

    if cfg.smooth_env_jumps and v.any():
        for a, b in singer_src.voiced_runs(v):
            if b - a < 5:
                continue
            seg = c.log_env[a:b]
            d = np.sqrt(np.mean(np.diff(seg, axis=0) ** 2, axis=1)) * 8.686
            jumps = np.r_[False, d > 4.2] | np.r_[d > 4.2, False]
            if jumps.any():
                sm = gaussian_filter1d(seg, sigma=0.85, axis=0, mode="nearest")
                w = gaussian_filter1d(jumps.astype(float), sigma=0.75).clip(0.0, 1.0)[:, None] * 0.60
                c.log_env[a:b] = (1.0 - w) * seg + w * sm

    if cfg.smooth_f0 and (not lock_pitch) and v.any():
        c.f0_hz = c.f0_hz.copy()
        for a, b in singer_src.voiced_runs(v):
            if b - a < 5:
                continue
            logf = np.log(np.maximum(c.f0_hz[a:b], 55.0))
            c.f0_hz[a:b] = np.exp(gaussian_filter1d(logf, sigma=0.70, mode="nearest"))
    return c


def render_natural_v4_harmonic(
    c_use: LarynxControl,
    cfg: RenderConfig,
    nat_cfg: NaturalV4Config,
    *,
    lead_ms: dict[int, float] | None = None,
    poles=None,
) -> np.ndarray:
    """Zero-NN Natural-v4 harmonic renderer (F0-adaptive HPF, 4th-order sub-F0/UV rolloff, DC-clean MP Hilbert)."""
    from pybot_singer.performance import source as singer_src
    from pybot_singer.performance.aspiration import flow_gate
    from pybot_singer.performance.dispersion import differential

    c_use = _polish_control_v4(c_use, nat_cfg, lock_pitch=False)
    poles_use = poles if poles is not None else (
        build_auto_poles(c_use, weight_gain=cfg.dispersion_weight) if cfg.auto_poles else None
    )

    n_fr = len(c_use.voiced)
    n_tot = n_fr * HOP
    v_act = c_use.voiced & (c_use.f0_hz > 55.0)
    med_f0 = float(np.median(c_use.f0_hz[v_act])) if v_act.any() else 0.0

    rng = np.random.default_rng(int(cfg.seed) + 1228)
    micro_rng = np.random.default_rng(int(cfg.seed) + 41923)
    bw_rng = np.random.default_rng(int(cfg.seed) + 77113)
    noise_rng = np.random.default_rng(int(cfg.seed) + 2782)
    deviations = (
        singer_src._modulation(c_use, np.random.default_rng(int(cfg.seed) + 9265), singing_body_v2=False)
        if cfg.partial_motion
        else None
    )

    amp_all, ap_orig = singer_src.spectrum(c_use, slice(0, n_fr))
    ap_all = build_blended_d4c_ap_513(c_use, ap_orig, nat_cfg.to_v3_compat())

    signal = np.zeros(n_tot, dtype=np.float64)
    gate = np.ones(n_tot, dtype=np.float64)
    lead_map = lead_ms or {}

    for a, b in singer_src.voiced_runs(c_use.voiced):
        ix = slice(a, b)
        f = c_use.f0_hz[ix]
        nf_r = b - a
        n = nf_r * HOP
        times = (np.arange(n) + 0.5) / HOP - 0.5
        frames = np.arange(nf_r, dtype=np.float64)

        f_inst = np.interp(times, frames, f)
        clock = np.cumsum(f_inst / SR)
        cycles = np.arange(int(clock[-1]) + 2)
        jitter = np.interp(clock, cycles, singer_src._smoothed_random(rng, len(cycles), 0.36))
        jitter *= np.interp(times, frames, c_use.jitter_frac[ix])
        phi = math.tau * np.cumsum(f_inst * (1.0 + np.clip(jitter, -0.035, 0.035)) / SR)
        phi += rng.uniform(-math.pi, math.pi)
        shimmer = np.interp(clock, cycles, singer_src._smoothed_random(rng, len(cycles), 0.48))
        shimmer *= np.interp(times, frames, c_use.shimmer_frac[ix])

        amp = amp_all[ix]
        ap = ap_all[ix]
        rd = c_use.rd[ix] if c_use.rd is not None else np.ones_like(f)
        hz, volume, extra = singer_src._partials(amp, ap, f, rd, cfg.source_shape, wide_glottal=cfg.wide_glottal)
        if deviations is not None:
            singer_src._partial_motion(volume, hz, deviations[ix], singing_body_v2=False)

        if nat_cfg.dc_clean_mp:
            amp_mp = amp.copy()
            amp_mp[:, 0] = amp_mp[:, 1]
            mp = rfft(irfft(amp_mp, axis=1) * _MP, axis=1).imag
        else:
            mp = rfft(irfft(amp, axis=1) * _MP, axis=1).imag

        ph_h = singer_src._sample(mp, hz) + extra
        if poles_use is not None:
            ph_h += differential(poles_use[ix], hz)

        if nat_cfg.harm_bw_rad > 0.0 and nf_r >= 2:
            n_h = hz.shape[1]
            raw_p = bw_rng.standard_normal((nf_r + 12, n_h))
            wand = lfilter([math.sqrt(1.0 - 0.72 ** 2)], [1.0, -0.72], raw_p, axis=0)[12:]
            u_bw = np.clip((hz - 1200.0) / 3000.0, 0.0, 1.0)
            w_bw = u_bw * u_bw * (3.0 - 2.0 * u_bw)
            ph_h += nat_cfg.harm_bw_rad * w_bw * wand

        tau_micro = None
        if cfg.closure_micro:
            raw_m = np.interp(clock, cycles, singer_src._smoothed_random(micro_rng, len(cycles), 0.68))
            if nf_r > 1:
                st = 12.0 * np.log2(f / 220.0)
                vel = abs(np.gradient(gaussian_filter1d(st, 3.0, mode="nearest")))
                slide = np.clip(vel / 0.055, 0.0, 1.0)
                adduct = abs(np.gradient(gaussian_filter1d(rd, 3.0, mode="nearest")))
                slide = np.maximum(slide, 0.55 * np.clip(adduct / 0.014, 0.0, 1.0))
            else:
                slide = np.zeros(nf_r)
            f_scale = np.clip(210.0 / np.maximum(f, 180.0), 0.25, 1.0)
            sigma_us = f_scale * (10.0 + 16.5 * slide + 8.0 * np.clip(rd - 0.86, 0.0, 1.2))
            sigma_s = np.interp(times, frames, sigma_us) * 1.0e-6
            tau_micro = 50.0e-6 * np.tanh(raw_m * sigma_s / 50.0e-6)

        y = singer_src._oscillate(volume, ph_h, phi, (0, n), HOP, f_inst=f_inst, tau_micro=tau_micro)
        edge_on = min(n // 2, round(0.0045 * SR))
        edge_off = min(n // 2, round(nat_cfg.offset_ramp_ms * 0.001 * SR))
        ramp_on = np.sin(np.linspace(0.0, math.pi * 0.5, edge_on)) ** 2
        ramp_off = np.sin(np.linspace(0.0, math.pi * 0.5, edge_off)) ** 2
        ahead = min(a * HOP, round(lead_map.get(int(a), 0.0) * 0.001 * SR))
        if ahead > 0:
            k = np.arange(1.0, volume.shape[1] + 1)
            times0 = np.arange(-ahead, 0)
            angle = phi[0] + math.tau * f_inst[0] * times0 / SR
            contact = (times0 + ahead) / ahead
            pole = np.maximum(f[0] * 1.25, 650.0) * (1.0 + 16.0 * contact ** 12)
            lowpass = (1.0 + (hz[0] / pole[:, None]) ** 4) ** -0.5
            before = np.cos(angle[:, None] * k + ph_h[0]) * volume[0] * lowpass
            gain0 = (0.5 - 0.5 * np.cos(math.pi * contact)) ** 1.5
            signal[a * HOP - ahead : a * HOP] = before.sum(axis=1) * gain0 * (1.0 + shimmer[0])
        else:
            y[:edge_on] *= ramp_on
        y[-edge_off:] *= ramp_off[::-1]
        signal[a * HOP : b * HOP] = y * (1.0 + np.clip(shimmer, -0.25, 0.25))

        depth = np.clip(0.31 + 0.16 * (np.interp(times, frames, rd) - 1.0), 0.16, 0.54)
        overlap = np.minimum(1.0, np.minimum(np.arange(n), np.arange(n)[::-1]) / HOP)
        if nat_cfg.aperture_gate:
            gate[a * HOP : b * HOP] = flow_gate(phi, np.interp(times, frames, rd), overlap)
        else:
            depth *= overlap
            gate[a * HOP : b * HOP] = (1.0 + depth * np.cos(phi + 2.06)) / np.sqrt(1.0 + 0.5 * depth ** 2)

    pad = N_FFT // 2
    white = noise_rng.standard_normal(n_tot + 2 * pad)
    white[pad : pad + n_tot] *= gate
    result = np.zeros(n_tot + HOP, dtype=np.float64)
    windows = np.lib.stride_tricks.sliding_window_view(white, N_FFT)[HOP // 2 : n_tot : HOP]
    window = 0.5 - 0.5 * np.cos(math.tau * (np.arange(HOP * 2) + 0.5) / (HOP * 2))

    if nat_cfg.extra_hf_air_db != 0.0:
        u_air = np.clip((_HZ - 3200.0) / 3600.0, 0.0, 1.0)
        s_air = u_air * u_air * (3.0 - 2.0 * u_air) * np.clip((11800.0 - _HZ) / 2200.0, 0.0, 1.0)
        air_gain = np.exp((nat_cfg.extra_hf_air_db * _DB) * s_air)[None, :]
    else:
        air_gain = 1.0

    uv_cut_hz = max(135.0, 0.85 * med_f0) if med_f0 > 55.0 else 135.0
    aa = singer_src._AA
    for start in range(0, n_fr, 384):
        ix = slice(start, start + 384)
        pitch_ix = c_use.f0_hz[ix]
        if nat_cfg.clean_uv_noise_cut:
            cut = np.where(pitch_ix > 55.0, np.maximum(75.0, 0.92 * pitch_ix), uv_cut_hz)
            roll = np.minimum(1.0, _HZ[None, :] / cut[:, None]) ** 4
            gain = np.exp(amp_all[ix]) * ap_all[ix] * aa * roll * air_gain
        else:
            gain = singer_src._noise_gain(amp_all[ix], ap_all[ix], pitch_ix) * air_gain
        log_gain = np.log(np.maximum(gain, 1e-10))
        log_gain[:, 0] = log_gain[:, 1]
        log_gain[:, _HZ > 11750] = log_gain[:, np.searchsorted(_HZ, 11750) - 1, None]
        ph_n = rfft(irfft(log_gain, axis=1) * _MP, axis=1).imag
        y_n = irfft(rfft(windows[ix], axis=1) * gain * np.exp(1j * ph_n), axis=1)
        out = window * y_n[:, pad - HOP : pad + HOP]
        lo = start * HOP
        hi = lo + len(y_n) * HOP
        result[lo:hi] += out[:, :HOP].ravel()
        result[lo + HOP : hi + HOP] += out[:, HOP:].ravel()
    noise = result[HOP // 2 : n_tot + HOP // 2]

    raw = (signal + noise)[: c_use.n_samples]
    if nat_cfg.f0_adaptive_hpf and len(raw) > 64:
        hpf_hz = (
            float(np.clip(nat_cfg.hpf_f0_ratio * med_f0, nat_cfg.hpf_min_hz, nat_cfg.hpf_max_hz))
            if med_f0 > 55.0
            else 85.0
        )
        sos_hp = butter(4, hpf_hz, btype="high", fs=SR, output="sos")
        raw = sosfiltfilt(sos_hp, raw)

    if nat_cfg.room_air_dbfs is not None:
        raw = _add_room_air(raw, nat_cfg.room_air_dbfs, cfg.seed)
        if nat_cfg.room_air_hpf_hz > 0.0 and len(raw) > 64:
            sos_sub = butter(2, nat_cfg.room_air_hpf_hz, btype="high", fs=SR, output="sos")
            raw = sosfiltfilt(sos_sub, raw)
    return raw


def render_natural_singing_harmonic(
    ctrl: LarynxControl,
    *,
    carrier: LarynxControl | None,
    nat_cfg: NaturalV3Config,
    render_cfg: RenderConfig,
    lead_ms: dict[int, float] | None = None,
    poles=None,
    hpf_factor: float = 0.0,
) -> RenderResult:
    """Singing-Safe Natural-v4 Dual-Carrier Renderer (`lock_pitch=True`, `max|dF0| == 0.0 Hz`)."""
    from pybot_singer.performance import source as singer_src
    from pybot_singer.performance.aspiration import flow_gate
    from pybot_singer.performance.dispersion import differential

    c_use = _to_singer_ctrl(ctrl)
    car_use = _to_singer_ctrl(carrier) if carrier is not None else None

    car_pol = _polish_control(car_use, nat_cfg, lock_pitch=True) if car_use is not None else None
    c_pol = _polish_control(c_use, nat_cfg, lock_pitch=True)

    per_ctrl = car_pol if car_pol is not None else c_pol
    poles_use = poles if poles is not None else (
        build_auto_poles(per_ctrl, weight_gain=render_cfg.dispersion_weight) if render_cfg.auto_poles else None
    )

    n_fr = len(per_ctrl.voiced)
    n_tot = n_fr * HOP
    rng = np.random.default_rng(int(render_cfg.seed) + 1228)
    micro_rng = np.random.default_rng(int(render_cfg.seed) + 41923)
    bw_rng = np.random.default_rng(int(render_cfg.seed) + 77113)
    noise_rng = np.random.default_rng(int(render_cfg.seed) + 2782)

    deviations = (
        singer_src._modulation(per_ctrl, np.random.default_rng(int(render_cfg.seed) + 9265), singing_body_v2=False)
        if render_cfg.partial_motion
        else None
    )

    use_d4c = nat_cfg.d4c_blend_lo > 0.0 or nat_cfg.d4c_blend_hi > 0.0
    amp_per, ap_per_orig = singer_src.spectrum(per_ctrl, slice(0, n_fr))
    ap_per = build_blended_d4c_ap_513(per_ctrl, ap_per_orig, nat_cfg) if use_d4c else ap_per_orig

    if car_pol is not None:
        amp_noi, ap_noi_orig = singer_src.spectrum(c_pol, slice(0, n_fr))
        ap_noi = build_blended_d4c_ap_513(c_pol, ap_noi_orig, nat_cfg) if use_d4c else ap_noi_orig
    else:
        amp_noi, ap_noi = amp_per, ap_per

    signal = np.zeros(n_tot, dtype=np.float64)
    gate = np.ones(n_tot, dtype=np.float64)
    lead_map = lead_ms or {}

    for a, b in singer_src.voiced_runs(per_ctrl.voiced):
        ix = slice(a, b)
        f = per_ctrl.f0_hz[ix]
        n = (b - a) * HOP
        times = (np.arange(n) + 0.5) / HOP - 0.5
        frames = np.arange(b - a)

        f_inst = np.interp(times, frames, f)
        clock = np.cumsum(f_inst / SR)
        cycles = np.arange(int(clock[-1]) + 2)
        jitter = np.interp(clock, cycles, singer_src._smoothed_random(rng, len(cycles), 0.36))
        jitter *= np.interp(times, frames, per_ctrl.jitter_frac[ix])
        phi = math.tau * np.cumsum(f_inst * (1.0 + np.clip(jitter, -0.035, 0.035)) / SR)
        phi += rng.uniform(-math.pi, math.pi)
        shimmer = np.interp(clock, cycles, singer_src._smoothed_random(rng, len(cycles), 0.48))
        shimmer *= np.interp(times, frames, per_ctrl.shimmer_frac[ix])

        amp = amp_per[ix]
        ap = ap_per[ix]
        rd = per_ctrl.rd[ix] if per_ctrl.rd is not None else np.ones_like(f)
        hz, volume, extra = singer_src._partials(amp, ap, f, rd, render_cfg.source_shape, wide_glottal=render_cfg.wide_glottal)
        if deviations is not None:
            singer_src._partial_motion(volume, hz, deviations[ix], singing_body_v2=False)

        amp_mp = amp.copy()
        amp_mp[:, 0] = amp_mp[:, 1]
        mp = rfft(irfft(amp_mp, axis=1) * _MP, axis=1).imag
        ph_h = singer_src._sample(mp, hz) + extra
        if poles_use is not None:
            ph_h += differential(poles_use[ix], hz)

        if nat_cfg.harm_bw_rad > 0.0 and (b - a) >= 2:
            n_h = hz.shape[1]
            raw_p = bw_rng.standard_normal((b - a + 12, n_h))
            wand = lfilter([math.sqrt(1.0 - 0.72 ** 2)], [1.0, -0.72], raw_p, axis=0)[12:]
            u_bw = np.clip((hz - 1400.0) / 3000.0, 0.0, 1.0)
            w_bw = u_bw * u_bw * (3.0 - 2.0 * u_bw)
            ph_h += nat_cfg.harm_bw_rad * w_bw * wand

        tau_micro = None
        if render_cfg.closure_micro:
            raw_m = np.interp(clock, cycles, singer_src._smoothed_random(micro_rng, len(cycles), 0.68))
            if b - a > 1:
                st = 12.0 * np.log2(f / 220.0)
                vel = abs(np.gradient(gaussian_filter1d(st, 3.0, mode="nearest")))
                slide = np.clip(vel / 0.055, 0.0, 1.0)
                adduct = abs(np.gradient(gaussian_filter1d(rd, 3.0, mode="nearest")))
                slide = np.maximum(slide, 0.55 * np.clip(adduct / 0.014, 0.0, 1.0))
            else:
                slide = np.zeros(b - a)
            f_scale = np.clip(210.0 / np.maximum(f, 180.0), 0.25, 1.0)
            sigma_us = f_scale * (10.0 + 16.5 * slide + 8.0 * np.clip(rd - 0.86, 0.0, 1.2))
            sigma_s = np.interp(times, frames, sigma_us) * 1.0e-6
            tau_micro = 50.0e-6 * np.tanh(raw_m * sigma_s / 50.0e-6)

        y = singer_src._oscillate(volume, ph_h, phi, (0, n), HOP, f_inst=f_inst, tau_micro=tau_micro)
        edge_on = min(n // 2, round(0.0045 * SR))
        edge_off = min(n // 2, round(nat_cfg.offset_ramp_ms * 0.001 * SR))
        ramp_on = np.sin(np.linspace(0.0, math.pi * 0.5, edge_on)) ** 2
        ramp_off = np.sin(np.linspace(0.0, math.pi * 0.5, edge_off)) ** 2
        ahead = min(a * HOP, round(lead_map.get(int(a), 0.0) * 0.001 * SR))
        if ahead > 0:
            k = np.arange(1.0, volume.shape[1] + 1)
            times0 = np.arange(-ahead, 0)
            angle = phi[0] + math.tau * f_inst[0] * times0 / SR
            contact = (times0 + ahead) / ahead
            pole = np.maximum(f[0] * 1.25, 650.0) * (1.0 + 16.0 * contact ** 12)
            lowpass = (1.0 + (hz[0] / pole[:, None]) ** 4) ** -0.5
            before = np.cos(angle[:, None] * k + ph_h[0]) * volume[0] * lowpass
            gain0 = (0.5 - 0.5 * np.cos(math.pi * contact)) ** 1.5
            signal[a * HOP - ahead : a * HOP] = before.sum(axis=1) * gain0 * (1.0 + shimmer[0])
        else:
            y[:edge_on] *= ramp_on
        y[-edge_off:] *= ramp_off[::-1]
        signal[a * HOP : b * HOP] = y * (1.0 + np.clip(shimmer, -0.25, 0.25))

        depth = np.clip(0.31 + 0.16 * (np.interp(times, frames, rd) - 1.0), 0.16, 0.54)
        overlap = np.minimum(1.0, np.minimum(np.arange(n), np.arange(n)[::-1]) / HOP)
        if nat_cfg.aperture_gate:
            gate[a * HOP : b * HOP] = flow_gate(phi, np.interp(times, frames, rd), overlap)
        else:
            depth *= overlap
            gate[a * HOP : b * HOP] = (1.0 + depth * np.cos(phi + 2.06)) / np.sqrt(1.0 + 0.5 * depth ** 2)

    if car_pol is not None:
        gate.reshape(-1, HOP)[~c_pol.voiced] = 1.0

    pad = N_FFT // 2
    white = noise_rng.standard_normal(n_tot + 2 * pad)
    white[pad : pad + n_tot] *= gate
    result = np.zeros(n_tot + HOP, dtype=np.float64)
    windows = np.lib.stride_tricks.sliding_window_view(white, N_FFT)[HOP // 2 : n_tot : HOP]
    window = 0.5 - 0.5 * np.cos(math.tau * (np.arange(HOP * 2) + 0.5) / (HOP * 2))
    for start in range(0, n_fr, 384):
        ix = slice(start, start + 384)
        gain = singer_src._noise_gain(amp_noi[ix], ap_noi[ix], c_pol.f0_hz[ix])
        log_gain = np.log(np.maximum(gain, 1e-10))
        log_gain[:, 0] = log_gain[:, 1]
        log_gain[:, _HZ > 11750] = log_gain[:, np.searchsorted(_HZ, 11750) - 1, None]
        ph_n = rfft(irfft(log_gain, axis=1) * _MP, axis=1).imag
        y_n = irfft(rfft(windows[ix], axis=1) * gain * np.exp(1j * ph_n), axis=1)
        out = window * y_n[:, pad - HOP : pad + HOP]
        lo = start * HOP
        hi = lo + len(y_n) * HOP
        result[lo:hi] += out[:, :HOP].ravel()
        result[lo + HOP : hi + HOP] += out[:, HOP:].ravel()
    noise = result[HOP // 2 : n_tot + HOP // 2]

    raw = (signal + noise)[: c_use.n_samples]
    if nat_cfg.room_air_dbfs is not None:
        raw = _add_room_air(raw, nat_cfg.room_air_dbfs, render_cfg.seed)
        if len(raw) > 64:
            sos_sub = butter(2, 48.0, btype="high", fs=SR, output="sos")
            raw = sosfiltfilt(sos_sub, raw)

    if hpf_factor > 0.0:
        wav = apply_f0_adaptive_hpf(raw, f0_hz=c_use.f0_hz, voiced=c_use.voiced, factor=hpf_factor)
    else:
        wav = _normalize_mono(raw, target_rms=render_cfg.target_rms, peak_limit=render_cfg.peak_limit)
    return RenderResult(
        wav=wav,
        sr=SR,
        ctrl=ctrl,
        engine_mode="harmonic",
        meta=dict(mode="harmonic", natural_v4_singing=True, wide_glottal=render_cfg.wide_glottal, seed=render_cfg.seed),
    )


def synthesize_cyber_larynx(
    ctrl: LarynxControl,
    cfg: RenderConfig | None = None,
    *,
    excitation: ExcitationState | None = None,
    phase: np.ndarray | None = None,
    carrier: LarynxControl | None = None,
    lead_ms: dict[int, float] | None = None,
    poles=None,
) -> RenderResult:
    """Render any 24 kHz / 5 ms / 513-bin LarynxControl through the Unified Cyber Larynx."""
    cfg = cfg or RenderConfig()
    if (ctrl.sr, ctrl.hop, ctrl.n_fft) != (SR, HOP, N_FFT):
        raise ValueError(f"Expected 24 kHz / 5 ms / 1024 grid, got {(ctrl.sr, ctrl.hop, ctrl.n_fft)}")

    chosen = cfg.mode
    if chosen == "auto":
        if carrier is not None or poles is not None or lead_ms is not None:
            chosen = "harmonic"
        elif excitation is not None and excitation.has_nonmodal():
            chosen = "pulse"
        else:
            chosen = "harmonic"

    use_natural_v3 = False
    use_natural_v4 = False
    if chosen == "harmonic":
        c_use = _to_singer_ctrl(ctrl)
        car_use = _to_singer_ctrl(carrier) if carrier is not None else None
        # One-sided anti-overpress guard for speech/clone/acting (never touches Singer's calibrated carrier
        # and never pulls soft/breathy voices with med_rd >= 0.96 downward!).
        if cfg.anti_overpress and car_use is None and c_use.rd is not None:
            v_rd = c_use.voiced & (c_use.f0_hz > 55.0)
            if v_rd.any():
                med_rd = float(np.median(c_use.rd[v_rd]))
                if med_rd < 0.96:
                    c_use.rd = c_use.rd.copy()
                    c_use.rd[v_rd] = np.clip(c_use.rd[v_rd] + (0.98 - med_rd), 0.72, 1.85)
        if cfg.natural_v3 and car_use is None:
            if cfg.natural_v4 and (cfg.nat_v4_cfg is not None or cfg.nat_cfg is None):
                use_natural_v4 = True
                use_natural_v3 = True
                nat4 = cfg.nat_v4_cfg or NaturalV4Config.for_speech()
                raw = render_natural_v4_harmonic(c_use, cfg, nat4, lead_ms=lead_ms, poles=poles)
            else:
                use_natural_v3 = True
                nat_cfg = cfg.nat_cfg or NaturalV3Config()
                raw = _render_natural_v3_harmonic(c_use, cfg, nat_cfg, lead_ms=lead_ms, poles=poles)
        else:
            from pybot_singer.performance import source as singer_src

            poles_use = poles
            if poles_use is None and cfg.auto_poles:
                poles_use = build_auto_poles(car_use if car_use is not None else c_use, weight_gain=cfg.dispersion_weight)
            sources = singer_src.synthesize(
                c_use,
                seed=cfg.seed,
                fry=cfg.fry,
                source_shape=cfg.source_shape,
                lead_ms=lead_ms,
                carrier=car_use,
                partial_motion=cfg.partial_motion,
                poles=poles_use,
                aperture_gate=False,
                closure_micro=cfg.closure_micro,
                singing_body_v2=False,
                expressive_v2=cfg.expressive_v2,
                wide_glottal=cfg.wide_glottal,
            )
            raw = sources.mono
    elif chosen == "pulse":
        from exp_20_pybot_larynx.expressive.acting import pulse as exp_pulse

        n = len(ctrl.voiced)
        ex = excitation or ExcitationState.neutral(n, ctrl.rd, ctrl.voiced)
        exc_obj = exp_pulse.Excitation(
            pressure=ex.pressure,
            leak=ex.leak,
            constrict=ex.constrict,
            irregular=ex.irregular,
            excess=ex.excess,
        )
        phase_use = phase
        if phase_use is None and cfg.auto_poles:
            v_p = ctrl.voiced & (ctrl.f0_hz > 55.0)
            med_f0 = float(np.median(ctrl.f0_hz[v_p])) if v_p.any() else 200.0
            sc_p = float(np.clip(0.92 + 0.24 * np.clip((med_f0 - 105.0) / 180.0, 0.0, 1.0), 0.90, 1.18))
            phase_use = build_dispersed_phase(sc_p)
        pulses_rng, noise_rng = (
            np.random.default_rng(s) for s in np.random.SeedSequence(cfg.seed).spawn(2)
        )
        h, ap = exp_pulse._filter(ctrl), exp_pulse._noise_floor(ctrl)
        harmonic, cycle = exp_pulse._voiced(ctrl, exc_obj, h, ap, phase_use, pulses_rng)
        raw = harmonic + cycle * exp_pulse._turbulence(h, ap, noise_rng)
    else:
        from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2

        raw = synthesize_larynx_v2(
            ctrl,
            seed=cfg.seed,
            glottal_mode="parametric_lf",
            coherent_phasor=None,
            coh_mix=0.0,
            phase_dispersion=False,
            ap_glottal_mod=0.0,
            uv_level_boost_db=0.35,
        )

    wav = _normalize_mono(raw, target_rms=cfg.target_rms, peak_limit=cfg.peak_limit) if cfg.normalize else raw.astype(np.float32)
    return RenderResult(
        wav=wav,
        sr=SR,
        ctrl=ctrl,
        engine_mode=chosen,
        meta=dict(mode=chosen, natural_v3=use_natural_v3, natural_v4=use_natural_v4, wide_glottal=cfg.wide_glottal, seed=cfg.seed),
    )


class CyberLarynx:
    """Stateful thin wrapper around `synthesize_cyber_larynx` with default RenderConfig."""

    def __init__(self, cfg: RenderConfig | None = None):
        self.cfg = cfg or RenderConfig()

    def render(
        self,
        ctrl: LarynxControl,
        *,
        mode: str | None = None,
        seed: int | None = None,
        excitation: ExcitationState | None = None,
        phase: np.ndarray | None = None,
        carrier: LarynxControl | None = None,
        lead_ms: dict[int, float] | None = None,
        poles=None,
        normalize: bool | None = None,
    ) -> RenderResult:
        c = RenderConfig(
            mode=mode or self.cfg.mode,
            seed=self.cfg.seed if seed is None else seed,
            wide_glottal=self.cfg.wide_glottal,
            natural_v3=self.cfg.natural_v3,
            nat_cfg=self.cfg.nat_cfg,
            natural_v4=self.cfg.natural_v4,
            nat_v4_cfg=self.cfg.nat_v4_cfg,
            auto_poles=self.cfg.auto_poles,
            dispersion_weight=self.cfg.dispersion_weight,
            anti_overpress=self.cfg.anti_overpress,
            source_shape=self.cfg.source_shape,
            partial_motion=self.cfg.partial_motion,
            closure_micro=self.cfg.closure_micro,
            expressive_v2=self.cfg.expressive_v2,
            fry=self.cfg.fry,
            target_rms=self.cfg.target_rms,
            peak_limit=self.cfg.peak_limit,
            normalize=self.cfg.normalize if normalize is None else normalize,
        )
        return synthesize_cyber_larynx(
            ctrl,
            c,
            excitation=excitation,
            phase=phase,
            carrier=carrier,
            lead_ms=lead_ms,
            poles=poles,
        )
