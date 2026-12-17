"""Unified Zero-Shot Voice Cloning & Cross-Modal Timbre Adapter (`pybot_cyber_larynx.clone`).

CyberLarynx v3 zero-NN physical voice cloning engine:
- **Uncompressed 513-bin Enrollment Manifold + Base-CyberLarynx Self-Calibration**:
  Preserves narrow formants & piriform notches while keeping clean 32-mel 3-tap Viterbi keys.
- **100% Pure-NumPy Disjoint-Cycle Coherence-D4C (`analyze_coherence_d4c_bap6`, zero `pyworld`)**:
  Measures pitch-synchronous adjacent-cycle spectral coherence across 6 bands directly from the
  30s enrollment audio (`ap_b = clip(1 - rho_b, 0.004, 0.84)`), eliminating low-mid buzz/mud while
  unlocking each speaker's personal `3-10 kHz` glottal air.
- **Articulation-Protected Dual-Band Trajectory Projection + Phonation-Coupled Prosody**:
  Protects consonant releases, nasal codas, F1/F3 phonetic bands, and high-flux transitions;
  aligns speaking rate, decoupled F0 phrase trend vs local tone IQR, smooth 30ms syllabic energy
  contrast, gentle final softening, stop-safe V/UV feathering, and strict slow-legato `Delta1`.
- **`VoiceIdentity` & `CloneEngine`**: powers Speak, Cloned Acting, and Cloned Singing on ONE
  zero-NN 24 kHz / 5 ms / 513-bin physical vocal cord (`pybot_cyber_larynx.core`).

Strictly ZERO neural networks, ZERO `pyworld`, ZERO raw waveform/residual/frame-phase splicing,
strictly TRAIN-only banks, ZERO scratch disk writes.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.ndimage import gaussian_filter1d as gf
from scipy.signal import find_peaks, resample_poly

_THIS_DIR = Path(__file__).resolve().parent
_PYBOT_TTS_ROOT = _THIS_DIR.parent
_TRAJ_DIR = _PYBOT_TTS_ROOT / "exp_20_pybot_larynx" / "samples" / "zh_nat_p9" / "trajectory"
for _p in (str(_TRAJ_DIR), str(_PYBOT_TTS_ROOT), str(_PYBOT_TTS_ROOT / "legacy")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.clone.audio_io import _read_wav_bytes_raw
from exp_20_pybot_larynx.larynx.synth import BAND_CENTERS_6, LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from tools.naturalness.zh_p9_trajectory_match import BAND, DB, FREQ, _covariance_map, interp, rms_db, shape
from tools.naturalness.zh_p9_trajectory_voice import _masks

from .core import CyberLarynx, NaturalV3Config, NaturalV4Config, RenderConfig, RenderResult

_M32_CENTERS = BAND.reshape(32, 3).mean(axis=1).astype(np.float64)
_M32_LIFT = np.zeros((len(FREQ), 32), dtype=np.float64)
for _b, _f in enumerate(FREQ):
    if _f <= _M32_CENTERS[0]:
        _M32_LIFT[_b, 0] = 1.0
    elif _f >= _M32_CENTERS[-1]:
        _M32_LIFT[_b, -1] = 1.0
    else:
        _j = int(np.searchsorted(_M32_CENTERS, _f))
        _f0, _f1 = _M32_CENTERS[_j - 1], _M32_CENTERS[_j]
        _t = (_f - _f0) / max(1e-9, _f1 - _f0)
        _M32_LIFT[_b, _j - 1] = 1.0 - _t
        _M32_LIFT[_b, _j] = _t

_M_HI_SIB = (FREQ >= 3500.0) & (FREQ <= 10500.0)
_M_LO_SIB = (FREQ >= 300.0) & (FREQ <= 3000.0)
_HI_CAL_MASK = np.clip((FREQ - 4200.0) / 1400.0, 0.0, 1.0) * np.clip((11200.0 - FREQ) / 1400.0, 0.0, 1.0)


def _sibilance_score(env_513_shape: np.ndarray) -> np.ndarray:
    hi_db = env_513_shape[:, _M_HI_SIB].mean(axis=1) * 8.686
    lo_db = env_513_shape[:, _M_LO_SIB].mean(axis=1) * 8.686
    return np.clip(((hi_db - lo_db) - (-4.0)) / 14.0, 0.0, 1.0)


def _m32_full_from_513(full_log_env: np.ndarray) -> np.ndarray:
    m96 = interp(full_log_env, FREQ, BAND)
    return m96.reshape(len(m96), 32, 3).mean(axis=2).astype(np.float64)


def _tilt_free(env513: np.ndarray, sigma: float = 18.0) -> np.ndarray:
    return env513 - gf(env513, sigma, axis=1)


def _soft_f0_knee(f0: np.ndarray, f0_med: float) -> np.ndarray:
    knee = max(305.0, min(380.0, 1.42 * f0_med))
    cap = max(knee + 48.0, min(440.0, 1.62 * f0_med))
    span = cap - knee
    hi = f0 > knee
    if not hi.any():
        return f0
    out = f0.copy()
    out[hi] = knee + span * np.tanh((f0[hi] - knee) / span)
    return out


def _stack_5tap(
    x: np.ndarray,
    adjacent: np.ndarray | None,
    lag1: int = 4,
    lag2: int = 8,
    w1: float = 0.56,
    w2: float = 0.30,
) -> np.ndarray:
    n = len(x)
    if n == 0:
        return np.zeros((0, 5 * x.shape[1]), dtype=np.float64)
    idx = np.arange(n)
    p1, n1 = idx.copy(), idx.copy()
    if adjacent is None:
        p1 = np.maximum(0, idx - lag1)
        p2 = np.maximum(0, idx - lag2)
        n1 = np.minimum(n - 1, idx + lag1)
        n2 = np.minimum(n - 1, idx + lag2)
    else:
        adj = np.asarray(adjacent, dtype=bool)
        for _ in range(lag1):
            p1 = np.where((p1 > 0) & adj[np.maximum(0, p1 - 1)], p1 - 1, p1)
            n1 = np.where((n1 < n - 1) & adj[n1], n1 + 1, n1)
        p2, n2 = p1.copy(), n1.copy()
        for _ in range(lag2 - lag1):
            p2 = np.where((p2 > 0) & adj[np.maximum(0, p2 - 1)], p2 - 1, p2)
            n2 = np.where((n2 < n - 1) & adj[n2], n2 + 1, n2)
    return np.hstack([w2 * x[p2], w1 * x[p1], x, w1 * x[n1], w2 * x[n2]])


@dataclass(frozen=True)
class CyberV4SpeakConfig:
    """Unified CyberLarynx v4 Speech Config (Timbre-v5 + Prosody-v4 + Natural-v4 LTAS recenter)."""

    # Zero-blur formant-fidelity gated dual-band projection (baritone-safe exact V3 knots)
    mid_max: float = 0.36
    mid_max_mid_male: float = 0.28
    pass2_mid_scale: float = 0.28
    pass2_mid_scale_mid_male: float = 0.22
    edge_tgt: float = 0.96
    pass2_mix: float = 0.62
    phon_law_mix: float = 0.88
    # Keep CloneModel21 mid-male articulation guards intact
    mid_male_alpha_mid: float = 0.45
    mid_male_guard_nuc: float = 0.45
    # Smooth low-pass anti-swallow level & tone-safe F0 pull
    lvl_base: float = 0.64
    lvl_conf: float = 0.36
    lvl_lo: float = -2.6
    lvl_hi: float = 4.1
    f0_pull_w: float = 0.17
    f0_clip: float = 0.15
    pb_f0: float = 0.31
    pb_lv: float = 0.23
    # MOS-safe slow-legato source speaking-rate planning
    legato_rate_alpha: float = 0.42
    legato_rate_floor: float = 0.84
    # General Mandarin prosodic phrasing & rhythm contrast (BZNSYP routes)
    min_run_pause: int = 6
    word_pause_ms: float = 42.0
    func_dur_scale: float = 0.93
    pfinal_dur_scale: float = 1.06
    dense_clause_rate: float = 0.96
    soft_f0_knee: bool = True
    # Sub-F0-safe & temporally-smoothed FullEnv-Cov32-BW (preserving 513-bin Toda GV)
    cov32_w: float = 0.54
    cov32_reg: float = 0.52
    cov32_tr_guard: float = 0.55
    cov32_lvl_mix: float = 0.42
    cov32_clip: float = 0.74
    cov32_smooth_sigma: float = 1.15
    cov32_f_lo: float = 180.0
    cov32_f_hi_ramp: float = 180.0
    # Smooth continuous-sibilance 2-class UV + ±20ms V/UV boundary coarticulation
    uv_lo_mix: float = 0.78
    uv_hi_mix: float = 0.70
    uv_rel_mix: float = 0.52
    vuv_edge_env_mix: float = 0.38
    vuv_edge_bap_mix: float = 0.36
    # Breathy-speaker weak-tail air (v_frac < 0.62)
    breathy_vfrac_thresh: float = 0.62
    # Natural-v4 >4.5 kHz LTAS re-centering weight
    natv4_hi_ltas_recenter: float = 0.45


def _apply_bz_prosody_plan(units: list[dict], ucfg: CyberV4SpeakConfig) -> float:
    """General Mandarin prosodic word-boundary phrasing + content/function rhythm contrast."""
    n = len(units)
    max_run, cur_run = 0, 0
    for u in units:
        if float(u.get("pause_after_ms", 0.0)) >= 30.0:
            max_run = max(max_run, cur_run)
            cur_run = 0
        else:
            cur_run += 1
    max_run = max(max_run, cur_run)

    run = 0
    for i, u in enumerate(units):
        run += 1
        p_after = float(u.get("pause_after_ms", 0.0))
        if p_after >= 30.0:
            run = 0
            continue
        if run >= ucfg.min_run_pause and i < n - 2:
            if bool(u.get("is_word_final", False)) or int(u.get("prosodic_break", 0)) >= 1:
                if not bool(units[i + 1].get("is_func_word", False)):
                    u["pause_after_ms"] = max(p_after, ucfg.word_pause_ms)
                    run = 0

    if n >= 4:
        for i, u in enumerate(units):
            dur = float(u.get("duration_ms", 190.0))
            is_func = bool(u.get("is_func_word", False)) or int(u.get("tone", 1)) == 5
            is_pfinal = (i == n - 1) or float(u.get("pause_after_ms", 0.0)) >= 35.0
            if is_func and not is_pfinal:
                u["duration_ms"] = float(np.clip(dur * ucfg.func_dur_scale, 96.0, 220.0))
            elif is_pfinal:
                u["duration_ms"] = float(np.clip(dur * ucfg.pfinal_dur_scale, 130.0, 340.0))

    if ucfg.dense_clause_rate < 0.995 and max_run >= 10:
        return ucfg.dense_clause_rate
    return 1.0


@dataclass(frozen=True)
class CyberV3SpeakConfig:
    """Unified CyberLarynx v3 winning configuration (`V3_B_id_max`)."""

    # Speaker-specific Coherence-D4C + gentle Natural-v3 D4C blend (zero double-shaping)
    cohd4c_mix: float = 0.75
    nat_d4c_blend_lo: float = 0.08
    nat_d4c_blend_hi: float = 0.22
    # Calibrated Natural-v3 spectral polish on top of uncompressed 513-bin envelope
    nat_hf_lift_db: float = 2.0
    nat_low_demud_db: float = 0.6
    nat_relief_boost: float = 0.12
    nat_smooth_uv_sigma: float = 1.2
    # Articulation-protected route-aware trajectory projection
    mid_min: float = 0.0
    mid_max: float = 0.46
    mid_max_mid_male: float = 0.34
    edge_tgt: float = 0.93
    tr_edge_gate: float = 0.55
    tr_mid_pow: float = 1.50
    tr_lvl_gate: float = 0.65
    w_lvl_tgt: float = 0.66
    phon_law_mix: float = 0.78
    f0_pull_w: float = 0.22
    pass2_mix: float = 0.56
    pass2_mid_scale: float = 0.48
    pass2_mid_scale_mid_male: float = 0.24
    restart_pen: float = 1.80
    lo_knots: tuple[float, float, float] = (180.0, 260.0, 360.0)
    hi_knots: tuple[float, float, float] = (2550.0, 3050.0, 3600.0)
    hi_knots_mid_male: tuple[float, float, float] = (2680.0, 3180.0, 3780.0)
    # Full spectral & unvoiced calibration (on uncompressed 513-bin targets)
    gv_mix: float = 0.80
    gv_cap: float = 1.34
    ltas_mix: float = 0.78
    ltas_clip: float = 1.08
    contrast: float = 0.12
    uv_tilt_mix: float = 0.70
    uv_rel_mix: float = 0.35
    bap_cal_mix: float = 0.55
    # Deduplicated Phonation-Coupled Target Prosody + Slow-Legato Delta1
    rate_alpha: float = 0.18
    male_rate_floor: float = 0.88
    rem_vowel_cadence: float = 0.55
    pause_strength: float = 0.52
    syl_lvl_expand: float = 0.28
    final_soften: float = 0.15
    final_drop_cap_db: float = 1.6
    couple_tilt: float = 0.50
    vuv_feather: float = 0.35
    pros_lvl_mix: float = 0.25
    use_legato_delta1: bool = True

    def to_natural_v3_config(self) -> NaturalV3Config:
        return NaturalV3Config(
            d4c_blend_lo=self.nat_d4c_blend_lo,
            d4c_blend_hi=self.nat_d4c_blend_hi,
            hf_lift_db=self.nat_hf_lift_db,
            low_demud_db=self.nat_low_demud_db,
            relief_boost=self.nat_relief_boost,
            smooth_uv_sigma=self.nat_smooth_uv_sigma,
        )


def preset_v3_config(preset: str, base_cfg: CyberV3SpeakConfig | None = None) -> CyberV3SpeakConfig:
    """Resolve `'max_likeness'`, `'balanced'`, or `'clarity'` preset for CyberLarynx v3 speech."""
    b = base_cfg or CyberV3SpeakConfig()
    if preset == "max_likeness":
        return b
    if preset in ("balanced", "clarity"):
        return replace(
            b,
            mid_min=0.0,
            mid_max=0.28,
            mid_max_mid_male=0.26,
            pass2_mid_scale=0.20,
            pass2_mid_scale_mid_male=0.18,
            edge_tgt=0.94,
            pass2_mix=0.58,
            w_lvl_tgt=0.70,
            hi_knots=(2700.0, 3200.0, 3800.0),
            hi_knots_mid_male=(2700.0, 3200.0, 3800.0),
            tr_mid_pow=1.60,
            tr_edge_gate=0.60,
            rate_alpha=0.45,
            male_rate_floor=0.86,
            syl_lvl_expand=0.55,
            final_soften=0.42,
            final_drop_cap_db=2.0,
            couple_tilt=0.55,
        )
    raise ValueError(f"Unknown clone preset: {preset!r}. Use 'max_likeness', 'balanced', or 'clarity'.")


def analyze_coherence_d4c_bap6(x: np.ndarray, f0_hz: np.ndarray, voiced: np.ndarray) -> np.ndarray:
    """100% Pure-NumPy/SciPy Zero-NN Disjoint-Cycle Normalized Coherence D4C (6-band aperiodicity)."""
    arr = np.asarray(x, dtype=np.float64).ravel()
    n_fr = len(f0_hz)
    bap = np.ones((n_fr, 6), dtype=np.float64)
    if n_fr == 0 or len(arr) == 0:
        return bap
    c6 = np.asarray(BAND_CENTERS_6, dtype=np.float64)
    edges = np.r_[80.0, 0.5 * (c6[:-1] + c6[1:]), 11800.0]
    nf = 1024
    freqs = rfftfreq(nf, 1.0 / SR)
    band_masks = [(freqs >= edges[b]) & (freqs < edges[b + 1]) for b in range(6)]
    m_low = (freqs >= 100.0) & (freqs <= 2000.0)
    pad = 1024
    xp = np.pad(arr, (pad, pad))
    t_grid = np.arange(len(xp), dtype=np.float64)
    v_idx = np.flatnonzero(voiced & (f0_hz > 55.0))
    dts_unit = np.linspace(-0.08, 0.08, 25)
    for i in v_idx:
        c = i * HOP + pad
        f0 = float(f0_hz[i])
        T0 = SR / f0
        wlen = int(np.clip(round(1.35 * T0), 96, 480))
        half = 0.5 * (wlen - 1)
        win = np.hanning(wlen)
        pos0 = (c - 0.5 * T0) + np.arange(wlen) - half
        pos1 = (c + 0.5 * T0) + np.arange(wlen) - half
        x0 = np.interp(pos0, t_grid, xp) * win
        x1 = np.interp(pos1, t_grid, xp) * win
        S0 = rfft(x0, n=nf)
        S1 = rfft(x1, n=nf)
        dts = dts_unit * T0
        cross_low = S0[m_low] * np.conj(S1[m_low])
        ph = np.exp(1j * math.tau * np.outer(dts / SR, freqs[m_low]))
        best_dt = dts[int(np.argmax(np.real(ph @ cross_low)))]
        S1_al = S1 * np.exp(-1j * math.tau * freqs * (best_dt / SR))
        b6 = np.empty(6, dtype=np.float64)
        for b in range(6):
            mb = band_masks[b]
            n0 = float(np.sum(np.abs(S0[mb]) ** 2))
            n1 = float(np.sum(np.abs(S1_al[mb]) ** 2))
            denom = math.sqrt(n0 * n1) + 1e-18
            rho = float(np.real(np.sum(S0[mb] * np.conj(S1_al[mb]))) / denom)
            b6[b] = float(np.clip(1.0 - max(0.0, rho), 0.004, 0.84))
        bap[i] = b6
    runs = np.flatnonzero(np.diff(np.r_[False, voiced & (f0_hz > 55.0), False])).reshape(-1, 2)
    for a, b in runs:
        if (b - a) >= 4:
            bap[a:b] = gf(bap[a:b], 1.2, axis=0, mode="nearest")
    return bap


def _extract_full513_and_cohd4c(refs: list[Path], expected_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Zero-NN 1-to-1 uncompressed 513-bin magnitude envelope + Coherence-D4C BAP matching Enrollment."""
    envs, baps = [], []
    for path in refs:
        raw = Path(path).read_bytes()
        x, sr, _ = _read_wav_bytes_raw(raw)
        x = x[: 30 * sr]
        if sr != SR:
            x = resample_poly(x, SR, sr)
        env, pitch, v, _ = analyze_true_harmonic_env(x)
        bap_d4c = analyze_coherence_d4c_bap6(x, pitch, v)
        if envs:
            envs.append(np.full((1, 513), -20.0, dtype=np.float64))
            baps.append(np.ones((1, 6), dtype=np.float64))
        envs.append(env.astype(np.float64))
        baps.append(bap_d4c.astype(np.float64))
    full_e, full_b = np.vstack(envs), np.vstack(baps)
    if len(full_e) > expected_len:
        full_e, full_b = full_e[:expected_len], full_b[:expected_len]
    elif len(full_e) < expected_len:
        pad = expected_len - len(full_e)
        full_e = np.vstack([full_e, np.repeat(full_e[-1:], pad, axis=0)])
        full_b = np.vstack([full_b, np.repeat(full_b[-1:], pad, axis=0)])
    return full_e, full_b


def extract_enrollment_prosody_sig(enrollment) -> dict:
    """Zero-NN extraction of target speaker's prosodic signature strictly from 30s enrollment."""
    ef = enrollment.frames.astype(np.float64)
    f0 = ef[:, 0]
    lvl = ef[:, 1]
    breaks = np.flatnonzero(lvl < -80.0)
    bounds = np.r_[0, breaks, len(lvl)]
    clips = [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= 40]
    if not clips:
        clips = [(0, len(lvl))]

    valid_lvl = lvl[lvl > -80.0]
    p92_all = float(np.percentile(valid_lvl, 92)) if len(valid_lvl) else -15.0
    v_all = (f0 > 60.0) & (lvl > p92_all - 26.0)
    act_all = lvl > (p92_all - 26.0)
    if v_all.sum() < 15:
        return dict(
            syl_rate=3.8, pause_frac=0.05, f0_med=160.0, f0_iqr=5.0,
            f0_decl=-1.6, end_f0=-1.2, end_lvl=-2.5, lvl_iqr=9.0, f0_vel=0.08, v_frac=0.72,
        )

    f0_med = float(np.median(f0[v_all]))
    st_all = 12.0 * np.log2(f0[v_all] / f0_med)
    f0_iqr = float(np.diff(np.percentile(st_all, [15, 85]))[0])
    lvl_iqr = float(np.diff(np.percentile(lvl[v_all], [15, 85]))[0])
    v_frac = float(v_all.sum() / max(1, act_all.sum()))
    adj = v_all[:-1] & v_all[1:]
    f0_vel = (
        float(np.median(np.abs(12.0 * np.log2(np.maximum(f0[1:][adj], 55.0) / np.maximum(f0[:-1][adj], 55.0)))))
        if adj.sum() > 10
        else 0.08
    )

    syl_rates, pause_fracs, decls, end_f0s, end_lvls = [], [], [], [], []
    for a, b in clips:
        f_c, l_c = f0[a:b], lvl[a:b]
        p92 = float(np.percentile(l_c, 92))
        ai = np.flatnonzero(l_c > p92 - 28.0)
        if len(ai) < 30:
            continue
        s0, s1 = int(ai[0]), int(ai[-1]) + 1
        f_s, l_s = f_c[s0:s1], l_c[s0:s1]
        v_s = (f_s > 60.0) & (l_s > p92 - 26.0)
        if v_s.sum() < 16:
            continue
        dur_s = len(l_s) * 0.005
        l_sm = gf(np.maximum(l_s - p92, -32.0), 3.0)
        pks, _ = find_peaks(l_sm, distance=18, prominence=3.5, height=-18.0)
        v_pks = [p for p in pks if v_s[max(0, p - 2) : min(len(v_s), p + 3)].any()]
        sil = (~v_s) & (l_s < p92 - 34.0)
        s_runs = np.diff(np.flatnonzero(np.diff(np.r_[False, sil, False])).reshape(-1, 2), axis=1)[:, 0] * 5.0
        pauses = s_runs[(s_runs >= 80.0) & (s_runs <= 1500.0)]
        pause_s = float(pauses.sum() / 1000.0)
        speech_s = max(0.25, dur_s - pause_s)
        if len(v_pks) >= 2:
            syl_rates.append(len(v_pks) / speech_s)
        pause_fracs.append(pause_s / max(0.3, dur_s))

        st_s = 12.0 * np.log2(f_s[v_s] / f0_med)
        lv_s = l_s[v_s]
        nv = len(st_s)
        q4 = max(4, nv // 4)
        q6 = max(3, nv // 6)
        decls.append(float(np.median(st_s[-q4:]) - np.median(st_s[:q4])))
        mid_st = float(np.median(st_s[q4 : nv - q4])) if nv > 2 * q4 else float(np.median(st_s))
        end_f0s.append(float(np.median(st_s[-q6:]) - mid_st))
        if nv > 2 * q4:
            end_lvls.append(float(np.median(lv_s[-q6:]) - np.median(lv_s[q4 : nv - q4])))

    return dict(
        syl_rate=float(np.median(syl_rates)) if syl_rates else 3.8,
        pause_frac=float(np.mean(pause_fracs)) if pause_fracs else 0.05,
        f0_med=f0_med,
        f0_iqr=f0_iqr,
        f0_decl=float(np.median(decls)) if decls else -1.6,
        end_f0=float(np.median(end_f0s)) if end_f0s else -1.2,
        end_lvl=float(np.median(end_lvls)) if end_lvls else -2.5,
        lvl_iqr=lvl_iqr,
        f0_vel=f0_vel,
        v_frac=v_frac,
    )


def compute_articulation_protection(
    u_src,
    vi_s: np.ndarray,
    m32_s: np.ndarray,
    transition: np.ndarray,
    stop: np.ndarray,
    obs: np.ndarray,
    sib: np.ndarray,
) -> np.ndarray:
    """Zero-NN physical articulation protection mask in [0, 1] on voiced frames `vi_s`."""
    n_all = len(u_src.control.voiced)
    n_v = len(vi_s)
    if n_v == 0:
        return np.zeros(0, dtype=np.float64)

    onset_edge = np.zeros(n_all, dtype=np.float64)
    for u, (a_f, s_f, b_f) in zip(u_src.units, u_src.spans):
        a_f, b_f = max(0, a_f), min(n_all, b_f)
        s_f = max(a_f, min(b_f, s_f))
        ons = str(u.get("onset", ""))
        if ons in ("b", "p", "d", "t", "g", "k", "z", "c", "zh", "ch", "j", "q", "s", "sh", "x", "f", "h"):
            onset_edge[a_f:s_f] = 1.0
            r_len = min(7, b_f - s_f)
            if r_len > 0:
                onset_edge[s_f : s_f + r_len] = np.maximum(
                    onset_edge[s_f : s_f + r_len], np.exp(-0.45 * np.arange(r_len))
                )
        elif ons in ("m", "n", "l", "r"):
            onset_edge[a_f:s_f] = np.maximum(onset_edge[a_f:s_f], 0.90)
            r_len = min(5, b_f - s_f)
            if r_len > 0:
                onset_edge[s_f : s_f + r_len] = np.maximum(
                    onset_edge[s_f : s_f + r_len], 0.85 * np.exp(-0.55 * np.arange(r_len))
                )
        else:
            r_len = min(4, b_f - a_f)
            if r_len > 0:
                onset_edge[a_f : a_f + r_len] = np.maximum(
                    onset_edge[a_f : a_f + r_len], 0.65 * np.exp(-0.65 * np.arange(r_len))
                )
        fin = str(u.get("final", ""))
        if fin.endswith("n") or fin.endswith("ng"):
            c_len = min(4, max(0, b_f - s_f))
            if c_len > 0:
                onset_edge[b_f - c_len : b_f] = np.maximum(
                    onset_edge[b_f - c_len : b_f], 0.45 * np.linspace(0.3, 1.0, c_len)
                )

    v_full = u_src.control.voiced
    uv_near = gf((~v_full).astype(np.float64), 1.0).clip(0.0, 1.0)
    tr_ling = np.maximum.reduce([
        gf(transition, 1.0),
        gf(onset_edge, 0.9),
        0.75 * uv_near,
        np.clip(stop + 0.8 * obs + 0.8 * sib, 0.0, 1.0),
    ])[vi_s]

    if n_v >= 3:
        dm = np.zeros_like(m32_s)
        dm[1:-1] = 0.5 * (m32_s[2:] - m32_s[:-2])
        dm[0] = m32_s[1] - m32_s[0]
        dm[-1] = m32_s[-1] - m32_s[-2]
        flux = np.sqrt(np.mean(dm[:, 3:24] ** 2, axis=1))
        flux_med = float(np.median(flux)) + 1e-4
        flux_n = gf(np.clip((flux - 1.15 * flux_med) / (1.8 * flux_med), 0.0, 1.0), 0.8).clip(0.0, 1.0)
    else:
        flux_n = np.zeros(n_v, dtype=np.float64)

    return np.clip(np.maximum(tr_ling, 0.85 * flux_n), 0.0, 1.0)


def apply_phonation_coupled_prosody(
    out: LarynxControl,
    beta_env_tgt: np.ndarray | None,
    stop: np.ndarray,
    sig: dict,
    cfg: CyberV3SpeakConfig,
) -> LarynxControl:
    """Apply decoupled F0 trend/IQR + phonation-coupled loudness contrast & final softening + V/UV feather."""
    n = len(out.voiced)
    if out.voiced.sum() < 20:
        return out
    iv = np.flatnonzero(out.voiced)
    nv = len(iv)
    pos = np.linspace(0.0, 1.0, nv)
    p_c = pos - 0.5

    # 1. Decoupled F0 phrase declination & local tone IQR
    f0v = out.f0_hz[iv].astype(np.float64)
    med_f0 = float(np.median(f0v))
    st = 12.0 * np.log2(np.maximum(f0v, 55.0) / med_f0)
    slope_cur = float(np.dot(p_c, st - st.mean()) / (np.dot(p_c, p_c) + 1e-9))
    trend_cur = st.mean() + slope_cur * p_c
    local_st = st - trend_cur

    tgt_decl = float(np.clip(sig["f0_decl"], -4.0, 0.5))
    tgt_loc_iqr = max(2.2, float(np.sqrt(max(1.0, sig["f0_iqr"] ** 2 - (0.65 * tgt_decl) ** 2))))
    cur_loc_iqr = float(np.diff(np.percentile(local_st, [15, 85]))[0])
    if cur_loc_iqr > 0.8:
        sc_loc = float(np.clip(0.80 * (tgt_loc_iqr / cur_loc_iqr) + 0.20, 0.65, 1.32))
        local_st = local_st * sc_loc

    if slope_cur > 0.5:
        slope_tgt = slope_cur
        end_corr = 0.0
    else:
        slope_tgt = 0.45 * slope_cur + 0.55 * float(np.clip(1.20 * tgt_decl, -4.2, 0.2))
        q6 = max(3, nv // 6)
        base_curve = local_st + slope_tgt * p_c
        cur_end_res = float(np.median(base_curve[-q6:]) - np.median(base_curve[nv // 4 : 3 * nv // 4]))
        end_corr = float(np.clip(0.45 * (sig["end_f0"] - cur_end_res), -1.4, 1.4))

    end_ramp = np.clip((pos - 0.78) / 0.22, 0.0, 1.0) ** 2
    st_new = local_st + slope_tgt * p_c + end_corr * end_ramp
    st_new = st_new - float(np.median(st_new))
    out.f0_hz[iv] = np.clip(med_f0 * np.exp2(st_new / 12.0), 64.0, 485.0)

    # 2. Phonation-Coupled 30ms Syllable Energy Contrast + Speaker-Matched Utterance-Final Softening
    if nv >= 24 and (cfg.syl_lvl_expand > 0.0 or cfg.final_soften > 0.0):
        lv_all = rms_db(out.log_env)
        lv_v = lv_all[iv].copy()
        lv_delta = np.zeros_like(lv_v)

        if cfg.syl_lvl_expand > 0.0:
            lv_smooth = gf(lv_v, 6.0)
            lv_med = float(np.median(lv_smooth))
            cur_iqr = float(np.diff(np.percentile(lv_smooth, [15, 85]))[0])
            tgt_iqr = float(np.clip(sig["lvl_iqr"] * 1.04, 7.5, 13.2))
            if cur_iqr > 2.0 and tgt_iqr > cur_iqr:
                sc_l = float(np.clip(tgt_iqr / cur_iqr, 1.0, 1.35))
                eff_sc = 1.0 + cfg.syl_lvl_expand * (sc_l - 1.0)
                lv_delta += np.clip((lv_smooth - lv_med) * (eff_sc - 1.0), -3.8, 2.5)

        if cfg.final_soften > 0.0:
            q6 = max(4, nv // 6)
            q4 = max(4, nv // 4)
            cur_end = float(np.median((lv_v + lv_delta)[-q6:]) - np.median((lv_v + lv_delta)[q4 : nv - q4]))
            tgt_end = float(np.clip(sig["end_lvl"], -5.5, -0.3))
            need_drop = float(np.clip(tgt_end - cur_end, -cfg.final_drop_cap_db, 0.8))
            u_tail = np.clip((pos - 0.84) / 0.16, 0.0, 1.0)
            ramp = 0.5 * (1.0 - np.cos(np.pi * u_tail))
            lv_delta += cfg.final_soften * need_drop * ramp

        if np.any(np.abs(lv_delta) > 1e-4):
            e_v = shape(out.log_env[iv])
            x_dlv = np.clip(lv_delta / 10.0, -0.6, 0.4)
            if cfg.couple_tilt > 0.0 and beta_env_tgt is not None:
                e_v = e_v + np.clip(cfg.couple_tilt * x_dlv[:, None] * beta_env_tgt[0][None, :], -0.55, 0.55)
            out.log_env[iv] = e_v + DB * (lv_v + lv_delta - rms_db(e_v))[:, None]

    # 3. Stop-safe V/UV boundary level feathering
    if cfg.vuv_feather > 0.0 and n >= 16:
        lv_now = rms_db(out.log_env)
        v_mask = out.voiced
        offsets = np.flatnonzero(v_mask[:-1] & (~v_mask[1:]))
        onsets = np.flatnonzero((~v_mask[:-1]) & v_mask[1:]) + 1
        feath_db = np.zeros(n, dtype=np.float64)
        for t_off in offsets:
            nxt_lv = lv_now[min(n - 1, t_off + 1)]
            drop = lv_now[t_off] - nxt_lv
            if drop > 4.2:
                for k, w in enumerate((0.40, 0.20, 0.08)):
                    idx = t_off - k
                    if idx >= 0 and v_mask[idx] and stop[idx] < 0.25:
                        feath_db[idx] -= cfg.vuv_feather * w * min(drop - 3.2, 7.5)
        for t_on in onsets:
            if stop[max(0, t_on - 2) : min(n, t_on + 2)].max() > 0.25:
                continue
            prv_lv = lv_now[max(0, t_on - 1)]
            jump = lv_now[t_on] - prv_lv
            if jump > 4.8:
                for k, w in enumerate((0.32, 0.14)):
                    idx = t_on + k
                    if idx < n and v_mask[idx]:
                        feath_db[idx] -= cfg.vuv_feather * w * min(jump - 3.8, 6.5)
        if np.any(np.abs(feath_db) > 1e-4):
            out.log_env += (DB * feath_db)[:, None]

    return out


class _TimbreV4Profile:
    """In-memory uncompressed 513-bin + Coherence-D4C + base-CyberLarynx self-cal profile (zero disk cache)."""

    @cached_property
    def connected(self):
        """Build the R5.1 articulation context only when that preset is used."""
        from ._connected import Reference

        return Reference.from_profile(self, self.voice.hz)

    def __init__(self, voice: "VoiceIdentity", refs: list[Path] | None, cal_larynx: CyberLarynx):
        import exp23_likeness as e23
        import exp29_coupling_ceiling as e29

        self.voice = voice
        self.m30 = voice.handle["m30"]
        enr = voice.handle["base_h"]["enrollment"]
        ef = enr.frames.astype(np.float64)

        if refs:
            full_env, full_bap = _extract_full513_and_cohd4c(refs, len(ef))
            full_env_al = full_env + DB * (ef[:, 1] - rms_db(full_env))[:, None]
            self.env_513_raw = shape(full_env_al[self.m30.ti])
            self.ltas_v_513 = e23.power_ltas(self.env_513_raw)
            self.std_513_raw = self.env_513_raw.std(axis=0) + 1e-4

            bap_p = full_bap[self.m30.ti].copy()
            if voice.is_male:
                bap_p[:, 1] = np.clip(bap_p[:, 1] * 0.78, 0.004, 0.84)
            self.bap_d4c_pool = bap_p
            self.bap_d4c_mean = bap_p.mean(axis=0)

            if self.m30.u_env_513 is not None and len(self.m30.ui) >= 24:
                self.ltas_uv_513 = e23.power_ltas(shape(full_env_al[self.m30.ui]))
            else:
                self.ltas_uv_513 = self.m30.tgt_uv_ltas

            self.beta_env_tgt_513, _, _, _ = e29._fit_phonation_law(
                self.env_513_raw, self.bap_d4c_pool, self.m30.lvl_pool, self.m30.f0_pool, ridge=30.0
            )
            self._has_raw_wavs = True
        else:
            # Graceful fallback when enroll_profile() is invoked directly without raw WAV paths
            from exp_20_pybot_larynx.larynx.synth_v2 import mel_dct_to_log_env

            full_env = mel_dct_to_log_env(ef[:, 8:])
            full_env_al = full_env + DB * (ef[:, 1] - rms_db(full_env))[:, None]
            self.env_513_raw = self.m30.env_513_shape.copy()
            self.ltas_v_513 = voice.ltas_v.copy()
            self.std_513_raw = self.m30.tgt_std_513.copy()
            self.bap_d4c_pool = self.m30.bap_pool.copy()
            self.bap_d4c_mean = self.m30.prof["bap_v"].copy()
            self.ltas_uv_513 = self.m30.tgt_uv_ltas
            self.beta_env_tgt_513 = self.m30.beta_env_tgt.copy()
            self._has_raw_wavs = False

        adj = self.m30.adjacent[:-1]
        if adj.sum() > 20:
            d1_t = np.diff(self.env_513_raw, axis=0)[adj]
            self.tgt_delta1_rms = float(
                np.median(np.sqrt(np.mean(d1_t[:, (FREQ >= 200) & (FREQ <= 7500)] ** 2, axis=1)))
            )
        else:
            self.tgt_delta1_rms = 0.35

        # True slow-legato detector (strictly selects slow legato voices like ssb0005)
        self.is_slow_legato = bool(self.m30.tgt_v_frac > 0.76 and self.m30.tgt_syl_rate < 3.6)

        # True base-CyberLarynx self-roundtrip LTAS & BAP calibration (never cancels Natural-v3 HF lift!)
        n_rt = min(2000, len(ef))
        f0_rt = np.where(ef[:n_rt, 0] > 60.0, ef[:n_rt, 0], 0.0)
        v_rt = f0_rt > 60.0
        act_rt = ef[:n_rt, 1] > (np.percentile(ef[:n_rt, 1], 92) - 26.0)
        c_rt = LarynxControl(
            f0_hz=f0_rt,
            voiced=v_rt,
            log_env=full_env_al[:n_rt].copy(),
            bap=np.clip(ef[:n_rt, 2:8], 0.004, 1.0),
            rd=np.full(n_rt, voice.base_rd),
        )
        y_cl = cal_larynx.render(c_rt, mode="harmonic", seed=2026).wav.astype(np.float64)
        e_re, _, v_re, bap_re = analyze_true_harmonic_env(y_cl)
        ml = min(len(v_re), n_rt)
        bv = v_rt[:ml] & v_re[:ml] & act_rt[:ml]
        if bv.sum() >= 20:
            self.voc_ltas_bias_cl = gf(
                e23.power_ltas(shape(c_rt.log_env[:ml][bv])) - e23.power_ltas(shape(e_re[:ml][bv])), 5.0
            )
            self.voc_bap_bias_cl = np.clip(ef[:ml, 2:8][bv].mean(0) - bap_re[:ml][bv].mean(0), -0.04, 0.10)
        else:
            self.voc_ltas_bias_cl = np.zeros(513)
            self.voc_bap_bias_cl = np.zeros(6)


class _CyberV4EnrollmentAssets:
    """Immutable, thread-safe enrollment assets for unified CyberLarynx v4 (zero disk writes)."""

    def __init__(self, voice: "VoiceIdentity", st: _TimbreV4Profile, refs: list[Path] | None, nat_larynx: CyberLarynx):
        import exp23_likeness as e23
        import exp24_traj_vc as e24
        import exp30_joint_2pass as e30

        self.voice = voice
        self.st = st
        self.m30 = voice.handle["m30"]
        enr = voice.handle["base_h"]["enrollment"]
        ef = enr.frames.astype(np.float64)

        # 1. Target Full-Energy 32-Mel distribution (Shape + Level)
        tgt_m32_shape = e24._m32_from_513(st.env_513_raw)
        tgt_full_env = st.env_513_raw + DB * (self.m30.lvl_pool - rms_db(st.env_513_raw))[:, None]
        self.tgt_m32_full = _m32_full_from_513(tgt_full_env)

        # 2. Set Voiced20 fine detail to uncompressed 513-bin ONCE at enrollment (immutable / thread-safe)
        y96_raw = shape(interp(st.env_513_raw, FREQ, BAND))
        self.tgt_detail513_raw = (st.env_513_raw - interp(y96_raw, BAND, FREQ)).astype(np.float32)
        self.m30.vd.tgt_detail513 = self.tgt_detail513_raw

        # 3. 85 ms 5-Tap Uncompressed Pass-2 Keys (`env_513_raw` + `CohD4C`)
        self.p2_mu_raw = tgt_m32_shape.mean(axis=0)
        self.p2_sd_raw = tgt_m32_shape.std(axis=0) + 0.12
        Y1_w = ((tgt_m32_shape - self.p2_mu_raw) / (0.45 + 0.55 * self.p2_sd_raw)) * self.m30._w_spec
        Y5_raw = _stack_5tap(Y1_w, adjacent=self.m30.adjacent, lag1=4, lag2=8, w1=0.56, w2=0.30)
        y_f0 = np.clip(np.log2(np.maximum(self.m30.f0_pool, 55.0) / self.m30.f0_med), -0.65, 0.65)
        y_lv = np.clip((self.m30.lvl_pool - self.m30.lvl_med) / 22.0, -0.75, 0.45)
        Y3_f0 = e30._stack_3tap_1d(y_f0, self.m30.adjacent, lag=4, side_w=0.65)
        Y3_lv = e30._stack_3tap_1d(y_lv, self.m30.adjacent, lag=4, side_w=0.65)
        y_bp_d4c = st.bap_d4c_pool[:, :2]
        self.p2_keys_5tap = np.column_stack(
            [Y5_raw, 0.42 * Y3_f0, 0.38 * Y3_lv, 0.22 * y_bp_d4c[:, 0], 0.16 * y_bp_d4c[:, 1]]
        ).astype(np.float32)
        self.p2_bias_5tap = -np.einsum("ij,ij->i", self.p2_keys_5tap, self.p2_keys_5tap).astype(np.float32)
        ratio_dim = self.p2_keys_5tap.shape[1] / float(self.m30.p2_keys.shape[1])
        self.p2_d2_ref_5tap = float(self.m30.j_d2_ref * ratio_dim)
        self.p2_temp_5tap = float(self.m30.p2_temp * ratio_dim)

        # 4. Smooth 2-Class Unvoiced 513-bin LTAS + V/UV Boundary Targets
        if refs:
            full_env, full_bap = _extract_full513_and_cohd4c(refs, len(ef))
            full_env_al = full_env + DB * (ef[:, 1] - rms_db(full_env))[:, None]
            if voice.is_male:
                full_bap[:, 1] = np.clip(full_bap[:, 1] * 0.78, 0.004, 0.84)
        else:
            from exp_20_pybot_larynx.larynx.synth_v2 import mel_dct_to_log_env

            full_env = mel_dct_to_log_env(ef[:, 8:])
            full_env_al = full_env + DB * (ef[:, 1] - rms_db(full_env))[:, None]
            full_bap = np.clip(ef[:, 2:8], 0.004, 0.88)

        p92 = float(np.percentile(ef[:, 1][ef[:, 1] > -80.0], 92))
        v_enr = (ef[:, 0] > 60.0) & (ef[:, 1] > p92 - 26.0)
        act_enr = ef[:, 1] > (p92 - 28.0)

        uv_idx = np.flatnonzero((~v_enr) & act_enr)
        if len(uv_idx) >= 24:
            uv_env = shape(full_env_al[uv_idx])
            sib_u = _sibilance_score(uv_env)
            lo_m = sib_u < 0.48
            hi_m = ~lo_m
            self.ltas_uv_lo = e23.power_ltas(uv_env[lo_m]) if lo_m.sum() >= 10 else e23.power_ltas(uv_env)
            self.ltas_uv_hi = e23.power_ltas(uv_env[hi_m]) if hi_m.sum() >= 10 else e23.power_ltas(uv_env)
        else:
            self.ltas_uv_lo = st.ltas_uv_513
            self.ltas_uv_hi = st.ltas_uv_513

        vf = v_enr.astype(np.float64)
        near_uv = gf(1.0 - vf, 1.8) > 0.12
        vuv_idx = np.flatnonzero(v_enr & near_uv)
        if len(vuv_idx) >= 20:
            self.ltas_vuv_edge = e23.power_ltas(shape(full_env_al[vuv_idx]))
            self.bap_vuv_edge = np.clip(full_bap[vuv_idx].mean(axis=0), 0.006, 0.84)
        else:
            self.ltas_vuv_edge = None
            self.bap_vuv_edge = None

        # 5. Natural-v4 >4.5 kHz LTAS Delta Calibration (keeps sub-F0 hygiene intact)
        n_rt = min(1400, len(ef))
        f0_rt = np.where(ef[:n_rt, 0] > 60.0, ef[:n_rt, 0], 0.0)
        v_rt = f0_rt > 60.0
        act_rt = ef[:n_rt, 1] > (np.percentile(ef[:n_rt, 1], 92) - 26.0)
        c_rt = LarynxControl(
            f0_hz=f0_rt,
            voiced=v_rt,
            log_env=full_env_al[:n_rt].copy(),
            bap=np.clip(ef[:n_rt, 2:8], 0.004, 1.0),
            rd=np.full(n_rt, voice.base_rd),
        )
        base_nat4 = nat_larynx.cfg.nat_v4_cfg or NaturalV4Config.for_speech()
        cal_nat = CyberLarynx(
            RenderConfig(
                mode="harmonic",
                wide_glottal=True,
                natural_v3=True,
                natural_v4=True,
                nat_v4_cfg=replace(base_nat4, f0_adaptive_hpf=False),
            )
        )
        y_nat = cal_nat.render(c_rt, mode="harmonic", seed=2026).wav.astype(np.float64)
        e_nat, _, v_nat, _ = analyze_true_harmonic_env(y_nat)
        ml = min(len(v_nat), n_rt)
        bv = v_rt[:ml] & v_nat[:ml] & act_rt[:ml]
        if bv.sum() >= 20:
            raw_nat_bias = gf(e23.power_ltas(shape(c_rt.log_env[:ml][bv])) - e23.power_ltas(shape(e_nat[:ml][bv])), 6.0)
            self.natv4_hi_bias_delta = (raw_nat_bias - st.voc_ltas_bias_cl) * _HI_CAL_MASK
        else:
            self.natv4_hi_bias_delta = np.zeros(513)

    def make_p2_query_5tap(
        self,
        fused: np.ndarray,
        f0_use: np.ndarray,
        lvl_use: np.ndarray,
        bap_use: np.ndarray,
        adjacent: np.ndarray,
    ) -> np.ndarray:
        import exp24_traj_vc as e24
        import exp30_joint_2pass as e30

        Y1 = e24._m32_from_513(fused)
        Y1_w = ((Y1 - self.p2_mu_raw) / (0.45 + 0.55 * self.p2_sd_raw)) * self.m30._w_spec
        Y5 = _stack_5tap(Y1_w, adjacent=adjacent, lag1=4, lag2=8, w1=0.56, w2=0.30)
        y_f0 = np.clip(np.log2(np.maximum(f0_use, 55.0) / self.m30.f0_med), -0.65, 0.65)
        y_lv = np.clip((lvl_use - float(np.median(lvl_use))) / 22.0, -0.75, 0.45)
        Y3_f0 = e30._stack_3tap_1d(y_f0, adjacent, lag=4, side_w=0.65)
        Y3_lv = e30._stack_3tap_1d(y_lv, adjacent, lag=4, side_w=0.65)
        y_bp = bap_use[:, :2]
        return np.column_stack([Y5, 0.42 * Y3_f0, 0.38 * Y3_lv, 0.22 * y_bp[:, 0], 0.16 * y_bp[:, 1]]).astype(np.float32)

    def apply_cov32_subf0_smooth(
        self,
        fused_shape: np.ndarray,
        lvl_use: np.ndarray,
        adj_s: np.ndarray,
        tr_v: np.ndarray,
        ucfg: CyberV4SpeakConfig,
        *,
        weight_scale: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        T = len(fused_shape)
        if T < 30 or ucfg.cov32_w <= 0.0:
            return fused_shape, lvl_use
        len_w = float(np.clip((T - 24) / 200.0, 0.28, 1.0))
        eff_w = (ucfg.cov32_w * weight_scale * len_w * (1.0 - ucfg.cov32_tr_guard * tr_v))[:, None]

        full_env = fused_shape + DB * (lvl_use - rms_db(fused_shape))[:, None]
        X = _m32_full_from_513(full_env)
        mu_x = X.mean(axis=0, keepdims=True)
        T_bw = _covariance_map(X, self.tgt_m32_full, ucfg.cov32_reg).astype(np.float64)
        X_new = (X - mu_x) @ T_bw + mu_x
        delta_32 = np.clip(X_new - X, -ucfg.cov32_clip, ucfg.cov32_clip)
        delta_32 -= delta_32.mean(axis=0, keepdims=True)

        runs = np.flatnonzero(np.diff(np.r_[False, adj_s, False])).reshape(-1, 2)
        if ucfg.cov32_smooth_sigma > 0.0:
            for ra, rb in runs:
                rb = min(T, rb + 1)
                if rb - ra >= 4:
                    delta_32[ra:rb] = gf(delta_32[ra:rb], ucfg.cov32_smooth_sigma, axis=0, mode="nearest")

        f_taper = (
            np.clip((FREQ - ucfg.cov32_f_lo) / max(1.0, ucfg.cov32_f_hi_ramp), 0.0, 1.0)
            * np.clip((10500.0 - FREQ) / 2000.0, 0.0, 1.0)
        )[None, :]
        delta_513 = (delta_32 @ _M32_LIFT.T) * f_taper
        full_new = full_env + eff_w * delta_513

        if ucfg.cov32_lvl_mix > 0.0:
            dlvl = rms_db(full_new) - lvl_use
            for ra, rb in runs:
                rb = min(T, rb + 1)
                if rb - ra >= 4:
                    dlvl[ra:rb] = gf(dlvl[ra:rb], 3.0, mode="nearest")
            new_lvl = lvl_use + ucfg.cov32_lvl_mix * np.clip(dlvl, -1.6, 1.6)
        else:
            new_lvl = lvl_use
        return shape(full_new), new_lvl


@dataclass
class VoiceIdentity:
    """Reusable 30s zero-NN voice identity usable across Speak, Act, and Sing."""

    name: str
    hz: float
    route: str
    handle: dict
    is_male: bool
    ltas_v: np.ndarray        # (513,) natural-log amplitude voiced LTAS
    ltas_uv: np.ndarray       # (513,) natural-log amplitude unvoiced LTAS
    bap_v: np.ndarray         # (6,) mean voiced BAP
    base_rd: float
    f0_iqr: float
    f0_decl: float
    v_frac: float

    def to_singer_voice_profile(self, base_ltas_v: np.ndarray | None = None):
        """Convert this 30s VoiceIdentity into Singer P19's pure-numeric `VoiceProfile`."""
        from pybot_singer.performance.tract import VoiceProfile

        passaggio = float(np.clip(self.hz * (2.55 if self.is_male else 1.75), 180.0, 620.0))
        anchors_hz = [160.0, 320.0, 550.0, 900.0, 1400.0, 2100.0, 2900.0, 3800.0, 4800.0, 6200.0, 8000.0, 10200.0]
        if base_ltas_v is not None and len(base_ltas_v) == len(self.ltas_v):
            diff_db = gf((self.ltas_v - base_ltas_v) / DB, 10.0)
            diff_db = diff_db - float(np.mean(diff_db[(FREQ >= 300) & (FREQ <= 3200)]))
            spectral = tuple(
                (float(f), float(np.clip(np.interp(f, FREQ, diff_db) * 0.55, -10.0, 10.0)))
                for f in anchors_hz
            )
        else:
            spectral = ()
        closure_off = float(np.clip((self.base_rd - 1.02) * 0.45, -0.40, 0.40))
        noise_off = float(np.clip((float(self.bap_v[:3].mean()) - 0.24) * 0.65, -0.25, 0.25))
        return VoiceProfile(
            passaggio_hz=passaggio,
            spectral_db=spectral,
            closure_offset=closure_off,
            noise_offset=noise_off,
        )


def _preset_cfg(preset: str):
    """Legacy Exp30Config preset helper retained for backward compatibility."""
    import exp30_final as e30f

    if preset == "max_likeness":
        return e30f.Exp30Config()
    if preset == "balanced":
        return e30f.Exp30Config(
            mid_min=0.0,
            mid_max=0.22,
            pass2_mix=0.45,
            pass2_mid_scale=0.18,
            w_lvl_tgt=0.52,
            f0_pull_w=0.18,
        )
    if preset == "clarity":
        return e30f.Exp30Config(
            mid_min=0.0,
            mid_max=0.0,
            pass2_mix=0.35,
            pass2_mid_scale=0.0,
            w_lvl_tgt=0.45,
            f0_pull_w=0.14,
        )
    raise ValueError(f"Unknown clone preset: {preset!r}. Use 'max_likeness', 'balanced', or 'clarity'.")


class CloneEngine:
    """Zero-NN Voice Cloning Engine (`CyberLarynx v4`: Timbre-v5 + Prosody-v4 + Natural-v4)."""

    def __init__(
        self,
        larynx: CyberLarynx | None = None,
        speak_cfg: CyberV3SpeakConfig | None = None,
        v4_cfg: CyberV4SpeakConfig | None = None,
    ):
        import exp30_final as e30f

        self.speak_cfg = speak_cfg or CyberV3SpeakConfig()
        self.v4_cfg = v4_cfg or CyberV4SpeakConfig()
        self.larynx = larynx or CyberLarynx(
            RenderConfig(
                mode="harmonic",
                wide_glottal=True,
                natural_v3=True,
                natural_v4=True,
                nat_v4_cfg=NaturalV4Config.for_speech(),
            )
        )
        # Neutral base CyberLarynx strictly for self-roundtrip calibration (never cancels Natural-v4 HF lift!)
        self._cal_larynx = CyberLarynx(RenderConfig(mode="harmonic", wide_glottal=True, natural_v3=False, natural_v4=False))
        self.sys30 = e30f.Exp30System()
        self._cache: dict[str, VoiceIdentity] = {}
        self._v4_profiles: dict[str, _TimbreV4Profile] = {}
        self._v4_assets: dict[str, _CyberV4EnrollmentAssets] = {}
        self._pros_sigs: dict[str, dict] = {}
        self._speech_planner = None

    def enroll_profile(self, name: str, enr, wav_paths: list[str | Path] | None = None) -> VoiceIdentity:
        """Enroll from an existing `SpeakerEnrollment` object (zero-NN, immutable in-memory v4 profile)."""
        h = self.sys30.enroll_speaker(enr)
        m30 = h["m30"]
        prof = m30.prof
        hz = float(h["hz"])
        vid = VoiceIdentity(
            name=name,
            hz=hz,
            route=str(h["route"]),
            handle=h,
            is_male=(hz < 175.0),
            ltas_v=prof["ltas_v"].copy(),
            ltas_uv=prof["ltas_uv"].copy(),
            bap_v=prof["bap_v"].copy(),
            base_rd=float(prof["base_rd"]),
            f0_iqr=float(prof["f0_iqr"]),
            f0_decl=float(prof["f0_decl"]),
            v_frac=float(prof["v_frac"]),
        )
        self._cache[name] = vid
        refs = [Path(p) for p in wav_paths] if wav_paths else None
        st = _TimbreV4Profile(vid, refs, self._cal_larynx)
        self._v4_profiles[name] = st
        self._v4_assets[name] = _CyberV4EnrollmentAssets(vid, st, refs, self.larynx)
        self._pros_sigs[name] = extract_enrollment_prosody_sig(enr)
        return vid

    def enroll_wavs(self, name: str, wav_paths: list[str | Path]) -> VoiceIdentity:
        """Enroll any speaker directly from one or more 15-60s reference WAV files (zero-NN)."""
        from tools.naturalness.zh_p9_trajectory_voice import Enrollment

        paths = [Path(p).resolve() for p in wav_paths]
        enr = Enrollment.from_files(paths)
        return self.enroll_profile(name, enr, wav_paths=paths)

    def enroll_dev_speaker(self, name: str) -> VoiceIdentity:
        """Convenience helper for dev benchmark speakers (`welt`, `ssb0073`, `ssb0005`, `sparkle`)."""
        if name in self._cache and name in self._v4_profiles and name in self._v4_assets:
            return self._cache[name]
        from tools.naturalness.zh_p9_trajectory_eval import _references, _speakers, profile

        meta = _speakers("dev")
        if name not in meta:
            raise KeyError(f"Unknown dev speaker {name!r}; available: {sorted(meta)}")
        enr = profile(name, meta[name])
        refs = _references(meta[name])
        return self.enroll_profile(name, enr, wav_paths=refs)

    def speak(
        self,
        voice: VoiceIdentity,
        text: str,
        *,
        preset: str = "max_likeness",
        seed_idx: int = 0,
        render_mode: str | None = None,
    ) -> RenderResult:
        """Synthesize Mandarin. Optional presets include clear_speech, natural_speech and connected_speech."""
        import exp18_timbre as e18
        import exp23_likeness as e23
        import exp24_traj_vc as e24
        import exp24_v2 as e24v2
        import exp27_cadence_vc as e27

        st = self._v4_profiles.get(voice.name)
        if st is None:
            st = _TimbreV4Profile(voice, None, self._cal_larynx)
            self._v4_profiles[voice.name] = st
        sig = self._pros_sigs.get(voice.name)
        if sig is None:
            sig = extract_enrollment_prosody_sig(voice.handle["base_h"]["enrollment"])
            self._pros_sigs[voice.name] = sig
        assets = self._v4_assets.get(voice.name)
        if assets is None:
            assets = _CyberV4EnrollmentAssets(voice, st, None, self.larynx)
            self._v4_assets[voice.name] = assets

        ucfg = self.v4_cfg
        use_connected = preset == "connected_speech"
        use_natural = use_connected or preset == "natural_speech"
        use_clear = use_natural or preset == "clear_speech"
        base_cfg = preset_v3_config("max_likeness" if use_clear else preset, self.speak_cfg)
        is_max = use_clear or preset == "max_likeness"
        if is_max:
            cfg = replace(
                base_cfg,
                mid_max=ucfg.mid_max,
                mid_max_mid_male=ucfg.mid_max_mid_male,
                pass2_mid_scale=ucfg.pass2_mid_scale,
                pass2_mid_scale_mid_male=ucfg.pass2_mid_scale_mid_male,
                edge_tgt=ucfg.edge_tgt,
                pass2_mix=ucfg.pass2_mix,
                phon_law_mix=ucfg.phon_law_mix,
                f0_pull_w=ucfg.f0_pull_w,
            )
        else:
            cfg = replace(
                base_cfg,
                mid_max=min(base_cfg.mid_max, 0.24),
                mid_max_mid_male=min(base_cfg.mid_max_mid_male, 0.20),
                pass2_mid_scale=min(base_cfg.pass2_mid_scale, 0.18),
                pass2_mid_scale_mid_male=min(base_cfg.pass2_mid_scale_mid_male, 0.15),
                edge_tgt=ucfg.edge_tgt,
                pass2_mix=ucfg.pass2_mix,
                phon_law_mix=ucfg.phon_law_mix,
                f0_pull_w=min(ucfg.f0_pull_w, 0.14),
            )

        sys21 = self.sys30.sys21
        m30 = st.m30
        route = m30.base_h["route"]
        model = m30.base_h["model"]
        c21 = sys21.cfg

        # 1. MOS-Safe Source-Level Speaking-Rate Planning + Mandarin Prosodic Phrasing
        eff_rate_alpha = ucfg.legato_rate_alpha if st.is_slow_legato else cfg.rate_alpha
        eff_rate_floor = ucfg.legato_rate_floor if st.is_slow_legato else 0.84
        rate_adjusted = False
        raw_ratio = float(np.clip(sig["syl_rate"] / max(2.2, m30.src_syl_rate), 0.72, 1.06))
        if raw_ratio < 0.90:
            plan_rate = float(np.clip(1.0 + eff_rate_alpha * (raw_ratio - 1.0), eff_rate_floor, 1.00))
            rate_adjusted = True
        else:
            plan_rate = 1.0

        if route == "mid_male_direct":
            # Keep CleanMaleSource's contiguous pair_bonus & _join() chain 100% intact
            plan_rate = max(plan_rate, cfg.male_rate_floor)
            pm = float(np.clip(model.style["pause_mul"], 0.95, 1.30))
            u_src = sys21.male_src.synthesize_source(text, rate=plan_rate, pause_mul=pm, same_bonus=0.85)
            ctrl_21 = model.convert(
                u_src,
                alpha_mid=ucfg.mid_male_alpha_mid if is_max else c21.alpha_mid_mid_male,
                guard_onset=c21.guard_onset_mid_male,
                guard_nuc=ucfg.mid_male_guard_nuc if is_max else c21.guard_nuc_mid_male,
                tgt_detail_mix=c21.tgt_detail_mix_direct,
                contrast=c21.contrast_mid_male,
                restore_amt=c21.restore_amt,
                uv_rel_mix=c21.uv_rel_mix,
                prosody_transfer=c21.prosody_transfer,
            )
        else:
            if plan_rate >= 0.995:
                raw_r = model.cadence.rate(1.0)
                plan_rate = float(np.clip(1.0 + 0.40 * (raw_r - 1.0), 0.90, 1.05))
            words = e18.plan18(sys21.events, text, sys21.opt18)
            dense_mul = _apply_bz_prosody_plan(words, ucfg)
            eff_rate = float(np.clip(plan_rate * dense_mul, 0.83, 1.05))
            u_bz = e18.articulate18(sys21.rp18_bz, words, eff_rate * sys21.opt18.rate)
            e18.transfer18(sys21.events, u_bz, sys21.opt18, defer_nonmodal=True)
            if route == "deep_male_bridge":
                u_src = sys21.bridge.bridge(u_bz, uv_mix=0.92, voiced_mix=0.96)
                ctrl_21 = model.convert(
                    u_src,
                    alpha_mid=c21.alpha_mid_deep_male,
                    guard_onset=c21.guard_onset_deep_male,
                    guard_nuc=c21.guard_nuc_deep_male,
                    tgt_detail_mix=c21.tgt_detail_mix_bridge,
                    contrast=c21.contrast_deep_male,
                    restore_amt=c21.restore_amt,
                    uv_rel_mix=c21.uv_rel_mix,
                    prosody_transfer=c21.prosody_transfer,
                )
            else:
                u_src = u_bz
                ctrl_21 = model.convert(
                    u_src,
                    alpha_mid=c21.alpha_mid_female,
                    guard_onset=c21.guard_onset_female,
                    guard_nuc=c21.guard_nuc_female,
                    tgt_detail_mix=c21.tgt_detail_mix_direct,
                    contrast=c21.contrast_female,
                    restore_amt=c21.restore_amt,
                    uv_rel_mix=c21.uv_rel_mix,
                    prosody_transfer=c21.prosody_transfer,
                )

        src = u_src.control
        out = ctrl_21.copy()
        stop, obs, sib, transition = _masks(u_src, 0.55)
        v = src.voiced & ctrl_21.voiced

        cohd4c_mix = cfg.cohd4c_mix if st._has_raw_wavs else 0.0
        bap_pool_use = (1.0 - cohd4c_mix) * m30.bap_pool + cohd4c_mix * st.bap_d4c_pool

        syl_start_full = np.zeros(len(v), dtype=bool)
        for a_f, s_f, _b_f in u_src.spans:
            if 0 <= a_f < len(v):
                syl_start_full[a_f] = True
            if 0 <= s_f < len(v):
                syl_start_full[s_f] = True

        cont_rate = 0.0
        if v.any():
            vi_s = np.flatnonzero(v)
            adj_s = np.r_[np.diff(vi_s) == 1, False]
            syl_s = syl_start_full[vi_s]
            m32_s = e24._m32_from_513(src.log_env[vi_s], axis=m30.vd.axis)
            lvl_s = rms_db(src.log_env[vi_s])

            hi_sc = float(np.clip((m30.f0_med / 185.0) ** 0.25, 0.96, 1.16))
            lo_sc = float(np.clip((m30.f0_med / 185.0) ** 0.20, 0.88, 1.10))
            form_mask = (FREQ >= 340.0 * lo_sc) & (FREQ <= 2650.0 * hi_sc)

            # Target-space vowel prior strictly for zero-blur gating (never blended into 513-bin fused)
            warp_v = interp(src.log_env[vi_s], FREQ, m30.vd.axis)
            x96_v = shape(interp(warp_v, FREQ, BAND))
            prior_513 = shape(interp(m30.vd.dist.baseline(x96_v), BAND, FREQ))
            hp_prior = _tilt_free(prior_513, 18.0)

            # 2. PASS 1: 32-mel 3-tap Joint Viterbi + Zero-Blur Formant-Fidelity Gating
            query = m30._make_joint_query(m32_s, src.f0_hz[vi_s], lvl_s, src.bap[vi_s], adjacent=adj_s)
            keys_u, bias_u, temp_u, d2_r = m30.j_keys, m30.j_bias, m30.j_temp, m30.j_d2_ref

            logits = (2.0 * query) @ keys_u.T + bias_u
            logits -= logits.max(axis=1, keepdims=True)
            log_em = np.maximum(logits / temp_u, -45.0).astype(np.float64)
            sel = e24v2._viterbi_syllable_aware(log_em, m30.adjacent, m30.adv2, syl_s, restart_pen=cfg.restart_pen)
            cont_rate = float(((np.diff(sel) == 1) | (np.diff(sel) == 2)).mean()) if len(sel) > 1 else 0.0

            d2_spec = np.sum((query[:, :96] - keys_u[sel, :96]) ** 2, axis=1)
            d2_s_ref = float(np.median(d2_spec)) + 1e-4
            conf_full = np.clip((3.2 * d2_r - np.sum((query - keys_u[sel]) ** 2, axis=1)) / (2.0 * d2_r), 0.0, 1.0)
            conf_spec = np.clip((2.4 * d2_s_ref - d2_spec) / (1.5 * d2_s_ref), 0.0, 1.0)
            conf = np.minimum(conf_full, conf_spec)
            tr_v = compute_articulation_protection(u_src, vi_s, m32_s, transition, stop, obs, sib)

            tgt_513 = st.env_513_raw[sel].copy()
            jumps = np.r_[False, (np.diff(sel) != 1) & (np.diff(sel) != 2)]
            jw = gf(jumps.astype(float), 0.75).clip(0.0, 1.0)[:, None] if jumps.any() else None
            if jw is not None:
                tgt_513 = tgt_513 + 0.55 * jw * (gf(tgt_513, 0.65, axis=0) - tgt_513)

            hp_tgt = _tilt_free(tgt_513, 18.0)
            err_form = np.sqrt(np.mean((hp_tgt[:, form_mask] - hp_prior[:, form_mask]) ** 2, axis=1))
            err_ref = max(0.32, float(np.median(err_form)))
            conf_mid = conf * np.clip((1.75 * err_ref - err_form) / (0.90 * err_ref), 0.0, 1.0)

            eff_mid_max = cfg.mid_max_mid_male if route == "mid_male_direct" else cfg.mid_max
            eff_p2_mid = cfg.pass2_mid_scale_mid_male if route == "mid_male_direct" else cfg.pass2_mid_scale
            w_mid = (cfg.mid_min + (eff_mid_max - cfg.mid_min) * conf_mid) * ((1.0 - tr_v) ** cfg.tr_mid_pow)
            w_edge = cfg.edge_tgt * (1.0 - cfg.tr_edge_gate * tr_v)

            e21_v = shape(ctrl_21.log_env[vi_s])
            lvl_21 = rms_db(ctrl_21.log_env[vi_s])

            lk = cfg.lo_knots
            hk = cfg.hi_knots_mid_male if route == "mid_male_direct" else cfg.hi_knots
            knots = np.array([0.0, lk[0] * lo_sc, lk[1] * lo_sc, lk[2] * lo_sc, hk[0] * hi_sc, hk[1] * hi_sc, hk[2] * hi_sc, 12000.0])
            is_mid = np.interp(FREQ, knots, [0.0, 0.0, 0.65, 1.0, 1.0, 0.55, 0.0, 0.0])[None, :]

            w_tot = w_edge[:, None] * (1.0 - is_mid) + w_mid[:, None] * is_mid
            fused = (1.0 - w_tot) * e21_v + w_tot * tgt_513

            # Smooth low-pass anti-swallow level trajectory
            if cfg.w_lvl_tgt > 0.0:
                tgt_lv = m30.lvl_pool[sel].copy()
                if jw is not None:
                    tgt_lv = tgt_lv + 0.55 * jw[:, 0] * (gf(tgt_lv, 0.75) - tgt_lv)
                lv_tgt_aligned = float(np.median(lvl_21)) + gf(tgt_lv - m30.lvl_med, 1.2)
                raw_dlv = gf(lv_tgt_aligned - lvl_21, 1.4, mode="nearest")
                delta_lv = (
                    np.clip(raw_dlv, ucfg.lvl_lo, ucfg.lvl_hi)
                    * (ucfg.lvl_base + ucfg.lvl_conf * conf_mid)
                    * (1.0 - cfg.tr_lvl_gate * tr_v)
                )
                lvl_use = lvl_21 + cfg.w_lvl_tgt * delta_lv
            else:
                lvl_use = lvl_21

            # Smooth low-pass tone-safe F0 pull
            f0_cur = out.f0_hz[vi_s]
            f0_t = m30.f0_pool[sel]
            raw_df0 = np.log(np.maximum(f0_t, 55.0)) - np.log(np.maximum(f0_cur, 55.0))
            df0 = np.clip(gf(raw_df0, 2.0, mode="nearest"), -ucfg.f0_clip, ucfg.f0_clip)
            f0_use = np.clip(f0_cur * np.exp(cfg.f0_pull_w * df0), 64.0, 485.0)

            # Personal Vocal-Fold Phonation Law
            if cfg.phon_law_mix > 0.0 and len(fused) >= 15:
                x_lv = np.clip((lvl_use - np.median(lvl_use)) / 10.0, -2.2, 1.5)
                x_f0 = np.clip(12.0 * np.log2(np.maximum(f0_use, 55.0) / np.median(f0_use)) / 6.0, -2.0, 2.0)
                d_be = st.beta_env_tgt_513 - m30.beta_env_src
                phon_delta = (x_lv[:, None] * d_be[0][None, :] + x_f0[:, None] * d_be[1][None, :]).clip(-0.85, 0.85)
                fused = fused + cfg.phon_law_mix * (1.0 - w_tot) * phon_delta

            # Full 6-band Coherence-D4C BAP with gentle transition guard on bands [0:2]
            bap_vit = np.clip(bap_pool_use[sel], 0.004, 0.86)
            if jw is not None:
                bap_vit = bap_vit + 0.55 * jw * (gf(bap_vit, 0.65, axis=0) - bap_vit)
            bw_base = np.clip((0.45 + 0.42 * conf) * (1.0 - cohd4c_mix) + cohd4c_mix * 0.94, 0.0, 0.96)
            bw_mat = np.repeat(bw_base[:, None], 6, axis=1)
            bw_mat[:, :2] = bw_base[:, None] * (1.0 - 0.35 * tr_v)[:, None]
            bap_fused = np.clip(bw_mat * bap_vit + (1.0 - bw_mat) * ctrl_21.bap[vi_s], 0.004, 0.86)

            # 3. PASS 2: 85 ms 5-Tap Uncompressed Target-Space Self-Projection + Zero-Blur Formant Gating
            if cfg.pass2_mix > 0.0 and len(fused) >= 12:
                q2 = assets.make_p2_query_5tap(fused, f0_use, lvl_use, bap_fused, adjacent=adj_s)
                logits2 = (2.0 * q2) @ assets.p2_keys_5tap.T + assets.p2_bias_5tap
                logits2 -= logits2.max(axis=1, keepdims=True)
                log_em2 = np.maximum(logits2 / assets.p2_temp_5tap, -45.0).astype(np.float64)
                sel2 = e24v2._viterbi_syllable_aware(log_em2, m30.adjacent, m30.adv2, syl_s, restart_pen=2.0)
                cont_rate = float(((np.diff(sel2) == 1) | (np.diff(sel2) == 2)).mean()) if len(sel2) > 1 else cont_rate

                t2_513 = st.env_513_raw[sel2].copy()
                t2_bap = np.clip(bap_pool_use[sel2], 0.004, 0.86)
                t2_lv = m30.lvl_pool[sel2].copy()
                j2 = np.r_[False, (np.diff(sel2) != 1) & (np.diff(sel2) != 2)]
                if j2.any():
                    jw2 = gf(j2.astype(float), 0.70).clip(0.0, 1.0)[:, None]
                    t2_513 = t2_513 + 0.50 * jw2 * (gf(t2_513, 0.65, axis=0) - t2_513)
                    t2_bap = t2_bap + 0.50 * jw2 * (gf(t2_bap, 0.65, axis=0) - t2_bap)
                    t2_lv = t2_lv + 0.50 * jw2[:, 0] * (gf(t2_lv, 0.70) - t2_lv)

                d2_p2 = np.sum((q2 - assets.p2_keys_5tap[sel2]) ** 2, axis=1)
                conf2 = np.clip((3.0 * assets.p2_d2_ref_5tap - d2_p2) / (2.0 * assets.p2_d2_ref_5tap), 0.15, 1.0)
                hp_t2 = _tilt_free(t2_513, 18.0)
                err_f2 = np.sqrt(np.mean((hp_t2[:, form_mask] - hp_prior[:, form_mask]) ** 2, axis=1))
                err_r2 = max(0.32, float(np.median(err_f2)))
                conf2_m = conf2 * np.clip((1.75 * err_r2 - err_f2) / (0.90 * err_r2), 0.0, 1.0)

                wp2_m = (cfg.pass2_mix * eff_p2_mid * np.sqrt(conf_mid * conf2_m) * ((1.0 - tr_v) ** cfg.tr_mid_pow))[:, None]
                wp2_e = (cfg.pass2_mix * (1.0 - 0.48 * tr_v))[:, None]
                wp2 = wp2_e * (1.0 - is_mid) + wp2_m * is_mid
                fused = (1.0 - wp2) * fused + wp2 * t2_513

                wp2_bap = np.repeat(0.65 * wp2_e, 6, axis=1)
                wp2_bap[:, :2] *= (1.0 - 0.30 * tr_v)[:, None]
                bap_fused = np.clip((1.0 - wp2_bap) * bap_fused + wp2_bap * t2_bap, 0.004, 0.86)

                lv2_al = float(np.median(lvl_use)) + gf(t2_lv - m30.lvl_med, 1.2)
                d2_lv = np.clip(gf(lv2_al - lvl_use, 1.4, mode="nearest"), -1.8, 2.8) * (1.0 - cfg.tr_lvl_gate * tr_v)
                lvl_use = lvl_use + 0.30 * cfg.pass2_mix * d2_lv

            # 4. Articulation-Safe Slow-Legato Delta1 Smoothness
            if cfg.use_legato_delta1 and st.is_slow_legato and len(fused) >= 16:
                adj_v = adj_s[:-1]
                if adj_v.sum() > 10:
                    d1_cur = float(
                        np.median(np.sqrt(np.mean(np.diff(fused, axis=0)[adj_v][:, (FREQ >= 200) & (FREQ <= 7500)] ** 2, axis=1)))
                    )
                    if d1_cur > st.tgt_delta1_rms * 1.04:
                        runs = np.flatnonzero(np.diff(np.r_[False, adj_s, False])).reshape(-1, 2)
                        for ra, rb in runs:
                            rb = min(len(fused), rb + 1)
                            if rb - ra >= 6:
                                sm_seg = gf(fused[ra:rb], 0.56, axis=0, mode="nearest")
                                w_sm = (0.30 * ((1.0 - tr_v[ra:rb]) ** 2))[:, None]
                                fused[ra:rb] = (1.0 - w_sm) * fused[ra:rb] + w_sm * sm_seg

            # 5. Toda 513-bin GV + FullEnv-Cov32-BW + Natural-v4 Re-Centered LTAS + Contrast + V/UV Edge
            if cfg.gv_mix > 0.0 and len(fused) >= 20:
                len_w = float(np.clip((len(fused) - 16) / 180.0, 0.35, 1.0))
                eff_gv = cfg.gv_mix * len_w
                cur_mu = fused.mean(axis=0)
                cur_sd = fused.std(axis=0) + 1e-4
                gv_scale = gf(np.clip(st.std_513_raw / cur_sd, 0.86, cfg.gv_cap), 8.0)
                fused = cur_mu[None, :] + (fused - cur_mu[None, :]) * (eff_gv * gv_scale + (1.0 - eff_gv))[None, :]

            fused, lvl_use = assets.apply_cov32_subf0_smooth(
                fused, lvl_use, adj_s, tr_v, ucfg, weight_scale=(1.0 if is_max else 0.72)
            )

            if cfg.ltas_mix > 0.0 and len(fused) >= 15:
                cur_ltas = e23.power_ltas(fused)
                goal_ltas = (
                    st.ltas_v_513
                    + 0.85 * st.voc_ltas_bias_cl
                    + ucfg.natv4_hi_ltas_recenter * assets.natv4_hi_bias_delta
                )
                corr = gf(goal_ltas - cur_ltas, 8.0).clip(-cfg.ltas_clip, cfg.ltas_clip)
                fused = fused + cfg.ltas_mix * corr[None, :]

            eff_c = cfg.contrast
            if m30.f0_med >= 230.0:
                eff_c = cfg.contrast * float(np.clip((310.0 - m30.f0_med) / 90.0, 0.30, 1.0))
            if eff_c > 0.0:
                fused = fused + eff_c * (fused - gf(fused, 5.0, axis=1))

            # Smooth V/UV Boundary Coarticulation (±20 ms voiced edges)
            if assets.ltas_vuv_edge is not None and len(fused) >= 15:
                vf_all = out.voiced.astype(np.float64)
                near_uv_s = (gf(1.0 - vf_all, 1.6)[vi_s] > 0.14) & (stop[vi_s] < 0.30)
                if near_uv_s.sum() >= 6:
                    edge_corr = gf(assets.ltas_vuv_edge - e23.power_ltas(fused[near_uv_s]), 14.0).clip(-0.70, 0.70)
                    fused[near_uv_s] = fused[near_uv_s] + ucfg.vuv_edge_env_mix * edge_corr[None, :]
                    if assets.bap_vuv_edge is not None:
                        bap_fused[near_uv_s] = np.clip(
                            (1.0 - ucfg.vuv_edge_bap_mix) * bap_fused[near_uv_s] + ucfg.vuv_edge_bap_mix * assets.bap_vuv_edge[None, :],
                            0.004,
                            0.88,
                        )

            out.log_env[vi_s] = fused + DB * (lvl_use - rms_db(fused))[:, None]

            if cfg.bap_cal_mix > 0.0 and len(bap_fused) >= 15:
                goal_v9 = np.clip(m30.prof["bap_v"] + 0.85 * st.voc_bap_bias_cl, 0.006, 0.82)
                goal_bap = (1.0 - cohd4c_mix) * goal_v9 + cohd4c_mix * st.bap_d4c_mean
                bap_diff = np.clip(goal_bap - bap_fused.mean(axis=0), -0.10, 0.14)
                bap_fused = np.clip(bap_fused + cfg.bap_cal_mix * bap_diff[None, :], 0.004, 0.86)
            out.bap[vi_s] = bap_fused
            out.f0_hz[vi_s] = f0_use

        # 6. Smooth Continuous-Sibilance 2-Class Unvoiced 513-bin Calibration (with sibilant shield)
        lv_all = rms_db(out.log_env)
        act_th = float(np.percentile(lv_all, 92)) - 27.0
        uv_act = (~out.voiced) & (lv_all > act_th) & (stop < 0.35)
        if uv_act.sum() >= 6 and assets.ltas_uv_lo is not None:
            ui_s = np.flatnonzero(uv_act)
            e_u = shape(out.log_env[ui_s])
            s_sib = _sibilance_score(e_u)
            lo_m = s_sib < 0.48
            hi_m = ~lo_m
            c_lo = gf(assets.ltas_uv_lo - e23.power_ltas(e_u[lo_m]), 14.0).clip(-1.05, 1.05) if lo_m.sum() >= 4 else np.zeros(513)
            c_hi = gf(assets.ltas_uv_hi - e23.power_ltas(e_u[hi_m]), 14.0).clip(-0.85, 0.85) if hi_m.sum() >= 4 else np.zeros(513)
            w_hi = np.clip((s_sib - 0.32) / 0.36, 0.0, 1.0)[:, None]
            sib_shield = (1.0 - 0.20 * sib[ui_s])[:, None]
            e_u = e_u + sib_shield * ((1.0 - w_hi) * (ucfg.uv_lo_mix * c_lo[None, :]) + w_hi * (ucfg.uv_hi_mix * c_hi[None, :]))
            lv_u = lv_all[ui_s].copy()
            if out.voiced.any():
                cur_rel = float(np.median(lv_u) - np.median(lv_all[out.voiced]))
                sh_u = float(np.clip(ucfg.uv_rel_mix * (m30.prof["uv_rel"] - cur_rel), -2.0, 2.0))
                if sh_u < 0.0:
                    lv_u = lv_u + sh_u * (1.0 - 0.40 * sib[ui_s])
                else:
                    lv_u = lv_u + sh_u
            out.log_env[ui_s] = e_u + DB * (lv_u - rms_db(e_u))[:, None]

        # 7. Clean Target Prosody + Phonation-Coupled Prosody + Soft F0 Knee + Breathy Weak-Tail Air
        iqr_tgt = float(m30.prof["f0_iqr"])
        expr_damp = float(np.clip((8.2 - iqr_tgt) / 2.0, 0.25, 1.0))
        out = e24v2._clean_prosody_transfer(
            m30.prof["pros_bank"],
            u_src,
            out,
            f0_mix=ucfg.pb_f0 * expr_damp,
            lvl_mix=ucfg.pb_lv * expr_damp,
            bap_mix=0.0,
        )
        out = apply_phonation_coupled_prosody(out, st.beta_env_tgt_513, stop, sig, cfg)
        if ucfg.soft_f0_knee and out.voiced.any():
            out.f0_hz[out.voiced] = _soft_f0_knee(out.f0_hz[out.voiced], m30.f0_med)

        if voice.v_frac < ucfg.breathy_vfrac_thresh and out.voiced.sum() >= 20:
            lv_now = rms_db(out.log_env)
            p92 = float(np.percentile(lv_now, 92))
            vf_now = out.voiced.astype(np.float64)
            near_off = gf(1.0 - vf_now, 2.5) > 0.16
            weak_v = out.voiced & near_off & (lv_now < p92 - 13.0) & (stop < 0.25)
            if weak_v.any():
                out.bap[weak_v] = np.clip(
                    0.35 * out.bap[weak_v] + 0.65 * np.array([0.45, 0.58, 0.68, 0.78, 0.84, 0.88]), 0.004, 0.90
                )

        if use_clear:
            from ._clarity import preserve_formants

            out = preserve_formants(src, out, m30.vd.axis, st.env_513_raw)

        # 8. Adaptive Residual Stop-Safe Cadence (MOS-safe, no aggressive post-stretch)
        if rate_adjusted:
            rem_cap = 1.30 if st.is_slow_legato else 1.24
            rem_ratio = float(np.clip((m30.src_syl_rate * plan_rate) / max(2.0, sig["syl_rate"]), 0.96, rem_cap))
            v_str = float(1.0 + cfg.rem_vowel_cadence * max(0.0, rem_ratio - 1.0)) if m30.tgt_v_frac >= 0.72 else 1.0
        else:
            max_v = 1.38 if st.is_slow_legato else 1.26
            c_str = 0.70 if st.is_slow_legato else 0.62
            raw_v = float(np.clip(m30.src_syl_rate / max(2.0, m30.tgt_syl_rate), 0.90, max_v))
            if m30.tgt_v_frac < 0.65:
                raw_v = max(1.00, raw_v)
            v_str = float(1.0 + c_str * (raw_v - 1.0))
        raw_p = float(np.clip(m30.tgt_pause_frac / max(0.06, m30.src_pause_frac), 0.85, 1.28))
        p_str = float(1.0 + cfg.pause_strength * (raw_p - 1.0))
        fallback = None
        if use_natural:
            from ._reading import SpeechPlanner

            if self._speech_planner is None:
                self._speech_planner = SpeechPlanner(sys21.events.p)
            reading = self._speech_planner.plan(text)
            if use_connected:
                from ._connected import convert

                spoken, fallback = convert(
                    reading, out, u_src.spans, voice.hz, st, v_str, sig=sig, seed=2026 + seed_idx
                )
            else:
                from ._spoken_clone import convert

                spoken, fallback = convert(reading, out, u_src.spans, voice.hz, st, v_str)
            if spoken is not None:
                out = spoken
        new_clock = use_natural and fallback is None
        if not new_clock and (abs(v_str - 1.0) >= 0.02 or abs(p_str - 1.0) >= 0.05):
            out = e27._stretch_stop_safe(out, transition, stop, vowel_stretch=v_str, pause_stretch=p_str, sil_thresh_db=38.0)

        # 9. Explicit legacy renderer requests still take precedence.
        if use_clear and render_mode in (None, "auto", "cycles"):
            from ._cycles import render_cycles, render_spoken

            renderer = render_spoken if new_clock else render_cycles
            res = renderer(out, self.larynx.cfg, seed=2026 + seed_idx)
        else:
            res = self.larynx.render(out, mode=render_mode or "harmonic", seed=2026 + seed_idx)
        if fallback:
            res.meta["fallback"] = fallback
        engine = "cyber_larynx_r4" if use_clear else "cyber_larynx_v4"
        if new_clock:
            engine = "cyber_larynx_r5_1" if use_connected else "cyber_larynx_r5"
        res.meta.update(
            dict(
                task="speak",
                speaker=voice.name,
                preset=preset,
                cont_rate=round(cont_rate, 3),
                engine=engine,
            )
        )
        return res

    def adapt_control_timbre(
        self,
        voice: VoiceIdentity,
        ctrl: LarynxControl,
        *,
        src_ref_hz: float = 238.0,
        preserve_pitch: bool = False,
        apply_vt_warp: bool = True,
        timbre_strength: float = 0.78,
        mid_viterbi_mix: float = 0.0,
        edge_viterbi_mix: float = 0.55,
        bap_strength: float = 0.50,
        singers_formant_protect: bool = False,
        protect_mask: np.ndarray | None = None,
    ) -> LarynxControl:
        """Transfer `voice`'s vocal-tract identity onto ANY external `LarynxControl`
        (from Expressive E25 Acting OR Singer P19 Singing)!
        """
        import exp22_direct as e22d
        import exp23_likeness as e23
        import exp24_traj_vc as e24

        out = ctrl.copy()
        n = len(out.voiced)
        v = out.voiced & (out.f0_hz > 55.0)
        if not v.any():
            return out

        m30 = voice.handle["m30"]
        prot = np.zeros(n, dtype=bool) if protect_mask is None else np.asarray(protect_mask, dtype=bool)
        vi_all = np.flatnonzero(v)
        lv_all = rms_db(out.log_env)

        f0_src_med = float(np.median(out.f0_hz[vi_all]))
        ref_hz = src_ref_hz if src_ref_hz > 60.0 else f0_src_med
        vt_ratio = float(np.clip((voice.hz / max(75.0, ref_hz)) ** 0.22, 0.80, 1.18)) if apply_vt_warp else 1.0

        if not preserve_pitch:
            st = 12.0 * np.log2(np.maximum(out.f0_hz[vi_all], 55.0) / max(75.0, ref_hz))
            ex_scale = 0.82 if voice.hz < 135.0 else (0.90 if voice.hz < 175.0 else 1.0)
            f0_new = voice.hz * np.exp2((st * ex_scale) / 12.0)
            out.f0_hz[vi_all] = np.clip(f0_new, max(64.0, voice.hz * 0.62), min(520.0, voice.hz * 2.15))

        env_v = shape(out.log_env[vi_all])
        lv_v = lv_all[vi_all]

        if abs(vt_ratio - 1.0) > 0.015:
            warped_axis = np.clip(FREQ / vt_ratio, 0.0, FREQ[-1])
            env_w = interp(env_v, FREQ, warped_axis)
            w_vt = np.where(prot[vi_all], 0.55, 1.0)[:, None]
            env_v = (1.0 - w_vt) * env_v + w_vt * shape(env_w)

        speech_v = v & (~prot)
        if (edge_viterbi_mix > 0.0 or mid_viterbi_mix > 0.0) and speech_v.sum() >= 12:
            si = np.flatnonzero(speech_v)
            adj_s = np.r_[np.diff(si) == 1, False]
            env_s = shape(out.log_env[si])
            if abs(vt_ratio - 1.0) > 0.015:
                env_s = shape(interp(env_s, FREQ, np.clip(FREQ / vt_ratio, 0.0, FREQ[-1])))
            m32_s = e24._m32_from_513(env_s)
            m32_al = (m32_s - m32_s.mean(0)) * np.clip(m30.sd_t1 / (m32_s.std(0) + 0.20), 0.70, 1.40) + m30.mu_t1
            m32_w = ((m32_al - m30.mu_t1) / (0.45 + 0.55 * m30.sd_t1)) * m30._w_spec
            X3 = e24._stack_3tap(m32_w, adjacent=adj_s, lag=4, side_w=0.55)
            f0_q = np.clip(np.log2(np.maximum(out.f0_hz[si], 55.0) / voice.hz), -0.65, 0.65)
            lv_q = np.clip((lv_all[si] - np.median(lv_all[si])) / 22.0, -0.75, 0.45)
            q_bp = out.bap[si, :2]
            q = np.column_stack([X3, 0.30 * f0_q, 0.20 * lv_q, 0.15 * q_bp[:, 0], 0.10 * q_bp[:, 1]]).astype(np.float32)
            logits = (2.0 * q) @ m30.keys.T + m30.bias
            logits -= logits.max(axis=1, keepdims=True)
            sel = e22d._viterbi_target_513(np.maximum(logits / m30.temp, -45.0).astype(np.float64), m30.adjacent, m30.adv2, restart_pen=2.0)

            tgt_513 = m30.env_513_shape[sel]
            hi_sc = float(np.clip((voice.hz / 185.0) ** 0.25, 0.96, 1.16))
            knots = np.array([0, 260, 380, 540, 2400 * hi_sc, 3000 * hi_sc, 3700 * hi_sc, 12000])
            is_mid = np.interp(FREQ, knots, [0, 0, 0.65, 1.0, 1.0, 0.55, 0, 0])[None, :]
            w_spec = edge_viterbi_mix * (1.0 - is_mid) + mid_viterbi_mix * is_mid
            if singers_formant_protect:
                sf_ring = np.exp(-0.5 * ((FREQ - 3000.0) / 380.0) ** 2)[None, :]
                w_spec = w_spec * (1.0 - 0.35 * sf_ring)
            pos_in_v = np.searchsorted(vi_all, si)
            env_v[pos_in_v] = (1.0 - w_spec) * env_v[pos_in_v] + w_spec * tgt_513

            if bap_strength > 0.0:
                bap_t = np.clip(m30.bap_pool[sel], 0.004, 0.88)
                modal_w = np.clip((0.58 - out.bap[si, 1]) / 0.35, 0.0, 1.0)[:, None]
                bw = bap_strength * modal_w
                bap_new = (1.0 - bw) * out.bap[si] + bw * bap_t
                if voice.hz >= 220.0:
                    bap_new[:, 0] = np.minimum(bap_new[:, 0], np.maximum(out.bap[si, 0], voice.bap_v[0]))
                out.bap[si] = np.clip(bap_new, 0.004, 0.92)

        if timbre_strength > 0.0 and len(env_v) >= 15:
            cur_ltas = e23.power_ltas(env_v)
            goal_ltas = voice.ltas_v
            corr = gf(goal_ltas - cur_ltas, 7.0).clip(-1.15, 1.15)
            w_lt = np.where(prot[vi_all], 0.50 * timbre_strength, timbre_strength)[:, None]
            env_v = env_v + w_lt * corr[None, :]

        out.log_env[vi_all] = env_v + DB * (lv_v - rms_db(env_v))[:, None]

        uv_act = (~out.voiced) & (lv_all > float(np.percentile(lv_all, 92)) - 28.0) & (~prot)
        if uv_act.sum() >= 10:
            ui = np.flatnonzero(uv_act)
            e_u = shape(out.log_env[ui])
            uv_corr = gf(voice.ltas_uv - e23.power_ltas(e_u), 20.0).clip(-0.60, 0.60)
            e_u2 = e_u + 0.65 * timbre_strength * uv_corr[None, :]
            out.log_env[ui] = e_u2 + DB * (lv_all[ui] - rms_db(e_u2))[:, None]

        if out.rd is not None:
            rd_med = float(np.median(out.rd[vi_all]))
            rd_shift = float(np.clip(0.55 * (voice.base_rd - rd_med), -0.30, 0.30))
            out.rd[vi_all] = np.clip(out.rd[vi_all] + rd_shift, 0.55, 2.05)

        return out
