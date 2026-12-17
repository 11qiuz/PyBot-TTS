"""Independent Clone candidate electronic larynx (exp18_larynx.py).

Does NOT modify public `larynx/synth.py` or `larynx/synth_v2.py`.
Zero neural weights, zero neural inference, zero raw waveform/residual splicing.

Physical improvements over static `synthesize_larynx_v2` usage:
1. Harmonic-number-based phase dispersion (`k = f / f0_cur`):
   Instead of a fixed 1800 Hz threshold (which locks H1-H17 in a 103 Hz male voice
   into a rigid buzzing pulse train while dispersing H7+ in a 250 Hz female voice),
   phase dispersion begins smoothly above ~3.2 * F0, matching real vocal-fold
   mucosal-wave decorrelation across pitch registers.
2. Cycle-to-cycle glottal return-phase / open-quotient micro-perturbation (`rd` jitter):
   Real glottal pulses vary subtly in return-phase sharpness from cycle to cycle,
   introducing natural correlated spectral-phase & high-harmonic micro-variation
   without pitch instability.
3. Calibrated mid-band aperiodicity restoration & frequency-dependent glottal noise
   modulation: compensates for `bap_scale=0.50` (4x noise power deficit) during
   analysis, with stronger glottal-cycle modulation in low/mid aspiration bands and
   unmodulated turbulence above 2.5 kHz so high bands don't over-correlate at lag T0.
4. Dynamic phonation physiology (`populate_phonation`):
   Maps frame-level F0, loudness, voicing, and phrase-tail decay into dynamic per-frame
   LF `rd` (pressed at stressed peaks, relaxed/breathy at tails & dips), `jitter_frac`,
   `shimmer_frac`, and bounded subharmonic creak (`subharm_strength`) for low-F0 dips.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.fft import irfft, rfft, rfftfreq
from scipy.ndimage import gaussian_filter1d as gf
from scipy.signal import lfilter

from exp_20_pybot_larynx.larynx.synth import (
    _LF_RD_MAX,
    _LF_RD_MIN,
    _LF_RD_N,
    _LF_RD_STEP,
    BAND_CENTERS_6,
    LarynxControl,
    _lf_phasor_table,
    _smooth_bap_batch,
)
from tools.naturalness.zh_p9_trajectory_match import rms_db

_NEPER_TO_DB = 20.0 / math.log(10.0)


def populate_phonation(
    ctrl: LarynxControl,
    u=None,
    *,
    bap_restore: float = 1.45,
    mid_bap_boost: float = 0.08,
    rd_strength: float = 1.0,
    jitter_scale: float = 1.0,
    shimmer_scale: float = 1.0,
) -> LarynxControl:
    """Populate dynamic `rd`, `jitter_frac`, `shimmer_frac`, and calibrated `bap`
    from physical acoustic controls (F0, level, voicing, BAP, optional phrase spans).
    """
    c = ctrl.copy()
    v = c.voiced & (c.f0_hz > 50.0)
    n = len(v)
    if not v.any():
        return c

    f = c.f0_hz
    db = rms_db(c.log_env)
    f_med = float(np.median(f[v]))
    db_p75 = float(np.percentile(db[v], 75.0))
    pos = np.arange(n)
    k = np.flatnonzero(v)
    st = np.interp(pos, k, 12.0 * np.log2(f[k] / f_med))
    st_sm = gf(st, 1.8)
    rel_db = gf(db - db_p75, 1.2)

    # Low-F0 register factor: 1.0 for 100 Hz male, 0.55 for 140 Hz male, 0.0 for >=230 Hz female
    low_reg = float(np.clip((215.0 - f_med) / 115.0, 0.0, 1.0))

    # Phrase-tail & tone-3 / weak-syllable indicators if spans are available
    tail_env = np.zeros(n, dtype=np.float64)
    creak_env = np.zeros(n, dtype=np.float64)
    if u is not None and getattr(u, "spans", None):
        for j, ((l, s, r), w) in enumerate(zip(u.spans, u.units)):
            if s >= r or r > n:
                continue
            final = w.get("pause_after_ms", 0.0) >= 35.0 or (j + 1 == len(u.spans))
            if final:
                tail_env[s:r] = np.linspace(0.0, 1.0, r - s) ** 1.8
            if w.get("tone") == 3:
                creak_env[s:r] = 0.75
            elif w.get("tone") == 5:
                creak_env[s:r] = 0.30

    # Local phonatory relaxation: low pitch, low loudness, phrase tail, high BAP
    low_pitch = np.clip((-st_sm - 1.5) / 5.5, 0.0, 1.0)
    quiet = np.clip((-rel_db - 2.5) / 11.0, 0.0, 1.0)
    loud = np.clip((rel_db - 1.0) / 6.0, 0.0, 1.0)
    ap_lo = gf(c.bap[:, :3].mean(1), 1.0)
    relax = np.clip(0.45 * low_pitch + 0.35 * quiet + 0.35 * tail_env + 0.35 * ap_lo + 0.25 * creak_env * low_pitch, 0.0, 1.0)

    # 1. Dynamic LF Rd (glottal waveshape): pressed on loud peaks, relaxed/breathy on tails/dips
    # Note: Rd in [0.65, 1.85], baseline ~0.98 for male, ~1.05 for female
    rd_base = 1.04 - 0.06 * low_reg
    rd_arr = rd_base + rd_strength * (0.58 * relax - 0.20 * loud)
    c.rd = np.clip(gf(rd_arr, 1.4), _LF_RD_MIN + 0.08, _LF_RD_MAX - 0.15)

    # 2. Dynamic jitter & shimmer (cycle-to-cycle physiological irregularity)
    # Real low male voices have ~0.8-1.4% modal jitter and up to 3-5% in creaky dips/tails
    jit_base = 0.0055 + 0.0038 * low_reg
    shim_base = 0.025 + 0.015 * low_reg
    c.jitter_frac = np.clip(
        jitter_scale * (jit_base + (0.018 + 0.016 * low_reg) * (relax ** 1.3)),
        0.003,
        0.055,
    )
    c.shimmer_frac = np.clip(
        shimmer_scale * (shim_base + (0.055 + 0.045 * low_reg) * (relax ** 1.2)),
        0.015,
        0.16,
    )

    # 3. Calibrated BAP restoration (compensate analyze_true_harmonic_env's bap_scale=0.50!)
    # Apply band-dependent restoration: keep b0 (0-500 Hz) clean for chest pitch clarity,
    # restore mid/high glottal turbulence (500-5000 Hz) especially for low-F0 voices and relaxed frames.
    ap = c.bap.copy()
    # Band multipliers for the 6 BAP centers [250, 750, 1500, 2750, 4500, 7500] Hz
    # Slightly stronger in b1/b2/b3 (750-2750 Hz) where b1_corr/b2_corr were 1.5-2.1x too periodic
    band_mul = np.array([
        1.05 + 0.15 * low_reg,
        1.0 + (bap_restore - 1.0) * (0.75 + 0.65 * low_reg),
        1.0 + (bap_restore - 1.0) * (0.85 + 0.45 * low_reg),
        1.0 + (bap_restore - 1.0) * (0.70 + 0.30 * low_reg),
        1.0 + (bap_restore - 1.0) * 0.45,
        1.0 + (bap_restore - 1.0) * 0.25,
    ], dtype=np.float64)
    ap_v = ap[v] * band_mul[None, :]
    # Subtle floor for mid-band glottal aspiration turbulence in low-F0 voices & relaxed intervals
    # (scales smoothly with low_reg and relax so female voices stay crystal clear)
    floor_profile = np.array([0.0, 0.95, 1.0, 0.80, 0.35, 0.12], dtype=np.float64)
    extra = mid_bap_boost * (0.25 + 0.95 * low_reg) * (0.45 + 0.85 * relax[v])[:, None] * floor_profile[None, :]
    # Combine in power domain: sqrt(ap^2 + extra^2) so already-noisy frames aren't over-pushed
    ap_v = np.sqrt(np.clip(ap_v * ap_v + extra * extra, 0.0, 0.96))
    # Cap b0 safely so chest fundamental never gets fuzzy
    ap_v[:, 0] = np.clip(ap_v[:, 0], 0.004, 0.58)
    ap[v] = np.clip(ap_v, 0.004, 0.95)
    c.bap = ap
    return c


def synthesize_clone_v1(
    ctrl: LarynxControl,
    *,
    coherent_phasor: np.ndarray | None = None,
    phase_dispersion: bool = True,
    lp_crossover_hz: float = 3500.0,
    rd: float = 1.0,
    seed: int = 123,
    disp_strength: float = 4.8,
    ap_glottal_mod: float = 0.40,
    coh_mix: float = 0.68,
    subharm_strength: float = 0.12,
    uv_level_boost_db: float = 0.35,
    pulse_edge_taper: int = 64,
    # New physical parameters for low-male de-buzzing:
    harm_disp_start_k: float = 2.8,   # harmonic number k = f/F0 where cycle phase dispersion starts
    harm_disp_strength: float = 0.72, # max phase jitter strength for high harmonics
    harm_disp_ar: float = 0.34,       # cycle-to-cycle AR memory (lower = less periodic lock)
    rd_cycle_jit: float = 0.08,       # cycle-to-cycle LF Rd micro-perturbation (smooth return-phase variation)
    return_jit_ms: float = 0.14,      # cycle-to-cycle glottal return-phase timing micro-jitter (ms) above ~2.5*F0
    glottal_mod_cut_hz: float = 1800.0,  # only modulate aspiration noise below this frequency
) -> np.ndarray:
    """Candidate Clone electronic vocal cord synthesizer with harmonic-number phase physics."""
    sr = int(ctrl.sr)
    hop = int(ctrl.hop)
    n_fft = int(ctrl.n_fft)
    n_fr = len(ctrl.f0_hz)
    if n_fr == 0:
        return np.zeros(0, dtype=np.float64)

    n = int(ctrl.n_samples) if ctrl.n_samples is not None else n_fr * hop
    freqs = rfftfreq(n_fft, 1.0 / sr)
    n_bins = len(freqs)
    rng = np.random.default_rng(seed)

    # 1. Dynamic glottal spectral tilt + active unvoiced level calibration
    env_use = np.asarray(ctrl.log_env, dtype=np.float64).copy()
    tilt = ctrl.glottal_tilt_db_per_oct
    if tilt is not None and np.any(np.abs(tilt) > 1e-6):
        oct_from_1k = np.log2(np.clip(freqs, 120.0, 11500.0) / 1000.0)
        hi_taper = np.where(freqs > 8000.0, np.maximum(0.0, 1.0 - (freqs - 8000.0) / max(1.0, sr * 0.5 - 8000.0)), 1.0)
        delta_ln = (tilt[:, None] / _NEPER_TO_DB) * (oct_from_1k * hi_taper)[None, :]
        env_use[ctrl.voiced] += delta_ln[ctrl.voiced]

    uv_boost = float(np.clip(uv_level_boost_db, -1.5, 2.0))
    if abs(uv_boost) > 1e-6:
        frame_lvl = np.max(env_use, axis=1)
        lvl_thresh = float(np.percentile(frame_lvl, 15)) + 0.35
        uv_active = (~ctrl.voiced) & (frame_lvl > lvl_thresh)
        if np.any(uv_active):
            env_use[uv_active] += uv_boost / _NEPER_TO_DB

    # 2. Vectorized minimum-phase causal vocal tract filter H_min (T, 513)
    ceps = irfft(env_use, n=n_fft, axis=1)
    win_mp = np.zeros(n_fft, dtype=np.float64)
    win_mp[0] = 1.0
    win_mp[1 : n_fft // 2] = 2.0
    win_mp[n_fft // 2] = 1.0
    H_min = np.exp(rfft(ceps * win_mp[None, :], n=n_fft, axis=1))

    h_env_all = H_min.copy()
    v_h_idx = np.where(ctrl.voiced & (ctrl.f0_hz > 40.0))[0]
    if v_h_idx.size > 0:
        f_cut_h = 0.78 * ctrl.f0_hz[v_h_idx][:, None]
        k_sub_h = min(n_bins, int(np.searchsorted(freqs, float(np.max(f_cut_h)), side="left")) + 1)
        if k_sub_h > 0:
            f_sub_h = freqs[None, :k_sub_h]
            h_atten = np.clip((f_sub_h / np.maximum(1.0, f_cut_h)) ** 4, 0.0, 1.0)
            h_env_all[v_h_idx, :k_sub_h] *= np.where(f_sub_h < f_cut_h, h_atten, 1.0)
        h_env_all[v_h_idx, 0] = 0.0

    # 3. Full-band aperiodicity ap_full (T, 513)
    ap_full = _smooth_bap_batch(np.clip(ctrl.bap, 0.0, 1.0), freqs, BAND_CENTERS_6)
    uv_mask = ~ctrl.voiced
    if np.any(uv_mask):
        ap_full[uv_mask] = 1.0

    sub70 = freqs < 70.0
    ap_full[:, sub70] *= ((freqs[sub70] / 70.0) ** 2)[None, :]
    v_idx = np.where(ctrl.voiced & (ctrl.f0_hz > 0.0))[0]
    if v_idx.size > 0:
        f_cuts = 0.85 * ctrl.f0_hz[v_idx][:, None]
        k_sub_v = min(n_bins, int(np.searchsorted(freqs, float(np.max(f_cuts)), side="left")) + 1)
        if k_sub_v > 0:
            f_sub_v = freqs[None, :k_sub_v]
            atten = np.clip((f_sub_v / np.maximum(1.0, f_cuts)) ** 3, 0.0, 1.0)
            ap_full[v_idx, :k_sub_v] *= np.where(f_sub_v < f_cuts, atten, 1.0)
    ap_full = np.clip(ap_full, 0.0, 1.0)
    harm_gain = np.sqrt(np.maximum(0.0, 1.0 - ap_full * ap_full))

    # 4. Dynamic coherent LF glottal phasor table (ALWAYS keep LUT available for cycle Rd jitter!)
    if phase_dispersion:
        f_u = np.clip((freqs - 350.0) / 3650.0, 0.0, 3.0)
        phi_disp = np.exp(-1j * (float(disp_strength) * (f_u ** 1.75) * 0.45 * math.pi))
    else:
        f_u = np.zeros_like(freqs)
        phi_disp = np.ones(n_bins, dtype=np.complex128)

    lo_x = max(1200.0, lp_crossover_hz - 700.0)
    hi_x = lp_crossover_hz + 700.0
    u_x = np.clip((freqs - lo_x) / (hi_x - lo_x), 0.0, 1.0)
    w_hf = 0.5 * (1.0 - np.cos(math.pi * u_x))

    if ctrl.rd is None:
        rd_arr = np.full(n_fr, float(rd), dtype=np.float64)
    else:
        rd_arr = np.asarray(ctrl.rd, dtype=np.float64).ravel()
    rd_arr = np.clip(np.nan_to_num(rd_arr, nan=1.0, posinf=_LF_RD_MAX, neginf=_LF_RD_MIN), _LF_RD_MIN, _LF_RD_MAX)

    lf_table = _lf_phasor_table(n_fft, sr)
    if coherent_phasor is not None and len(coherent_phasor) == n_bins:
        phi_coh = np.asarray(coherent_phasor, dtype=np.complex128)
        phi_coh = phi_coh / np.maximum(np.abs(phi_coh), 1e-8)
        mix_c = min(1.0, max(0.0, float(coh_mix)))
        u_chest = np.clip((freqs - 1200.0) / 1000.0, 0.0, 1.0)
        w_chest = mix_c * 0.5 * (1.0 + np.cos(math.pi * u_chest))
        phi_chest_tbl = (1.0 - w_chest[None, :]) * lf_table + w_chest[None, :] * phi_coh[None, :]
        phi_chest_tbl /= np.maximum(np.abs(phi_chest_tbl), 1e-8)
        if phase_dispersion:
            u_d_coh = np.clip((freqs - 1000.0) / 1200.0, 0.0, 1.0)
            w_d_coh = 0.5 * (1.0 - np.cos(math.pi * u_d_coh))
            phi_disp_coh = np.exp(-1j * (float(disp_strength) * (f_u ** 1.75) * 0.45 * math.pi * w_d_coh))
        else:
            phi_disp_coh = np.ones(n_bins, dtype=np.complex128)
        hybrid_table = ((1.0 - w_hf[None, :]) * phi_chest_tbl + w_hf[None, :]) * phi_disp_coh[None, :]
    else:
        hybrid_table = ((1.0 - w_hf[None, :]) * lf_table + w_hf[None, :]) * phi_disp[None, :]
    hybrid_table /= np.maximum(np.abs(hybrid_table), 1e-8)

    # 5. Voiced sample gate
    v_smp = np.repeat(ctrl.voiced.astype(np.float64), hop)
    gate_len = n + n_fft
    if len(v_smp) < gate_len:
        v_smp = np.pad(v_smp, (0, gate_len - len(v_smp)), constant_values=0.0)
    else:
        v_smp = v_smp[:gate_len]
    k_sm = max(48, min(144, hop))
    kernel = np.hanning(k_sm + 2)[1:-1]
    kernel /= np.sum(kernel)
    voiced_sample_gate = np.convolve(v_smp, kernel, mode="same")

    # 6. Pitch-synchronous pulse OLA with F0-scaled harmonic phase dispersion & cycle Rd micro-variation
    y_harm = np.zeros(n + n_fft, dtype=np.float64)
    pulse_offset = n_fft // 4
    w_ang = math.tau * freqs / sr
    roll_phasor = np.exp(-1j * (math.tau * pulse_offset / n_fft) * np.arange(n_bins, dtype=np.float64))
    hybrid_table_rolled = hybrid_table * roll_phasor[None, :]

    jit_arr = ctrl.jitter_frac if ctrl.jitter_frac is not None else np.full(n_fr, 0.0055)
    shim_arr = ctrl.shimmer_frac if ctrl.shimmer_frac is not None else np.full(n_fr, 0.025)
    sub_s = float(np.clip(subharm_strength, 0.0, 0.25))
    v_pos_f0 = ctrl.f0_hz[ctrl.voiced & (ctrl.f0_hz > 50.0)]
    f0_med_utt = float(np.median(v_pos_f0)) if v_pos_f0.size > 0 else 220.0

    # Harmonic-number-based start frequency:
    # For 103 Hz male: 2.8 * 103 = 288 Hz; for 136 Hz male: 381 Hz; for 247 Hz female: 692 Hz!
    low_reg_utt = float(np.clip((220.0 - f0_med_utt) / 120.0, 0.0, 1.0))
    disp_start_hz = float(np.clip(harm_disp_start_k * f0_med_utt, 260.0, 1800.0))
    disp_span_hz = float(np.clip(9.0 * f0_med_utt, 900.0, 3400.0))
    hf_start = int(np.searchsorted(freqs, disp_start_hz, side="right"))
    has_hf = bool(phase_dispersion and harm_disp_strength > 1e-4 and hf_start < n_bins)
    if has_hf:
        u_hd = np.clip((freqs[hf_start:] - disp_start_hz) / disp_span_hz, 0.0, 1.0)
        hf_rand_scale = (0.5 - 0.5 * np.cos(math.pi * u_hd)) * harm_disp_strength * (0.45 + 0.75 * low_reg_utt)
    else:
        hf_rand_scale = None
    # Smooth frequency weight for glottal return-phase timing micro-jitter (zero at H1-H2, rises over H3-H8)
    u_rt = np.clip((freqs - 2.3 * f0_med_utt) / max(320.0, 5.0 * f0_med_utt), 0.0, 1.0)
    w_rt = (0.5 - 0.5 * np.cos(math.pi * u_rt)) * np.clip((3800.0 - freqs) / 2000.0, 0.25, 1.0)
    ret_jit_rad_per_hz = math.tau * (return_jit_ms * 1e-3) * (0.25 + 0.75 * low_reg_utt)

    p_f0_i: list[int] = []
    p_f1_i: list[int] = []
    p_w1: list[float] = []
    p_fi_round: list[int] = []
    p_both_v: list[bool] = []
    p_idx_int: list[int] = []
    p_frac: list[float] = []
    p_scale: list[float] = []
    p_t_cur: list[float] = []
    p_t0: list[float] = []
    p_seg_start: list[bool] = []
    p_rd_jit: list[float] = []

    ar_j = 0.52
    ar_j_in = math.sqrt(1.0 - ar_j * ar_j)
    ar_s = 0.80
    ar_s_in = math.sqrt(1.0 - ar_s * ar_s)
    ar_r = 0.45
    ar_r_in = math.sqrt(1.0 - ar_r * ar_r)

    t_cur = 0.0
    jit_state = 0.0
    shim_state = 0.0
    rd_state = 0.0
    in_voiced_run = False
    alt_sign = 1.0
    t0_min = sr / 460.0
    t0_max = sr / 60.0
    while t_cur < n:
        f_pos = min(float(n_fr - 1), max(0.0, t_cur / hop))
        f0_i = int(math.floor(f_pos))
        f1_i = min(n_fr - 1, f0_i + 1)
        w1 = f_pos - f0_i
        fi_round = min(n_fr - 1, max(0, int(round(f_pos))))
        f0 = float(ctrl.f0_hz[fi_round])
        if ctrl.voiced[fi_round] and f0 > 0.0:
            both_v = bool(ctrl.voiced[f0_i] and ctrl.voiced[f1_i] and ctrl.f0_hz[f0_i] > 0.0 and ctrl.f0_hz[f1_i] > 0.0)
            if both_v:
                f0 = (1.0 - w1) * float(ctrl.f0_hz[f0_i]) + w1 * float(ctrl.f0_hz[f1_i])

            j_scale = float(jit_arr[fi_round])
            s_scale = float(shim_arr[fi_round])
            jit_state = ar_j * jit_state + ar_j_in * float(rng.standard_normal()) * j_scale
            shim_state = ar_s * shim_state + ar_s_in * float(rng.standard_normal()) * s_scale
            rd_state = ar_r * rd_state + ar_r_in * float(rng.standard_normal()) * rd_cycle_jit
            t0_nom = sr / f0

            sub_t0_mul = 1.0
            sub_amp_mul = 1.0
            if sub_s > 1e-4:
                rd_cur = float(rd_arr[fi_round])
                a_f0 = float(np.clip((0.78 * f0_med_utt - f0) / max(14.0, 0.22 * f0_med_utt), 0.0, 1.0))
                a_rd = float(np.clip((rd_cur - 1.32) / 0.40, 0.0, 1.0))
                s_act = sub_s * max(a_f0, a_rd)
                if s_act > 1e-4:
                    sub_t0_mul = 1.0 + alt_sign * 0.028 * s_act
                    sub_amp_mul = 1.0 - alt_sign * 0.13 * s_act

            t0 = max(t0_min, min(t0_max, t0_nom * (1.0 + jit_state) * sub_t0_mul))
            amp_mul = max(0.74, min(1.26, (1.0 + shim_state) * sub_amp_mul))
            idx_int = int(math.floor(t_cur))

            p_f0_i.append(f0_i)
            p_f1_i.append(f1_i)
            p_w1.append(w1)
            p_fi_round.append(fi_round)
            p_both_v.append(both_v)
            p_idx_int.append(idx_int)
            p_frac.append(t_cur - idx_int)
            p_scale.append(math.sqrt(t0_nom) * amp_mul)
            p_t_cur.append(t_cur)
            p_t0.append(t0)
            p_seg_start.append(not in_voiced_run)
            p_rd_jit.append(rd_state)
            in_voiced_run = True
            alt_sign = -alt_sign
            t_cur += t0
        else:
            jit_state = 0.0
            shim_state = 0.0
            rd_state = 0.0
            in_voiced_run = False
            alt_sign = 1.0
            t_cur += hop

    n_pulses = len(p_idx_int)
    if n_pulses > 0:
        arr_f0_i = np.asarray(p_f0_i, dtype=np.intp)
        arr_f1_i = np.asarray(p_f1_i, dtype=np.intp)
        arr_fi_r = np.asarray(p_fi_round, dtype=np.intp)
        arr_w1 = np.asarray(p_w1, dtype=np.float64)
        arr_both = np.asarray(p_both_v, dtype=bool)
        arr_frac = np.asarray(p_frac, dtype=np.float64)
        arr_scale = np.asarray(p_scale, dtype=np.float64)
        arr_rd_jit = np.asarray(p_rd_jit, dtype=np.float64)
        y_len = len(y_harm)
        n_hf = (n_bins - hf_start) if has_hf else 0

        ar_hf_phases: np.ndarray | None = None
        if has_hf and hf_rand_scale is not None and n_hf > 0:
            # Smoothly correlate neighboring frequency bins (~150 Hz coherence bandwidth) so
            # formants stay crisp & natural (no metallic bin-to-bin phase scrambling!), while
            # decorrelating pulse-to-pulse in time (ar_p = harm_disp_ar ≈ 0.36)!
            ar_p = float(np.clip(harm_disp_ar, 0.0, 0.90))
            ar_in = math.sqrt(1.0 - ar_p * ar_p)
            # Generate smooth-in-frequency phase noise per pulse (~3 bins sigma ≈ 70 Hz)
            raw_eps = rng.standard_normal((n_pulses, n_hf))
            smooth_eps = gf(raw_eps, sigma=2.6, axis=1)
            smooth_eps /= max(float(np.std(smooth_eps)), 1e-6)
            smooth_eps = np.clip(smooth_eps * 1.15, -math.pi, math.pi)
            ar_hf_phases = np.empty_like(smooth_eps)
            seg_starts = np.flatnonzero(p_seg_start)
            for s_idx_i, r0 in enumerate(seg_starts):
                r1 = int(seg_starts[s_idx_i + 1]) if s_idx_i + 1 < len(seg_starts) else n_pulses
                ar_hf_phases[r0:r1] = lfilter([ar_in], [1.0, -ar_p], smooth_eps[r0:r1], axis=0)

        edge_taper: np.ndarray | None = None
        ew = min(max(0, int(pulse_edge_taper)), n_fft // 4)
        if ew > 0:
            edge_taper = np.ones(n_fft, dtype=np.float64)
            ramp = 0.5 * (1.0 - np.cos(math.pi * np.arange(ew, dtype=np.float64) / float(ew)))
            edge_taper[:ew] = ramp
            edge_taper[-ew:] = ramp[::-1]

        chunk_sz = 256
        for c0 in range(0, n_pulses, chunk_sz):
            c1 = min(n_pulses, c0 + chunk_sz)
            c_f0 = arr_f0_i[c0:c1]
            c_f1 = arr_f1_i[c0:c1]
            c_fi = arr_fi_r[c0:c1]
            c_w1 = arr_w1[c0:c1, None]
            c_w0 = 1.0 - c_w1
            nb_idx = np.flatnonzero(~arr_both[c0:c1])

            spec_b = c_w0 * h_env_all[c_f0] + c_w1 * h_env_all[c_f1]
            hg_b = c_w0 * harm_gain[c_f0] + c_w1 * harm_gain[c_f1]
            if nb_idx.size > 0:
                spec_b[nb_idx] = h_env_all[c_fi[nb_idx]]
                hg_b[nb_idx] = harm_gain[c_fi[nb_idx]]
            spec_b *= hg_b

            # Always use dynamic Rd LUT + cycle-to-cycle Rd micro-perturbation
            rd_p = c_w0[:, 0] * rd_arr[c_f0] + c_w1[:, 0] * rd_arr[c_f1]
            if nb_idx.size > 0:
                rd_p[nb_idx] = rd_arr[c_fi[nb_idx]]
            rd_p = np.clip(rd_p + arr_rd_jit[c0:c1], _LF_RD_MIN, _LF_RD_MAX)
            rd_pos = (rd_p - _LF_RD_MIN) / _LF_RD_STEP
            r_lo = np.clip(np.floor(rd_pos).astype(np.intp), 0, _LF_RD_N - 2)
            r_alpha = np.clip(rd_pos - r_lo, 0.0, 1.0)[:, None]
            hybrid_b = (1.0 - r_alpha) * hybrid_table_rolled[r_lo] + r_alpha * hybrid_table_rolled[r_lo + 1]
            hybrid_b /= np.maximum(np.abs(hybrid_b), 1e-8)
            spec_b *= hybrid_b

            spec_b *= np.exp(-1j * (arr_frac[c0:c1, None] * w_ang[None, :]))
            if ret_jit_rad_per_hz > 1e-7:
                # Cycle-to-cycle glottal return-phase timing micro-jitter (preserves H1-H2 pitch,
                # naturally decorrelates H4-H14 phase in 400-1800 Hz where male buzz lives!)
                dt_vec = rng.standard_normal(c1 - c0).clip(-2.2, 2.2)
                phi_rt = (dt_vec[:, None] * ret_jit_rad_per_hz) * (freqs[None, :] * w_rt[None, :])
                spec_b *= np.exp(-1j * phi_rt)
            if ar_hf_phases is not None and hf_rand_scale is not None:
                ap_mod = 0.35 + 0.85 * ap_full[c_fi, hf_start:]
                jit_phases = ar_hf_phases[c0:c1] * (hf_rand_scale[None, :] * ap_mod)
                spec_b[:, hf_start:] *= np.exp(1j * jit_phases)

            pulses = irfft(spec_b, n=n_fft, axis=1)
            pulses -= np.mean(pulses, axis=1, keepdims=True)
            if edge_taper is not None:
                pulses *= edge_taper[None, :]
                pulses -= np.mean(pulses, axis=1, keepdims=True)
            pulses *= arr_scale[c0:c1, None]

            for k in range(c1 - c0):
                start = p_idx_int[c0 + k] - pulse_offset
                if start >= 0 and start + n_fft <= y_len:
                    y_harm[start : start + n_fft] += pulses[k]
                elif start < 0 and start + n_fft > 0:
                    y_harm[0 : start + n_fft] += pulses[k, -start:]

    y_harm *= voiced_sample_gate

    # 7. Band-split COLA STFT noise synthesis:
    # Low/mid aspiration noise (< glottal_mod_cut_hz) is glottal-cycle modulated;
    # High-band turbulence (> glottal_mod_cut_hz) is unmodulated so it does NOT create
    # artificial pitch-lag autocorrelation in b2/b3 (1.4-4.8 kHz)!
    win_len = min(n_fft, 4 * hop)
    if win_len % 2 == 1:
        win_len -= 1
    half_w = win_len // 2
    win_ola = np.hanning(win_len)
    w2 = win_ola * win_ola

    noise_all = rng.standard_normal((n_fr, n_fft))
    noise_specs = rfft(noise_all, axis=1)
    ap_spec = H_min * ap_full * noise_specs

    # Smooth crossover at glottal_mod_cut_hz
    u_gm = np.clip((freqs - (glottal_mod_cut_hz - 600.0)) / 1200.0, 0.0, 1.0)
    w_hi_ap = 0.5 * (1.0 - np.cos(math.pi * u_gm))
    w_lo_ap = 1.0 - w_hi_ap

    def _cola_synth(spec_mat):
        y_buf = np.zeros(n + n_fft, dtype=np.float64)
        n_buf = np.zeros(n + n_fft, dtype=np.float64)
        ap_t = np.fft.fftshift(irfft(spec_mat, n=n_fft, axis=1), axes=1)
        mid = n_fft // 2
        af = ap_t[:, mid - half_w : mid + half_w] * win_ola[None, :]
        for i in range(n_fr):
            s = i * hop - half_w
            e = s + win_len
            if e <= 0 or s >= len(y_buf):
                continue
            src_s = 0 if s >= 0 else -s
            dst_s = max(0, s)
            dst_e = min(len(y_buf), e)
            take = dst_e - dst_s
            y_buf[dst_s:dst_e] += af[i, src_s : src_s + take]
            n_buf[dst_s:dst_e] += w2[src_s : src_s + take]
        return (y_buf / np.maximum(np.sqrt(n_buf), 1e-6))[:n]

    y_ap_lo = _cola_synth(ap_spec * w_lo_ap[None, :])
    y_ap_hi = _cola_synth(ap_spec * w_hi_ap[None, :])

    mod_depth = min(0.90, max(0.0, float(ap_glottal_mod)))
    if n_pulses > 0 and mod_depth > 1e-6:
        cyc_mod = np.ones(n, dtype=np.float64)
        for tc, t0_p in zip(p_t_cur, p_t0):
            i0 = max(0, int(math.floor(tc)))
            i1 = min(n, int(math.floor(tc + t0_p)))
            if i1 <= i0 + 2:
                continue
            phi = (np.arange(i0, i1, dtype=np.float64) - tc) / t0_p
            m_cyc = np.maximum(0.08, 1.0 - mod_depth * np.cos(math.tau * phi))
            rms_m = float(np.sqrt(np.mean(m_cyc * m_cyc)))
            if rms_m > 1e-9:
                m_cyc /= rms_m
            cyc_mod[i0:i1] = m_cyc
        v_gate = voiced_sample_gate[:n]
        y_ap_lo *= (1.0 - v_gate) + v_gate * cyc_mod

    return y_harm[:n] + y_ap_lo + y_ap_hi
