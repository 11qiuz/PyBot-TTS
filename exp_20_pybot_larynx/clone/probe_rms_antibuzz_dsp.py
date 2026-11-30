"""Pure-DSP anti-buzz benchmark (Stage 1) on the 20 dev texts: band-selective BAP, glottal AM, and pulse-edge taper."""

from __future__ import annotations

import argparse
import hashlib
import math
import pickle
from pathlib import Path

import numpy as np
from scipy.fft import irfft, rfft, rfftfreq
from scipy.signal import lfilter

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.clone import probe_full_carrier_unlock as unlock
from exp_20_pybot_larynx.clone.probe_arctic_label_bank import LabeledBank
from exp_20_pybot_larynx.clone.probe_buzz_source_followup import landmarks, modulation, periodicity
from exp_20_pybot_larynx.clone.synthesize_arctic_phone import synthesize
from exp_20_pybot_larynx.larynx.synth import (
    _LF_RD_MAX,
    _LF_RD_MIN,
    _LF_RD_N,
    _LF_RD_STEP,
    LarynxControl,
    _lf_phasor_table,
    _smooth_bap_batch,
    BAND_CENTERS_6,
)
from exp_20_pybot_larynx.larynx.synth_v2 import _NEPER_TO_DB, synthesize_larynx_v2
from exp_20_pybot_larynx.samples.english_buzz_20261127.measure import measures

prior = unlock.prior
OUT = prior.SAMPLES / "rms_antibuzz_dev"

SAME_CLOCK_CANDS = ("taper64_only", "gradA_tap64_keepap", "gradC_tap64_keepap", "gradC_tap64_ap0")


def synthesize_larynx_v2_tapered(
    ctrl: LarynxControl,
    *,
    glottal_mode: str = "dynamic_coherent",
    coherent_phasor: np.ndarray | None = None,
    phase_dispersion: bool = True,
    lp_crossover_hz: float = 3500.0,
    rd: float = 1.0,
    seed: int = 123,
    disp_strength: float = 4.8,
    ap_glottal_mod: float = 0.55,
    coh_mix: float = 0.55,
    subharm_strength: float = 0.0,
    uv_level_boost_db: float = 0.0,
    pulse_edge_taper: int = 64,
) -> np.ndarray:
    """Exact copy of `synth_v2.synthesize_larynx_v2` adding optional cosine pulse-window edge tapering."""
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

    edge_taper: np.ndarray | None = None
    if pulse_edge_taper > 0:
        ew = min(int(pulse_edge_taper), n_fft // 4)
        edge_taper = np.ones(n_fft, dtype=np.float64)
        ramp = 0.5 * (1.0 - np.cos(math.pi * np.arange(ew, dtype=np.float64) / ew))
        edge_taper[:ew] = ramp
        edge_taper[-ew:] = ramp[::-1]

    # 1. Dynamic glottal spectral tilt (voiced) + optional active unvoiced level calibration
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

    # 4. Glottal phase crossover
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
        if abs(float(rd) - 1.0) > 1e-6 and np.allclose(rd_arr, 1.0):
            rd_arr = np.full(n_fr, float(rd), dtype=np.float64)
    rd_arr = np.clip(np.nan_to_num(rd_arr, nan=1.0, posinf=_LF_RD_MAX, neginf=_LF_RD_MIN), _LF_RD_MIN, _LF_RD_MAX)

    eff_mode = glottal_mode
    if eff_mode == "dynamic_coherent" and (coherent_phasor is None or len(coherent_phasor) != n_bins):
        eff_mode = "parametric_lf"

    use_rd_lut = False
    hybrid_table: np.ndarray | None = None
    hybrid_phasor_static: np.ndarray | None = None

    if eff_mode == "dynamic_coherent":
        assert coherent_phasor is not None
        phi_coh = np.asarray(coherent_phasor, dtype=np.complex128)
        phi_coh = phi_coh / np.maximum(np.abs(phi_coh), 1e-8)
        mix_c = min(1.0, max(0.0, float(coh_mix)))
        u_chest = np.clip((freqs - 1200.0) / 1000.0, 0.0, 1.0)
        w_chest = mix_c * 0.5 * (1.0 + np.cos(math.pi * u_chest))
        lf_table = _lf_phasor_table(n_fft, sr)
        phi_chest_tbl = (1.0 - w_chest[None, :]) * lf_table + w_chest[None, :] * phi_coh[None, :]
        phi_chest_tbl /= np.maximum(np.abs(phi_chest_tbl), 1e-8)

        if phase_dispersion:
            u_d_coh = np.clip((freqs - 1000.0) / 1200.0, 0.0, 1.0)
            w_d_coh = 0.5 * (1.0 - np.cos(math.pi * u_d_coh))
            phi_disp_coh = np.exp(-1j * (float(disp_strength) * (f_u ** 1.75) * 0.45 * math.pi * w_d_coh))
        else:
            phi_disp_coh = np.ones(n_bins, dtype=np.complex128)

        hybrid_table = ((1.0 - w_hf[None, :]) * phi_chest_tbl + w_hf[None, :]) * phi_disp_coh[None, :]
        hybrid_table /= np.maximum(np.abs(hybrid_table), 1e-8)

        if float(np.ptp(rd_arr)) < 1e-6:
            rd_pos = (float(rd_arr[0]) - _LF_RD_MIN) / _LF_RD_STEP
            r_lo = min(_LF_RD_N - 2, max(0, int(math.floor(rd_pos))))
            r_alpha = min(1.0, max(0.0, rd_pos - r_lo))
            p_mix = (1.0 - r_alpha) * hybrid_table[r_lo] + r_alpha * hybrid_table[r_lo + 1]
            hybrid_phasor_static = p_mix / np.maximum(np.abs(p_mix), 1e-8)
        else:
            use_rd_lut = True
    elif eff_mode == "speaker_coherent" and coherent_phasor is not None and len(coherent_phasor) == n_bins:
        phi_coh = np.asarray(coherent_phasor, dtype=np.complex128)
        phi_coh = phi_coh / np.maximum(np.abs(phi_coh), 1e-8)
        mix_c = min(1.0, max(0.0, float(coh_mix)))
        u_chest = np.clip((freqs - 1200.0) / 1000.0, 0.0, 1.0)
        w_chest = mix_c * 0.5 * (1.0 + np.cos(math.pi * u_chest))
        lf_table = _lf_phasor_table(n_fft, sr)
        rd_ref_idx = min(_LF_RD_N - 1, max(0, int(round((1.0 - _LF_RD_MIN) / _LF_RD_STEP))))
        phi_chest = (1.0 - w_chest) * lf_table[rd_ref_idx] + w_chest * phi_coh
        phi_chest /= np.maximum(np.abs(phi_chest), 1e-8)
        if phase_dispersion:
            u_d_coh = np.clip((freqs - 1000.0) / 1200.0, 0.0, 1.0)
            w_d_coh = 0.5 * (1.0 - np.cos(math.pi * u_d_coh))
            phi_disp_coh = np.exp(-1j * (float(disp_strength) * (f_u ** 1.75) * 0.45 * math.pi * w_d_coh))
        else:
            phi_disp_coh = 1.0
        hybrid_phasor_static = ((1.0 - w_hf) * phi_chest + w_hf) * phi_disp_coh
        hybrid_phasor_static /= np.maximum(np.abs(hybrid_phasor_static), 1e-8)
    elif eff_mode == "parametric_lf":
        lf_table = _lf_phasor_table(n_fft, sr)
        hybrid_table = ((1.0 - w_hf[None, :]) * lf_table + w_hf[None, :]) * phi_disp[None, :]
        hybrid_table /= np.maximum(np.abs(hybrid_table), 1e-8)
        if float(np.ptp(rd_arr)) < 1e-6:
            rd_pos = (float(rd_arr[0]) - _LF_RD_MIN) / _LF_RD_STEP
            r_lo = min(_LF_RD_N - 2, max(0, int(math.floor(rd_pos))))
            r_alpha = min(1.0, max(0.0, rd_pos - r_lo))
            p_mix = (1.0 - r_alpha) * hybrid_table[r_lo] + r_alpha * hybrid_table[r_lo + 1]
            hybrid_phasor_static = p_mix / np.maximum(np.abs(p_mix), 1e-8)
        else:
            use_rd_lut = True
    elif eff_mode == "zero_phase":
        hybrid_phasor_static = phi_disp
    else:
        raise ValueError(f"Unsupported glottal_mode: {glottal_mode!r}")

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

    # 6. Pitch-synchronous coherent glottal pulse overlap-add
    y_harm = np.zeros(n + n_fft, dtype=np.float64)
    pulse_offset = n_fft // 4
    w_ang = math.tau * freqs / sr
    roll_phasor = np.exp(-1j * (math.tau * pulse_offset / n_fft) * np.arange(n_bins, dtype=np.float64))
    hybrid_table_rolled = (hybrid_table * roll_phasor[None, :]) if (use_rd_lut and hybrid_table is not None) else None
    hybrid_static_rolled = (hybrid_phasor_static * roll_phasor)[None, :] if hybrid_phasor_static is not None else None

    hf_start = int(np.searchsorted(freqs, 1800.0, side="right"))
    has_hf = bool(phase_dispersion and hf_start < n_bins)
    hf_rand_scale = (np.clip((freqs[hf_start:] - 1800.0) / 5000.0, 0.0, 1.0) * 0.42) if has_hf else None

    jit_arr = ctrl.jitter_frac if ctrl.jitter_frac is not None else np.full(n_fr, 0.0055)
    shim_arr = ctrl.shimmer_frac if ctrl.shimmer_frac is not None else np.full(n_fr, 0.025)
    sub_s = float(np.clip(subharm_strength, 0.0, 0.25))
    v_pos_f0 = ctrl.f0_hz[ctrl.voiced & (ctrl.f0_hz > 50.0)]
    f0_med_utt = float(np.median(v_pos_f0)) if v_pos_f0.size > 0 else 220.0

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

    ar_j = 0.52
    ar_j_in = math.sqrt(1.0 - ar_j * ar_j)
    ar_s = 0.82
    ar_s_in = math.sqrt(1.0 - ar_s * ar_s)

    t_cur = 0.0
    jit_state = 0.0
    shim_state = 0.0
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
            t0_nom = sr / f0

            sub_t0_mul = 1.0
            sub_amp_mul = 1.0
            if sub_s > 1e-4:
                rd_cur = float(rd_arr[fi_round])
                a_f0 = float(np.clip((0.72 * f0_med_utt - f0) / max(15.0, 0.22 * f0_med_utt), 0.0, 1.0))
                a_rd = float(np.clip((rd_cur - 1.35) / 0.40, 0.0, 1.0))
                s_act = sub_s * max(a_f0, a_rd)
                if s_act > 1e-4:
                    sub_t0_mul = 1.0 + alt_sign * 0.025 * s_act
                    sub_amp_mul = 1.0 - alt_sign * 0.12 * s_act

            t0 = max(t0_min, min(t0_max, t0_nom * (1.0 + jit_state) * sub_t0_mul))
            amp_mul = max(0.75, min(1.25, (1.0 + shim_state) * sub_amp_mul))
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
            in_voiced_run = True
            alt_sign = -alt_sign
            t_cur += t0
        else:
            jit_state = 0.0
            shim_state = 0.0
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
        y_len = len(y_harm)
        n_hf = (n_bins - hf_start) if has_hf else 0

        ar_hf_phases: np.ndarray | None = None
        if has_hf and hf_rand_scale is not None and n_hf > 0:
            ar_p = 0.82
            ar_in = math.sqrt(1.0 - ar_p * ar_p)
            eps_hf = rng.uniform(-math.pi, math.pi, size=(n_pulses, n_hf))
            ar_hf_phases = np.empty_like(eps_hf)
            seg_starts = np.flatnonzero(p_seg_start)
            for s_idx_i, r0 in enumerate(seg_starts):
                r1 = int(seg_starts[s_idx_i + 1]) if s_idx_i + 1 < len(seg_starts) else n_pulses
                ar_hf_phases[r0:r1] = lfilter([ar_in], [1.0, -ar_p], eps_hf[r0:r1], axis=0)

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

            if use_rd_lut and hybrid_table_rolled is not None:
                rd_p = c_w0[:, 0] * rd_arr[c_f0] + c_w1[:, 0] * rd_arr[c_f1]
                if nb_idx.size > 0:
                    rd_p[nb_idx] = rd_arr[c_fi[nb_idx]]
                rd_pos = (rd_p - _LF_RD_MIN) / _LF_RD_STEP
                r_lo = np.clip(np.floor(rd_pos).astype(np.intp), 0, _LF_RD_N - 2)
                r_alpha = np.clip(rd_pos - r_lo, 0.0, 1.0)[:, None]
                hybrid_b = (1.0 - r_alpha) * hybrid_table_rolled[r_lo] + r_alpha * hybrid_table_rolled[r_lo + 1]
                hybrid_b /= np.maximum(np.abs(hybrid_b), 1e-8)
                spec_b *= hybrid_b
            else:
                spec_b *= hybrid_static_rolled

            spec_b *= np.exp(-1j * (arr_frac[c0:c1, None] * w_ang[None, :]))
            if ar_hf_phases is not None and hf_rand_scale is not None:
                jit_phases = ar_hf_phases[c0:c1] * (hf_rand_scale[None, :] * ap_full[c_fi, hf_start:])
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

    # 7. Vectorized 20 ms centered Hann COLA STFT noise synthesis + glottal-cycle modulation
    win_len = min(n_fft, 4 * hop)
    if win_len % 2 == 1:
        win_len -= 1
    half_w = win_len // 2
    y_ap = np.zeros(n + n_fft, dtype=np.float64)
    norm_ola = np.zeros(n + n_fft, dtype=np.float64)
    win_ola = np.hanning(win_len)
    w2 = win_ola * win_ola
    noise_all = rng.standard_normal((n_fr, n_fft))
    noise_specs = rfft(noise_all, axis=1)
    ap_time = np.fft.fftshift(irfft(H_min * ap_full * noise_specs, n=n_fft, axis=1), axes=1)
    mid = n_fft // 2
    ap_frames = ap_time[:, mid - half_w : mid + half_w] * win_ola[None, :]
    for i in range(n_fr):
        s = i * hop - half_w
        e = s + win_len
        if e <= 0 or s >= len(y_ap):
            continue
        src_s = 0 if s >= 0 else -s
        dst_s = max(0, s)
        dst_e = min(len(y_ap), e)
        take = dst_e - dst_s
        y_ap[dst_s:dst_e] += ap_frames[i, src_s : src_s + take]
        norm_ola[dst_s:dst_e] += w2[src_s : src_s + take]

    y_ap_out = (y_ap / np.maximum(np.sqrt(norm_ola), 1e-6))[:n]
    mod_depth = min(0.95, max(0.0, float(ap_glottal_mod)))
    if n_pulses > 0 and mod_depth > 1e-6:
        cyc_mod = np.ones(n, dtype=np.float64)
        for tc, t0_p in zip(p_t_cur, p_t0):
            i0 = max(0, int(math.floor(tc)))
            i1 = min(n, int(math.floor(tc + t0_p)))
            if i1 <= i0 + 2:
                continue
            phi = (np.arange(i0, i1, dtype=np.float64) - tc) / t0_p
            m_cyc = np.maximum(0.05, 1.0 - mod_depth * np.cos(math.tau * phi))
            rms_m = float(np.sqrt(np.mean(m_cyc * m_cyc)))
            if rms_m > 1e-9:
                m_cyc /= rms_m
            cyc_mod[i0:i1] = m_cyc
        v_gate = voiced_sample_gate[:n]
        y_ap_out *= (1.0 - v_gate) + v_gate * cyc_mod

    return y_harm[:n] + y_ap_out


def apply_band_bap(
    ctrl: LarynxControl,
    spans,
    natural_lb: LarynxControl,
    alphas_hi: tuple[float, float, float, float, float] | float = (0.45, 0.65, 0.85, 0.90, 0.90),
    b0_cap: float = 0.18,
) -> LarynxControl:
    out = ctrl.copy()
    area = np.zeros(len(out.voiced), dtype=bool)
    for s in spans:
        area[s.start : s.end] = True
    out.bap[area, 0] = np.minimum(out.bap[area, 0], b0_cap)
    alpha_arr = (
        np.full((1, 5), float(alphas_hi), dtype=np.float64)
        if np.ndim(alphas_hi) == 0
        else np.asarray(alphas_hi, dtype=np.float64)[None, :]
    )
    out.bap[area, 1:] = np.clip(
        alpha_arr * natural_lb.bap[area, 1:] + (1.0 - alpha_arr) * out.bap[area, 1:],
        0.005,
        0.99,
    )
    return out


def render_mode(mode: str, ctrl: LarynxControl, opts: dict, spans, plan_phones, speaker: str, bundle, lb_pred) -> np.ndarray:
    natural_lb, _, dur_lb = lb_pred
    if mode == "prod_base":
        return synthesize_larynx_v2(ctrl, **opts)
    if mode == "clock_bap50":
        c = unlock._apply_clock(unlock._apply_bap(ctrl, spans, natural_lb, 0.50), spans, plan_phones, dur_lb, speaker, bundle)
        return synthesize_larynx_v2(c, **opts)

    with_clock = mode.endswith("_clock")
    stem = mode[:-6] if with_clock else mode
    c = ctrl.copy()
    if stem == "taper64_only":
        if with_clock:
            c = unlock._apply_clock(c, spans, plan_phones, dur_lb, speaker, bundle)
        return synthesize_larynx_v2_tapered(c, pulse_edge_taper=64, **opts)

    if stem.startswith("gradA_"):
        alphas = (0.35, 0.55, 0.85, 0.90, 0.90)
    elif stem.startswith("gradC_"):
        alphas = (0.45, 0.65, 0.85, 0.90, 0.90)
    else:
        raise ValueError(f"Unknown anti-buzz mode {mode!r}")

    c = apply_band_bap(c, spans, natural_lb, alphas_hi=alphas, b0_cap=0.18)
    if with_clock:
        c = unlock._apply_clock(c, spans, plan_phones, dur_lb, speaker, bundle)

    o_use = {**opts, "uv_level_boost_db": 0.0, "subharm_strength": 0.0}
    if stem.endswith("_ap0"):
        o_use["ap_glottal_mod"] = 0.0
    elif not stem.endswith("_keepap"):
        raise ValueError(f"Unknown anti-buzz mode {mode!r}")
    return synthesize_larynx_v2_tapered(c, pulse_edge_taper=64, **o_use)


def _buzz_metrics(wav_n: np.ndarray) -> dict[str, float | None]:
    ms = measures(wav_n)
    out = dict(
        rho_lo=float(ms["rho_lo"]),
        rho_mid=float(ms["rho_mid"]),
        rho_high=float(ms["rho_high"]),
        v_air=float(ms["v_air"]),
        u_high=(None if ms["u_high"] is None else float(ms["u_high"])),
        u_high_voicedlow=(None if ms["u_high_voicedlow"] is None else float(ms["u_high_voicedlow"])),
    )
    try:
        mk = landmarks(wav_n)
        per = periodicity(wav_n, mk)
        out["mid_contrast"] = float(per["mid_contrast"])
        out["hi_contrast"] = float(per["hi_contrast"])
        out["mod_depth"] = float(modulation(wav_n, mk))
    except ValueError:
        out["mid_contrast"] = None
        out["hi_contrast"] = None
        out["mod_depth"] = None
    return out


def evaluate_sentence(
    studio,
    row,
    takes,
    centers,
    bundle,
    label_banks,
    modes: tuple[str, ...],
    *,
    save_dir: Path | None = None,
    save_modes: tuple[str, ...] = (),
):
    sid = row["sentence"]
    axis = centers["rms"] - centers["bdl"]
    report = {}

    for sp in prior.READERS:
        synthesize(row["text"], sp, studio=studio)
        ctrl = studio.control.copy()
        opts = studio.options.copy()
        spans = list(studio.spans)
        plan_phones = unlock.sharp._span_meta(row["text"], spans)
        lb_pred = label_banks[sp].predict(ctrl, spans)

        real_w = prior._rms_norm(prior.data.active_region(takes[sp, sid]), target_dbfs=-20)
        real_dur = len(real_w) / SR
        gold_mel = prior.mel_frames(real_w, SR)
        real_bz = _buzz_metrics(real_w)

        tracks = {"recorded": real_w}
        for m in modes:
            if m == "c0":
                raw = unlock.render_c0(real_w, int(opts["seed"]))
            else:
                raw = render_mode(m, ctrl, opts, spans, plan_phones, sp, bundle, lb_pred)
            tracks[m] = prior._rms_norm(prior.data.active_region(raw), target_dbfs=-20)

        cells = {}
        for m in modes:
            wn = tracks[m]
            pt = prior.descriptor(wn).ravel()
            bz = _buzz_metrics(wn)
            err_rho_mid = abs(bz["rho_mid"] - real_bz["rho_mid"])
            err_rho_high = abs(bz["rho_high"] - real_bz["rho_high"])
            err_v_air = abs(bz["v_air"] - real_bz["v_air"])
            err_midC = (
                abs(bz["mid_contrast"] - real_bz["mid_contrast"])
                if (bz["mid_contrast"] is not None and real_bz["mid_contrast"] is not None)
                else None
            )
            err_hiC = (
                abs(bz["hi_contrast"] - real_bz["hi_contrast"])
                if (bz["hi_contrast"] is not None and real_bz["hi_contrast"] is not None)
                else None
            )
            cells[m] = dict(
                take_mel=prior.score(gold_mel, wn),
                dur_s=len(wn) / SR,
                dur_rel_err=abs(len(wn) / SR - real_dur) / max(1e-4, real_dur),
                gallery_dist=prior.paired_rms(pt, centers[sp]),
                gallery_axis=float((pt - centers["bdl"]) @ axis / (axis @ axis)),
                err_rho_mid=float(err_rho_mid),
                err_rho_high=float(err_rho_high),
                err_v_air=float(err_v_air),
                err_midC=err_midC,
                err_hiC=err_hiC,
                buzz_score=float(err_rho_mid + err_rho_high + 0.02 * err_v_air),
                **bz,
            )

        report[sp] = dict(real_bz=real_bz, real_dur=real_dur, cells=cells)
        if save_dir is not None and save_modes:
            to_save = {k: tracks[k] for k in save_modes if k in tracks}
            prior.write_listening_wavs(save_dir, f"{sid}_{sp}", to_save)

    return dict(sentence=sid, text=row["text"], speakers=report)


def summarize_rows(rows):
    modes = list(rows[0]["speakers"]["bdl"]["cells"].keys())
    scalar_keys = (
        "take_mel",
        "dur_rel_err",
        "gallery_dist",
        "gallery_axis",
        "rho_lo",
        "rho_mid",
        "rho_high",
        "v_air",
        "u_high",
        "u_high_voicedlow",
        "mid_contrast",
        "hi_contrast",
        "mod_depth",
        "err_rho_mid",
        "err_rho_high",
        "err_v_air",
        "err_midC",
        "err_hiC",
        "buzz_score",
    )
    out = {}
    for sp in prior.READERS:
        ratings = [r["speakers"][sp] for r in rows]
        sp_sum = {}
        for m in modes:
            cell = {}
            for k in scalar_keys:
                vals = [x["cells"][m][k] for x in ratings if x["cells"][m][k] is not None]
                cell[k] = float(np.mean(vals)) if vals else None
            sp_sum[m] = cell
        real_keys = ("rho_lo", "rho_mid", "rho_high", "v_air", "u_high", "u_high_voicedlow", "mid_contrast", "hi_contrast", "mod_depth")
        sp_sum["recorded"] = {
            k: float(np.mean([x["real_bz"][k] for x in ratings if x["real_bz"][k] is not None]))
            for k in real_keys
        }
        out[sp] = sp_sum
    return out


def print_summary(title: str, summary: dict, modes: tuple[str, ...]):
    print(f"\n=== {title} ===")
    for sp in prior.READERS:
        print(f"[{sp.upper()}]")
        rec = summary[sp]["recorded"]
        print(
            f"  recorded                | r_lo={rec['rho_lo']:.3f} r_mid={rec['rho_mid']:.3f} r_hi={rec['rho_high']:.3f} "
            f"v_air={rec['v_air']:+5.1f} u_hi={rec['u_high']:+5.1f} midC={rec['mid_contrast']:+4.2f} mod={rec['mod_depth']:.3f}"
        )
        for m in modes:
            c = summary[sp][m]
            print(
                f"  {m:23s} | mel={c['take_mel']:.3f} dur_e={c['dur_rel_err']:.3f} gal_d={c['gallery_dist']:.3f} | "
                f"r_lo={c['rho_lo']:.3f} r_mid={c['rho_mid']:.3f} r_hi={c['rho_high']:.3f} "
                f"v_air={c['v_air']:+5.1f} midC={c['mid_contrast']:+4.2f} mod={c['mod_depth']:.3f} | "
                f"e_mid={c['err_rho_mid']:.3f} e_hi={c['err_rho_high']:.3f} e_air={c['err_v_air']:.1f} bz={c['buzz_score']:.3f}"
            )


def select_locked_mode(summary: dict) -> dict[str, str]:
    rms = summary["rms"]
    base = rms["prod_base"]
    eligible = []
    for m in SAME_CLOCK_CANDS:
        c = rms[m]
        if (
            c["rho_lo"] >= 0.92
            and c["err_v_air"] <= 4.0
            and c["take_mel"] <= base["take_mel"] + 0.22
            and c["gallery_dist"] <= base["gallery_dist"] + 0.05
        ):
            eligible.append((c["buzz_score"], m))
    assert eligible, "No candidate satisfied RMS dev anti-buzz selection constraints!"
    eligible.sort()
    best_same = eligible[0][1]
    return {
        "locked_same_clock": best_same,
        "locked_with_clock": best_same + "_clock",
        "eligible_ranked": [m for _, m in eligible],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    bundle = pickle.loads((unlock.OUT / "unlock_models_199.pkl").read_bytes())
    studio = prior.PhoneCapture()

    dev_rows = prior.load_json(prior.SAMPLES / "audible_bank_transfer/protocol.json")["rows"]
    _, first, _ = prior.splits()
    anchor = next(r for r in first if r["sentence"] == "b0303")
    unseen_ids = {r["sentence"] for r in prior.load_json(prior.SAMPLES / "voicecue_unseen/protocol.json")["rows"]}
    dev_ids = {r["sentence"] for r in dev_rows}
    assert len(dev_ids) == 20 and not (dev_ids & unseen_ids) and "b0303" not in unseen_ids

    # Mandatory zero-taper exact parity self-test
    synthesize(anchor["text"], "rms", studio=studio)
    chk_zero = synthesize_larynx_v2_tapered(studio.control, pulse_edge_taper=0, **studio.options)
    chk_ref = synthesize_larynx_v2(studio.control, **studio.options)
    parity_diff = float(np.max(np.abs(chk_zero - chk_ref)))
    assert parity_diff == 0.0, f"Zero-taper parity failed: {parity_diff}"
    print(f"Zero-taper exact parity self-test passed (max diff = {parity_diff:.1f})", flush=True)

    modes = (
        "prod_base",
        "clock_bap50",
        "taper64_only",
        "gradA_tap64_keepap",
        "gradC_tap64_keepap",
        "gradC_tap64_ap0",
        "gradA_tap64_keepap_clock",
        "gradC_tap64_keepap_clock",
        "gradC_tap64_ap0_clock",
        "c0",
    )

    centers, _, _ = prior.real_centers()
    label_banks = {s: LabeledBank.load(unlock.sharp.BANK_PATH / f"test_{s}_bank.npz") for s in prior.READERS}
    takes = prior.recordings([anchor, *dev_rows])

    anchor_res = evaluate_sentence(studio, anchor, takes, centers, bundle, label_banks, modes)
    dev_res = []
    for i, r in enumerate(dev_rows):
        res = evaluate_sentence(studio, r, takes, centers, bundle, label_banks, modes)
        dev_res.append(res)
        print(f"dev {i + 1}/20 ({r['sentence']}) done", flush=True)

    dev_sum = summarize_rows(dev_res)
    anchor_sum = summarize_rows([anchor_res])
    print_summary("DEV 20 SENTENCES", dev_sum, modes)
    print_summary("ANCHOR b0303", anchor_sum, modes)

    choice = select_locked_mode(dev_sum)
    locked = dict(
        **choice,
        criterion="Minimum RMS dev buzz_score = err_rho_mid + err_rho_high + 0.02*err_v_air s.t. rho_lo>=0.92, err_v_air<=4.0, take_mel<=prod_base+0.22, gallery_dist<=prod_base+0.05",
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    print("\nSelected locked anti-buzz recipes:", locked, flush=True)

    prior.write_json(OUT / "locked.json", locked)
    prior.write_json(OUT / "results.json", dict(anchor=anchor_res, rows=dev_res))
    prior.write_json(OUT / "summary.json", dict(dev=dev_sum, anchor=anchor_sum))


if __name__ == "__main__":
    main()
