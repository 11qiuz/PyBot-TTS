"""Stage P8 Track 8B: Zero-Transcript, 0.0 MB ML Mandarin Prosody, Intonation & Rhythm Cloning.

Strictly 0.0 MB neural network weights and zero `object`/pickle persistence (`allow_pickle=False`).
Provides:
  - `extract_zh_p8_prosody(wavs, prof)`: extracts a pure-float / `np.ndarray` prosody profile
    (10-quantile F0 CDF, breath-group declination/onset/final contour, F0 agility, and rhythm
    elasticity statistics) directly from raw 24 kHz audio with zero transcript required.
  - `apply_zh_p8_prosody_to_control(ctrl, events, tgt_prosody, *, strength=0.75, clone_f0=True, clone_rate=False)`:
    applies tone-topology-preserving monotonic F0 quantile mapping, bounded phrase-level
    declination / onset lift / final excursion, smooth frame continuity, and optional (`clone_rate`)
    duration elasticity while staying strictly orthogonal to `pitch_shift_st`, `speed`,
    `clone_f0`, `clone_rate`, and `imitation_strength`.
  - `_P8BProsodyPatch`: reusable context manager composable with Track 8A (`_P8ASpectralPatch`)
    and Track 3C (`_P73CGlottalPatch` / `apply_glottal_dynamics_to_ctrl`).
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import replace as dc_replace
import math
from pathlib import Path
from typing import Any, Sequence
from unittest.mock import patch

import numpy as np
from scipy.signal import resample_poly

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.clone.speaking_habit import (
    _CDF_PROBS,
    _DEFAULT_F0_CDF_Q10,
    _LANG_ELASTICITY,
    SpeakingHabitProfile,
    _check_topology_invariants,
    _safe_f0_cdf_q10,
    _safe_float,
    _split_breath_groups,
    extract_speaking_habit,
    habit_from_voice_profile,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl, retime
from exp_20_pybot_larynx.multilingual.schema import (
    PhoneEvent,
    lookup_ipa_info,
    strip_allophone_suffix,
)

_ZH_LIMITS = _LANG_ELASTICITY["zh"]
_DEFAULT_ZH_CDF = np.asarray(_DEFAULT_F0_CDF_Q10, dtype=np.float64)
_PROBS_ARR = np.asarray(_CDF_PROBS, dtype=np.float64)
_LN2_OVER_12 = math.log(2.0) / 12.0


def _to_24k_float64(item: Any, sr: int = SR) -> np.ndarray:
    """Coerce waveform array or audio path into a finite 24 kHz mono float64 array."""
    if isinstance(item, (str, Path)):
        import soundfile as sf

        arr, file_sr = sf.read(str(item), dtype="float64")
        cur_sr = int(file_sr)
    else:
        arr = np.asarray(item, dtype=np.float64)
        cur_sr = int(sr)
    if arr.ndim == 2:
        arr = np.mean(arr, axis=1)
    arr = np.nan_to_num(arr.ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.size == 0:
        return arr
    if cur_sr > 0 and cur_sr != SR:
        g = math.gcd(SR, cur_sr)
        arr = resample_poly(arr, SR // g, cur_sr // g)
    return arr.astype(np.float64, copy=False)


def _center_and_monotone_q10(raw_q10: Any, f0_iqr_st: float = 4.2, f0_skew: float = 0.0, *, min_step: float = 0.05) -> np.ndarray:
    """Validate, center on 50th percentile (0.0 st), and enforce strict monotonicity on 10-quantile F0 knots."""
    q = np.asarray(_safe_f0_cdf_q10(raw_q10, f0_iqr_st, f0_skew), dtype=np.float64).copy()
    q = np.nan_to_num(q, nan=0.0, posinf=14.0, neginf=-14.0)
    for i in range(1, 10):
        if q[i] < q[i - 1] + min_step:
            q[i] = q[i - 1] + min_step
    med_mid = 0.5 * (q[4] + q[5])
    q = q - med_mid
    for i in range(1, 10):
        if q[i] < q[i - 1] + min_step:
            q[i] = q[i - 1] + min_step
    return np.clip(q, -16.0, 16.0)


def _prosody_dict_from_habit(habit: SpeakingHabitProfile, *, prof: Any | None = None) -> dict[str, float | np.ndarray]:
    """Convert a `SpeakingHabitProfile` into a pure-float / `np.ndarray` Stage P8 prosody dict."""
    iqr_st = _safe_float(habit.f0_iqr_st, 4.2, 0.5, 14.0)
    skew = _safe_float(habit.f0_skewness, 0.0, -4.0, 4.0)
    q10 = _center_and_monotone_q10(habit.f0_cdf_q10_st, iqr_st, skew, min_step=0.05)

    prof_std_st = 0.0
    if prof is not None:
        raw_log_std = _safe_float(getattr(prof, "f0_log_std", 0.0), 0.0, 0.0, 2.0)
        if raw_log_std > 1e-4:
            prof_std_st = raw_log_std * 12.0 / math.log(2.0)
    q_std_st = float(np.std(q10)) * 1.04
    f0_std_st = _safe_float(prof_std_st if prof_std_st > 0.4 else max(q_std_st, iqr_st / 1.349), 3.0, 0.4, 10.0)

    f0_med_hz = _safe_float(habit.f0_median_hz, 200.0, 55.0, 480.0)
    if prof is not None:
        p_f0 = _safe_float(getattr(prof, "f0_median_hz", 0.0), 0.0, 0.0, 520.0)
        if 55.0 <= p_f0 <= 480.0 and habit.total_voiced_s < 0.05:
            f0_med_hz = p_f0

    return {
        "version": 1.0,
        "n_clips": float(max(0, int(habit.n_clips))),
        "total_voiced_s": _safe_float(habit.total_voiced_s, 0.0, 0.0, 1e6),
        "f0_median_hz": f0_med_hz,
        "f0_iqr_st": iqr_st,
        "f0_std_st": f0_std_st,
        "f0_skewness": skew,
        "f0_kurtosis": _safe_float(habit.f0_kurtosis, 0.0, -2.5, 10.0),
        "f0_cdf_q10_st": q10,
        "df0_dt_p50_st_per_s": _safe_float(habit.df0_dt_p50_st_per_s, 8.0, 0.5, 120.0),
        "df0_dt_p90_st_per_s": _safe_float(habit.df0_dt_p90_st_per_s, 26.0, 1.0, 250.0),
        "phrase_declin_st_per_s": _safe_float(habit.phrase_declin_st_per_s, -1.2, -8.0, 4.0),
        "onset_lift_st": _safe_float(habit.onset_lift_st, 0.6, -6.0, 6.0),
        "final_offset_st": _safe_float(habit.final_offset_st, -1.2, -6.0, 6.0),
        "onset_f0_slope_st_per_s": _safe_float(habit.onset_f0_slope_st_per_s, 0.0, -25.0, 25.0),
        "final_f0_slope_st_per_s": _safe_float(habit.final_f0_slope_st_per_s, -3.0, -30.0, 20.0),
        "syllables_per_sec": _safe_float(habit.syllables_per_sec, 4.3, 1.5, 9.0),
        "pause_ratio": _safe_float(habit.pause_ratio, 0.08, 0.0, 0.65),
        "pause_ms_p50": _safe_float(habit.pause_ms_p50, 180.0, 40.0, 2500.0),
        "pause_ms_p90": _safe_float(habit.pause_ms_p90, 360.0, 40.0, 4000.0),
        "voiced_run_ms_p50": _safe_float(habit.voiced_run_ms_p50, 210.0, 15.0, 4000.0),
        "unvoiced_run_ms_p50": _safe_float(habit.unvoiced_run_ms_p50, 75.0, 10.0, 800.0),
        "sonorant_obstruent_dur_ratio": _safe_float(habit.sonorant_obstruent_dur_ratio, 2.6, 0.8, 7.0),
        "phrase_final_lengthening_ratio": _safe_float(habit.phrase_final_lengthening_ratio, 1.25, 0.85, 2.20),
        "syllable_npvi": _safe_float(habit.syllable_npvi, 45.0, 10.0, 95.0),
        "syllable_loudness_range_db": _safe_float(habit.syllable_loudness_range_db, 7.5, 1.5, 22.0),
        "voiced_unvoiced_contrast_db": _safe_float(habit.voiced_unvoiced_contrast_db, 10.0, 0.0, 28.0),
        "glottal_openness_rd_proxy": _safe_float(habit.glottal_openness_rd_proxy, 1.0, 0.55, 1.85),
    }


def zh_p8_prosody_from_profile(prof: Any | None) -> dict[str, float | np.ndarray]:
    """Derive zero-ML Stage P8 prosody dictionary solely from a `VoiceCloneProfile`."""
    habit = habit_from_voice_profile(prof)
    return _prosody_dict_from_habit(habit, prof=prof)


def extract_zh_p8_prosody(
    wavs: Sequence[np.ndarray | Path | str] | None,
    prof: Any | None = None,
) -> dict[str, float | np.ndarray]:
    """Extract zero-transcript, pure-float/`np.ndarray` speaker prosody profile (`allow_pickle=False` safe)."""
    wave_list: list[np.ndarray] = []
    if wavs is not None:
        for w in wavs:
            arr = _to_24k_float64(w, sr=SR)
            if arr.size >= int(0.045 * SR):
                wave_list.append(arr)

    if wave_list:
        habit = extract_speaking_habit(wave_list, sr=SR)
        if habit.n_clips > 0 and habit.total_voiced_s >= 0.05:
            return _prosody_dict_from_habit(habit, prof=prof)

    return zh_p8_prosody_from_profile(prof)


def _coerce_tgt_prosody(tgt_prosody: Any) -> dict[str, float | np.ndarray] | None:
    """Normalize dict or `SpeakingHabitProfile` into a Stage P8 prosody dict."""
    if tgt_prosody is None:
        return None
    if isinstance(tgt_prosody, SpeakingHabitProfile):
        return _prosody_dict_from_habit(tgt_prosody)
    if isinstance(tgt_prosody, dict):
        if "f0_cdf_q10_st" in tgt_prosody and "phrase_declin_st_per_s" in tgt_prosody:
            return tgt_prosody
        if "p8_prosody" in tgt_prosody and isinstance(tgt_prosody["p8_prosody"], dict):
            return tgt_prosody["p8_prosody"]
        if any(str(k).startswith("p8p_") for k in tgt_prosody):
            return {str(k)[4:]: v for k, v in tgt_prosody.items() if str(k).startswith("p8p_")}
        # Accept partial dict by merging with SpeakingHabitProfile defaults
        habit = SpeakingHabitProfile.from_dict(tgt_prosody)
        return _prosody_dict_from_habit(habit)
    return None


def _build_bounded_monotone_knots(
    src_q: np.ndarray,
    tgt_q: np.ndarray,
    *,
    slope_min: float = 0.65,
    slope_max: float = 1.48,
) -> np.ndarray:
    """Rebuild target Q10 knots from `src_q` with bounded local slopes so tones cannot collapse or invert."""
    out = np.zeros(10, dtype=np.float64)
    # Anchor the 45th..55th percentile midpoint near 0.0 st while honoring target asymmetry
    src_mid_step = max(0.08, float(src_q[5] - src_q[4]))
    tgt_mid_step = float(tgt_q[5] - tgt_q[4])
    mid_slope = float(np.clip(tgt_mid_step / src_mid_step, slope_min, slope_max))
    half_mid = 0.5 * mid_slope * src_mid_step
    out[4] = -half_mid
    out[5] = +half_mid

    for i in range(4, 0, -1):
        dx = max(0.08, float(src_q[i] - src_q[i - 1]))
        dy = float(tgt_q[i] - tgt_q[i - 1])
        sl = float(np.clip(dy / dx, slope_min, slope_max))
        out[i - 1] = out[i] - sl * dx

    for i in range(5, 9):
        dx = max(0.08, float(src_q[i + 1] - src_q[i]))
        dy = float(tgt_q[i + 1] - tgt_q[i])
        sl = float(np.clip(dy / dx, slope_min, slope_max))
        out[i + 1] = out[i] + sl * dx

    return out


def _apply_monotonic_q10_map(orig_st: np.ndarray, src_q: np.ndarray, tgt_q_bounded: np.ndarray) -> np.ndarray:
    """Evaluate monotonic piecewise-linear quantile map with bounded tail slopes."""
    mapped = np.interp(orig_st, src_q, tgt_q_bounded)
    lo_slope = float(np.clip((tgt_q_bounded[1] - tgt_q_bounded[0]) / max(0.08, src_q[1] - src_q[0]), 0.74, 1.48))
    hi_slope = float(np.clip((tgt_q_bounded[-1] - tgt_q_bounded[-2]) / max(0.08, src_q[-1] - src_q[-2]), 0.74, 1.48))
    m_lo = orig_st < src_q[0]
    if np.any(m_lo):
        mapped[m_lo] = tgt_q_bounded[0] + lo_slope * (orig_st[m_lo] - src_q[0])
    m_hi = orig_st > src_q[-1]
    if np.any(m_hi):
        mapped[m_hi] = tgt_q_bounded[-1] + hi_slope * (orig_st[m_hi] - src_q[-1])
    return mapped


def _measure_group_prosody(orig_st: np.ndarray, v_idx: np.ndarray, dt_s: float) -> tuple[float, float, float, float, float]:
    """Measure current breath group's (declin_st_s, onset_lift_st, final_offset_st, onset_slope, final_slope)."""
    n = len(orig_st)
    t_s = (v_idx - int(v_idx[0])).astype(np.float64) * dt_s
    t_dur = max(dt_s, float(t_s[-1]))
    bg_med = float(np.median(orig_st))

    declin = 0.0
    if n >= 12 and t_dur >= 0.25:
        tc = t_s - float(np.mean(t_s))
        denom = float(np.sum(tc * tc))
        if denom > 1e-4:
            declin = float(np.sum(tc * (orig_st - float(np.mean(orig_st)))) / denom)

    k_edge = max(3, min(24, n // 5))
    onset_lift = float(np.median(orig_st[:k_edge]) - bg_med)
    final_off = float(np.median(orig_st[-k_edge:]) - bg_med)

    on_fr = min(n, max(4, min(36, n // 3)))
    t_on = (v_idx[:on_fr] - int(v_idx[0])).astype(np.float64) * dt_s
    t_on_c = t_on - float(np.mean(t_on))
    denom_on = float(np.sum(t_on_c * t_on_c))
    onset_sl = float(np.sum(t_on_c * (orig_st[:on_fr] - float(np.mean(orig_st[:on_fr])))) / denom_on) if denom_on > 1e-5 else 0.0

    fn_fr = min(n, max(4, min(44, n // 3)))
    t_fn = (v_idx[-fn_fr:] - int(v_idx[-fn_fr])).astype(np.float64) * dt_s
    t_fn_c = t_fn - float(np.mean(t_fn))
    denom_fn = float(np.sum(t_fn_c * t_fn_c))
    final_sl = float(np.sum(t_fn_c * (orig_st[-fn_fr:] - float(np.mean(orig_st[-fn_fr:]))) ) / denom_fn) if denom_fn > 1e-5 else 0.0

    return declin, onset_lift, final_off, onset_sl, final_sl


def _check_zh_tone_topology(
    orig_f0: np.ndarray,
    cand_f0: np.ndarray,
    voiced: np.ndarray,
    events: Sequence[PhoneEvent] | None,
) -> bool:
    """Verify both intra-syllable tone contours and adjacent Mandarin vowel tone height contrast."""
    if not events:
        return True
    if not _check_topology_invariants("zh", orig_f0, cand_f0, voiced, events):
        return False

    n_fr = len(orig_f0)
    vow_meds: list[tuple[int, float, float]] = []
    for ev in events:
        if ev.is_pause or not ev.is_vowel:
            continue
        a = max(0, min(n_fr, int(ev.start_fr)))
        b = max(a, min(n_fr, int(ev.end_fr)))
        vm = voiced[a:b] & (orig_f0[a:b] > 40.0) & (cand_f0[a:b] > 40.0)
        if int(np.count_nonzero(vm)) >= 2:
            m_o = float(np.median(12.0 * np.log2(orig_f0[a:b][vm] / 200.0)))
            m_n = float(np.median(12.0 * np.log2(cand_f0[a:b][vm] / 200.0)))
            vow_meds.append((int(ev.prosody_tag), m_o, m_n))

    for (t0, o0, n0), (t1, o1, n1) in zip(vow_meds, vow_meds[1:]):
        if t0 != t1 and abs(o0 - o1) >= 0.75:
            d_o = o0 - o1
            d_n = n0 - n1
            if d_o * d_n <= 0.0 or abs(d_n) < 0.55 * abs(d_o):
                return False
    return True


def _smooth_and_stabilize_f0_runs(
    orig_f0: np.ndarray,
    cand_f0: np.ndarray,
    voiced: np.ndarray,
    *,
    tgt_df0_p90: float,
    strength: float,
    dt_s: float,
) -> np.ndarray:
    """Apply gentle agility-matched smoothing and frame-step continuity clamping on voiced runs."""
    out_f0 = cand_f0.copy()
    v_int = voiced.astype(np.int8)
    dv = np.diff(np.pad(v_int, (1, 1)))
    starts = np.flatnonzero(dv == 1)
    ends = np.flatnonzero(dv == -1)
    k_hann = np.hanning(7)[1:-1]  # 5-tap smooth window
    k_hann /= np.sum(k_hann)

    # Measure current p90 F0 velocity across all voiced runs
    slopes: list[np.ndarray] = []
    for s_i, e_i in zip(starts, ends):
        if (e_i - s_i) >= 4:
            df = np.abs(np.diff(12.0 * np.log2(np.maximum(40.0, out_f0[s_i:e_i])))) / dt_s
            df = df[df <= 240.0]
            if df.size > 0:
                slopes.append(df)
    cur_p90 = float(np.percentile(np.concatenate(slopes), 90.0)) if slopes else tgt_df0_p90

    w_sm = 0.0
    if cur_p90 > 5.0 and tgt_df0_p90 < 48.0 and tgt_df0_p90 < 0.85 * cur_p90:
        w_sm = float(np.clip(strength * 0.30 * (1.0 - tgt_df0_p90 / cur_p90), 0.0, 0.24))

    for s_i, e_i in zip(starts, ends):
        rlen = int(e_i - s_i)
        if rlen < 4:
            continue
        seg_st = 12.0 * np.log2(np.maximum(40.0, out_f0[s_i:e_i]))
        orig_seg_st = 12.0 * np.log2(np.maximum(40.0, orig_f0[s_i:e_i]))

        if w_sm > 1e-4 and rlen >= 7:
            pad_seg = np.pad(seg_st, (2, 2), mode="edge")
            sm_seg = np.convolve(pad_seg, k_hann, mode="valid")
            # Anchor endpoints so syllable boundaries never drift discontinuously
            sm_seg[0] = seg_st[0]
            sm_seg[-1] = seg_st[-1]
            seg_st = (1.0 - w_sm) * seg_st + w_sm * sm_seg

        # Frame-to-frame jump guard: never introduce steps much larger than source contour's natural steps
        orig_max_step = float(np.max(np.abs(np.diff(orig_seg_st)))) if rlen >= 2 else 0.6
        max_step = max(0.85, 1.15 * orig_max_step + 0.12)
        for k in range(1, rlen):
            diff_k = seg_st[k] - seg_st[k - 1]
            if abs(diff_k) > max_step:
                seg_st[k] = seg_st[k - 1] + math.copysign(max_step, diff_k)

        out_f0[s_i:e_i] = np.clip(np.exp2(seg_st / 12.0), 55.0, 520.0)

    return out_f0


def _measure_ctrl_rhythm(
    ctrl: LarynxControl,
    events: Sequence[PhoneEvent] | None,
) -> dict[str, float]:
    """Estimate current syllable rate, pause ratio, sonorant/obstruent ratio, and final lengthening."""
    n_fr = len(ctrl.f0_hz)
    dt_s = float(max(1, int(ctrl.hop))) / float(max(1, int(ctrl.sr)))
    voi = np.asarray(ctrl.voiced, dtype=bool)
    active = voi | (np.max(ctrl.log_env, axis=1) > -13.5)
    act_idx = np.flatnonzero(active)
    if act_idx.size >= 4:
        a0, a1 = int(act_idx[0]), int(act_idx[-1]) + 1
        pause_fr = int(np.count_nonzero(~active[a0:a1]))
        pause_ratio = float(np.clip(pause_fr / max(1, a1 - a0), 0.0, 0.65))
        active_s = max(0.05, float(np.count_nonzero(active[a0:a1])) * dt_s)
    else:
        pause_ratio = 0.08
        active_s = max(0.05, n_fr * dt_s)

    if not events:
        return {"syl_rate": 4.3, "pause_ratio": pause_ratio, "so_ratio": 2.6, "fl_ratio": 1.25}

    son_durs: list[int] = []
    obs_durs: list[int] = []
    fin_durs: list[int] = []
    med_durs: list[int] = []
    n_syl = 0
    seen_words: set[str] = set()

    ev_list = list(events)
    for idx_e, ev in enumerate(ev_list):
        if ev.is_pause:
            continue
        dur_fr = max(1, int(ev.end_fr) - int(ev.start_fr))
        wid = str(getattr(ev, "word_id", "") or "")
        if wid:
            if wid not in seen_words:
                seen_words.add(wid)
                n_syl += 1
        elif ev.is_vowel:
            n_syl += 1

        info = lookup_ipa_info(strip_allophone_suffix(ev.ipa))
        is_son = bool(ev.is_vowel or info.manner in ("vowel", "diphthong", "glide", "liquid", "nasal", "tap"))
        if is_son:
            son_durs.append(dur_fr)
            is_fin = bool(ev.is_phrase_final) or (idx_e + 1 < len(ev_list) and ev_list[idx_e + 1].is_pause)
            if is_fin:
                fin_durs.append(dur_fr)
            else:
                med_durs.append(dur_fr)
        else:
            obs_durs.append(dur_fr)

    syl_rate = float(np.clip(n_syl / active_s, 1.5, 9.0)) if n_syl >= 2 else 4.3
    so_ratio = (
        float(np.clip(float(np.median(son_durs)) / max(1.0, float(np.median(obs_durs))), 0.8, 7.0))
        if (son_durs and obs_durs)
        else 2.6
    )
    fl_ratio = (
        float(np.clip(float(np.median(fin_durs)) / max(1.0, float(np.median(med_durs))), 0.85, 2.20))
        if (fin_durs and med_durs)
        else 1.25
    )
    return {
        "syl_rate": syl_rate,
        "pause_ratio": pause_ratio,
        "so_ratio": so_ratio,
        "fl_ratio": fl_ratio,
    }


def _retime_control_by_prosody(
    ctrl: LarynxControl,
    events: Sequence[PhoneEvent] | None,
    tgt_prosody: dict[str, Any],
    *,
    strength: float,
    apply_global_rate: bool,
) -> tuple[LarynxControl, list[PhoneEvent] | None, dict[str, Any]]:
    """Apply Mandarin-safe rhythm/duration elasticity to `ctrl` via `synth.retime`."""
    n_fr = len(ctrl.f0_hz)
    if n_fr < 4 or not events:
        return ctrl, list(events) if events is not None else None, {"rhythm_applied": False}

    cur_r = _measure_ctrl_rhythm(ctrl, events)
    sp_lo, sp_hi = _ZH_LIMITS["speed"]  # type: ignore[misc]
    pa_lo, pa_hi = _ZH_LIMITS["pause"]  # type: ignore[misc]

    if apply_global_rate:
        tgt_sps = _safe_float(tgt_prosody.get("syllables_per_sec", cur_r["syl_rate"]), cur_r["syl_rate"], 1.5, 9.0)
        raw_sp = tgt_sps / max(1.5, cur_r["syl_rate"])
        speed_scale = float(np.clip(1.0 + strength * (raw_sp - 1.0), sp_lo, sp_hi))
        base_dur_scale = 1.0 / max(0.5, speed_scale)

        tgt_pr = _safe_float(tgt_prosody.get("pause_ratio", cur_r["pause_ratio"]), cur_r["pause_ratio"], 0.0, 0.65)
        raw_pr = (tgt_pr + 0.04) / max(0.04, cur_r["pause_ratio"] + 0.04)
        pause_scale = float(np.clip(1.0 + 0.55 * strength * (raw_pr - 1.0), pa_lo, pa_hi))
    else:
        speed_scale = 1.0
        base_dur_scale = 1.0
        pause_scale = 1.0

    tgt_so = _safe_float(tgt_prosody.get("sonorant_obstruent_dur_ratio", cur_r["so_ratio"]), cur_r["so_ratio"], 0.8, 7.0)
    so_scale = float(np.clip(1.0 + 0.40 * strength * (tgt_so / max(0.8, cur_r["so_ratio"]) - 1.0), 0.84, 1.22))

    tgt_fl = _safe_float(tgt_prosody.get("phrase_final_lengthening_ratio", cur_r["fl_ratio"]), cur_r["fl_ratio"], 0.85, 2.20)
    fl_scale = float(np.clip(1.0 + 0.55 * strength * (tgt_fl / max(0.85, cur_r["fl_ratio"]) - 1.0), 0.88, 1.32))

    tgt_npvi = _safe_float(tgt_prosody.get("syllable_npvi", 45.0), 45.0, 10.0, 95.0)
    npvi_delta = float(np.clip((tgt_npvi - 45.0) / 50.0, -0.30, 0.30))

    ev_list = list(events)
    seg_ranges: list[tuple[int, int, int, PhoneEvent | None]] = []
    prev_end = 0
    for idx_e, ev in enumerate(ev_list):
        sa = max(0, min(n_fr, int(ev.start_fr)))
        sb = max(sa, min(n_fr, int(ev.end_fr)))
        if sb <= sa:
            continue
        if sa > prev_end:
            seg_ranges.append((prev_end, sa, sa - prev_end, None))
        orig_len = sb - sa
        if ev.is_pause:
            new_len = max(2, int(round(orig_len * pause_scale))) if orig_len >= 4 else orig_len
        else:
            info = lookup_ipa_info(strip_allophone_suffix(ev.ipa))
            is_son = bool(ev.is_vowel or info.manner in ("vowel", "diphthong", "glide", "liquid", "nasal", "tap"))
            sc = base_dur_scale * ((so_scale ** 0.5) if is_son else (so_scale ** (-0.5)))
            is_fin = bool(ev.is_phrase_final) or (idx_e + 1 < len(ev_list) and ev_list[idx_e + 1].is_pause and is_son)
            if is_fin:
                sc *= fl_scale
            if ev.prosody_tag >= 2 and ev.is_vowel:
                sc *= 1.0 + 0.08 * strength * npvi_delta
            elif ev.is_func_word:
                sc *= 1.0 - 0.06 * strength * npvi_delta
            sc = float(np.clip(sc, 0.74, 1.44))
            min_len = 3 if orig_len >= 3 else orig_len
            new_len = max(min_len, int(round(orig_len * sc)))
        seg_ranges.append((sa, sb, new_len, ev))
        prev_end = sb
    if prev_end < n_fr:
        seg_ranges.append((prev_end, n_fr, n_fr - prev_end, None))

    if not seg_ranges:
        return ctrl, ev_list, {"rhythm_applied": False}

    pos_parts: list[np.ndarray] = []
    out_events: list[PhoneEvent] = []
    cursor = 0
    frame_ms = 1000.0 * float(max(1, int(ctrl.hop))) / float(max(1, int(ctrl.sr)))
    for sa, sb, new_len, ev in seg_ranges:
        if new_len <= 0:
            continue
        if new_len == 1:
            pos_parts.append(np.array([float(sa)], dtype=np.float64))
        else:
            pos_parts.append(np.linspace(float(sa), float(max(sa, sb - 1)), new_len, dtype=np.float64))
        if ev is not None:
            out_events.append(dc_replace(ev, start_fr=cursor, end_fr=cursor + new_len))
        cursor += new_len

    for idx_e, ev in enumerate(out_events):
        if ev.is_pause:
            continue
        p_prev = float(ev.pause_prev_ms)
        p_after = float(ev.pause_after_ms)
        if idx_e > 0 and out_events[idx_e - 1].is_pause:
            p_prev = float(out_events[idx_e - 1].end_fr - out_events[idx_e - 1].start_fr) * frame_ms
        if idx_e + 1 < len(out_events) and out_events[idx_e + 1].is_pause:
            p_after = float(out_events[idx_e + 1].end_fr - out_events[idx_e + 1].start_fr) * frame_ms
        out_events[idx_e] = dc_replace(ev, pause_prev_ms=p_prev, pause_after_ms=p_after)

    positions = np.clip(np.concatenate(pos_parts), 0.0, float(n_fr - 1))
    retimed = retime(ctrl, positions, sample_count=len(positions) * int(ctrl.hop))
    return retimed, out_events, {
        "rhythm_applied": True,
        "speed_scale": round(speed_scale, 4),
        "pause_scale": round(pause_scale, 4),
        "so_scale": round(so_scale, 4),
        "fl_scale": round(fl_scale, 4),
        "orig_frames": int(n_fr),
        "new_frames": int(len(retimed.f0_hz)),
    }


def apply_zh_p8_prosody_to_control(
    ctrl: LarynxControl,
    events: Sequence[PhoneEvent] | None,
    tgt_prosody: dict[str, Any] | SpeakingHabitProfile | None,
    *,
    strength: float = 0.75,
    clone_f0: bool = True,
    clone_rate: bool = False,
    apply_global_rate: bool = True,
) -> tuple[LarynxControl, dict[str, Any]]:
    """Apply tone-safe monotonic F0 quantile mapping, phrase intonation contour & optional rhythm transfer.

    Strictly orthogonal to:
      - `pitch_shift_st`: preserves utterance voiced median F0 identically.
      - `speed` & `clone_rate`: leaves frame count/timing untouched when `clone_rate=False`.
      - `clone_f0`: leaves `f0_hz` and `voiced` untouched when `clone_f0=False`.
      - `imitation_strength`: identity no-op at `strength <= 1e-4`; monotonic scaling in `[0, 1]`.
    """
    out = ctrl.copy()
    s = float(np.clip(_safe_float(strength, 0.75, 0.0, 1.0), 0.0, 1.0))
    tgt = _coerce_tgt_prosody(tgt_prosody)
    n_fr = len(out.f0_hz)

    if s <= 1e-4 or tgt is None or n_fr == 0 or ((not clone_f0) and (not clone_rate)):
        return out, {
            "applied": False,
            "strength": round(s, 4),
            "clone_f0": bool(clone_f0),
            "clone_rate": bool(clone_rate),
            "guardrail_clamped": False,
            "events": list(events) if events is not None else None,
        }

    meta: dict[str, Any] = {
        "applied": False,
        "strength": round(s, 4),
        "clone_f0": bool(clone_f0),
        "clone_rate": bool(clone_rate),
        "guardrail_clamped": False,
        "f0_applied": False,
        "rhythm_applied": False,
        "events": list(events) if events is not None else None,
    }

    if clone_f0:
        orig_f0 = np.nan_to_num(np.asarray(out.f0_hz, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        voi = np.asarray(out.voiced, dtype=bool) & (orig_f0 > 40.0)
        n_v = int(np.count_nonzero(voi))
        if n_v >= 6:
            utt_med_hz = float(np.median(orig_f0[voi]))
            utt_orig_st = 12.0 * np.log2(orig_f0[voi] / max(45.0, utt_med_hz))

            emp_q = np.percentile(utt_orig_st, _PROBS_ARR)
            w_emp = float(n_v) / float(n_v + 32.0)
            src_q_raw = w_emp * emp_q + (1.0 - w_emp) * _DEFAULT_ZH_CDF
            src_q = _center_and_monotone_q10(src_q_raw, min_step=0.08)

            tgt_iqr = _safe_float(tgt.get("f0_iqr_st", 4.2), 4.2, 0.5, 14.0)
            tgt_skew = _safe_float(tgt.get("f0_skewness", 0.0), 0.0, -4.0, 4.0)
            tgt_q = _center_and_monotone_q10(tgt.get("f0_cdf_q10_st"), tgt_iqr, tgt_skew, min_step=0.05)
            tgt_q_bounded = _build_bounded_monotone_knots(src_q, tgt_q, slope_min=0.74, slope_max=1.48)

            src_iqr_est = float(np.interp(75.0, _PROBS_ARR, src_q) - np.interp(25.0, _PROBS_ARR, src_q))
            iqr_diff = abs(tgt_iqr - src_iqr_est)
            # Narrow-IQR or closely matched targets need gentler quantile warping to avoid intelligibility loss.
            s_q_base = s * (0.78 if (tgt_iqr < 3.4 or iqr_diff < 1.0) else 1.0)

            dc_lo, dc_hi = _ZH_LIMITS["declin_delta"]  # type: ignore[misc]
            macro_cap = min(0.28, float(_ZH_LIMITS["macro_cap_st"]))

            tgt_declin = _safe_float(tgt.get("phrase_declin_st_per_s", -1.2), -1.2, -8.0, 4.0)
            tgt_df0_p90 = _safe_float(tgt.get("df0_dt_p90_st_per_s", 26.0), 26.0, 1.0, 250.0)

            dt_s = float(max(1, int(out.hop))) / float(max(1, int(out.sr)))
            groups = _split_breath_groups(voi, orig_f0, events)
            if not groups:
                v_all_idx = np.flatnonzero(voi)
                groups = [(int(v_all_idx[0]), int(v_all_idx[-1]) + 1)]

            new_f0 = orig_f0.copy()
            clamped = False

            # Anchor gentle declination delta against canonical Mandarin baseline; keep phrase onset/final
            # edge shifts disabled so initial consonants and boundary tones are never distorted.
            d_dec_global = 0.18 * float(np.clip(tgt_declin - (-1.2), max(-0.80, dc_lo), min(0.80, dc_hi)))
            d_on_global = 0.0
            d_fn_global = 0.0

            for ga, gb in groups:
                v_idx = ga + np.flatnonzero(voi[ga:gb])
                if v_idx.size < 4:
                    continue
                f0_g = orig_f0[v_idx]

                # Quantile map in utterance-centered coordinates so inter-phrase & intra-phrase range match target CDF
                utt_g_st = 12.0 * np.log2(f0_g / max(45.0, utt_med_hz))
                mapped_utt_st = _apply_monotonic_q10_map(utt_g_st, src_q, tgt_q_bounded)

                t_rel = (v_idx - int(v_idx[0])).astype(np.float64) * dt_s
                t_dur = max(dt_s, float(t_rel[-1]))
                len_wt = float(np.clip(t_dur / 0.50, 0.0, 1.0))

                macro_raw = (
                    d_dec_global * (t_rel - 0.5 * t_dur)
                    + d_on_global * np.exp(-t_rel / 0.16)
                    + d_fn_global * np.exp(-(t_dur - t_rel) / 0.16)
                ) * len_wt
                macro_raw = np.clip(macro_raw - float(np.median(macro_raw)), -macro_cap, macro_cap)

                cand_f0 = new_f0.copy()
                ev_sub = (
                    [e for e in events if (not e.is_pause) and int(e.end_fr) > ga and int(e.start_fr) < gb]
                    if events is not None
                    else None
                )
                for scale_g in (1.0, 0.65, 0.35, 0.15, 0.0):
                    s_eff = s_q_base * scale_g
                    st_new = (1.0 - s_eff) * utt_g_st + s_eff * mapped_utt_st + s_eff * macro_raw
                    cand_f0[v_idx] = np.clip(utt_med_hz * np.exp2(st_new / 12.0), 55.0, 520.0)
                    if ev_sub is None or _check_zh_tone_topology(orig_f0, cand_f0, voi, ev_sub):
                        if scale_g < 1.0:
                            clamped = True
                        break
                new_f0[v_idx] = cand_f0[v_idx]

            new_f0 = _smooth_and_stabilize_f0_runs(
                orig_f0,
                new_f0,
                voi,
                tgt_df0_p90=tgt_df0_p90,
                strength=s,
                dt_s=dt_s,
            )

            # Final tone check after smoothing; fall back cleanly if smoothing ever touched a sensitive tone
            if events is not None and not _check_zh_tone_topology(orig_f0, new_f0, voi, events):
                new_f0 = np.where(voi, new_f0, 0.0)
                for ga, gb in groups:
                    v_idx = ga + np.flatnonzero(voi[ga:gb])
                    if v_idx.size >= 4:
                        ev_sub = [e for e in events if (not e.is_pause) and int(e.end_fr) > ga and int(e.start_fr) < gb]
                        if ev_sub and not _check_zh_tone_topology(orig_f0, new_f0, voi, ev_sub):
                            new_f0[v_idx] = 0.5 * orig_f0[v_idx] + 0.5 * new_f0[v_idx]
                            clamped = True

            # Preserve utterance voiced median F0 strictly (orthogonal to `pitch_shift_st`)
            cur_med_hz = float(np.median(new_f0[voi]))
            if cur_med_hz > 40.0 and utt_med_hz > 40.0:
                med_corr = utt_med_hz / cur_med_hz
                new_f0[voi] = np.clip(new_f0[voi] * med_corr, 55.0, 520.0)

            new_f0[~voi] = 0.0
            out.f0_hz = new_f0
            meta["applied"] = True
            meta["f0_applied"] = True
            meta["guardrail_clamped"] = clamped
            meta["f0_med_hz"] = round(float(np.median(out.f0_hz[voi])), 3)
            meta["f0_iqr_out_st"] = round(
                float(np.percentile(12.0 * np.log2(out.f0_hz[voi]), 75.0) - np.percentile(12.0 * np.log2(out.f0_hz[voi]), 25.0)),
                4,
            )

    if clone_rate:
        out, retimed_events, r_meta = _retime_control_by_prosody(
            out,
            events,
            tgt,
            strength=s,
            apply_global_rate=apply_global_rate,
        )
        meta.update(r_meta)
        meta["events"] = retimed_events
        if r_meta.get("rhythm_applied"):
            meta["applied"] = True

    return out, meta


class _P8BProsodyPatch:
    """Reusable context manager applying Stage P8 Track 8B prosody & rhythm cloning.

    Composes cleanly with Track 8A (`_P8ASpectralPatch`) regardless of `ExitStack` entry order:
      - In `use_zh_p7=True` production runs, hooks `zh_p7_runtime.apply_glottal_dynamics_to_ctrl`
        (running after Track 8A spectral conversion and before Track 3C boundary/loudness polish).
      - In `use_zh_p7=False` fallback runs, hooks `xling_profile.apply_xling_clone_to_control`.
      - Tracks `clone_rate`, `clone_strength`, and `zh_p7_preset` across `synthesize_multilingual_native`.
    """

    def __init__(
        self,
        tgt_prosody: dict[str, Any] | None = None,
        *,
        strength: float = 0.75,
        strength_scale: float | None = None,
        clone_rate_override: bool | None = None,
        apply_global_rate: bool = False,
    ) -> None:
        self.tgt_prosody = tgt_prosody
        self.strength = float(np.clip(strength, 0.0, 1.0))
        self.strength_scale = None if strength_scale is None else float(np.clip(strength_scale, 0.0, 1.5))
        self.clone_rate_override = clone_rate_override
        self.apply_global_rate = bool(apply_global_rate)
        self._stack: ExitStack | None = None
        self._call_state: dict[str, Any] = {}

    def _resolve_prosody(self, tgt_prof: Any | None) -> dict[str, Any] | None:
        if isinstance(self.tgt_prosody, dict):
            if "f0_cdf_q10_st" in self.tgt_prosody and "phrase_declin_st_per_s" in self.tgt_prosody:
                return self.tgt_prosody
            pid = str(getattr(tgt_prof, "profile_id", "") or "")
            if pid and isinstance(self.tgt_prosody.get(pid), dict):
                return self.tgt_prosody[pid]
        if tgt_prof is not None:
            p7_data = getattr(tgt_prof, "p7_data", None)
            if isinstance(p7_data, dict):
                if isinstance(p7_data.get("p8_prosody"), dict):
                    return p7_data["p8_prosody"]
                if any(str(k).startswith("p8p_") for k in p7_data):
                    return {str(k)[4:]: v for k, v in p7_data.items() if str(k).startswith("p8p_")}
            return zh_p8_prosody_from_profile(tgt_prof)
        return None

    @staticmethod
    def _is_pure_zh_events(events: Sequence[PhoneEvent] | None) -> bool:
        if not events:
            return False
        non_pause = [e for e in events if not getattr(e, "is_pause", False)]
        return bool(non_pause) and all(str(getattr(e, "lang", "")).strip().lower() == "zh" for e in non_pause)

    def _eff_strength(self, raw_strength: float) -> float:
        rs = float(np.clip(raw_strength, 0.0, 1.0))
        if rs <= 1e-4:
            return 0.0
        if self.strength_scale is not None:
            return float(np.clip(rs * self.strength_scale, 0.0, 1.0))
        return float(np.clip((rs / 0.90) * self.strength, 0.0, 1.0))

    def __enter__(self) -> _P8BProsodyPatch:
        from exp_20_pybot_larynx.clone import xling_profile as _xp
        from exp_20_pybot_larynx.clone import zh_p7_runtime as _rt
        from exp_20_pybot_larynx.multilingual import renderer as _mr

        real_synth = _mr.synthesize_multilingual_native
        real_build_utt = _mr.build_multilingual_native_utterance
        real_xling = _xp.apply_xling_clone_to_control
        real_glottal = _rt.apply_glottal_dynamics_to_ctrl
        owner = self

        def _wrapped_synth(*args: Any, **kwargs: Any):
            params = kwargs.get("params")
            cr = kwargs.get("clone_rate")
            if cr is None and params is not None:
                cr = bool(getattr(params, "clone_rate", False))
            preset = kwargs.get("zh_p7_preset")
            if preset is None and params is not None and hasattr(params, "zh_p7_preset"):
                preset = getattr(params, "zh_p7_preset")
            prev_state = dict(owner._call_state)
            owner._call_state = {
                "in_synth": True,
                "clone_rate": bool(cr) if cr is not None else False,
                "zh_p7_preset": str(preset).strip().lower() if preset is not None else None,
                "clone_strength": float(kwargs.get("clone_strength", 0.90)),
                "tgt_prof": kwargs.get("target_profile"),
                "pre_spectral_f0": None,
                "applied_in_xling": False,
            }
            try:
                return real_synth(*args, **kwargs)
            finally:
                owner._call_state = prev_state

        def _wrapped_build_utt(*args: Any, **kwargs: Any):
            st = owner._call_state
            cr = kwargs.get("clone_rate")
            if cr is None and kwargs.get("params") is not None:
                cr = bool(getattr(kwargs["params"], "clone_rate", False))
            if cr is not None:
                st["clone_rate"] = bool(cr)
            st["applied_in_xling"] = False
            st["pre_spectral_f0"] = None
            return real_build_utt(*args, **kwargs)

        def _wrapped_xling(ctrl: LarynxControl, events: Sequence[PhoneEvent], tgt_prof: Any, *args: Any, **kwargs: Any):
            out_ctrl, eff_ph, clone_meta = real_xling(ctrl, events, tgt_prof, *args, **kwargs)
            st = owner._call_state
            raw_s = float(kwargs.get("strength", st.get("clone_strength", 0.90)))
            st["tgt_prof"] = tgt_prof
            st["clone_strength"] = raw_s
            st["pre_spectral_f0"] = np.asarray(out_ctrl.f0_hz, dtype=np.float64).copy()
            st["applied_in_xling"] = False

            preset_s = st.get("zh_p7_preset")
            if preset_s == "off" or not owner._is_pure_zh_events(events):
                return out_ctrl, eff_ph, clone_meta

            # Defer to `_wrapped_glottal` when `use_zh_p7` branch will invoke `apply_glottal_dynamics_to_ctrl`.
            bid = str(kwargs.get("base_id", "sf")).strip().lower()
            will_run_p7_glottal = (
                (getattr(tgt_prof, "p7_data", None) is not None)
                and _rt.is_zh_p7_ready()
                and (not bid.startswith("zhen_"))
                and (preset_s != "off")
            )
            if will_run_p7_glottal:
                return out_ctrl, eff_ph, clone_meta

            eff_s = owner._eff_strength(raw_s)
            clone_f0 = bool(kwargs.get("clone_f0", True))
            eff_cr = bool(owner.clone_rate_override) if owner.clone_rate_override is not None else bool(st.get("clone_rate", False))
            tgt_p = owner._resolve_prosody(tgt_prof)
            out_ctrl, p8b_meta = apply_zh_p8_prosody_to_control(
                out_ctrl,
                events,
                tgt_p,
                strength=eff_s,
                clone_f0=clone_f0,
                clone_rate=eff_cr,
                apply_global_rate=owner.apply_global_rate,
            )
            st["applied_in_xling"] = True
            p8b_clean = {k: v for k, v in p8b_meta.items() if k != "events"}
            clone_meta = {**clone_meta, "p8b_prosody": p8b_clean}
            return out_ctrl, eff_ph, clone_meta

        def _wrapped_glottal(
            ctrl: LarynxControl,
            events: Sequence[Any],
            tgt_glottal: dict[str, Any],
            *,
            strength: float = 0.90,
            clone_f0: bool = True,
            apply_f0_declin: bool = False,
            smooth_boundaries: bool = True,
            stabilize_loudness: bool = True,
        ) -> tuple[LarynxControl, dict[str, Any]]:
            st = owner._call_state
            eff_ctrl = ctrl
            eff_events = events
            if (not st.get("applied_in_xling", False)) and st.get("zh_p7_preset") != "off" and owner._is_pure_zh_events(events):
                # Restore pre-spectral F0 on still-voiced frames so P7's naive std(log_f0) scaling doesn't pre-distort CDF.
                pre_f0 = st.get("pre_spectral_f0")
                if isinstance(pre_f0, np.ndarray) and len(pre_f0) == len(eff_ctrl.f0_hz) and clone_f0:
                    eff_ctrl = eff_ctrl.copy()
                    vm_keep = np.asarray(eff_ctrl.voiced, dtype=bool) & (pre_f0 > 40.0)
                    eff_ctrl.f0_hz[vm_keep] = pre_f0[vm_keep]

                raw_s = float(st.get("clone_strength", strength / (0.85 / 0.90)))
                eff_s = owner._eff_strength(raw_s)
                eff_cr = bool(owner.clone_rate_override) if owner.clone_rate_override is not None else bool(st.get("clone_rate", False))
                tgt_p = owner._resolve_prosody(st.get("tgt_prof"))
                eff_ctrl, p8b_meta = apply_zh_p8_prosody_to_control(
                    eff_ctrl,
                    events,
                    tgt_p,
                    strength=eff_s,
                    clone_f0=bool(clone_f0),
                    clone_rate=eff_cr,
                    apply_global_rate=owner.apply_global_rate,
                )
                if p8b_meta.get("events") is not None:
                    eff_events = p8b_meta["events"]

            return real_glottal(
                eff_ctrl,
                eff_events,
                tgt_glottal,
                strength=strength,
                clone_f0=clone_f0,
                apply_f0_declin=apply_f0_declin,
                smooth_boundaries=smooth_boundaries,
                stabilize_loudness=stabilize_loudness,
            )

        stack = ExitStack()
        stack.enter_context(patch.object(_mr, "synthesize_multilingual_native", _wrapped_synth))
        stack.enter_context(patch.object(_mr, "build_multilingual_native_utterance", _wrapped_build_utt))
        stack.enter_context(patch.object(_xp, "apply_xling_clone_to_control", _wrapped_xling))
        stack.enter_context(patch.object(_rt, "apply_glottal_dynamics_to_ctrl", _wrapped_glottal))
        self._stack = stack
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        self._call_state = {}
        stack = self._stack
        self._stack = None
        return stack.__exit__(exc_type, exc, tb) if stack is not None else False


__all__ = [
    "_P8BProsodyPatch",
    "apply_zh_p8_prosody_to_control",
    "extract_zh_p8_prosody",
    "zh_p8_prosody_from_profile",
]
