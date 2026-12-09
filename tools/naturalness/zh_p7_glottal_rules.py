"""Stage P7 Track 3C: Physics-Driven Dynamic Glottal & Micro-Prosody Rules for `larynx_v2`.

Strictly 0.0 MB runtime neural weights. Extracts phrase-position glottal open-quotient
(`H1-H2` -> LF `rd`), phrase-final creak/subharmonic probability (`subharm_strength`),
6-band `bap` onset/release contours, and voiced `F0` phrase-declination/range statistics
from target enrollment audio, and drives `LarynxControl.rd`, `LarynxControl.bap`, and
`synthesize_larynx_v2` kwargs (`subharm_strength`, `ap_glottal_mod`, `coh_mix`).
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Sequence
from unittest.mock import patch

import numpy as np
from scipy.fft import rfft, rfftfreq

from exp_20_pybot_larynx import HOP, N_BAP, N_FFT, SR
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    extract_clone_profile_from_wavs,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine

from .en_nat_step2_clone_ab import _l2_norm, _to_16k
from .m15_lj_data import write_json
from .zh_nat_p6_bank import (
    OUT_ROOT as P6_OUT_ROOT,
    _bank_patches,
    _human_ref_acoustic_stats,
    _read_24k_pcm,
    _run_stage_b_controls,
    _score_zh_arms,
    load_p6_zh_eval_texts,
)
from .zh_nat_p6_male_v2 import BANK_NAME as MALE_V2_BANK
from .zh_p7_highorder_clone import OUT_ROOT, SRC_FEMALE_REF, SRC_MALE_REF, _materialize_p7_refs
from .zh_p7_phase2_clone import (
    _P72ClonePatch,
    build_same_domain_source_stats,
    extract_contiguous_target_pool,
    fit_p72_pair_model,
)

_DB_PER_NP = 20.0 / math.log(10.0)
_CTRL_FREQS = rfftfreq(N_FFT, 1.0 / SR)
_HF_RELEASE_ATTEN_NP = np.where(_CTRL_FREQS > 2400.0, np.clip((_CTRL_FREQS - 2400.0) / 3600.0, 0.0, 1.0) * 1.4, 0.0)


def _a_weighting_sq(freqs: np.ndarray) -> np.ndarray:
    """Compute IEC 61672-1 A-weighting squared-gain curve normalized to 1.0 at 1000 Hz."""
    f = np.asarray(freqs, dtype=np.float64)
    def _ra(hz: np.ndarray) -> np.ndarray:
        f2 = hz * hz
        num = (12194.0 ** 2) * (f2 * f2)
        den = (f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194.0 ** 2)
        return np.where(hz > 0.0, num / np.maximum(den, 1e-30), 0.0)

    ra_1k = float(_ra(np.array([1000.0], dtype=np.float64))[0])
    return (_ra(f) / max(ra_1k, 1e-18)) ** 2


_AW2 = _a_weighting_sq(_CTRL_FREQS)
_STFT_WIN_LEN = 2048
_STFT_HALF = _STFT_WIN_LEN // 2
_STFT_HANN = np.hanning(_STFT_WIN_LEN)
_STFT_FREQS = rfftfreq(_STFT_WIN_LEN, 1.0 / SR)

_DEFAULT_SYNTH_KW: dict[str, float] = {
    "subharm_strength": 0.0,
    "ap_glottal_mod": 0.55,
    "coh_mix": 0.55,
}


def _h1_h2_to_rd(h1_h2_db: float) -> float:
    """Map acoustic H1-H2 (dB) monotonically to Fant LF waveshape parameter Rd in [0.62, 1.85]."""
    return float(np.clip(1.0 + 0.065 * float(h1_h2_db), 0.62, 1.85))


def _measure_frame_h1h2_and_shr(
    wav: np.ndarray,
    f0_hz: np.ndarray,
    indices: np.ndarray,
    *,
    sr: int = SR,
    hop: int = HOP,
) -> tuple[list[float], list[float]]:
    """Measure per-frame narrowband H1-H2 (dB) and subharmonic-to-harmonic ratio (SHR)."""
    h12_vals: list[float] = []
    shr_vals: list[float] = []
    arr = np.asarray(wav, dtype=np.float64).ravel()
    n_smp = len(arr)
    if n_smp < _STFT_WIN_LEN or len(indices) == 0:
        return h12_vals, shr_vals

    freqs = _STFT_FREQS if sr == SR else rfftfreq(_STFT_WIN_LEN, 1.0 / sr)
    df = float(sr) / float(_STFT_WIN_LEN)
    for fi in indices:
        f0 = float(f0_hz[int(fi)])
        if not (65.0 <= f0 <= 380.0):
            continue
        if 0.85 * f0 < df:
            continue
        c = int(fi) * int(hop)
        lo = c - _STFT_HALF
        hi = c + _STFT_HALF
        if lo < 0 or hi > n_smp:
            continue
        seg = arr[lo:hi]
        seg = (seg - float(np.mean(seg))) * _STFT_HANN
        mag = np.abs(rfft(seg)) + 1e-9

        m1 = (freqs >= 0.85 * f0) & (freqs <= 1.15 * f0)
        m2 = (freqs >= 1.80 * f0) & (freqs <= 2.20 * f0)
        if not np.any(m1) or not np.any(m2):
            continue
        h1 = float(np.max(mag[m1]))
        h2 = float(np.max(mag[m2]))
        h12_vals.append(float(np.clip(20.0 * math.log10(h1 / max(h2, 1e-9)), -12.0, 22.0)))

        ms_lo = (freqs >= max(1.5 * df, 0.42 * f0)) & (freqs <= 0.62 * f0)
        ms_hi = (freqs >= 1.38 * f0) & (freqs <= 1.62 * f0)
        if np.any(ms_lo) and np.any(ms_hi):
            sub_e = 0.5 * (float(np.max(mag[ms_lo])) + float(np.max(mag[ms_hi])))
            shr_vals.append(float(np.clip(sub_e / max(h1, 1e-9), 0.0, 1.5)))
    return h12_vals, shr_vals


def glottal_dynamics_from_profile(tgt_prof: VoiceCloneProfile) -> dict[str, Any]:
    """Derive zero-ML dynamic glottal defaults solely from a `VoiceCloneProfile`."""
    h12_med = float(np.clip(getattr(tgt_prof, "ope_h1_h2_db", 2.0) or 2.0, -12.0, 22.0))
    f0_med = float(np.clip(getattr(tgt_prof, "f0_median_hz", 160.0) or 160.0, 60.0, 420.0))
    f0_p10 = float(getattr(tgt_prof, "f0_p10_hz", 0.0) or 0.0)
    f0_p90 = float(getattr(tgt_prof, "f0_p90_hz", 0.0) or 0.0)
    if f0_p10 > 40.0 and f0_p90 > f0_p10:
        f0_range_st = float(np.clip(12.0 * math.log2(f0_p90 / f0_p10), 1.5, 16.0))
    else:
        f0_range_st = float(np.clip(getattr(tgt_prof, "f0_iqr_st", 4.0) or 4.0, 1.5, 14.0)) * 1.45
    declin = float(np.clip(getattr(tgt_prof, "phrase_declin_st_per_s", -1.2) or -1.2, -8.0, 4.0))
    hnr_med = float(np.clip(getattr(tgt_prof, "hnr_median_db", 13.0) or 13.0, 2.0, 30.0))
    raw_bap = list(getattr(tgt_prof, "bap6_voiced_median", []) or [])
    if len(raw_bap) == N_BAP and all(math.isfinite(float(x)) for x in raw_bap):
        bap6_med = [round(float(np.clip(x, 0.004, 0.985)), 4) for x in raw_bap]
    else:
        bap6_med = [0.05, 0.25, 0.45, 0.65, 0.80, 0.88]

    creak_base = float(np.clip(getattr(tgt_prof, "creak_subharm_score", 0.0) or 0.0, 0.0, 0.25))
    pitch_wt = float(np.clip((195.0 - f0_med) / 85.0, 0.0, 1.0))
    subharm = float(np.clip(creak_base * (0.75 + 0.35 * pitch_wt), 0.0, 0.25))
    creak_prob = float(np.clip(subharm / 0.18, 0.0, 1.0))

    rd_med = _h1_h2_to_rd(h12_med)
    if h12_med > 2.5:
        h12_init = float(np.clip(h12_med + 0.4, -12.0, 22.0))
        h12_fin = float(np.clip(h12_med + 0.8, -12.0, 22.0))
        bap_fin_d = [0.04, 0.06, 0.05, 0.02, 0.005, 0.0]
        rel_style = "airy"
    elif creak_prob > 0.25:
        h12_init = float(np.clip(h12_med + 0.4, -12.0, 22.0))
        h12_fin = float(np.clip(h12_med - 0.3, -12.0, 22.0))
        bap_fin_d = [0.10, 0.04, 0.02, 0.0, 0.0, 0.0]
        rel_style = "pressed"
    else:
        h12_init = h12_med
        h12_fin = float(np.clip(h12_med + 0.3, -12.0, 22.0))
        bap_fin_d = [0.03, 0.02, 0.01, 0.0, 0.0, 0.0]
        rel_style = "modal"

    rd_init = _h1_h2_to_rd(h12_init)
    rd_final = _h1_h2_to_rd(h12_fin)
    ap_mod = float(np.clip(0.55 + 0.30 * (rd_med - 1.0) + 0.008 * (hnr_med - 12.0), 0.44, 0.82))
    ph_frames = int(getattr(tgt_prof, "glottal_phase_frames", 0) or 0)
    if ph_frames < 8:
        coh_mix = 0.35
    elif f0_med < 145.0:
        coh_mix = float(np.clip(0.36 - 0.12 * (rd_med - 1.0) + 0.006 * (hnr_med - 11.0), 0.24, 0.42))
    else:
        coh_mix = float(np.clip(0.50 - 0.16 * (rd_med - 1.0) + 0.008 * (hnr_med - 11.0), 0.32, 0.54))

    return {
        "schema": "p7-3c-glottal-v1",
        "n_clips": int(getattr(tgt_prof, "n_clips", 0) or 0),
        "n_phrases": 0,
        "h1_h2_init_db": round(h12_init, 3),
        "h1_h2_med_db": round(h12_med, 3),
        "h1_h2_final_db": round(h12_fin, 3),
        "rd_init": round(rd_init, 4),
        "rd_med": round(rd_med, 4),
        "rd_final": round(rd_final, 4),
        "creak_prob": round(creak_prob, 4),
        "shr_med_p50": 0.0,
        "shr_final_p50": 0.0,
        "shr_final_p80": 0.0,
        "subharm_strength": round(subharm, 4),
        "bap6_med": bap6_med,
        "bap6_init_delta": [0.0] * N_BAP,
        "bap6_final_delta": bap_fin_d,
        "release_style": rel_style,
        "f0_med_hz": round(f0_med, 2),
        "f0_range_st": round(f0_range_st, 3),
        "f0_range_ratio": round(float(np.clip(f0_range_st / 5.5, 0.55, 1.85)), 4),
        "phrase_declin_st_per_s": round(declin, 3),
        "ap_glottal_mod": round(ap_mod, 4),
        "coh_mix": round(coh_mix, 4),
    }


def extract_glottal_dynamics(
    wavs: Sequence[np.ndarray],
    tgt_prof: VoiceCloneProfile,
) -> dict[str, Any]:
    """Extract zero-ML phrase-position glottal & micro-prosody dynamics from target WAVs."""
    fallback = glottal_dynamics_from_profile(tgt_prof)
    wave_list = [np.asarray(w, dtype=np.float64).ravel() for w in wavs if np.asarray(w).size >= _STFT_WIN_LEN]
    if not wave_list:
        return fallback

    init_h12: list[float] = []
    med_h12: list[float] = []
    fin_h12: list[float] = []
    med_shr: list[float] = []
    fin_shr: list[float] = []
    init_bap: list[np.ndarray] = []
    med_bap: list[np.ndarray] = []
    fin_bap: list[np.ndarray] = []
    declins: list[float] = []
    f0_voiced_all: list[np.ndarray] = []
    fin_f0_all: list[np.ndarray] = []
    n_phrases = 0

    for w in wave_list:
        _, f0, v, bap = analyze_true_harmonic_env(w, sr=SR, hop=HOP, bap_scale=1.0)
        vm = np.asarray(v, dtype=bool) & (np.asarray(f0, dtype=np.float64) > 50.0)
        if int(np.count_nonzero(vm)) < 8:
            continue
        f0_voiced_all.append(f0[vm])

        vi = vm.astype(np.int8)
        dv = np.diff(np.pad(vi, (1, 1)))
        vs = np.where(dv == 1)[0]
        ve = np.where(dv == -1)[0]
        bridged = vm.copy()
        for sg, eg in zip(ve[:-1], vs[1:]):
            if int(eg - sg) <= 36:  # bridge gaps <= 180 ms into one breath group
                bridged[sg:eg] = True
        bi = np.diff(np.pad(bridged.astype(np.int8), (1, 1)))
        phrase_spans = list(zip(np.where(bi == 1)[0], np.where(bi == -1)[0]))

        valid_spans = [
            np.where(vm[bs:be])[0] + bs
            for bs, be in phrase_spans
            if int(np.count_nonzero(vm[bs:be])) >= 16
        ]
        if not valid_spans:
            valid_spans = [np.flatnonzero(vm)]

        for sub_idx in valid_spans:
            n = len(sub_idx)
            if n < 8:
                continue
            n_phrases += 1
            if n >= 16:
                t_s = sub_idx.astype(np.float64) * (HOP / float(SR))
                y_st = 12.0 * np.log2(f0[sub_idx])
                sl, _ = np.polyfit(t_s - float(np.mean(t_s)), y_st, 1)
                if math.isfinite(float(sl)):
                    declins.append(float(sl))

            k1 = max(2, n // 5)
            k3 = max(2, n // 4)
            i_idx = sub_idx[:k1]
            m_idx = sub_idx[k1 : max(k1 + 2, n - k3)]
            f_idx = sub_idx[n - k3 :]

            hi, _ = _measure_frame_h1h2_and_shr(w, f0, i_idx)
            hm, sm = _measure_frame_h1h2_and_shr(w, f0, m_idx)
            hf, sf = _measure_frame_h1h2_and_shr(w, f0, f_idx)
            init_h12.extend(hi)
            med_h12.extend(hm)
            fin_h12.extend(hf)
            med_shr.extend(sm)
            fin_shr.extend(sf)
            fin_f0_all.append(f0[f_idx])

            init_bap.append(np.median(bap[i_idx], axis=0))
            med_bap.append(np.median(bap[m_idx], axis=0))
            fin_bap.append(np.median(bap[f_idx], axis=0))

    if not f0_voiced_all or n_phrases == 0:
        return fallback

    f0_cat = np.concatenate(f0_voiced_all)
    f0_med = float(np.median(f0_cat))
    if len(f0_cat) >= 8:
        f0_range_st = float(np.clip(12.0 * math.log2(np.percentile(f0_cat, 90) / max(40.0, np.percentile(f0_cat, 10))), 1.5, 16.0))
    else:
        f0_range_st = fallback["f0_range_st"]
    f0_range_ratio = float(np.clip(f0_range_st / 5.5, 0.55, 1.85))
    declin = float(np.clip(np.median(declins), -8.0, 4.0)) if declins else fallback["phrase_declin_st_per_s"]

    h12_m = float(np.median(med_h12)) if med_h12 else fallback["h1_h2_med_db"]
    h12_i = float(np.median(init_h12)) if init_h12 else h12_m
    h12_f = float(np.median(fin_h12)) if fin_h12 else h12_m

    rd_init = _h1_h2_to_rd(h12_i)
    rd_med = _h1_h2_to_rd(h12_m)
    rd_final = _h1_h2_to_rd(h12_f)

    shr_m50 = float(np.median(med_shr)) if med_shr else 0.0
    shr_f50 = float(np.median(fin_shr)) if fin_shr else 0.0
    shr_f80 = float(np.percentile(fin_shr, 80)) if len(fin_shr) >= 5 else shr_f50

    fin_f0_cat = np.concatenate(fin_f0_all) if fin_f0_all else f0_cat
    fin_low_frac = float(np.mean(fin_f0_cat < 0.85 * f0_med)) if len(fin_f0_cat) > 0 else 0.0
    hnr_med = float(np.clip(getattr(tgt_prof, "hnr_median_db", 13.0) or 13.0, 2.0, 30.0))

    pitch_wt = float(np.clip((195.0 - f0_med) / 85.0, 0.0, 1.0))
    shr_score = (
        0.60 * float(np.clip((shr_f50 - 0.02) / 0.08, 0.0, 1.0))
        + 0.40 * float(np.clip((shr_f80 - 0.07) / 0.16, 0.0, 1.0))
    )
    hnr_wt = float(np.clip((13.5 - hnr_med) / 7.5, 0.0, 1.0))
    creak_prob = float(np.clip(pitch_wt * (0.45 * shr_score + 0.30 * hnr_wt + 0.25 * min(1.0, fin_low_frac * 2.0)), 0.0, 1.0))
    prof_creak = float(np.clip(getattr(tgt_prof, "creak_subharm_score", 0.0) or 0.0, 0.0, 0.16))
    subharm = float(np.clip(0.16 * creak_prob + 0.04 * (prof_creak / 0.16), 0.0, 0.25))

    if med_bap:
        b_med_arr = np.clip(np.median(np.stack(med_bap, axis=0), axis=0), 0.004, 0.985)
        b_ini_arr = np.clip(np.median(np.stack(init_bap, axis=0), axis=0), 0.004, 0.985)
        b_fin_arr = np.clip(np.median(np.stack(fin_bap, axis=0), axis=0), 0.004, 0.985)
        b_ini_d = np.clip(b_ini_arr - b_med_arr, -0.35, 0.35)
        b_fin_d = np.clip(b_fin_arr - b_med_arr, -0.35, 0.35)
    else:
        b_med_arr = np.asarray(fallback["bap6_med"], dtype=np.float64)
        b_ini_d = np.zeros(N_BAP, dtype=np.float64)
        b_fin_d = np.zeros(N_BAP, dtype=np.float64)

    if float(np.mean(b_fin_d[1:4])) > 0.03 or (h12_f - h12_m) > 0.6:
        rel_style = "airy"
    elif h12_f < -1.0 and creak_prob > 0.25:
        rel_style = "pressed"
    else:
        rel_style = "modal"

    ap_mod = float(np.clip(0.55 + 0.30 * (rd_med - 1.0) + 0.008 * (hnr_med - 12.0), 0.44, 0.82))
    ph_frames = int(getattr(tgt_prof, "glottal_phase_frames", 0) or 0)
    if ph_frames < 8:
        coh_mix = 0.35
    elif f0_med < 145.0:
        coh_mix = float(np.clip(0.36 - 0.12 * (rd_med - 1.0) + 0.006 * (hnr_med - 11.0), 0.24, 0.42))
    else:
        coh_mix = float(np.clip(0.50 - 0.16 * (rd_med - 1.0) + 0.008 * (hnr_med - 11.0), 0.32, 0.54))

    return {
        "schema": "p7-3c-glottal-v1",
        "n_clips": len(wave_list),
        "n_phrases": int(n_phrases),
        "h1_h2_init_db": round(h12_i, 3),
        "h1_h2_med_db": round(h12_m, 3),
        "h1_h2_final_db": round(h12_f, 3),
        "rd_init": round(rd_init, 4),
        "rd_med": round(rd_med, 4),
        "rd_final": round(rd_final, 4),
        "creak_prob": round(creak_prob, 4),
        "shr_med_p50": round(shr_m50, 4),
        "shr_final_p50": round(shr_f50, 4),
        "shr_final_p80": round(shr_f80, 4),
        "subharm_strength": round(subharm, 4),
        "bap6_med": [round(float(x), 4) for x in b_med_arr],
        "bap6_init_delta": [round(float(x), 4) for x in b_ini_d],
        "bap6_final_delta": [round(float(x), 4) for x in b_fin_d],
        "release_style": rel_style,
        "f0_med_hz": round(f0_med, 2),
        "f0_range_st": round(f0_range_st, 3),
        "f0_range_ratio": round(f0_range_ratio, 4),
        "phrase_declin_st_per_s": round(declin, 3),
        "ap_glottal_mod": round(ap_mod, 4),
        "coh_mix": round(coh_mix, 4),
    }


def _extract_phrase_spans(
    voiced: np.ndarray,
    events: Sequence[Any] | None,
) -> list[tuple[int, int]]:
    """Return non-empty `(start_fr, end_fr)` phrase spans from events or acoustic gaps."""
    n_fr = len(voiced)
    if n_fr == 0:
        return []

    if events:
        spans: list[tuple[int, int]] = []
        cur_s: int | None = None
        cur_e: int = 0
        for ev in events:
            is_pause = bool(getattr(ev, "is_pause", False))
            s_fr = max(0, min(n_fr, int(getattr(ev, "start_fr", 0))))
            e_fr = max(s_fr, min(n_fr, int(getattr(ev, "end_fr", s_fr))))
            if is_pause:
                if (e_fr - s_fr) >= 12 and cur_s is not None and cur_e > cur_s:
                    spans.append((cur_s, cur_e))
                    cur_s = None
                continue
            if cur_s is None:
                cur_s = s_fr
            cur_e = max(cur_e, e_fr)
            p_after = float(getattr(ev, "pause_after_ms", 0.0) or 0.0)
            is_pf = bool(getattr(ev, "is_phrase_final", False))
            if is_pf or p_after >= 60.0:
                if cur_e > cur_s:
                    spans.append((cur_s, cur_e))
                cur_s = None
        if cur_s is not None and cur_e > cur_s:
            spans.append((cur_s, cur_e))
        if spans:
            return [(s, e) for s, e in spans if np.any(voiced[s:e])]

    # Acoustic fallback (used when `events` is empty or lacks phrase boundaries)
    vi = np.asarray(voiced, dtype=bool)
    dv = np.diff(np.pad(vi.astype(np.int8), (1, 1)))
    vs = np.where(dv == 1)[0]
    ve = np.where(dv == -1)[0]
    bridged = vi.copy()
    for sg, eg in zip(ve[:-1], vs[1:]):
        if int(eg - sg) <= 36:
            bridged[sg:eg] = True
    bi = np.diff(np.pad(bridged.astype(np.int8), (1, 1)))
    return [(int(bs), int(be)) for bs, be in zip(np.where(bi == 1)[0], np.where(bi == -1)[0]) if np.any(vi[bs:be])]


def _frame_rms_db(log_env: np.ndarray) -> np.ndarray:
    """Compute per-frame log-RMS spectral energy in dB from natural-log envelopes."""
    pwr = np.mean(np.exp(2.0 * np.clip(log_env, -16.0, 5.0)), axis=1)
    return 10.0 * np.log10(np.maximum(pwr, 1e-16))


def smooth_glottal_boundaries(
    ctrl: LarynxControl,
    *,
    max_drop_db_per_hop: float = 10.5,
    release_frames: int = 4,
    onset_frames: int = 2,
    repair_voicing: bool = True,
) -> LarynxControl:
    """Repair 1-2 frame voicing dropouts and enforce physical vocal-fold ringdown at boundaries.

    Preserves unvoiced fricatives (`s/ʂ`) and internal silence pauses (`Stage B pause_ok`)
    while preventing abrupt `>18 dB` / `>24 dB` energy cliffs across adjacent 5 ms hops.
    """
    out = ctrl.copy()
    n_fr = len(out.f0_hz)
    if n_fr < 3:
        return out

    # 1. Repair isolated 1-2 frame unvoiced glitches inside continuous voiced runs
    if repair_voicing:
        e_np_mean = np.mean(out.log_env[:, 1:], axis=1) if out.log_env.shape[1] > 1 else np.mean(out.log_env, axis=1)
        i = 1
        while i < n_fr - 1:
            if (not out.voiced[i]) and out.voiced[i - 1] and out.f0_hz[i - 1] > 40.0:
                k = 0
                if out.voiced[i + 1] and out.f0_hz[i + 1] > 40.0:
                    k = 1
                elif (i + 2 < n_fr) and (not out.voiced[i + 1]) and out.voiced[i + 2] and out.f0_hz[i + 2] > 40.0:
                    k = 2
                if k > 0:
                    f0_l = float(out.f0_hz[i - 1])
                    f0_r = float(out.f0_hz[i + k])
                    if abs(12.0 * math.log2(f0_r / f0_l)) < 3.5 and max(float(e_np_mean[i - 1]), float(e_np_mean[i + k])) > -10.0:
                        for j in range(k):
                            idx = i + j
                            alpha = float(j + 1) / float(k + 1)
                            out.voiced[idx] = True
                            out.f0_hz[idx] = (1.0 - alpha) * f0_l + alpha * f0_r
                            out.log_env[idx] = np.clip((1.0 - alpha) * out.log_env[i - 1] + alpha * out.log_env[i + k], -16.0, 5.0)
                            out.bap[idx] = np.clip((1.0 - alpha) * out.bap[i - 1] + alpha * out.bap[i + k], 0.004, 0.985)
                            if out.rd is not None:
                                out.rd[idx] = float(np.clip((1.0 - alpha) * out.rd[i - 1] + alpha * out.rd[i + k], 0.50, 2.20))
                            if out.glottal_tilt_db_per_oct is not None:
                                out.glottal_tilt_db_per_oct[idx] = float((1.0 - alpha) * out.glottal_tilt_db_per_oct[i - 1] + alpha * out.glottal_tilt_db_per_oct[i + k])
                        i += k
                        continue
            i += 1

    # 2. Cosine release decay at voiced -> low-energy unvoiced/silence boundaries & gentle onset
    e_db = _frame_rms_db(out.log_env)
    hf_atten = _HF_RELEASE_ATTEN_NP if out.log_env.shape[1] == len(_HF_RELEASE_ATTEN_NP) else 0.0
    n_rel = max(0, int(release_frames))
    n_ons = max(0, int(onset_frames))

    if n_rel > 0:
        for t in range(1, n_fr):
            if out.voiced[t - 1] and (not out.voiced[t]) and (e_db[t] < e_db[t - 1] - 6.0):
                base_env = out.log_env[t - 1] - hf_atten
                e_base = float(e_db[t - 1])
                for j in range(n_rel):
                    idx = t + j
                    if idx >= n_fr or out.voiced[idx]:
                        break
                    w = 0.5 * (1.0 + math.cos(math.pi * float(j + 1) / float(n_rel + 1)))
                    tgt_db = float(e_db[idx]) + w * (e_base - float(e_db[idx]))
                    cur_db = float(e_db[idx])
                    if tgt_db > cur_db + 0.5:
                        cand_env = np.clip(base_env + (tgt_db - e_base) / _DB_PER_NP, -16.0, 5.0)
                        out.log_env[idx] = np.maximum(out.log_env[idx], cand_env)
                        e_db[idx] = float(_frame_rms_db(out.log_env[idx : idx + 1])[0])

    if n_ons > 0:
        for t in range(1, n_fr):
            if (not out.voiced[t - 1]) and out.voiced[t] and (e_db[t - 1] < e_db[t] - 12.0):
                base_env = out.log_env[t] - hf_atten
                e_base = float(e_db[t])
                for j in range(n_ons):
                    idx = t - 1 - j
                    if idx < 0 or out.voiced[idx]:
                        break
                    w = 0.5 * (1.0 + math.cos(math.pi * float(j + 1) / float(n_ons + 1))) * 0.65
                    tgt_db = float(e_db[idx]) + w * (e_base - float(e_db[idx]))
                    cur_db = float(e_db[idx])
                    if tgt_db > cur_db + 0.5:
                        cand_env = np.clip(base_env + (tgt_db - e_base) / _DB_PER_NP, -16.0, 5.0)
                        out.log_env[idx] = np.maximum(out.log_env[idx], cand_env)
                        e_db[idx] = float(_frame_rms_db(out.log_env[idx : idx + 1])[0])

    # 3. Forward-pass vocal-fold ringdown energy-drop rate cap across 5 ms hops
    max_drop = max(2.0, float(max_drop_db_per_hop))
    for t in range(n_fr - 1):
        if e_db[t] > -55.0 and (e_db[t] - e_db[t + 1]) > max_drop:
            target_db = float(e_db[t]) - max_drop
            boost_np = (target_db - float(e_db[t + 1])) / _DB_PER_NP
            if out.voiced[t + 1]:
                out.log_env[t + 1] = np.clip(out.log_env[t + 1] + boost_np, -16.0, 5.0)
            else:
                shaped = out.log_env[t] - hf_atten
                s_db = float(_frame_rms_db(shaped[None, :])[0])
                shaped_scaled = shaped + (target_db - s_db) / _DB_PER_NP
                out.log_env[t + 1] = np.clip(np.maximum(out.log_env[t + 1] + 0.5 * boost_np, shaped_scaled), -16.0, 5.0)
            e_db[t + 1] = float(_frame_rms_db(out.log_env[t + 1 : t + 2])[0])

    return out


def stabilize_syllable_loudness(
    ctrl: LarynxControl,
    *,
    deadzone_db: float = 2.0,
    comp_ratio: float = 0.35,
    max_dev_db: float = 4.5,
    max_adj_jump_db: float = 4.5,
    min_syllable_frames: int = 4,
) -> LarynxControl:
    """Stabilize inter-syllable A-weighted loudness while preserving stress deadzone & pauses."""
    out = ctrl.copy()
    n_fr = len(out.f0_hz)
    if n_fr < max(2, int(min_syllable_frames)):
        return out

    v_mask = np.asarray(out.voiced, dtype=bool) & (np.asarray(out.f0_hz, dtype=np.float64) > 40.0)
    if not np.any(v_mask):
        return out

    aw2 = _AW2 if out.log_env.shape[1] == len(_AW2) and int(out.sr) == SR else _a_weighting_sq(
        rfftfreq((out.log_env.shape[1] - 1) * 2, 1.0 / max(8000, int(out.sr)))
    )
    l_aw = 10.0 * np.log10(
        np.sum(np.exp(2.0 * np.clip(out.log_env, -16.0, 5.0)) * aw2[None, :], axis=1) + 1e-18
    )
    act_thresh = max(float(np.max(l_aw[v_mask])) - 28.0, -90.0)

    dv = np.diff(np.pad(v_mask.astype(np.int8), (1, 1)))
    starts = np.where(dv == 1)[0]
    ends = np.where(dv == -1)[0]

    syl_spans: list[tuple[int, int]] = []
    syl_dbs: list[float] = []
    for s_i, e_i in zip(starts, ends):
        if int(e_i - s_i) < int(min_syllable_frames):
            continue
        med_db = float(np.median(l_aw[s_i:e_i]))
        if med_db > act_thresh:
            syl_spans.append((int(s_i), int(e_i)))
            syl_dbs.append(med_db)

    n_syl = len(syl_spans)
    if n_syl < 2:
        return out

    m_db = float(np.median(syl_dbs))
    dz = max(0.0, float(deadzone_db))
    cr = float(np.clip(comp_ratio, 0.0, 1.0))
    m_dev = max(0.5, float(max_dev_db))
    m_jump = max(0.5, float(max_adj_jump_db))

    tgt = np.empty(n_syl, dtype=np.float64)
    for k, lv in enumerate(syl_dbs):
        dev = lv - m_db
        if abs(dev) <= dz:
            tgt[k] = lv
        else:
            new_dev = math.copysign(dz + cr * (abs(dev) - dz), dev)
            tgt[k] = m_db + float(np.clip(new_dev, -m_dev, m_dev))

    # Bidirectional slew clamp on adjacent within-phrase syllables (gap <= 35 frames = 175 ms)
    for _ in range(48):
        changed = False
        for k in range(n_syl - 1):
            if (syl_spans[k + 1][0] - syl_spans[k][1]) > 35:
                continue
            diff = tgt[k + 1] - tgt[k]
            if abs(diff) > m_jump + 1e-6:
                half_exc = 0.5 * (abs(diff) - m_jump) * (1.0 if diff > 0.0 else -1.0)
                tgt[k] = float(np.clip(tgt[k] + half_exc, m_db - m_dev, m_db + m_dev))
                tgt[k + 1] = float(np.clip(tgt[k + 1] - half_exc, m_db - m_dev, m_db + m_dev))
                changed = True
        for k in range(n_syl - 2, -1, -1):
            if (syl_spans[k + 1][0] - syl_spans[k][1]) > 35:
                continue
            diff = tgt[k + 1] - tgt[k]
            if abs(diff) > m_jump + 1e-6:
                half_exc = 0.5 * (abs(diff) - m_jump) * (1.0 if diff > 0.0 else -1.0)
                tgt[k] = float(np.clip(tgt[k] + half_exc, m_db - m_dev, m_db + m_dev))
                tgt[k + 1] = float(np.clip(tgt[k + 1] - half_exc, m_db - m_dev, m_db + m_dev))
                changed = True
        if not changed:
            break

    # Apply shifts strictly on active syllable spans with smooth 3-frame edge cosine taper
    for (s_i, e_i), src_db, dst_db in zip(syl_spans, syl_dbs, tgt):
        delta_np = (dst_db - src_db) / _DB_PER_NP
        if abs(delta_np) <= 1e-4:
            continue
        slen = e_i - s_i
        w = np.ones(slen, dtype=np.float64)
        if slen >= 14:
            edge = np.array([0.70, 0.90, 0.98], dtype=np.float64)
            w[:3] = edge
            w[-3:] = edge[::-1]
        elif slen >= 6:
            edge2 = np.array([0.76, 0.92], dtype=np.float64)
            w[:2] = edge2
            w[-2:] = edge2[::-1]
        elif slen >= 4:
            w[0] = 0.80
            w[-1] = 0.80
        out.log_env[s_i:e_i] = np.clip(out.log_env[s_i:e_i] + (delta_np * w)[:, None], -16.0, 5.0)

    return out


def soft_limit_crest(
    wav: np.ndarray,
    *,
    max_crest_db: float = 14.5,
    knee_ratio: float = 0.72,
) -> np.ndarray:
    """Apply transparent soft-knee tanh crest limiting above knee while preserving active RMS."""
    x = np.asarray(wav, dtype=np.float64).ravel()
    if len(x) < 16:
        return x.copy()
    peak = float(np.max(np.abs(x)))
    if peak <= 1e-9:
        return x.copy()

    global_rms = float(np.sqrt(np.mean(x * x) + 1e-18))
    win = min(len(x), int(round(0.020 * SR)))
    hop = max(1, win // 4)
    act_mask = np.zeros(len(x), dtype=bool)
    if win >= 16 and len(x) >= win:
        n_fr = 1 + (len(x) - win) // hop
        idx = np.arange(n_fr)[:, None] * hop + np.arange(win)[None, :]
        win_rms = np.sqrt(np.mean(x[idx] ** 2, axis=1) + 1e-18)
        thr = global_rms * (10.0 ** (-18.0 / 20.0))
        for fi in np.flatnonzero(win_rms > thr):
            s0 = int(fi * hop)
            act_mask[s0 : min(len(x), s0 + win)] = True
    if not np.any(act_mask):
        act_mask = np.abs(x) > (0.02 * peak)
    rms = float(np.sqrt(np.mean(x[act_mask] ** 2) + 1e-18)) if np.any(act_mask) else global_rms
    if rms <= 1e-12:
        return x.copy()

    def _soft_clip(sig: np.ndarray, target_crest_db: float) -> np.ndarray:
        ceil = rms * (10.0 ** (float(target_crest_db) / 20.0))
        knee = float(np.clip(knee_ratio, 0.10, 0.99)) * ceil
        ax = np.abs(sig)
        if float(np.max(ax)) <= knee:
            return sig.copy()
        over = ax > knee
        out_s = sig.copy()
        head = max(1e-12, ceil - knee)
        out_s[over] = np.sign(sig[over]) * (knee + head * np.tanh((ax[over] - knee) / head))
        new_rms = float(np.sqrt(np.mean(out_s[act_mask] ** 2) + 1e-18))
        if new_rms > 1e-12:
            out_s *= rms / new_rms
        return out_s

    y = _soft_clip(x, max_crest_db)
    final_crest_db = 20.0 * math.log10(max(float(np.max(np.abs(y))), 1e-12) / rms)
    if final_crest_db > max(float(max_crest_db) + 0.4, 15.0):
        y = _soft_clip(y, min(float(max_crest_db), 14.2))
    return y


def apply_glottal_dynamics_to_ctrl(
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
    """Apply zero-ML dynamic glottal rules to `ctrl`, preserving Stage B 8/8 controls.

    Modulates `ctrl.rd` and `ctrl.bap` along phrase-initial / medial / phrase-final
    contours and returns recommended `synthesize_larynx_v2` kwargs (`subharm_strength`,
    `ap_glottal_mod`, `coh_mix`). NEVER mutates `f0_hz` when `clone_f0=False`.
    """
    out = ctrl.copy()
    s = float(np.clip(strength, 0.0, 1.0))
    n_fr = len(out.f0_hz)
    if s <= 1e-6 or n_fr == 0 or not tgt_glottal:
        return out, dict(_DEFAULT_SYNTH_KW)

    v_mask = np.asarray(out.voiced, dtype=bool) & (np.asarray(out.f0_hz, dtype=np.float64) > 40.0)
    if not np.any(v_mask):
        return out, dict(_DEFAULT_SYNTH_KW)

    rd_init = float(np.clip(tgt_glottal.get("rd_init", 1.0), 0.55, 1.95))
    rd_med = float(np.clip(tgt_glottal.get("rd_med", 1.0), 0.55, 1.95))
    rd_final = float(np.clip(tgt_glottal.get("rd_final", 1.0), 0.55, 1.95))
    tgt_subharm = float(np.clip(tgt_glottal.get("subharm_strength", 0.0), 0.0, 0.25))
    tgt_ap_mod = float(np.clip(tgt_glottal.get("ap_glottal_mod", 0.55), 0.0, 0.95))
    tgt_coh_mix = float(np.clip(tgt_glottal.get("coh_mix", 0.55), 0.0, 1.0))
    bap_ini_d = np.clip(np.asarray(tgt_glottal.get("bap6_init_delta", [0.0] * N_BAP), dtype=np.float64), -0.35, 0.35)
    bap_fin_d = np.clip(np.asarray(tgt_glottal.get("bap6_final_delta", [0.0] * N_BAP), dtype=np.float64), -0.35, 0.35)
    if bap_ini_d.shape != (N_BAP,):
        bap_ini_d = np.zeros(N_BAP, dtype=np.float64)
    if bap_fin_d.shape != (N_BAP,):
        bap_fin_d = np.zeros(N_BAP, dtype=np.float64)
    bap6_med = np.asarray(tgt_glottal.get("bap6_med", [0.05] * N_BAP), dtype=np.float64)
    clean_b0 = bool(len(bap6_med) == N_BAP and float(bap6_med[0]) <= 0.05 and tgt_subharm < 0.03)

    spans = _extract_phrase_spans(v_mask, events)
    if not spans:
        v_idx_all = np.flatnonzero(v_mask)
        spans = [(int(v_idx_all[0]), int(v_idx_all[-1]) + 1)]

    w_init = np.zeros(n_fr, dtype=np.float64)
    w_fin = np.zeros(n_fr, dtype=np.float64)
    u_phrase = np.full(n_fr, 0.5, dtype=np.float64)

    for p_s, p_e in spans:
        v_sub = np.flatnonzero(v_mask[p_s:p_e]) + p_s
        if v_sub.size < 2:
            continue
        a, b = int(v_sub[0]), int(v_sub[-1])
        denom = float(max(1, b - a))
        u = np.clip((v_sub.astype(np.float64) - float(a)) / denom, 0.0, 1.0)
        u_phrase[v_sub] = u

        wi = np.where(u < 0.22, np.cos(0.5 * math.pi * (u / 0.22)) ** 2, 0.0)
        wf = np.where(u > 0.70, np.sin(0.5 * math.pi * ((u - 0.70) / 0.30)) ** 2, 0.0)
        w_init[v_sub] = np.maximum(w_init[v_sub], wi)
        w_fin[v_sub] = np.maximum(w_fin[v_sub], wf)

    w_med = np.clip(1.0 - w_init - w_fin, 0.0, 1.0)
    rd_traj = w_init * rd_init + w_med * rd_med + w_fin * rd_final

    # Phrase-position localized creak: lift `rd` > 1.35 strictly at phrase-final dips
    # so medial vowel cores stay clean while phrase endings activate natural subharmonics.
    if tgt_subharm > 0.02:
        creak_w = float(np.clip(tgt_subharm / 0.12, 0.0, 1.0))
        creak_ramp = np.clip((u_phrase - 0.78) / 0.22, 0.0, 1.0) ** 1.15
        gate_creak = creak_ramp * creak_w
        creak_target_rd = 1.46 + 0.16 * creak_w
        rd_traj = np.maximum(rd_traj, (1.0 - gate_creak) * rd_traj + gate_creak * creak_target_rd)
    else:
        gate_creak = np.zeros(n_fr, dtype=np.float64)

    cur_rd = np.asarray(out.rd, dtype=np.float64) if out.rd is not None else np.ones(n_fr, dtype=np.float64)
    cur_rd_med = float(np.median(cur_rd[v_mask]))
    cur_rd_dev = cur_rd[v_mask] - cur_rd_med
    # Phrase-position localized Rd blending: gentle on medial vowel cores (0.28),
    # stronger on phrase onsets (0.68) and phrase-final releases (0.88).
    w_rd_pos = (0.28 * w_med[v_mask] + 0.68 * w_init[v_mask] + 0.88 * w_fin[v_mask]) * s
    w_rd_pos = np.maximum(w_rd_pos, 0.90 * s * gate_creak[v_mask])
    rd_target_blend = (1.0 - w_rd_pos) * cur_rd[v_mask] + w_rd_pos * (rd_traj[v_mask] + 0.50 * cur_rd_dev)
    tgt_f0_med = float(tgt_glottal.get("f0_med_hz", 160.0) or 160.0)
    rd_min_dark = 0.96 if tgt_f0_med < 145.0 else 0.50
    out.rd[v_mask] = np.clip(rd_target_blend, rd_min_dark, 2.20)

    # Phrase-position 6-band BAP contour (airy vs pressed release), preserving 0.50x synth_v2 scale
    bap_delta = w_init[v_mask, None] * bap_ini_d[None, :] + w_fin[v_mask, None] * bap_fin_d[None, :]
    bap_new = out.bap[v_mask] + (0.45 * s) * bap_delta
    if clean_b0:
        tgt_b0_scaled = float(np.clip(0.50 * float(bap6_med[0]), 0.008, 0.08))
        b0_med_cur = float(np.median(out.bap[v_mask, 0]))
        if b0_med_cur > tgt_b0_scaled:
            bap_new[:, 0] = np.minimum(
                bap_new[:, 0],
                (1.0 - 0.55 * s) * out.bap[v_mask, 0] + (0.55 * s) * tgt_b0_scaled + 0.015 * s,
            )
        else:
            bap_new[:, 0] = np.minimum(bap_new[:, 0], out.bap[v_mask, 0] + 0.015 * s)
    elif tgt_f0_med < 135.0 and len(bap6_med) == N_BAP and float(bap6_med[0]) >= 0.20:
        # Target-driven husky low-F0 Band-0 warmth (fills >10 ms inter-pulse valleys naturally)
        tgt_b0_husky = float(np.clip(0.80 * float(bap6_med[0]), 0.18, 0.25))
        w_b0 = float(np.clip(1.20 * s, 0.0, 1.0))
        bap_new[:, 0] = np.maximum(bap_new[:, 0], (1.0 - w_b0) * out.bap[v_mask, 0] + w_b0 * tgt_b0_husky)
    out.bap[v_mask] = np.clip(bap_new, 0.004, 0.985)

    # Optional gentle zero-median phrase-declination micro-prosody (NEVER when clone_f0=False)
    if clone_f0 and apply_f0_declin:
        declin = float(np.clip(tgt_glottal.get("phrase_declin_st_per_s", 0.0), -6.0, 3.0))
        if abs(declin) > 0.25:
            for p_s, p_e in spans:
                v_sub = np.flatnonzero(v_mask[p_s:p_e]) + p_s
                if v_sub.size < 16:
                    continue
                dur_s = float(v_sub[-1] - v_sub[0]) * (HOP / float(SR))
                if dur_s < 0.25:
                    continue
                u = u_phrase[v_sub] - 0.5
                shift_st = np.clip(0.18 * s * declin * dur_s * u, -0.65, 0.65)
                shift_st -= float(np.median(shift_st))
                out.f0_hz[v_sub] = np.clip(out.f0_hz[v_sub] * (2.0 ** (shift_st / 12.0)), 55.0, 520.0)

    if stabilize_loudness:
        out = stabilize_syllable_loudness(out)

    if smooth_boundaries:
        out = smooth_glottal_boundaries(out, repair_voicing=bool(clone_f0))

    sub_cap = 0.08 if tgt_f0_med < 145.0 else 0.25
    synth_kwargs = {
        "subharm_strength": round(float(np.clip(s * tgt_subharm, 0.0, sub_cap)), 4),
        "ap_glottal_mod": round(float(np.clip(0.55 + s * (tgt_ap_mod - 0.55), 0.0, 0.95)), 4),
        "coh_mix": round(float(np.clip(0.55 + s * (tgt_coh_mix - 0.55), 0.0, 1.0)), 4),
    }
    return out, synth_kwargs


class _P73CGlottalPatch:
    """Reusable context manager hooking `apply_xling_clone_to_control` and `synthesize_larynx_v2`."""

    def __init__(
        self,
        tgt_glottal: dict[str, Any] | None = None,
        *,
        strength_scale: float = 1.0,
        apply_f0_declin: bool = False,
        stabilize_loudness: bool = True,
        limit_crest: bool = True,
    ) -> None:
        self.tgt_glottal = tgt_glottal
        self.strength_scale = float(np.clip(strength_scale, 0.0, 1.5))
        self.apply_f0_declin = bool(apply_f0_declin)
        self.stabilize_loudness = bool(stabilize_loudness)
        self.limit_crest = bool(limit_crest)
        self._stack: ExitStack | None = None
        self._pending_synth_kw: dict[str, float] | None = None

    def _resolve_glottal(self, tgt_prof: VoiceCloneProfile) -> dict[str, Any]:
        if isinstance(self.tgt_glottal, dict):
            if "rd_med" in self.tgt_glottal:
                return self.tgt_glottal
            pid = str(getattr(tgt_prof, "profile_id", "") or "")
            if pid and isinstance(self.tgt_glottal.get(pid), dict):
                return self.tgt_glottal[pid]
        return glottal_dynamics_from_profile(tgt_prof)

    def __enter__(self) -> _P73CGlottalPatch:
        from exp_20_pybot_larynx.clone import xling_profile as _xp
        from exp_20_pybot_larynx.multilingual import renderer as _mr
        from pybot_webui import engine as _eng_mod

        real_xling = _xp.apply_xling_clone_to_control
        real_mr_v2 = _mr.synthesize_larynx_v2
        real_eng_v2 = _eng_mod.synthesize_larynx_v2
        owner = self

        def _wrapped_xling(ctrl: LarynxControl, events: Sequence[Any], tgt_prof: VoiceCloneProfile, *args: Any, **kwargs: Any):
            out_ctrl, eff_ph, clone_meta = real_xling(ctrl, events, tgt_prof, *args, **kwargs)
            raw_s = float(kwargs.get("strength", 0.90))
            eff_s = float(np.clip(raw_s * owner.strength_scale, 0.0, 1.0))
            clone_f0 = bool(kwargs.get("clone_f0", True))
            eff_glottal = owner._resolve_glottal(tgt_prof)
            out_ctrl, synth_kw = apply_glottal_dynamics_to_ctrl(
                out_ctrl,
                events,
                eff_glottal,
                strength=eff_s,
                clone_f0=clone_f0,
                apply_f0_declin=owner.apply_f0_declin,
                stabilize_loudness=owner.stabilize_loudness,
            )
            owner._pending_synth_kw = synth_kw
            tgt_f0_med = float(eff_glottal.get("f0_med_hz", 160.0) or 160.0)
            sub_cap = 0.08 if tgt_f0_med < 145.0 else 0.25
            rec_sub = min(
                sub_cap,
                max(
                    float(clone_meta.get("recommended_subharm_strength", 0.0) or 0.0),
                    float(synth_kw["subharm_strength"]),
                ),
            )
            owner._pending_sub_cap = sub_cap
            clone_meta = {
                **clone_meta,
                "recommended_subharm_strength": round(float(np.clip(rec_sub, 0.0, sub_cap)), 4),
                "p73c_glottal": synth_kw,
            }
            return out_ctrl, eff_ph, clone_meta

        def _merge_synth_kw(kw: dict[str, Any]) -> dict[str, Any]:
            g_kw = owner._pending_synth_kw
            sub_cap = float(getattr(owner, "_pending_sub_cap", 0.25))
            owner._pending_synth_kw = None
            if not g_kw:
                return kw
            merged = dict(kw)
            base_sub = float(merged.get("subharm_strength", 0.0) or 0.0)
            merged["subharm_strength"] = float(np.clip(max(base_sub, float(g_kw["subharm_strength"])), 0.0, sub_cap))
            if "ap_glottal_mod" not in merged:
                merged["ap_glottal_mod"] = float(g_kw["ap_glottal_mod"])
            if "coh_mix" not in merged:
                merged["coh_mix"] = float(g_kw["coh_mix"])
            return merged

        def _wrapped_mr_v2(ctrl: LarynxControl, *args: Any, **kwargs: Any) -> np.ndarray:
            wav = real_mr_v2(ctrl, *args, **_merge_synth_kw(kwargs))
            return soft_limit_crest(wav) if owner.limit_crest else wav

        def _wrapped_eng_v2(ctrl: LarynxControl, *args: Any, **kwargs: Any) -> np.ndarray:
            wav = real_eng_v2(ctrl, *args, **_merge_synth_kw(kwargs))
            return soft_limit_crest(wav) if owner.limit_crest else wav

        stack = ExitStack()
        stack.enter_context(patch.object(_xp, "apply_xling_clone_to_control", _wrapped_xling))
        stack.enter_context(patch.object(_mr, "synthesize_larynx_v2", _wrapped_mr_v2))
        stack.enter_context(patch.object(_eng_mod, "synthesize_larynx_v2", _wrapped_eng_v2))
        self._stack = stack
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        self._pending_synth_kw = None
        stack = self._stack
        self._stack = None
        return stack.__exit__(exc_type, exc, tb) if stack is not None else False


def run_glottal_ablation(*, out_root: Path = OUT_ROOT, skip_judge: bool = False, log=print) -> dict[str, Any]:
    """Run isolated Stage P7.3C ablation on `welt` & `sparkle` (`ZH_DEV10` + 8/8 Stage B controls)."""
    from . import zh_nat_p6_bank as _p6b

    out_root.mkdir(parents=True, exist_ok=True)
    dev10, _ = load_p6_zh_eval_texts()
    ref_map = _materialize_p7_refs(out_root)
    human_stats = {sp: _human_ref_acoustic_stats(ps) for sp, ps in ref_map.items() if sp in ("welt", "sparkle")}

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    ssb73_prof = extract_clone_profile_from_wavs(ref_map["ssb0073"], name="p7_ssb0073", profile_id="p7_eval_ssb0073")
    with eng._clone_lock:
        eng._clone_profiles[ssb73_prof.profile_id] = ssb73_prof
        welt_prof = eng._clone_profiles["hsr_welt_zh"]
        sparkle_prof = eng._clone_profiles["hsr_sparkle_zh"]

    src_m = build_same_domain_source_stats(MALE_V2_BANK, out_root=out_root)
    src_sm = build_same_domain_source_stats("studio_zh_male_500", out_root=out_root)
    src_f = build_same_domain_source_stats("f5_zh_female_500", out_root=out_root)

    welt_wavs = [_read_24k_pcm(p)[0] for p in ref_map["welt"]]
    sparkle_wavs = [_read_24k_pcm(p)[0] for p in ref_map["sparkle"]]
    g_welt = extract_glottal_dynamics(welt_wavs, welt_prof)
    g_sparkle = extract_glottal_dynamics(sparkle_wavs, sparkle_prof)

    welt_pool = extract_contiguous_target_pool(welt_wavs, welt_prof)
    pair_welt = fit_p72_pair_model(src_m, welt_pool)
    pair_welt_studio = fit_p72_pair_model(src_sm, welt_pool)
    pair_sparkle = fit_p72_pair_model(src_f, extract_contiguous_target_pool(sparkle_wavs, sparkle_prof))

    m_patches = _bank_patches(P6_OUT_ROOT, MALE_V2_BANK, "male")
    sm_patches = _bank_patches(P6_OUT_ROOT, "studio_zh_male_500", "male")
    f_patches = _bank_patches(P6_OUT_ROOT, "f5_zh_female_500", "sf")

    arms: list[dict[str, Any]] = [
        {"speaker": "welt", "foil": "ssb0073", "arm": "studio_p72_a4_base", "mode": "s13", "pid": "hsr_welt_zh", "policy": "male_s16", "quality_tier": "realtime", "patches": [*sm_patches, _P72ClonePatch(pair_welt_studio, mode="p72_a4_class12_cep64_viterbi")]},
        {"speaker": "welt", "foil": "ssb0073", "arm": "studio_p72_a4_plus_3c", "mode": "s13", "pid": "hsr_welt_zh", "policy": "male_s16", "quality_tier": "realtime", "patches": [*sm_patches, _P72ClonePatch(pair_welt_studio, mode="p72_a4_class12_cep64_viterbi"), _P73CGlottalPatch(g_welt)]},
        {"speaker": "welt", "foil": "ssb0073", "arm": "p72_a4_base", "mode": "s13", "pid": "hsr_welt_zh", "policy": "male_s16", "quality_tier": "realtime", "patches": [*m_patches, _P72ClonePatch(pair_welt, mode="p72_a4_class12_cep64_viterbi")]},
        {"speaker": "welt", "foil": "ssb0073", "arm": "p72_a4_plus_3c", "mode": "s13", "pid": "hsr_welt_zh", "policy": "male_s16", "quality_tier": "realtime", "patches": [*m_patches, _P72ClonePatch(pair_welt, mode="p72_a4_class12_cep64_viterbi"), _P73CGlottalPatch(g_welt)]},
        {"speaker": "sparkle", "foil": "welt", "arm": "p72_a4_base", "mode": "s13", "pid": "hsr_sparkle_zh", "policy": "female_sf", "quality_tier": "realtime", "patches": [*f_patches, _P72ClonePatch(pair_sparkle, mode="p72_a4_class12_cep64_viterbi")]},
        {"speaker": "sparkle", "foil": "welt", "arm": "p72_a4_plus_3c", "mode": "s13", "pid": "hsr_sparkle_zh", "policy": "female_sf", "quality_tier": "realtime", "patches": [*f_patches, _P72ClonePatch(pair_sparkle, mode="p72_a4_class12_cep64_viterbi"), _P73CGlottalPatch(g_sparkle)]},
    ]

    captured_w16: list[np.ndarray] = []
    real_to_16k = _p6b._to_16k

    def _cap_to_16k(w24: np.ndarray) -> np.ndarray:
        w16 = real_to_16k(w24)
        captured_w16.append(w16)
        return w16

    with patch.object(_p6b, "_to_16k", _cap_to_16k):
        scored, human_sim = _score_zh_arms(eng, arms, dev10, {k: ref_map[k] for k in ("welt", "sparkle", "ssb0073")}, human_stats, skip_judge=skip_judge, log=log)

    if not skip_judge:
        from tools.judge.judge_cli import JudgeModels, load_audio_16k_mono

        jm = JudgeModels(load_asr=False)
        src_embs = {
            "welt": jm.embed(load_audio_16k_mono(SRC_MALE_REF)),
            "sparkle": jm.embed(load_audio_16k_mono(SRC_FEMALE_REF)),
        }
        n_utt = len(dev10)
        for idx_a, spec in enumerate(arms):
            key = f"{spec['speaker']}/{spec['arm']}"
            row = scored[key]
            slice_w = captured_w16[idx_a * n_utt : (idx_a + 1) * n_utt]
            ss = float(np.mean([float(np.dot(jm.embed(w16), src_embs[spec["speaker"]])) for w16 in slice_w]))
            row["sim_src_base"] = round(ss, 4)
            row["margin_src"] = round(float(row.get("sim_target", 0.0)) - ss, 4)

    controls = {
        "welt": _run_stage_b_controls(eng, welt_prof, base_policy="male_s16", patches=[*m_patches, _P72ClonePatch(pair_welt, mode="p72_a4_class12_cep64_viterbi"), _P73CGlottalPatch(g_welt)]),
        "sparkle": _run_stage_b_controls(eng, sparkle_prof, base_policy="female_sf", patches=[*f_patches, _P72ClonePatch(pair_sparkle, mode="p72_a4_class12_cep64_viterbi"), _P73CGlottalPatch(g_sparkle)]),
    }
    if not (controls["welt"]["all_ok"] and controls["sparkle"]["all_ok"]):
        raise RuntimeError(f"Stage B controls FAILED in P7.3C: {controls}")

    doc = {
        "schema": "zh-nat-p7-3c-glottal-ablation-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "glottal_profiles": {"welt": g_welt, "sparkle": g_sparkle},
        "controls": controls,
        "human_reference": {sp: {**human_stats[sp], **human_sim.get(sp, {})} for sp in ("welt", "sparkle")},
        "arms": scored,
    }
    write_json(out_root / "p7_3c_glottal_ablation.json", doc)
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage P7 Track 3C Glottal Dynamics Ablation.")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()
    doc = run_glottal_ablation(out_root=args.out_root, skip_judge=args.skip_judge)
    print(json.dumps({"glottal_profiles": doc["glottal_profiles"], "controls": doc["controls"], "arms": doc["arms"]}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
