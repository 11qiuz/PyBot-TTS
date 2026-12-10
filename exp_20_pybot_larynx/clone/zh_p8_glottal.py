"""Stage P8 Track 8C: Glottal excitation, deep-bass dip cushion & target phasor blend (`0.0 MB` ML weights)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from exp_20_pybot_larynx import HOP, N_BAP, N_FFT, SR
from exp_20_pybot_larynx.clone.zh_p7_runtime import smooth_glottal_boundaries, stabilize_syllable_loudness
from exp_20_pybot_larynx.larynx.synth import LarynxControl

P8_GLOTTAL_SCHEMA = "p8-glottal-v3"

_DEFAULT_SYNTH_KW: dict[str, float] = {
    "subharm_strength": 0.0,
    "ap_glottal_mod": 0.55,
    "coh_mix": 0.55,
}



def refine_coherent_phasor(
    base_phasor: np.ndarray | None,
    tgt_prof: Any | None,
    *,
    strength: float = 0.90,
) -> np.ndarray | None:
    """Blend target chest-band `coherent_phasor` with `base_phasor` when phase frames >= 8."""
    s = float(np.clip(strength, 0.0, 1.0))
    if tgt_prof is None or s <= 1e-4:
        return base_phasor
    ph_frames = int(getattr(tgt_prof, "glottal_phase_frames", 0) or 0)
    if ph_frames < 8 or not hasattr(tgt_prof, "reconstruct_coherent_phasor"):
        return base_phasor
    tgt_ph = np.asarray(tgt_prof.reconstruct_coherent_phasor(n_fft=N_FFT, sr=SR), dtype=np.complex128)
    tgt_ph = tgt_ph / np.maximum(np.abs(tgt_ph), 1e-8)
    if base_phasor is None or len(base_phasor) != len(tgt_ph):
        return tgt_ph
    w_ph = s * float(ph_frames / (ph_frames + 20.0))
    b_ph = np.asarray(base_phasor, dtype=np.complex128)
    b_ph = b_ph / np.maximum(np.abs(b_ph), 1e-8)
    comb = w_ph * tgt_ph + (1.0 - w_ph) * b_ph
    return comb / np.maximum(np.abs(comb), 1e-8)


def smooth_voiced_interpulse_cushion(
    wav: np.ndarray,
    ctrl: LarynxControl,
    *,
    f0_thresh_hz: float = 110.0,
    max_drop_db: float = 15.0,
    max_boost_db: float = 6.0,
) -> np.ndarray:
    """Gently cushion deep-bass (`f0 < 110 Hz`) 5 ms hops that miss a glottal pulse inside continuous voiced runs."""
    x = np.asarray(wav, dtype=np.float64).ravel()
    hop = int(getattr(ctrl, "hop", HOP) or HOP)
    n_fr = min(len(x) // hop, len(ctrl.voiced))
    if n_fr < 4 or hop < 16:
        return x.copy()
    utt_rms = float(np.sqrt(np.mean(x * x) + 1e-18))
    if utt_rms <= 1e-9:
        return x.copy()

    hop_rms = np.sqrt(np.mean(x[: n_fr * hop].reshape(n_fr, hop) ** 2, axis=1) + 1e-18)
    hop_db = 20.0 * np.log10(hop_rms / utt_rms + 1e-12)
    gain_fr = np.ones(n_fr, dtype=np.float64)
    voiced = np.asarray(ctrl.voiced, dtype=bool)
    f0_hz = np.asarray(ctrl.f0_hz, dtype=np.float64)

    for t in range(1, n_fr - 1):
        if not (voiced[t - 1] and voiced[t] and voiced[t + 1]):
            continue
        f0_t = float(f0_hz[t])
        if not (40.0 < f0_t < float(f0_thresh_hz)):
            continue
        if hop_db[t - 1] > -10.0 and (hop_db[t - 1] - hop_db[t]) > float(max_drop_db):
            need_db = min(float(max_boost_db), (hop_db[t - 1] - float(max_drop_db)) - hop_db[t])
            if need_db > 0.2:
                gain_fr[t] = 10.0 ** (need_db / 20.0)

    if np.allclose(gain_fr, 1.0):
        return x.copy()
    t_fr = (np.arange(n_fr, dtype=np.float64) + 0.5) * float(hop)
    g_smp = np.interp(np.arange(len(x), dtype=np.float64), t_fr, gain_fr)
    return x * g_smp


def apply_zh_p8_glottal_to_control(
    ctrl: LarynxControl,
    events: Sequence[Any],
    tgt_glottal: dict[str, Any] | None,
    *,
    strength: float = 0.90,
    clone_f0: bool = True,
    max_drop_db_per_hop: float = 7.5,
    release_frames: int = 5,
    onset_frames: int = 2,
    stabilize_loudness: bool = True,
    match_rd: bool = True,
    enable_lowf0_cushion: bool = True,
    suppress_subharm: bool = True,
    deep_f0_max_hz: float = 122.0,
    tilt_trim_db_per_oct: float = -0.12,
    base_synth_kw: dict[str, Any] | None = None,
) -> tuple[LarynxControl, dict[str, float]]:
    """Apply Stage P8 Track 8C glottal, boundary-ringdown, & loudness refinement onto `ctrl`."""
    del events
    out = ctrl.copy()
    s = float(np.clip(strength, 0.0, 1.0))
    synth_kw: dict[str, float] = {k: float(v) for k, v in {**_DEFAULT_SYNTH_KW, **(base_synth_kw or {})}.items()}
    n_fr = len(out.f0_hz)
    if s <= 1e-4 or n_fr == 0 or not tgt_glottal:
        return out, synth_kw

    v_mask = np.asarray(out.voiced, dtype=bool) & (np.asarray(out.f0_hz, dtype=np.float64) > 40.0)
    if not np.any(v_mask):
        return out, synth_kw

    f0_med = float(tgt_glottal.get("f0_med_hz", 160.0) or 160.0)
    is_deep_bass = bool(f0_med < float(deep_f0_max_hz))
    rd_med = float(np.clip(tgt_glottal.get("rd_med", 1.0), 0.72, 1.85))
    bap6_med = list(tgt_glottal.get("bap6_med", []) or [])

    if match_rd and out.rd is not None:
        cur_rd = np.asarray(out.rd, dtype=np.float64)
        w_rd = 0.55 * s
        out.rd[v_mask] = np.clip((1.0 - w_rd) * cur_rd[v_mask] + w_rd * rd_med, 0.72, 2.20)

    if enable_lowf0_cushion and is_deep_bass and len(bap6_med) == N_BAP and float(bap6_med[0]) >= 0.20:
        low_m = v_mask & (np.asarray(out.f0_hz, dtype=np.float64) < 112.0)
        if np.any(low_m):
            w_f0 = np.clip((112.0 - out.f0_hz[low_m]) / 32.0, 0.0, 1.0)
            b0_floor = 0.24 + 0.05 * w_f0
            b1_floor = 0.50 + 0.10 * w_f0
            out.bap[low_m, 0] = np.clip(
                np.maximum(out.bap[low_m, 0], (1.0 - s) * out.bap[low_m, 0] + s * b0_floor),
                0.004,
                0.985,
            )
            out.bap[low_m, 1] = np.clip(
                np.maximum(out.bap[low_m, 1], (1.0 - s) * out.bap[low_m, 1] + s * b1_floor),
                0.004,
                0.985,
            )

    if clone_f0 and is_deep_bass and abs(float(tilt_trim_db_per_oct)) > 1e-6 and out.glottal_tilt_db_per_oct is not None:
        out.glottal_tilt_db_per_oct[v_mask] = np.clip(
            out.glottal_tilt_db_per_oct[v_mask] + float(tilt_trim_db_per_oct) * s,
            -3.0,
            3.0,
        )

    if stabilize_loudness:
        out = stabilize_syllable_loudness(
            out,
            deadzone_db=2.0,
            comp_ratio=0.35,
            max_dev_db=4.5,
            max_adj_jump_db=4.5,
            min_syllable_frames=4,
        )

    eff_drop = float(max_drop_db_per_hop) if is_deep_bass else max(float(max_drop_db_per_hop), 9.5)
    out = smooth_glottal_boundaries(
        out,
        max_drop_db_per_hop=eff_drop,
        release_frames=int(release_frames) if is_deep_bass else min(int(release_frames), 4),
        onset_frames=int(onset_frames),
        repair_voicing=bool(clone_f0),
    )

    if suppress_subharm:
        synth_kw["subharm_strength"] = 0.0
    if is_deep_bass:
        cur_ap = float(synth_kw.get("ap_glottal_mod", 0.55))
        tgt_ap = (1.0 - s) * cur_ap + s * min(cur_ap, 0.20)
        synth_kw["ap_glottal_mod"] = round(float(np.clip(tgt_ap, 0.0, 0.95)), 4)

    return out, synth_kw



__all__ = [
    "P8_GLOTTAL_SCHEMA",
    "_DEFAULT_SYNTH_KW",
    "apply_zh_p8_glottal_to_control",
    "refine_coherent_phasor",
    "smooth_voiced_interpulse_cushion",
]
