"""Universal IPA physical & articulatory rules for Stage 13 Native Multilingual TTS.

Four language-agnostic rules operating purely on `PhoneEvent` + `IPAArticulatoryInfo`:
  1. IPAGlottalAntiBuzzRule: f0-coupled glottal Rd, smooth anti-buzz BAP floor, VOT & creak taper.
  2. IPANasalAntiresonanceRule: place-specific nasal zeros (m/n/ŋ/ɲ) + pre-nasal vowel coarticulation.
  3. IPAObstruentCrispnessRule: unvoiced obstruent rumble suppression, voiced obstruent noise/voicing mix.
  4. IPACoarticulationAndSwitchRule: adaptive cep[0:18] S-curve seam bridging (intra- & cross-lingual).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.fft import dct, rfftfreq

from exp_20_pybot_larynx import N_BAP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.arbiter import NEPER_TO_DB
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.multilingual.schema import (
    IPAArticulatoryInfo,
    PhoneEvent,
    lookup_ipa_info,
)

_FREQS = rfftfreq(N_FFT, 1.0 / SR)
_DB_TO_NEPER = 1.0 / NEPER_TO_DB
_CEP_BRIDGE_K = 18
_CEP_DCT18 = dct(np.eye(N_BINS, dtype=np.float64), type=2, norm="ortho", axis=1)[:, :_CEP_BRIDGE_K]

# Stage 4/11 anti-buzz physical glottal breathiness targets & bounds (keeps low bands clean and 4-12kHz natural)
_SONORANT_PHYS_BAP_TARGET = np.array([0.026, 0.165, 0.350, 0.740, 0.880, 0.930], dtype=np.float64)
_VOICED_OBST_PHYS_BAP_TARGET = np.array([0.060, 0.220, 0.440, 0.780, 0.900, 0.950], dtype=np.float64)
_SONORANT_BAP_FLOOR = np.array([0.014, 0.110, 0.240, 0.620, 0.780, 0.850], dtype=np.float64)
_SONORANT_BAP_CEIL = np.array([0.160, 0.380, 0.580, 0.900, 0.950, 0.970], dtype=np.float64)
_VOICED_OBST_BAP_FLOOR = np.array([0.040, 0.180, 0.360, 0.680, 0.820, 0.880], dtype=np.float64)
_VOICED_OBST_BAP_CEIL = np.array([0.240, 0.460, 0.700, 0.920, 0.960, 0.980], dtype=np.float64)
_EN_SONORANT_PHYS_BAP_TARGET = np.array([0.026, 0.190, 0.450, 0.840, 0.930, 0.960], dtype=np.float64)
_EN_SONORANT_BAP_FLOOR = np.array([0.014, 0.125, 0.320, 0.720, 0.840, 0.900], dtype=np.float64)
_EN_SONORANT_BAP_CEIL = np.array([0.160, 0.420, 0.660, 0.940, 0.975, 0.985], dtype=np.float64)
_EN_VOICED_OBST_PHYS_BAP_TARGET = np.array([0.060, 0.240, 0.500, 0.860, 0.940, 0.965], dtype=np.float64)
_EN_VOICED_OBST_BAP_FLOOR = np.array([0.040, 0.190, 0.400, 0.760, 0.870, 0.920], dtype=np.float64)
_EN_VOICED_OBST_BAP_CEIL = np.array([0.240, 0.500, 0.740, 0.950, 0.980, 0.990], dtype=np.float64)
_VOT_EDGE_FLOOR = np.array([0.220, 0.380, 0.540, 0.860, 0.910, 0.940], dtype=np.float64)

_SONORANT_MANNERS = frozenset({"vowel", "diphthong", "nasal", "liquid", "glide", "approximant", "tap"})
_OBSTRUENT_MANNERS = frozenset({"stop", "affricate", "fricative"})
_DEVOICED_HF_ROLLOFF = np.clip((_FREQS - 3500.0) / 2500.0, 0.0, 1.0) * (-4.0 * _DB_TO_NEPER)
_VOICED_STOP_HI_MASK = np.clip((_FREQS - 450.0) / 300.0, 0.0, 1.0)


def _gauss(center_hz: float, sigma_hz: float) -> np.ndarray:
    return np.exp(-0.5 * ((_FREQS - center_hz) / sigma_hz) ** 2)


# Place-specific nasal side-branch antiresonance templates (nepers)
_NASAL_TEMPLATES: dict[str, np.ndarray] = {
    "bilabial": _DB_TO_NEPER * (
        -0.75 + 0.45 * _gauss(240.0, 170.0) - 1.35 * _gauss(1350.0, 320.0) - 0.35 * _gauss(3000.0, 700.0)
    ),
    "alveolar": _DB_TO_NEPER * (
        -0.75 + 0.45 * _gauss(230.0, 170.0) - 0.55 * _gauss(900.0, 360.0) - 0.70 * _gauss(2300.0, 620.0)
    ),
    "palatal": _DB_TO_NEPER * (
        -0.75 + 0.45 * _gauss(230.0, 170.0) - 0.90 * _gauss(2100.0, 520.0)
    ),
    "velar": _DB_TO_NEPER * (
        -0.70 + 0.50 * _gauss(230.0, 190.0) - 0.95 * _gauss(1650.0, 560.0) - 0.30 * _gauss(3700.0, 720.0)
    ),
}

# Sub-380 Hz low-rumble suppression for voiceless obstruents + crisp high-band lift
_VOICELESS_RUMBLE_CUT = 1.0 / (1.0 + (_FREQS / 380.0) ** 3)
_VOICED_OBST_LO_WARM = _DB_TO_NEPER * 1.4 * _gauss(210.0, 140.0)


def _clipped_event_span(ev: PhoneEvent, n_fr: int) -> tuple[int, int]:
    a = max(0, min(n_fr, int(ev.start_fr)))
    b = max(a, min(n_fr, int(ev.end_fr)))
    return a, b


class IPAGlottalAntiBuzzRule:
    """Stage 4/11 anti-buzz glottal physics: physical BAP pull, soft Rd, VOT ramp & devoiced tail gate."""

    name = "ipa_glottal_anti_buzz"

    def apply(
        self,
        events: Sequence[PhoneEvent],
        ctrl: LarynxControl,
        speaker_f0_med_hz: float,
        *,
        expressive_drive: float = 0.0,
    ) -> dict[str, Any]:
        n_fr = len(ctrl.f0_hz)
        if n_fr == 0:
            return {"rule": self.name, "frames": 0}

        ref_f0 = max(65.0, float(speaker_f0_med_hz))
        voiced = np.asarray(ctrl.voiced, dtype=bool)
        f0 = np.asarray(ctrl.f0_hz, dtype=np.float64)
        e_drive = float(np.clip(expressive_drive, 0.0, 1.5))

        vm = voiced & (f0 > 40.0)
        n_v = int(np.sum(vm))
        touched = 0

        # Identify voiced-obstruent & English spans, and suppress devoiced sonorant tail static
        is_v_obst = np.zeros(n_fr, dtype=bool)
        is_en = np.zeros(n_fr, dtype=bool)
        tail_w = np.zeros(n_fr, dtype=np.float64)
        for ev in events:
            if ev.is_pause:
                continue
            a, b = _clipped_event_span(ev, n_fr)
            if b <= a:
                continue
            if ev.lang in ("en", "ja", "ko"):
                is_en[a:b] = True
            info = lookup_ipa_info(ev.ipa)
            if info.voiced and info.manner in _OBSTRUENT_MANNERS:
                is_v_obst[a:b] = True

            if info.manner in _SONORANT_MANNERS:
                uv_m = ~ctrl.voiced[a:b]
                n_uv = int(np.sum(uv_m))
                if n_uv > 0:
                    atten_nep = np.linspace(-10.0, -22.0, n_uv) * _DB_TO_NEPER
                    ctrl.log_env[a:b][uv_m] = np.clip(
                        ctrl.log_env[a:b][uv_m] + atten_nep[:, None] + _DEVOICED_HF_ROLLOFF[None, :],
                        -16.0,
                        2.5,
                    )

            if ev.is_phrase_final and ev.is_vowel and (b - a) >= 6:
                tail_k = min(6, max(2, (b - a) // 3))
                t0_e = b - tail_k
                tail_w[t0_e:b] = np.maximum(tail_w[t0_e:b], np.linspace(0.2, 0.85, tail_k, dtype=np.float64))

        if n_v == 0:
            return {"rule": self.name, "voiced_frames": 0, "edge_frames": 0}

        # Scan contiguous voiced runs for run phase, long-vowel relaxation, and universal VOT edge ramps
        u_run = np.zeros(n_fr, dtype=np.float64)
        len_run = np.zeros(n_fr, dtype=np.int32)
        edge_w = np.zeros(n_fr, dtype=np.float64)
        i = 0
        last_v_end = 0
        while i < n_fr:
            if not vm[i]:
                i += 1
                continue
            j = i + 1
            while j < n_fr and vm[j]:
                j += 1
            run_len = j - i
            u_run[i:j] = np.linspace(0.0, 1.0, run_len, dtype=np.float64)
            len_run[i:j] = run_len
            if i > 0:
                for k, rw in enumerate((0.80, 0.40, 0.16)):
                    if i + k < j:
                        edge_w[i + k] = rw
                        touched += 1
            last_v_end = j
            i = j

        t0 = max(0, last_v_end - 26)
        if last_v_end > t0:
            tail_w[t0:last_v_end] = np.maximum(
                tail_w[t0:last_v_end],
                np.linspace(0.0, 1.0, last_v_end - t0, dtype=np.float64) ** 1.4,
            )

        st = 12.0 * np.log2(np.maximum(f0[vm], 50.0) / ref_f0)
        u_m = u_run[vm]
        len_m = len_run[vm]
        e_m = edge_w[vm]
        tw_m = tail_w[vm]
        vo_m = is_v_obst[vm]

        frame_e = np.mean(ctrl.log_env[:, 8:170], axis=1)
        rel_e_db = (frame_e[vm] - float(np.median(frame_e[vm]))) * NEPER_TO_DB
        e_mul = np.clip(1.0 - 0.025 * np.clip(rel_e_db, -8.0, 6.0), 0.85, 1.25)
        reg_mul = np.clip(1.0 - 0.040 * np.clip(st, -5.0, 6.0), 0.75, 1.24)
        long_m = len_m >= 32
        lb = np.zeros_like(st)
        if np.any(long_m):
            ul = u_m[long_m]
            lb[long_m] = (
                0.09 * np.sin(math.pi * np.clip((ul - 0.20) / 0.75, 0.0, 1.0))
                + 0.07 * np.clip((ul - 0.65) / 0.35, 0.0, 1.0)
            )
        pos_mul = e_mul * (1.0 + 0.25 * tw_m) * (1.0 + lb)

        mod_band = np.stack(
            [
                reg_mul * pos_mul,
                reg_mul * pos_mul,
                (0.65 + 0.35 * reg_mul) * (0.60 + 0.40 * pos_mul),
                (0.75 + 0.25 * reg_mul) * (0.75 + 0.25 * pos_mul),
                0.88 + 0.12 * pos_mul,
                0.92 + 0.08 * pos_mul,
            ],
            axis=1,
        )

        # Self-normalizing physical BAP pull (eliminates 4-12 kHz metallic pulse buzz while keeping voiced bap0/1 clean)
        en_m = is_en[vm]
        tgt_zh = np.where(vo_m[:, None], _VOICED_OBST_PHYS_BAP_TARGET[None, :], _SONORANT_PHYS_BAP_TARGET[None, :])
        flr_zh = np.where(vo_m[:, None], _VOICED_OBST_BAP_FLOOR[None, :], _SONORANT_BAP_FLOOR[None, :])
        cei_zh = np.where(vo_m[:, None], _VOICED_OBST_BAP_CEIL[None, :], _SONORANT_BAP_CEIL[None, :])
        tgt_en = np.where(vo_m[:, None], _EN_VOICED_OBST_PHYS_BAP_TARGET[None, :], _EN_SONORANT_PHYS_BAP_TARGET[None, :])
        flr_en = np.where(vo_m[:, None], _EN_VOICED_OBST_BAP_FLOOR[None, :], _EN_SONORANT_BAP_FLOOR[None, :])
        cei_en = np.where(vo_m[:, None], _EN_VOICED_OBST_BAP_CEIL[None, :], _EN_SONORANT_BAP_CEIL[None, :])
        tgt_base = np.where(en_m[:, None], tgt_en, tgt_zh)
        flr_base = np.where(en_m[:, None], flr_en, flr_zh)
        cei_base = np.where(en_m[:, None], cei_en, cei_zh)
        phys_t = np.clip(tgt_base * mod_band, flr_base, cei_base)
        base_b = np.asarray(ctrl.bap[vm], dtype=np.float64)
        alpha = np.where(base_b > phys_t, 0.82, 0.74)
        tb = np.clip(alpha * phys_t + (1.0 - alpha) * base_b, flr_base, cei_base)
        if np.any(e_m > 0.0):
            tb = np.maximum(tb, (1.0 - e_m[:, None]) * tb + e_m[:, None] * _VOT_EDGE_FLOOR[None, :])
        tb[:, 0] = np.minimum(tb[:, 0], 0.25)
        tb[:, 1] = np.minimum(tb[:, 1], 0.48)
        ctrl.bap[vm] = tb

        # Softer dynamic LF waveshape rd & gentle register tilt (matches Stage 4/11 anti-buzz sign)
        ctrl.rd[vm] = np.clip(
            1.08 - 0.024 * np.clip(st, -5.0, 6.0) + 0.28 * tw_m + 0.80 * lb + 0.06 * e_drive * np.clip(-st / 6.0, 0.0, 1.0),
            0.94,
            1.72,
        )
        ctrl.glottal_tilt_db_per_oct[vm] = np.clip(0.025 * np.clip(st, -5.0, 5.0) - 0.06 * tw_m - 0.65 * e_m, -3.5, 1.5)
        ctrl.jitter_frac[vm] = np.clip(0.0070 - 0.00035 * st + 0.0020 * tw_m + 0.0032 * lb, 0.0042, 0.0125)
        ctrl.shimmer_frac[vm] = np.clip(0.0440 - 0.0020 * st + 0.0120 * tw_m + 0.0200 * lb, 0.0220, 0.0820)

        return {"rule": self.name, "voiced_frames": n_v, "edge_frames": touched}


class IPANasalAntiresonanceRule:
    """Language-agnostic oral-cavity nasal zero shaping and regressive vowel nasalization."""

    name = "ipa_nasal_antiresonance"

    def apply(self, events: Sequence[PhoneEvent], ctrl: LarynxControl) -> dict[str, Any]:
        n_fr = len(ctrl.f0_hz)
        if n_fr == 0:
            return {"rule": self.name, "nasal_phones": 0, "coartic_vowels": 0}

        n_nasals = 0
        n_coart = 0
        for idx, ev in enumerate(events):
            if ev.is_pause:
                continue
            a, b = _clipped_event_span(ev, n_fr)
            if b <= a:
                continue
            info: IPAArticulatoryInfo = lookup_ipa_info(ev.ipa)

            if info.manner == "nasal":
                tmpl = _NASAL_TEMPLATES.get(info.place, _NASAL_TEMPLATES["alveolar"])
                # Scale gently so native speaker recordings aren't over-attenuated while zeroes stay crisp
                ctrl.log_env[a:b] = np.clip(ctrl.log_env[a:b] + 0.55 * tmpl[None, :], -16.0, 2.5)
                vm = ctrl.voiced[a:b]
                if np.any(vm):
                    ctrl.bap[a:b, 1:4][vm] = np.clip(ctrl.bap[a:b, 1:4][vm] - 0.012, 0.008, 0.985)
                n_nasals += 1
                continue

            # Regressive VN coarticulation: any vowel right before a nasal consonant in any language
            if (ev.is_vowel or info.manner in ("vowel", "diphthong")) and idx + 1 < len(events):
                nxt = events[idx + 1]
                if (not nxt.is_pause) and int(nxt.start_fr) - b <= 1 and float(nxt.pause_prev_ms) < 20.0:
                    nxt_info = lookup_ipa_info(nxt.ipa)
                    if nxt_info.manner == "nasal":
                        tmpl = _NASAL_TEMPLATES.get(nxt_info.place, _NASAL_TEMPLATES["alveolar"])
                        length = b - a
                        u = np.linspace(0.0, 1.0, length) if length > 1 else np.array([1.0])
                        w = 0.42 * np.clip((u - 0.68) / 0.32, 0.0, 1.0)
                        nz = w > 0.0
                        if np.any(nz):
                            ctrl.log_env[a:b][nz] = np.clip(
                                ctrl.log_env[a:b][nz] + w[nz, None] * tmpl[None, :],
                                -16.0,
                                2.5,
                            )
                            n_coart += 1

        return {"rule": self.name, "nasal_phones": n_nasals, "coartic_vowels": n_coart}


class IPAObstruentCrispnessRule:
    """Universal voiceless/voiced obstruent clarity, low-rumble gating & burst preservation."""

    name = "ipa_obstruent_crispness"

    def apply(self, events: Sequence[PhoneEvent], ctrl: LarynxControl) -> dict[str, Any]:
        n_fr = len(ctrl.f0_hz)
        if n_fr == 0:
            return {"rule": self.name, "unvoiced_obstruents": 0, "voiced_obstruents": 0}

        n_uv = 0
        n_vo = 0
        vm_all = np.asarray(ctrl.voiced, dtype=bool) & (np.asarray(ctrl.f0_hz, dtype=np.float64) > 40.0)
        if np.any(vm_all):
            v_rms = 10.0 * np.log10(np.mean(np.exp(2.0 * ctrl.log_env[vm_all]), axis=1) + 1e-18)
            v_med_db = float(np.median(v_rms))
        else:
            v_med_db = -21.0
        uv_cap_db = v_med_db - 1.5
        n_evs = len(events)

        for ev_idx, ev in enumerate(events):
            if ev.is_pause:
                continue
            a, b = _clipped_event_span(ev, n_fr)
            if b <= a:
                continue
            info = lookup_ipa_info(ev.ipa)
            if info.manner not in _OBSTRUENT_MANNERS:
                continue

            nxt_is_c_stop_nasal = False
            if ev_idx + 1 < n_evs:
                nxt_ev = events[ev_idx + 1]
                if (
                    (not nxt_ev.is_pause)
                    and int(nxt_ev.start_fr) - b <= 1
                    and float(ev.pause_after_ms) < 20.0
                    and float(nxt_ev.pause_prev_ms) < 20.0
                ):
                    nxt_info = lookup_ipa_info(nxt_ev.ipa)
                    nxt_is_c_stop_nasal = nxt_info.manner in ("stop", "affricate", "fricative", "nasal")

            if not info.voiced:
                is_zh_unasp_stop = ev.lang == "zh" and ev.ipa in ("p", "t", "k")
                is_zh_stop_affr = ev.lang == "zh" and info.manner in ("stop", "affricate")
                is_native_stop = ev.lang in ("zh", "ko") and info.manner == "stop"
                if is_zh_unasp_stop:
                    # Preserve voiced release tail planned for Mandarin unaspirated stops
                    uv_m = ~ctrl.voiced[a:b]
                else:
                    # Enforce clean unvoiced excitation so pitch leakage cannot buzz inside stops/fricatives
                    ctrl.voiced[a:b] = False
                    ctrl.f0_hz[a:b] = 0.0
                    uv_m = np.ones(b - a, dtype=bool)
                if np.any(uv_m):
                    ctrl.bap[a:b][uv_m] = np.maximum(ctrl.bap[a:b][uv_m], 0.96)
                    # Suppress sub-380 Hz low rumble in unvoiced noise envelopes (-3.2 dB * cutoff)
                    ctrl.log_env[a:b][uv_m] = np.clip(
                        ctrl.log_env[a:b][uv_m] - (3.2 * _DB_TO_NEPER) * _VOICELESS_RUMBLE_CUT[None, :],
                        -16.0,
                        2.5,
                    )
                length = b - a
                if info.manner == "stop" and length >= 4:
                    u = np.linspace(0.0, 1.0, length)
                    if not is_zh_stop_affr and not is_native_stop:
                        clos_db = 10.0 if nxt_is_c_stop_nasal else 11.0
                        ramp = np.clip((u - 0.40) / 0.14, 0.0, 1.0)
                        clos_w = 0.5 * (1.0 + np.cos(math.pi * ramp))
                        ctrl.log_env[a:b] = np.clip(
                            ctrl.log_env[a:b] - (clos_db * _DB_TO_NEPER) * clos_w[:, None],
                            -16.0,
                            2.5,
                        )
                    if nxt_is_c_stop_nasal and not is_zh_stop_affr and not is_native_stop:
                        # Unreleased English stop before another obstruent/nasal: soften trailing 2 frames
                        tr_k = min(2, length)
                        ctrl.log_env[b - tr_k : b] = np.clip(
                            ctrl.log_env[b - tr_k : b] - (2.5 * _DB_TO_NEPER), -16.0, 2.5
                        )
                    elif not nxt_is_c_stop_nasal:
                        burst = np.exp(-0.5 * ((u - 0.64) / 0.16) ** 2)
                        hf = (_FREQS >= 1400.0).astype(np.float64)
                        ctrl.log_env[a:b] = np.clip(
                            ctrl.log_env[a:b] + (1.4 * _DB_TO_NEPER) * burst[:, None] * hf[None, :],
                            -16.0,
                            2.5,
                        )
                elif info.manner == "affricate" and length >= 4:
                    u = np.linspace(0.0, 1.0, length)
                    burst = np.exp(-0.5 * ((u - 0.62) / 0.18) ** 2)
                    hf = (_FREQS >= 1400.0).astype(np.float64)
                    ctrl.log_env[a:b] = np.clip(
                        ctrl.log_env[a:b] + (1.1 * _DB_TO_NEPER) * burst[:, None] * hf[None, :],
                        -16.0,
                        2.5,
                    )

                # Soft per-frame peak guard preventing loud static hiss bursts on fricatives/aspirates
                cap_db = (v_med_db + 0.5) if is_zh_stop_affr else uv_cap_db
                frm_db = 10.0 * np.log10(np.mean(np.exp(2.0 * ctrl.log_env[a:b]), axis=1) + 1e-18)
                over = frm_db - cap_db
                hi_m = over > 0.0
                if np.any(hi_m):
                    ctrl.log_env[a:b][hi_m] = np.clip(
                        ctrl.log_env[a:b][hi_m] - (over[hi_m, None] * _DB_TO_NEPER),
                        -16.0,
                        2.5,
                    )
                n_uv += 1
            else:
                # Voiced obstruent: soft upper-band closure on voiced stops + clean voicing bar + BAP ceiling
                length = b - a
                if info.manner == "stop" and length >= 4:
                    u = np.linspace(0.0, 1.0, length)
                    vclos_db = (1.8 if ev.lang == "ko" else 4.5) if nxt_is_c_stop_nasal else (2.0 if ev.lang == "ko" else 5.0)
                    ramp = np.clip((u - 0.30) / 0.28, 0.0, 1.0)
                    clos_w = 0.5 * (1.0 + np.cos(math.pi * ramp))
                    ctrl.log_env[a:b] = np.clip(
                        ctrl.log_env[a:b] - (vclos_db * _DB_TO_NEPER) * clos_w[:, None] * _VOICED_STOP_HI_MASK[None, :],
                        -16.0,
                        2.5,
                    )
                    if nxt_is_c_stop_nasal:
                        tr_k = min(2, length)
                        ctrl.log_env[b - tr_k : b] = np.clip(
                            ctrl.log_env[b - tr_k : b] - (2.0 * _DB_TO_NEPER) * _VOICED_STOP_HI_MASK[None, :],
                            -16.0,
                            2.5,
                        )
                vm = ctrl.voiced[a:b]
                if np.any(vm):
                    ctrl.bap[a:b][vm] = np.clip(
                        ctrl.bap[a:b][vm],
                        _VOICED_OBST_BAP_FLOOR[None, :],
                        _VOICED_OBST_BAP_CEIL[None, :],
                    )
                    ctrl.log_env[a:b][vm] = np.clip(
                        ctrl.log_env[a:b][vm] + 0.50 * _VOICED_OBST_LO_WARM[None, :],
                        -16.0,
                        2.5,
                    )
                n_vo += 1

        return {"rule": self.name, "unvoiced_obstruents": n_uv, "voiced_obstruents": n_vo}


class IPACoarticulationAndSwitchRule:
    """Adaptive cep[0:18] S-curve spectral bridging across intra-lingual and code-switched seams."""

    name = "ipa_coarticulation_switch"

    def apply(
        self,
        events: Sequence[PhoneEvent],
        ctrl: LarynxControl,
        *,
        jump_thresh_nep: float = 0.35,
        bridge_cross_lingual: bool = True,
    ) -> dict[str, Any]:
        n_fr = len(ctrl.f0_hz)
        if n_fr < 4 or len(events) < 2:
            return {"rule": self.name, "seams_bridged": 0, "switches_bridged": 0}

        # Copy immutable base log_env so multi-seam bridges compose cleanly without smearing
        base_env = np.asarray(ctrl.log_env, dtype=np.float64).copy()
        d_cep18 = np.zeros((n_fr, _CEP_BRIDGE_K), dtype=np.float64)
        mask = np.zeros(n_fr, dtype=bool)
        seams = 0
        switches = 0

        for idx in range(len(events) - 1):
            ev = events[idx]
            nxt = events[idx + 1]
            if ev.is_pause or nxt.is_pause:
                continue
            is_switch = ev.lang != nxt.lang
            if is_switch and not bridge_cross_lingual:
                continue
            a, b = _clipped_event_span(ev, n_fr)
            na, nb = _clipped_event_span(nxt, n_fr)
            if (b - a) < 3 or (nb - na) < 3:
                continue
            gap_fr = na - b
            if gap_fr < 0 or gap_fr > 2 or float(ev.pause_after_ms) >= 25.0 or float(nxt.pause_prev_ms) >= 25.0:
                continue

            cur_info = lookup_ipa_info(ev.ipa)
            nxt_info = lookup_ipa_info(nxt.ipa)
            if cur_info.voiceless_obstruent and nxt_info.voiceless_obstruent:
                continue

            is_switch = ev.lang != nxt.lang
            both_sonorant = (cur_info.manner in _SONORANT_MANNERS) and (nxt_info.manner in _SONORANT_MANNERS)
            has_vl_stop_affr = (
                (cur_info.voiceless_obstruent and cur_info.manner in ("stop", "affricate"))
                or (nxt_info.voiceless_obstruent and nxt_info.manner in ("stop", "affricate"))
            )
            if not both_sonorant and not is_switch:
                if ev.same_word_next and not has_vl_stop_affr:
                    half_w = 2
                    blend_max = 0.45
                else:
                    # Consonant <-> vowel transitions stay crisp (±1 frame micro-bridge max)
                    half_w = 1
                    blend_max = 0.32
            elif is_switch and both_sonorant:
                half_w = 4
                blend_max = 0.62
            elif is_switch:
                half_w = 2
                blend_max = 0.42
            else:
                half_w = 3
                blend_max = 0.52

            bnd = na
            i0 = max(a + 1, bnd - half_w)
            i1 = min(nb - 1, bnd + half_w)
            if i1 <= i0 + 1:
                continue

            left_idx = max(0, i0 - 1)
            right_idx = min(n_fr - 1, i1)
            span_env = np.vstack([
                base_env[left_idx : left_idx + 1],
                base_env[i0:i1],
                base_env[right_idx : right_idx + 1],
            ])
            span_cep = span_env @ _CEP_DCT18
            jump = float(np.sqrt(np.sum((span_cep[-1] - span_cep[0]) ** 2) / N_BINS))
            if jump < jump_thresh_nep:
                continue

            m = i1 - i0
            u_s = np.linspace(1.0 / (m + 1), m / (m + 1), m)
            alpha = 0.5 * (1.0 - np.cos(math.pi * u_s))[:, None]
            target_cep = (1.0 - alpha) * span_cep[0:1] + alpha * span_cep[-1:]
            blend = float(np.clip(0.32 + (blend_max - 0.32) * (jump - jump_thresh_nep) / 0.45, 0.32, blend_max))
            d_cep18[i0:i1] += blend * (target_cep - span_cep[1:-1])
            mask[i0:i1] = True
            seams += 1
            if is_switch:
                switches += 1

        if np.any(mask):
            ctrl.log_env[mask] = np.clip(ctrl.log_env[mask] + d_cep18[mask] @ _CEP_DCT18.T, -16.0, 2.5)

        return {"rule": self.name, "seams_bridged": seams, "switches_bridged": switches}


def apply_multilingual_native_rules(
    events: Sequence[PhoneEvent],
    ctrl: LarynxControl,
    speaker_f0_med_hz: float,
    *,
    expressive_drive: float = 0.0,
    bridge_cross_lingual: bool = True,
) -> tuple[LarynxControl, dict[str, Any]]:
    """Run the 4-rule universal IPA physical stack on a native multilingual LarynxControl."""
    glottal = IPAGlottalAntiBuzzRule()
    nasal = IPANasalAntiresonanceRule()
    obst = IPAObstruentCrispnessRule()
    coart = IPACoarticulationAndSwitchRule()

    s1 = glottal.apply(events, ctrl, speaker_f0_med_hz, expressive_drive=expressive_drive)
    s2 = nasal.apply(events, ctrl)
    s3 = obst.apply(events, ctrl)
    s4 = coart.apply(events, ctrl, bridge_cross_lingual=bridge_cross_lingual)

    return ctrl, {
        "rules": [s1, s2, s3, s4],
        "n_events": len(events),
    }
