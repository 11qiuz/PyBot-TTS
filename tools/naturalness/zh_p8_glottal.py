"""Stage P8 Track 8C: Zero-ML Glottal Excitation, Low-F0 Dip Cushion, & Loudness Polish.

Refines Stage P7 Track 3C (`exp_20_pybot_larynx/clone/zh_p7_runtime.py`) as a modular,
order-invariant context manager (`_P8CGlottalPatch`) that composes cleanly with Track 8A
(`_P8ASpectralPatch`) and Track 8B (`_P8BProsodyPatch`):
  1. Eliminates deep-bass (`f0_med < 122.0 Hz`) inter-pulse 5 ms energy cliffs (`drop18 <= 1`,
     `drop24 = 0`, `realism_ok = True`) via `7.5 dB/hop` boundary ringdown smoothing,
     low-F0-gated (`f0 < 112 Hz`) Band-0/1 cushion, `ap_glottal_mod <= 0.20` calibration,
     and a continuous voiced inter-pulse hop cushion (`_smooth_voiced_interpulse_cushion`).
  2. Suppresses alternating-period subharmonic bleed-through (`subharm_strength = 0.0` on
     `larynx_v2`) and relaxes P7's `0.96` male `Rd` floor toward measured target `rd_med`, while
     preserving Track 8A's `bap[:, 2:]` and gating `-0.12 dB/oct` tilt trim strictly to
     `f0_med < 122.0 Hz` so mid-F0 males (`ssb0073` at `~134.8 Hz`) incur zero bass bloat
     or consonant-closure smearing.
  3. Preserves blended target `coherent_phasor` (`tgt_prof.reconstruct_coherent_phasor()`) over
     `base_phasor`-only (verified on `welt` & `ssb0073` `ZH_DEV10` + 6-paragraph `welt` story).

Strictly `0.0 MB` runtime neural network weights (`allow_pickle=False` compatible).
"""

from __future__ import annotations

from contextlib import ExitStack
from typing import Any, Sequence
from unittest.mock import patch

import numpy as np

from exp_20_pybot_larynx import HOP, N_BAP, N_FFT, SR
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from tools.naturalness.zh_p7_glottal_rules import (
    glottal_dynamics_from_profile,
    smooth_glottal_boundaries,
    soft_limit_crest,
    stabilize_syllable_loudness,
)

P8_GLOTTAL_SCHEMA = "p8-glottal-v3"

_DEFAULT_SYNTH_KW: dict[str, float] = {
    "subharm_strength": 0.0,
    "ap_glottal_mod": 0.55,
    "coh_mix": 0.55,
}


def _is_pure_zh_events(events: Sequence[Any] | None) -> bool:
    if not events:
        return False
    non_pause = [e for e in events if not getattr(e, "is_pause", False)]
    return bool(non_pause) and all(str(getattr(e, "lang", "")).strip().lower() == "zh" for e in non_pause)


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


def _smooth_voiced_interpulse_cushion(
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
) -> tuple[LarynxControl, dict[str, Any]]:
    """Apply Stage P8 Track 8C glottal, boundary-ringdown, & loudness refinement onto `ctrl`.

    Deep-bass rules (`lowf0_cushion`, `7.5 dB/hop` ringdown cap, `ap_glottal_mod <= 0.20`, and
    `-0.12 dB/oct` tilt trim) are strictly gated to `f0_med < deep_f0_max_hz` (`122.0 Hz`), so
    mid/high-F0 voices (`ssb0073` at `~134.8 Hz`, `sparkle`, `ssb0005`) keep P7's crisp
    `9.5 dB/hop` boundary transitions with zero bass bloat or consonant smearing.
    Never mutates `f0_hz` or `voiced` when `clone_f0=False` and preserves `n_frames` identically.
    """
    out = ctrl.copy()
    s = float(np.clip(strength, 0.0, 1.0))
    synth_kw = {**_DEFAULT_SYNTH_KW, **(base_synth_kw or {})}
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


class _P8CGlottalPatch:
    """Reusable context manager applying Stage P8 Track 8C glottal & loudness refinement.

    Composes cleanly with Track 8A (`_P8ASpectralPatch`) and Track 8B (`_P8BProsodyPatch`)
    in any `ExitStack` entry order, and falls back to identity for `zh_p7_preset="off"` or
    `imitation_strength == 0.0`.
    """

    def __init__(
        self,
        tgt_glottal: dict[str, Any] | None = None,
        *,
        strength: float | None = None,
        strength_scale: float = 1.0,
        max_drop_db_per_hop: float = 7.5,
        release_frames: int = 5,
        onset_frames: int = 2,
        stabilize_loudness: bool = True,
        limit_crest: bool = True,
        blend_target_phasor: bool = True,
        match_rd: bool = True,
        enable_lowf0_cushion: bool = True,
        suppress_subharm: bool = True,
        deep_f0_max_hz: float = 122.0,
        tilt_trim_db_per_oct: float = -0.12,
        enable_interpulse_cushion: bool = True,
    ) -> None:
        self.tgt_glottal = tgt_glottal
        self.strength = None if strength is None else float(np.clip(strength, 0.0, 1.0))
        self.strength_scale = float(np.clip(strength_scale, 0.0, 1.5))
        self.max_drop_db_per_hop = float(max_drop_db_per_hop)
        self.release_frames = int(release_frames)
        self.onset_frames = int(onset_frames)
        self.stabilize_loudness = bool(stabilize_loudness)
        self.limit_crest = bool(limit_crest)
        self.blend_target_phasor = bool(blend_target_phasor)
        self.match_rd = bool(match_rd)
        self.enable_lowf0_cushion = bool(enable_lowf0_cushion)
        self.suppress_subharm = bool(suppress_subharm)
        self.deep_f0_max_hz = float(deep_f0_max_hz)
        self.tilt_trim_db_per_oct = float(tilt_trim_db_per_oct)
        self.enable_interpulse_cushion = bool(enable_interpulse_cushion)
        self._stack: ExitStack | None = None
        self._call_state: dict[str, Any] = {}

    def _resolve_glottal(self, tgt_prof: Any | None, fallback_dict: dict[str, Any] | None) -> dict[str, Any] | None:
        if isinstance(self.tgt_glottal, dict):
            if "rd_med" in self.tgt_glottal and "f0_med_hz" in self.tgt_glottal:
                return self.tgt_glottal
            pid = str(getattr(tgt_prof, "profile_id", "") or "")
            if pid and isinstance(self.tgt_glottal.get(pid), dict):
                return self.tgt_glottal[pid]
        if tgt_prof is not None:
            p7_data = getattr(tgt_prof, "p7_data", None)
            if isinstance(p7_data, dict) and isinstance(p7_data.get("glottal"), dict):
                return p7_data["glottal"]
            if fallback_dict:
                return fallback_dict
            return glottal_dynamics_from_profile(tgt_prof)
        return fallback_dict

    def _eff_strength(self, raw_strength: float) -> float:
        rs = float(np.clip(raw_strength, 0.0, 1.0))
        if rs <= 1e-4:
            return 0.0
        if self.strength is not None:
            return float(np.clip(self.strength, 0.0, 1.0))
        return float(np.clip(rs * self.strength_scale, 0.0, 1.0))

    def __enter__(self) -> _P8CGlottalPatch:
        from exp_20_pybot_larynx.clone import xling_profile as _xp
        from exp_20_pybot_larynx.clone import zh_p7_runtime as _rt
        from exp_20_pybot_larynx.multilingual import renderer as _mr

        real_synth = _mr.synthesize_multilingual_native
        real_xling = _xp.apply_xling_clone_to_control
        real_glottal = _rt.apply_glottal_dynamics_to_ctrl
        real_v2 = _mr.synthesize_larynx_v2
        real_soft_limit = _rt.soft_limit_crest
        owner = self

        def _wrapped_synth(*args: Any, **kwargs: Any):
            params = kwargs.get("params")
            preset = kwargs.get("zh_p7_preset")
            if preset is None and params is not None and hasattr(params, "zh_p7_preset"):
                preset = getattr(params, "zh_p7_preset")
            prev_state = dict(owner._call_state)
            owner._call_state = {
                "in_synth": True,
                "zh_p7_preset": str(preset).strip().lower() if preset is not None else None,
                "clone_strength": float(kwargs.get("clone_strength", 0.90)),
                "clone_f0": kwargs.get("clone_f0"),
                "tgt_prof": kwargs.get("target_profile"),
                "base_phasor": None,
                "p8c_active": False,
                "p8c_deep_bass": False,
                "p8c_synth_kw": None,
            }
            try:
                return real_synth(*args, **kwargs)
            finally:
                owner._call_state = prev_state

        def _wrapped_xling(ctrl: LarynxControl, events: Sequence[Any], tgt_prof: Any, *args: Any, **kwargs: Any):
            out_ctrl, eff_ph, clone_meta = real_xling(ctrl, events, tgt_prof, *args, **kwargs)
            st = owner._call_state
            raw_s = float(kwargs.get("strength", st.get("clone_strength", 0.90)))
            st["tgt_prof"] = tgt_prof
            st["clone_strength"] = raw_s
            st["clone_f0"] = bool(kwargs.get("clone_f0", True))
            st["base_phasor"] = kwargs.get("base_coherent_phasor")
            preset_s = st.get("zh_p7_preset")
            if owner.blend_target_phasor and preset_s != "off" and _is_pure_zh_events(events):
                eff_s = owner._eff_strength(raw_s)
                if eff_s > 1e-4:
                    eff_ph = refine_coherent_phasor(eff_ph, tgt_prof, strength=eff_s)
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
            # Always run upstream (`_P8BProsodyPatch` + P7 glottal) first so 8B->3C order is invariant.
            out_ctrl, synth_kw = real_glottal(
                ctrl,
                events,
                tgt_glottal,
                strength=strength,
                clone_f0=clone_f0,
                apply_f0_declin=apply_f0_declin,
                smooth_boundaries=smooth_boundaries,
                stabilize_loudness=stabilize_loudness,
            )
            st = owner._call_state
            preset_s = st.get("zh_p7_preset")
            raw_s = float(st.get("clone_strength", strength))
            eff_s = owner._eff_strength(raw_s)
            if preset_s == "off" or eff_s <= 1e-4 or (events and not _is_pure_zh_events(events)):
                st["p8c_active"] = False
                st["p8c_deep_bass"] = False
                st["p8c_synth_kw"] = None
                return out_ctrl, synth_kw

            eff_g = owner._resolve_glottal(st.get("tgt_prof"), tgt_glottal)
            f0_med = float((eff_g or {}).get("f0_med_hz", 160.0) or 160.0)
            out_ctrl, p8c_kw = apply_zh_p8_glottal_to_control(
                out_ctrl,
                events,
                eff_g,
                strength=eff_s,
                clone_f0=bool(clone_f0),
                max_drop_db_per_hop=owner.max_drop_db_per_hop,
                release_frames=owner.release_frames,
                onset_frames=owner.onset_frames,
                stabilize_loudness=owner.stabilize_loudness,
                match_rd=owner.match_rd,
                enable_lowf0_cushion=owner.enable_lowf0_cushion,
                suppress_subharm=owner.suppress_subharm,
                deep_f0_max_hz=owner.deep_f0_max_hz,
                tilt_trim_db_per_oct=owner.tilt_trim_db_per_oct,
                base_synth_kw=synth_kw,
            )
            st["p8c_active"] = True
            st["p8c_deep_bass"] = bool(f0_med < owner.deep_f0_max_hz)
            st["p8c_synth_kw"] = dict(p8c_kw)
            return out_ctrl, p8c_kw

        def _wrapped_v2(ctrl: LarynxControl, *args: Any, **kwargs: Any):
            st = owner._call_state
            if st.get("p8c_active") and st.get("p8c_synth_kw") is not None:
                kw2 = dict(kwargs)
                p8c_kw = st["p8c_synth_kw"]
                if owner.suppress_subharm:
                    kw2["subharm_strength"] = 0.0
                if "ap_glottal_mod" in p8c_kw:
                    kw2["ap_glottal_mod"] = float(p8c_kw["ap_glottal_mod"])
                if "coh_mix" in p8c_kw:
                    kw2["coh_mix"] = float(p8c_kw["coh_mix"])
                if owner.blend_target_phasor:
                    eff_s = owner._eff_strength(float(st.get("clone_strength", 0.90)))
                    kw2["coherent_phasor"] = refine_coherent_phasor(
                        kw2.get("coherent_phasor"),
                        st.get("tgt_prof"),
                        strength=eff_s,
                    )
                y = real_v2(ctrl, *args, **kw2)
                if owner.enable_interpulse_cushion and st.get("p8c_deep_bass"):
                    y = _smooth_voiced_interpulse_cushion(y, ctrl, f0_thresh_hz=110.0, max_drop_db=15.0, max_boost_db=6.0)
                return y
            return real_v2(ctrl, *args, **kwargs)

        def _wrapped_soft_limit(wav: np.ndarray, *args: Any, **kwargs: Any):
            if not owner.limit_crest:
                return np.asarray(wav, dtype=np.float64).copy()
            return real_soft_limit(wav, *args, **kwargs)

        stack = ExitStack()
        stack.enter_context(patch.object(_mr, "synthesize_multilingual_native", _wrapped_synth))
        stack.enter_context(patch.object(_xp, "apply_xling_clone_to_control", _wrapped_xling))
        stack.enter_context(patch.object(_rt, "apply_glottal_dynamics_to_ctrl", _wrapped_glottal))
        stack.enter_context(patch.object(_mr, "synthesize_larynx_v2", _wrapped_v2))
        stack.enter_context(patch.object(_rt, "soft_limit_crest", _wrapped_soft_limit))
        self._stack = stack
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        self._call_state = {}
        stack = self._stack
        self._stack = None
        return stack.__exit__(exc_type, exc, tb) if stack is not None else False


__all__ = [
    "P8_GLOTTAL_SCHEMA",
    "_P8CGlottalPatch",
    "apply_zh_p8_glottal_to_control",
    "refine_coherent_phasor",
]
