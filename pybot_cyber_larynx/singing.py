"""Unified Singing Engine (`pybot_cyber_larynx.singing` — CyberLarynx v4).

Wraps Singer P19 (`PerformanceEngine`, `Recipe()` with `param_concat=True, natural_v2=True`)
and connects it cleanly to:
1. Native Singer P19 personas (`shion_male`, `hoshishio`, `sparkle_singer`, etc.) upgraded
   with Singing-Safe `Natural-v4` Dual-Carrier Harmonic Renderer (`lock_pitch=True`, `max|ΔF0| == 0.0 Hz`).
2. ANY 30-second enrolled `VoiceIdentity` (`voice=VoiceIdentity`) via Cross-Modal v4:
   - Uncompressed 513-bin `_TimbreV4Profile` + 3-tap unvoiced consonant Viterbi manifold.
   - Universal Singing Harmonic Core Guard (`d4c_blend_lo=0.0`, `bap[:, 0:2]` guarded near carrier).
   - Full Effective-Spectrum Power-LTAS (`glottal_tilt` + differential `wide_glottal` Rd tilt + `hf_lift=0.5`).
   - Acoustic-regime tessitura & persona calibration (`1.14x` deep male, `1.24x` mid-male,
     clean-persona `1.16x` slow-legato female, `1.26x` bright female).
   - STRICT musical pitch lock: `max|ΔF0| == 0.000000 Hz` (`atol=1e-9`) on both `control` and `carrier`.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d as gf

_THIS_DIR = Path(__file__).resolve().parent
_PYBOT_TTS_ROOT = _THIS_DIR.parent
_TRAJ_DIR = _PYBOT_TTS_ROOT / "exp_20_pybot_larynx" / "samples" / "zh_nat_p9" / "trajectory"
for _p in (str(_TRAJ_DIR), str(_PYBOT_TTS_ROOT), str(_PYBOT_TTS_ROOT / "legacy"), str(_PYBOT_TTS_ROOT.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pybot_singer.performance.engine import PerformanceEngine, Recipe, Render
from pybot_singer.performance.melody import Expression, PerformanceStyle
from pybot_singer.performance.source import _OCT, _SHAPES, glottal_table
from pybot_singer.performance.tract import VoiceProfile
from pybot_singer.personas import PERSONA_MAP, SingerParams
from pybot_singer.score import SongScore, parse_shorthand_score
from tools.naturalness.zh_p9_trajectory_match import DB, FREQ, rms_db, shape

from .acting import _apply_uv_viterbi
from .clone import CloneEngine, VoiceIdentity
from .core import CyberLarynx, NaturalV3Config, RenderConfig, RenderResult, render_natural_singing_harmonic


def built_in_score(name: str) -> SongScore:
    """Load one of Singer's original built-in Mandarin scores (`river`, `light`, `fast`)."""
    from pybot_singer.research import scores as sc

    mapping = {
        "river": sc.RIVER,
        "light": sc.LIGHT,
        "fast": sc.FAST,
    }
    key = name.lower().strip()
    if key not in mapping:
        raise KeyError(f"Unknown built-in score {name!r}; available: {sorted(mapping)}")
    return parse_shorthand_score(mapping[key])


def default_singer_params(persona_id: str = "hoshishio", *, seed: int = 2026) -> SingerParams:
    """Build SingerParams from Singer's persona table with dry/clean vocal defaults."""
    spec = PERSONA_MAP.get(persona_id, PERSONA_MAP["hoshishio"])
    kw = dict(spec["params"])
    kw["seed"] = int(seed)
    valid = {f for f in SingerParams.__dataclass_fields__}
    return SingerParams(**{k: v for k, v in kw.items() if k in valid})


def _nat_hf_lift_curve(hf_lift_db: float, low_demud_db: float) -> np.ndarray:
    c = np.zeros_like(FREQ)
    if hf_lift_db > 0.0:
        u_hi = np.clip((FREQ - 2600.0) / 4800.0, 0.0, 1.0)
        w_hi = u_hi * u_hi * (3.0 - 2.0 * u_hi)
        roll = np.clip((11600.0 - FREQ) / 1400.0, 0.0, 1.0)
        c += (hf_lift_db * DB) * w_hi * roll
    if low_demud_db > 0.0:
        c -= (low_demud_db * DB) * np.exp(-0.5 * ((FREQ - 260.0) / 110.0) ** 2)
    return c


def _rd_tilt_513(rd_arr: np.ndarray, f0_arr: np.ndarray, *, wide: bool = True) -> np.ndarray:
    delta_tbl, _ = glottal_table(wide=wide)
    x = np.clip((rd_arr - _SHAPES[0]) / (_SHAPES[1] - _SHAPES[0]), 0.0, len(_SHAPES) - 1.00001)
    i = x.astype(int)
    f = (x - i)[:, None]
    d_harm = delta_tbl[i] * (1.0 - f) + delta_tbl[i + 1] * f
    n_h = d_harm.shape[1]
    k_grid = np.clip(FREQ[None, :] / np.maximum(f0_arr[:, None], 60.0) - 1.0, 0.0, n_h - 1.001)
    k0 = k_grid.astype(np.int32)
    kf = k_grid - k0
    rows = np.arange(len(rd_arr))[:, None]
    return (1.0 - kf) * d_harm[rows, k0] + kf * d_harm[rows, k0 + 1]


class SingingEngine:
    """Zero-NN Physical Singing Engine (native Singer P19 OR Cross-Modal v4 cloned voice, strict pitch lock)."""

    def __init__(self, larynx: CyberLarynx | None = None, clone_engine: CloneEngine | None = None):
        self.larynx = larynx or CyberLarynx(RenderConfig(mode="harmonic", wide_glottal=True))
        self.clone_engine = clone_engine
        self._native_engine: PerformanceEngine | None = None

    def _get_engine(self, profile: VoiceProfile | None = None, style: PerformanceStyle | None = None) -> PerformanceEngine:
        if profile is None and style is None:
            if self._native_engine is None:
                self._native_engine = PerformanceEngine(Recipe())
            return self._native_engine
        return PerformanceEngine(Recipe(), profile=profile or VoiceProfile(), style=style or PerformanceStyle())

    def sing(
        self,
        score: SongScore | str,
        *,
        voice: VoiceIdentity | None = None,
        persona_id: str | None = None,
        params: SingerParams | None = None,
        expression: Expression | None = None,
        style: PerformanceStyle | None = None,
        transpose_st: float | None = None,
        timbre_strength: float | None = None,
        mid_viterbi_mix: float | None = None,
        edge_viterbi_mix: float | None = None,
        seed: int = 2026,
    ) -> tuple[RenderResult, Render]:
        """Sing a `SongScore` (or shorthand string / `'river'|'light'|'fast'`) with strict `max|ΔF0| == 0.0 Hz`."""
        if isinstance(score, str):
            s_strip = score.strip()
            score_obj = built_in_score(s_strip) if ("\n" not in s_strip and ":" not in s_strip) else parse_shorthand_score(s_strip)
        else:
            score_obj = score

        # 1. Native Singer P19 upgraded with Singing-Safe Natural-v4 Dual-Carrier (`lock_pitch=True`)
        if voice is None:
            pid = persona_id or "hoshishio"
            p = params or default_singer_params(pid, seed=seed)
            if transpose_st is not None:
                p = replace(p, transpose_st=float(transpose_st))
            eng = self._get_engine(style=style)
            ren = eng.render(score_obj, p, expression=expression)
            v_nat = ren.control.voiced & (ren.control.f0_hz > 55.0)
            f_p10 = float(np.percentile(ren.control.f0_hz[v_nat], 10)) if v_nat.any() else 200.0
            nat_cfg = NaturalV3Config(
                d4c_blend_lo=0.14, d4c_blend_hi=0.55, hf_lift_db=2.2, low_demud_db=0.6,
                relief_boost=0.16, smooth_uv_sigma=1.5, smooth_env_jumps=True, smooth_f0=False,
                harm_bw_rad=0.38, offset_ramp_ms=8.5, aperture_gate=True, room_air_dbfs=-54.0,
            )
            hpf_fac = 0.68 if f_p10 > 210.0 else 0.0
            res = render_natural_singing_harmonic(
                ren.control,
                carrier=ren.meta.get("carrier"),
                nat_cfg=nat_cfg,
                render_cfg=RenderConfig(mode="harmonic", wide_glottal=True, seed=p.seed),
                lead_ms=ren.meta.get("lead_ms"),
                poles=ren.meta.get("poles"),
                hpf_factor=hpf_fac,
            )
            np.testing.assert_allclose(res.ctrl.f0_hz, ren.control.f0_hz, rtol=0.0, atol=1e-9)
            res.meta.update(dict(task="sing", title=score_obj.title, speaker=f"native_{pid}", transpose_st=p.transpose_st, engine="cyber_larynx_v4"))
            return res, ren

        # 2. Cloned Singing v4 (TimbreV4 513-bin + Harmonic Core Guard + Effective LTAS + UV Manifold + Natural-v4 Carrier)
        import exp22_direct as e22d
        import exp23_likeness as e23
        import exp24_traj_vc as e24

        is_m = voice.is_male
        is_deep_m = bool(is_m and voice.hz < 120.0)
        m30 = voice.handle["m30"]
        tv4 = self.clone_engine._v4_profiles.get(voice.name) if self.clone_engine is not None else None
        is_leg = bool((not is_m) and (tv4 is not None and tv4.is_slow_legato))

        base_pid = persona_id or ("shion_male" if is_m else "hoshishio")
        p = params or default_singer_params(base_pid, seed=seed)
        if is_leg and params is None and persona_id is None:
            p = replace(
                p, gender_vtln=1.00, brightness_db=0.0, clearness_q=0.04, openness=0.0, tension_rd=0.0,
                singers_formant_db=0.0, air_db=0.0, soprano_tuning=0.0, vibrato_depth_cents=4.0, overshoot_cents=6.0,
            )

        if transpose_st is not None:
            p = replace(p, transpose_st=float(transpose_st))
        else:
            midi_notes = [n.midi for n in score_obj.notes if n.midi > 0]
            if midi_notes:
                med_hz = 440.0 * (2.0 ** ((float(np.median(midi_notes)) - 69.0) / 12.0))
                ratio = 1.14 if is_deep_m else (1.24 if is_m else (1.16 if is_leg else 1.26))
                auto_st = float(np.clip(round(12.0 * np.log2((voice.hz * ratio) / max(80.0, med_hz))), -12.0, 12.0))
                p = replace(p, transpose_st=auto_st)

        vp = voice.to_singer_voice_profile()
        eng = self._get_engine(profile=vp, style=style)
        ren = eng.render(score_obj, p, expression=expression)

        car_orig = ren.meta.get("carrier")
        car_ad = (car_orig or ren.control).copy()
        ctrl_ad = ren.control.copy()

        env_pool = tv4.env_513_raw if tv4 is not None else m30.env_513_shape
        bap_pool = tv4.bap_d4c_pool if tv4 is not None else m30.bap_pool
        ltas_goal_base = tv4.ltas_v_513 if tv4 is not None else voice.ltas_v
        ltas_bias_use = tv4.voc_ltas_bias_cl if tv4 is not None else m30.prof["voc_ltas_bias"]
        std_513_use = tv4.std_513_raw if tv4 is not None else m30.tgt_std_513
        beta_tgt_use = tv4.beta_env_tgt_513 if tv4 is not None else m30.beta_env_tgt
        ltas_uv_use = (tv4.ltas_uv_513 if (tv4 is not None and tv4.ltas_uv_513 is not None) else voice.ltas_uv)

        if is_deep_m:
            d_edge, d_mid, d_ltas = 0.92, 0.68, 0.94
            p2_mix, p2_mid, sf_prot, v_smooth = 0.66, 0.64, 0.18, 0.95
            bap_b1_cap, uv_vit_w, d4c_hi, harm_bw = 0.06, 0.65, 0.58, 0.46
        elif is_m:
            d_edge, d_mid, d_ltas = 0.92, 0.52, 0.94
            p2_mix, p2_mid, sf_prot, v_smooth = 0.58, 0.52, 0.18, 1.15
            bap_b1_cap, uv_vit_w, d4c_hi, harm_bw = 0.04, 0.70, 0.60, 0.46
        elif is_leg:
            d_edge, d_mid, d_ltas = 0.90, 0.66, 0.94
            p2_mix, p2_mid, sf_prot, v_smooth = 0.60, 0.56, 0.0, 0.50
            bap_b1_cap, uv_vit_w, d4c_hi, harm_bw = 0.03, 0.80, 0.54, 0.46
        else:
            d_edge, d_mid, d_ltas = 0.86, 0.48, 0.92
            p2_mix, p2_mid, sf_prot, v_smooth = 0.38, 0.30, 0.24, 0.0
            bap_b1_cap, uv_vit_w, d4c_hi, harm_bw = 0.03, 0.72, 0.56, 0.44

        edge_w = float(edge_viterbi_mix) if edge_viterbi_mix is not None else d_edge
        mid_w = float(mid_viterbi_mix) if mid_viterbi_mix is not None else d_mid
        ltas_w = float(timbre_strength) if timbre_strength is not None else d_ltas
        hf_lift_db = 0.5

        n = len(car_ad.voiced)
        v = car_ad.voiced & (car_ad.f0_hz > 55.0)
        if v.any():
            vi = np.flatnonzero(v)
            adj = np.r_[np.diff(vi) == 1, False]

            tr_full = np.zeros(n, dtype=np.float64)
            long_nuclei = []
            for sp in ren.plan.phone_spans:
                a, b = max(0, int(sp.start_fr)), min(n, int(sp.end_fr))
                if b <= a:
                    continue
                if sp.role == "onset":
                    tr_full[a:b] = np.maximum(tr_full[a:b], 0.85)
                    tr_full[max(0, b - 1) : min(n, b + 2)] = np.maximum(tr_full[max(0, b - 1) : min(n, b + 2)], 0.55)
                elif sp.voiced and sp.role == "nucleus" and (b - a) >= 10:
                    loc = np.flatnonzero((vi >= a) & (vi < b))
                    if len(loc) >= 8:
                        long_nuclei.append(loc)
            tr_v = gf(tr_full, 1.0)[vi].clip(0.0, 1.0)

            env_car = shape(car_ad.log_env[vi])
            lv_car = rms_db(car_ad.log_env[vi])
            f0_v = car_ad.f0_hz[vi]

            hi_sc = float(np.clip((voice.hz / 185.0) ** 0.25, 0.96, 1.16))
            knots = np.array([0, 260, 380, 540, 2400 * hi_sc, 3000 * hi_sc, 3700 * hi_sc, 12000])
            is_mid = np.interp(FREQ, knots, [0, 0, 0.65, 1.0, 1.0, 0.55, 0, 0])[None, :]
            sf_ring = np.exp(-0.5 * ((FREQ - 3000.0) / 380.0) ** 2)[None, :]

            m32_s = e24._m32_from_513(env_car)
            m32_al = (m32_s - m32_s.mean(0)) * np.clip(m30.sd_t1 / (m32_s.std(0) + 0.20), 0.70, 1.40) + m30.mu_t1
            m32_w = ((m32_al - m30.mu_t1) / (0.45 + 0.55 * m30.sd_t1)) * m30._w_spec
            X3 = e24._stack_3tap(m32_w, adjacent=adj, lag=4, side_w=0.58)
            f0_q = 0.12 * np.clip(np.log2(np.maximum(f0_v, 55.0) / np.median(f0_v)), -0.5, 0.5)
            lv_q = 0.20 * np.clip((lv_car - np.median(lv_car)) / 22.0, -0.75, 0.45)
            q1 = np.column_stack([X3, f0_q, lv_q, np.full(len(vi), 0.15 * float(voice.bap_v[0])), np.full(len(vi), 0.10 * float(voice.bap_v[1]))]).astype(np.float32)

            logits1 = (2.0 * q1) @ m30.keys.T + m30.bias
            logits1 -= logits1.max(axis=1, keepdims=True)
            sel1 = e22d._viterbi_target_513(np.maximum(logits1 / m30.temp, -45.0).astype(np.float64), m30.adjacent, m30.adv2, restart_pen=2.4)

            tgt1_513 = env_pool[sel1].copy()
            tgt1_bap = np.clip(bap_pool[sel1], 0.004, 0.88)
            j1 = np.r_[False, (np.diff(sel1) != 1) & (np.diff(sel1) != 2)]
            if j1.any():
                jw1 = gf(j1.astype(float), 0.95).clip(0.0, 1.0)[:, None]
                tgt1_513 = tgt1_513 + 0.70 * jw1 * (gf(tgt1_513, 0.90, axis=0) - tgt1_513)
                tgt1_bap = tgt1_bap + 0.70 * jw1 * (gf(tgt1_bap, 0.90, axis=0) - tgt1_bap)
            if v_smooth > 0.0:
                for loc in long_nuclei:
                    tgt1_513[loc] = gf(tgt1_513[loc], v_smooth, axis=0, mode="nearest")
                    tgt1_bap[loc] = gf(tgt1_bap[loc], v_smooth, axis=0, mode="nearest")

            w_spec1 = (edge_w * (1.0 - is_mid) + mid_w * is_mid) * (1.0 - 0.50 * tr_v[:, None]) * (1.0 - sf_prot * sf_ring)
            fused = (1.0 - w_spec1) * env_car + w_spec1 * tgt1_513

            if len(fused) >= 15:
                x_lv = np.clip((lv_car - np.median(lv_car)) / 10.0, -1.8, 1.4)
                x_f0 = np.clip(12.0 * np.log2(np.maximum(f0_v, 55.0) / np.median(f0_v)) / 6.0, -1.8, 1.8)
                d_be = beta_tgt_use - m30.beta_env_src
                fused = fused + 0.72 * (1.0 - w_spec1) * (x_lv[:, None] * d_be[0][None, :] + 0.40 * x_f0[:, None] * d_be[1][None, :]).clip(-0.65, 0.65)

            sel_final, tgt2_bap = sel1, tgt1_bap
            if p2_mix > 0.0 and len(fused) >= 12:
                m32_f = e24._m32_from_513(fused)
                m32_fw = ((m32_f - m30.mu_t1) / (0.45 + 0.55 * m30.sd_t1)) * m30._w_spec
                X3_f = e24._stack_3tap(m32_fw, adjacent=adj, lag=4, side_w=0.58)
                q2 = np.column_stack([X3_f, f0_q, lv_q, 0.15 * m30.bap_pool[sel1, 0], 0.10 * m30.bap_pool[sel1, 1]]).astype(np.float32)
                logits2 = (2.0 * q2) @ m30.keys.T + m30.bias_raw
                logits2 -= logits2.max(axis=1, keepdims=True)
                sel2 = e22d._viterbi_target_513(np.maximum(logits2 / (m30.temp * 0.95), -45.0).astype(np.float64), m30.adjacent, m30.adv2, restart_pen=2.6)
                t2_513 = env_pool[sel2].copy()
                tgt2_bap = np.clip(bap_pool[sel2], 0.004, 0.88)
                j2 = np.r_[False, (np.diff(sel2) != 1) & (np.diff(sel2) != 2)]
                if j2.any():
                    jw2 = gf(j2.astype(float), 0.95).clip(0.0, 1.0)[:, None]
                    t2_513 = t2_513 + 0.70 * jw2 * (gf(t2_513, 0.90, axis=0) - t2_513)
                    tgt2_bap = tgt2_bap + 0.70 * jw2 * (gf(tgt2_bap, 0.90, axis=0) - tgt2_bap)
                if v_smooth > 0.0:
                    for loc in long_nuclei:
                        t2_513[loc] = gf(t2_513[loc], v_smooth, axis=0, mode="nearest")
                        tgt2_bap[loc] = gf(tgt2_bap[loc], v_smooth, axis=0, mode="nearest")
                wp2 = (p2_mix * (1.0 - is_mid) + (p2_mix * p2_mid) * is_mid) * (1.0 - 0.50 * tr_v[:, None]) * (1.0 - sf_prot * sf_ring)
                fused = (1.0 - wp2) * fused + wp2 * t2_513
                sel_final = sel2

            if len(fused) >= 20:
                cm = fused.mean(axis=0)
                cs = fused.std(axis=0) + 1e-4
                gs = gf(np.clip(std_513_use / cs, 0.88, 1.34), 9.0)
                fused = cm[None, :] + (fused - cm[None, :]) * (0.72 * gs + 0.28)[None, :]

            fused = fused + 0.11 * (fused - gf(fused, 5.0, axis=1))

            if car_ad.rd is not None:
                rd_t = gf(m30.rd_pool[sel_final], 2.2)
                car_ad.rd[vi] = np.clip(0.65 * car_ad.rd[vi] + 0.35 * rd_t, 0.58, 1.95)
                rd_shift = float(np.clip(0.75 * (voice.base_rd - float(np.median(car_ad.rd[vi]))), -0.40, 0.40))
                car_ad.rd[vi] = np.clip(car_ad.rd[vi] + rd_shift, 0.55, 2.05)
                if ctrl_ad.rd is not None:
                    ctrl_ad.rd[vi] = car_ad.rd[vi].copy()

            if ltas_w > 0.0 and len(fused) >= 15:
                eff_f = fused.copy()
                if car_ad.glottal_tilt_db_per_oct is not None:
                    eff_f = eff_f + car_ad.glottal_tilt_db_per_oct[vi, None] * (DB * _OCT[None, :])
                eff_f = eff_f + _nat_hf_lift_curve(hf_lift_db, 0.5)[None, :]
                if car_ad.rd is not None:
                    eff_f = eff_f + 0.70 * (
                        _rd_tilt_513(car_ad.rd[vi], f0_v, wide=True)
                        - _rd_tilt_513(np.full(len(vi), voice.base_rd, dtype=np.float64), f0_v, wide=True)
                    )
                cur_ltas = e23.power_ltas(shape(eff_f))
                goal_ltas = ltas_goal_base + 0.48 * ltas_bias_use
                corr = gf(goal_ltas - cur_ltas, 7.0).clip(-1.60, 1.60)
                fused = fused + ltas_w * corr[None, :]

            delta_env = fused - env_car
            car_ad.log_env[vi] = fused + DB * (lv_car - rms_db(fused))[:, None]
            v_ctrl = ctrl_ad.voiced & (ctrl_ad.f0_hz > 55.0)
            both_v = v & v_ctrl
            if both_v.any():
                bi = np.flatnonzero(both_v)
                pos_b = np.searchsorted(vi, bi)
                lv_c = rms_db(ctrl_ad.log_env[bi])
                e_c = shape(ctrl_ad.log_env[bi]) + delta_env[pos_b]
                ctrl_ad.log_env[bi] = e_c + DB * (lv_c - rms_db(e_c))[:, None]

            bap_t = np.clip(0.40 * tgt1_bap + 0.60 * tgt2_bap, 0.004, 0.88)
            tail_soft = np.clip((car_ad.bap[vi, 0] - 0.45) / 0.35, 0.0, 1.0)[:, None]
            bw_b = np.array([0.20, 0.25, 0.70, 0.70, 0.70, 0.70])[None, :] * (1.0 - 0.70 * tail_soft)
            bap_new = (1.0 - bw_b) * car_ad.bap[vi] + bw_b * bap_t
            bap_new[:, 0] = np.minimum(bap_new[:, 0], car_ad.bap[vi, 0] + 0.03)
            bap_new[:, 1] = np.minimum(bap_new[:, 1], car_ad.bap[vi, 1] + bap_b1_cap)
            car_ad.bap[vi] = np.clip(bap_new, 0.004, 0.90)
            if both_v.any():
                bi = np.flatnonzero(both_v)
                ctrl_ad.bap[bi] = np.clip(0.80 * car_ad.bap[bi] + 0.20 * ctrl_ad.bap[bi], 0.004, 0.92)

        lv_all_c = rms_db(ctrl_ad.log_env)
        uv_act = (~ctrl_ad.voiced) & (lv_all_c > float(np.percentile(lv_all_c, 92)) - 28.0)
        if uv_act.sum() >= 10:
            ui = np.flatnonzero(uv_act)
            e_u = shape(ctrl_ad.log_env[ui])
            e_u = _apply_uv_viterbi(e_u, ui, m30, w_uv=uv_vit_w)
            uv_corr = gf(ltas_uv_use - e23.power_ltas(e_u), 20.0).clip(-0.65, 0.65)
            e_u2 = e_u + 0.65 * uv_corr[None, :]
            ctrl_ad.log_env[ui] = e_u2 + DB * (lv_all_c[ui] - rms_db(e_u2))[:, None]

        np.testing.assert_allclose(ctrl_ad.f0_hz, ren.control.f0_hz, rtol=0.0, atol=1e-9)
        if car_orig is not None:
            np.testing.assert_allclose(car_ad.f0_hz, car_orig.f0_hz, rtol=0.0, atol=1e-9)

        nat_cfg = NaturalV3Config(
            d4c_blend_lo=0.0, d4c_blend_hi=d4c_hi, hf_lift_db=hf_lift_db, low_demud_db=0.5,
            relief_boost=0.16, smooth_uv_sigma=1.3, smooth_env_jumps=True, smooth_f0=False,
            harm_bw_rad=harm_bw, offset_ramp_ms=8.5, aperture_gate=True, room_air_dbfs=-53.0,
        )
        res = render_natural_singing_harmonic(
            ctrl_ad,
            carrier=car_ad if car_orig is not None else None,
            nat_cfg=nat_cfg,
            render_cfg=RenderConfig(mode="harmonic", wide_glottal=True, seed=p.seed),
            lead_ms=ren.meta.get("lead_ms"),
            poles=ren.meta.get("poles"),
            hpf_factor=0.76,
        )
        res.meta.update(
            dict(
                task="sing",
                title=score_obj.title,
                speaker=voice.name,
                base_persona=base_pid,
                transpose_st=p.transpose_st,
                engine="cyber_larynx_v4",
            )
        )
        return res, ren
