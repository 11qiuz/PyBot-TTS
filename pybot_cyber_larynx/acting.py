"""Unified Expressive Acting Engine (`pybot_cyber_larynx.acting` — CyberLarynx v4).

Wraps Expressive E25 (`Actor`, `Options(renderer="flow", inflection="context",
articulation="full", headroom_db=7.0)`) and seamlessly connects it to:
1. Native E25 voice (`voice=None`) -> 100% faithful E25 expressive speech, emotions,
   dialogue focus, and nonverbal paralinguistics (laughs, sighs, sobs, whispers, gasps).
2. ANY 30-second enrolled `VoiceIdentity` (`voice=VoiceIdentity`) -> Cross-Modal v4
   acting transfer: `_TimbreV4Profile` uncompressed 513-bin + Coherence-D4C, mid-male
   diagonal alignment + adult-male VTLN (`0.80/0.84/0.89`) + anchored F0 cap (`1.44x`),
   gentle 3-tap unvoiced consonant Viterbi manifold (`0.30`), 2-pass whisper cavity +
   voiced-weighted whisper LTAS + mid-male breathy whisper murmur, single non-stacked
   `hf_lift_db=2.6`, and utterance-F0 zero-phase Butterworth HPF (`factor=0.68`).
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d as gf

_THIS_DIR = Path(__file__).resolve().parent
_PYBOT_TTS_ROOT = _THIS_DIR.parent
_TRAJ_DIR = _PYBOT_TTS_ROOT / "exp_20_pybot_larynx" / "samples" / "zh_nat_p9" / "trajectory"
for _p in (str(_TRAJ_DIR), str(_PYBOT_TTS_ROOT), str(_PYBOT_TTS_ROOT / "legacy"), str(_PYBOT_TTS_ROOT.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp_20_pybot_larynx.expressive.acting.intent import ActorState
from exp_20_pybot_larynx.expressive.acting.pulse import Excitation
from exp_20_pybot_larynx.expressive.acting.render import Actor, Options, Performance
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env
from pybot_singer.performance.source import _OCT
from tools.naturalness.zh_p9_trajectory_match import DB, FREQ, _covariance_map, interp, rms_db, shape

from .clone import CloneEngine, VoiceIdentity
from .core import (
    CyberLarynx,
    ExcitationState,
    NaturalV3Config,
    RenderConfig,
    RenderResult,
    apply_f0_adaptive_hpf,
)


def default_e25_options(*, seed: int = 800, intensity: float = 0.9, stability: float = 0.55) -> Options:
    """Verified E25 recommended configuration (`flow + context + full`, headroom 7 dB)."""
    return Options(
        intensity=intensity,
        stability=stability,
        auto_breath=True,
        seed=seed,
        spectral=True,
        source=True,
        renderer="flow",
        calibration=True,
        joint=True,
        rhythm=True,
        inflection="context",
        coordination=True,
        landmarks=True,
        articulation="full",
        projection=True,
        actions=True,
        headroom_db=7.0,
    )


def _collect_e25_kb_envs(actor: Actor) -> np.ndarray:
    """Collect neutral Stage7 E25 vowel envelopes for cross-gender Bures-Wasserstein alignment."""
    envs = []
    for _k, item in actor.voice.kb.fin_f.items():
        if hasattr(item, "cep") and item.cep is not None and len(item.cep):
            c = item.cep
            step = max(1, len(c) // 6)
            for tok in c[::step]:
                e = cep_to_log_env(tok)
                if e.ndim == 2 and len(e) >= 3:
                    envs.append(shape(e[1:-1]))
    return np.vstack(envs)


def _nonlinear_vtln_axis(voice: VoiceIdentity, ref_hz: float) -> np.ndarray:
    """Anatomical frequency-dependent VTLN warp (stronger pharyngeal/F1 shift, moderate F3/F4)."""
    if voice.is_male:
        r_lo = float(np.clip((voice.hz / max(75.0, ref_hz)) ** 0.28, 0.75, 0.96))
        r_mid = float(np.clip((voice.hz / max(75.0, ref_hz)) ** 0.22, 0.80, 0.97))
        r_hi = float(np.clip((voice.hz / max(75.0, ref_hz)) ** 0.15, 0.86, 0.99))
        r_f = np.interp(FREQ, [0.0, 650.0, 1500.0, 3200.0, 6000.0, 12000.0], [r_lo, r_lo, r_mid, r_hi, r_hi, 1.0])
    else:
        r_lo = float(np.clip((voice.hz / max(75.0, ref_hz)) ** 0.20, 0.92, 1.12))
        r_hi = float(np.clip((voice.hz / max(75.0, ref_hz)) ** 0.14, 0.94, 1.08))
        r_f = np.interp(FREQ, [0.0, 900.0, 3000.0, 7000.0, 12000.0], [r_lo, r_lo, r_hi, r_hi, 1.0])
    return np.clip(FREQ / r_f, 0.0, FREQ[-1])


def _acting_span_masks(perf: Performance, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Extract syllable start/split markers and consonant-onset transition weights from E25 spans."""
    syl_start = np.zeros(n, dtype=bool)
    tr = np.zeros(n, dtype=np.float64)
    for sp in perf.spans:
        a = max(0, min(n - 1, int(sp.start_fr)))
        s = max(0, min(n - 1, int(sp.split_fr)))
        b = max(0, min(n, int(sp.end_fr)))
        syl_start[a] = True
        syl_start[s] = True
        if s > a:
            tr[a:s] = np.maximum(tr[a:s], 0.85)
        tr[max(0, s - 1) : min(n, s + 3)] = np.maximum(tr[max(0, s - 1) : min(n, s + 3)], 0.70)
        if b > 0:
            tr[max(0, b - 2) : min(n, b + 1)] = np.maximum(tr[max(0, b - 2) : min(n, b + 1)], 0.45)
    return syl_start, gf(tr, 1.0).clip(0.0, 1.0)


def _apply_uv_viterbi(e_u: np.ndarray, ui_abs: np.ndarray, m30, w_uv: float = 0.70) -> np.ndarray:
    """3-tap contiguous Viterbi unvoiced consonant manifold alignment from speaker enrollment."""
    import exp22_direct as e22d
    import exp24_traj_vc as e24

    if w_uv <= 0.0 or m30.u_env_513 is None or len(ui_abs) < 6 or len(m30.u_env_513) < 20:
        return e_u
    adj_u = np.r_[np.diff(ui_abs) == 1, False]
    U_s = e24._m32_from_513(e_u)
    U_al = (U_s - U_s.mean(0)) * np.clip(m30.u_sd / (U_s.std(0) + 0.20), 0.72, 1.38) + m30.u_mu
    U_w = ((U_al - m30.u_mu) / (0.50 + 0.50 * m30.u_sd)) * np.sqrt(e24._UV32_W / e24._UV32_W.sum())[None, :]
    q_u = e24._stack_3tap(U_w, adjacent=adj_u, lag=2, side_w=0.45).astype(np.float32)
    lu = (2.0 * q_u) @ m30.u_keys.T + m30.u_bias
    lu -= lu.max(axis=1, keepdims=True)
    sel_u = e22d._viterbi_target_513(np.maximum(lu / 0.16, -40.0).astype(np.float64), m30.u_adj, m30.u_adv2, restart_pen=1.8)
    w_f = np.interp(FREQ, [0, 600, 1800, 3800, 7000, 12000], [0.85, 0.85, 0.55, 0.55, 0.80, 0.80])[None, :]
    return (1.0 - w_uv * w_f) * e_u + (w_uv * w_f) * m30.u_env_513[sel_u]


class ActingEngine:
    """Zero-NN Expressive Acting & Paralinguistics Engine (native E25 or Cross-Modal v4 cloned voice)."""

    def __init__(self, larynx: CyberLarynx | None = None, clone_engine: CloneEngine | None = None):
        self.larynx = larynx or CyberLarynx(RenderConfig(mode="auto", wide_glottal=True))
        self.clone_engine = clone_engine
        self._actor: Actor | None = None
        self._e25_kb_envs: np.ndarray | None = None
        self._v4_bw_cache: dict[tuple[str, float], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        # Single non-stacked Natural-v3 Acting renderer (`hf_lift_db=2.6`, clean whisper Clk < 6.80)
        nat_act = NaturalV3Config(
            d4c_blend_lo=0.14,
            d4c_blend_hi=0.55,
            hf_lift_db=2.6,
            low_demud_db=0.8,
            relief_boost=0.20,
            smooth_uv_sigma=1.0,
        )
        self._act_v4_larynx = CyberLarynx(
            RenderConfig(mode="harmonic", wide_glottal=True, natural_v3=True, natural_v4=False, nat_cfg=nat_act)
        )

    @property
    def actor(self) -> Actor:
        if self._actor is None:
            self._actor = Actor()
        return self._actor

    def _get_e25_bw_v4(
        self, voice: VoiceIdentity, warped_axis: np.ndarray, tag: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import exp24_traj_vc as e24

        if self._e25_kb_envs is None:
            self._e25_kb_envs = _collect_e25_kb_envs(self.actor)
        key = (voice.name, tag)
        if key not in self._v4_bw_cache:
            m30 = voice.handle["m30"]
            E_w = shape(interp(self._e25_kb_envs, FREQ, warped_axis))
            X1 = e24._m32_from_513(E_w)
            Y1 = e24._m32_from_513(m30.env_513_shape)
            self._v4_bw_cache[key] = (
                X1.mean(axis=0),
                X1.std(axis=0) + 0.18,
                _covariance_map(X1, Y1, 0.18).astype(np.float64),
            )
        return self._v4_bw_cache[key]

    def act(
        self,
        script_text: str,
        *,
        voice: VoiceIdentity | None = None,
        mode: str = "auto",
        state: ActorState | None = None,
        options: Options | None = None,
        render_mode: str | None = None,
        timbre_strength: float | None = None,
        mid_viterbi_mix: float | None = None,
        edge_viterbi_mix: float | None = None,
    ) -> tuple[RenderResult, Performance]:
        """Plan and render an expressive Mandarin script in native E25 voice OR Cross-Modal v4 cloned voice."""
        opts = options or default_e25_options()
        perf = self.actor.plan(script_text, mode=mode, state=state, options=opts)
        ctrl = perf.ctrl.copy()
        n = len(ctrl.voiced)

        exc_raw = Excitation.from_performance(perf)
        exc = ExcitationState(
            pressure=exc_raw.pressure.copy(),
            leak=exc_raw.leak.copy(),
            constrict=exc_raw.constrict.copy(),
            irregular=exc_raw.irregular.copy(),
            excess=exc_raw.excess.copy(),
        )

        # Native E25 voice -> 100% faithful Expressive E25 pulse rendering
        if voice is None:
            rmode = render_mode or "pulse"
            res = self.larynx.render(ctrl, mode=rmode, seed=opts.seed, excitation=exc, phase=self.actor.voice.phase)
            res.meta.update(
                dict(
                    task="act",
                    speaker="native_e25",
                    events=[ev.kind for ev in perf.events],
                    has_nonmodal=exc.has_nonmodal(),
                )
            )
            return res, perf

        import exp22_direct as e22d
        import exp23_likeness as e23
        import exp24_traj_vc as e24
        import exp24_v2 as e24v2

        ev_mask = np.zeros(n, dtype=bool)
        for ev in perf.events:
            if ev.kind in ("laugh", "chuckle", "sigh", "sob", "whimper", "gasp", "catch", "refill", "exhale", "breath"):
                ev_mask[max(0, ev.start_fr) : min(n, ev.end_fr)] = True
        whisper_mask = (exc.leak > 0.45) & (~ev_mask)

        m30 = voice.handle["m30"]
        tv4 = self.clone_engine._v4_profiles.get(voice.name) if self.clone_engine is not None else None
        ref_hzs = [d.base.reference_hz for d in perf.deliveries if d.base.reference_hz > 60.0]
        src_ref_hz = float(np.median(ref_hzs)) if ref_hzs else 238.0
        syl_start_full, tr_full = _acting_span_masks(perf, n)

        is_m = voice.is_male
        is_mid_male = bool(is_m and voice.hz >= 120.0)
        use_tv4_bap = bool(tv4 is not None and (not is_m or is_mid_male))

        env_pool = tv4.env_513_raw if tv4 is not None else m30.env_513_shape
        bap_pool = tv4.bap_d4c_pool if use_tv4_bap else m30.bap_pool
        ltas_goal_base = tv4.ltas_v_513 if tv4 is not None else voice.ltas_v
        ltas_bias_use = tv4.voc_ltas_bias_cl if tv4 is not None else m30.prof["voc_ltas_bias"]
        bap_mean_use = tv4.bap_d4c_mean if use_tv4_bap else m30.prof["bap_v"]
        bap_bias_use = tv4.voc_bap_bias_cl if use_tv4_bap else m30.prof["voc_bap_bias"]
        std_513_use = tv4.std_513_raw if tv4 is not None else m30.tgt_std_513
        beta_tgt_use = tv4.beta_env_tgt_513 if tv4 is not None else m30.beta_env_tgt
        ltas_uv_use = (tv4.ltas_uv_513 if (tv4 is not None and tv4.ltas_uv_513 is not None) else voice.ltas_uv)

        out = ctrl.copy()
        v = out.voiced & (out.f0_hz > 55.0)
        lv_all = rms_db(out.log_env)
        act_th = float(np.percentile(lv_all, 92)) - 28.0 if n >= 10 else -60.0

        if is_mid_male:
            r_f = np.interp(FREQ, [0.0, 650.0, 1500.0, 3200.0, 6000.0, 12000.0], [0.80, 0.80, 0.84, 0.89, 0.89, 1.0])
            warped_axis = np.clip(FREQ / r_f, 0.0, FREQ[-1])
        else:
            warped_axis = _nonlinear_vtln_axis(voice, src_ref_hz)
        do_warp = float(np.max(np.abs(warped_axis - FREQ))) > 25.0
        mu_e25, sd_e25, bw_map = self._get_e25_bw_v4(voice, warped_axis, 0.80 if is_mid_male else 0.0)

        bw_w = (0.0 if is_mid_male else 1.0) if is_m else 0.15
        edge_w = float(edge_viterbi_mix) if edge_viterbi_mix is not None else (0.92 if is_m else 0.84)
        ltas_w = float(timbre_strength) if timbre_strength is not None else (0.94 if is_m else 0.88)
        if is_mid_male:
            mid_min, mid_max = 0.44, 0.82
            pass2_mix, pass2_mid_scale = 0.74, 0.70
            w_lvl_tgt, f0_pull_w = 0.44, 0.26
        elif is_m:
            mid_min, mid_max = 0.35, 0.76
            pass2_mix, pass2_mid_scale = 0.70, 0.64
            w_lvl_tgt, f0_pull_w = 0.36, 0.20
        else:
            mid_min, mid_max = 0.16, 0.48
            pass2_mix, pass2_mid_scale = 0.40, 0.32
            w_lvl_tgt, f0_pull_w = 0.10, 0.08
        if mid_viterbi_mix is not None:
            mid_max = float(mid_viterbi_mix)
            mid_min = min(mid_min, mid_max)

        restart_p1 = 1.90 if is_m else 2.60
        restart_p2 = 2.00 if is_m else 2.80
        j_smooth, j_sigma = (0.55, 0.75) if is_m else (0.78, 1.00)
        tr_mid_guard, soft_mid_guard, flux_tr_guard = (0.78, 0.48, 0.40) if is_m else (0.78, 0.45, 0.25)
        rd_traj_w = 0.45 if is_m else 0.0
        phon_w = 0.80 if is_m else 0.75
        gv_w, gv_cap = (0.78, 1.35) if is_m else (0.48, 1.30)
        contrast_w = 0.12 if is_m else 0.11
        bap_w, bap_cal_w = (0.72, 0.55) if is_m else (0.52, 0.42)
        paraling_vt_w, paraling_ltas_w = (0.94, 0.90) if is_m else (0.85, 0.78)
        f0_center_pull = 0.65 if is_mid_male else (0.35 if is_m else 0.30)

        if v.any():
            vi_all = np.flatnonzero(v)
            f0_src_med = float(np.median(out.f0_hz[vi_all]))
            eff_ref_hz = src_ref_hz * ((f0_src_med / max(75.0, src_ref_hz)) ** f0_center_pull)
            st = 12.0 * np.log2(np.maximum(out.f0_hz[vi_all], 55.0) / max(75.0, eff_ref_hz))
            if is_mid_male:
                ex_scale, f0_hi = 0.68, min(460.0, voice.hz * 1.44)
            elif is_m:
                ex_scale, f0_hi = 0.80, min(520.0, voice.hz * 2.10)
            else:
                ex_scale, f0_hi = 0.96, min(520.0, voice.hz * 2.10)
            f0_new = voice.hz * np.exp2((st * ex_scale) / 12.0)
            out.f0_hz[vi_all] = np.clip(f0_new, max(64.0, voice.hz * 0.60), f0_hi)

            env_v = shape(out.log_env[vi_all])
            lv_v = lv_all[vi_all].copy()

            if do_warp:
                env_w = shape(interp(env_v, FREQ, warped_axis))
                w_vt = np.where(ev_mask[vi_all], paraling_vt_w, 1.0)[:, None]
                env_v = (1.0 - w_vt) * env_v + w_vt * env_w

            hi_sc = float(np.clip((voice.hz / 185.0) ** 0.25, 0.96, 1.16))
            knots = np.array([0, 260, 380, 540, 2350 * hi_sc, 2900 * hi_sc, 3600 * hi_sc, 12000])
            is_mid = np.interp(FREQ, knots, [0, 0, 0.60, 1.0, 1.0, 0.55, 0, 0])[None, :]

            speech_v = v & (~ev_mask)
            if speech_v.sum() >= 10:
                si = np.flatnonzero(speech_v)
                pos_in_v = np.searchsorted(vi_all, si)
                adj_s = np.r_[np.diff(si) == 1, False]
                syl_s = syl_start_full[si]
                tr_s = tr_full[si]
                lv_s = lv_v[pos_in_v]
                lv_med_s = float(np.median(lv_s))
                soft_s = np.clip((lv_med_s - 6.0 - lv_s) / 10.0, 0.0, 1.0)

                env_s = env_v[pos_in_v].copy()
                flux_s = np.zeros(len(si), dtype=np.float64)
                if len(si) > 2:
                    df = np.sqrt(np.mean((env_s[1:] - env_s[:-1]) ** 2, axis=1))
                    flux_s[:-1] = np.where(adj_s[:-1], df, 0.0)
                    flux_s[1:] = np.maximum(flux_s[1:], np.where(adj_s[:-1], df, 0.0))
                    f_cut = float(np.percentile(flux_s, 75)) + 1e-4
                    flux_g = np.clip((flux_s - f_cut) / (f_cut + 0.2), 0.0, 1.0)
                else:
                    flux_g = np.zeros(len(si), dtype=np.float64)
                guard_m = (1.0 - tr_mid_guard * tr_s) * (1.0 - soft_mid_guard * soft_s) * (1.0 - flux_tr_guard * flux_g)

                m32_s = e24._m32_from_513(env_s)
                mu_blend = 0.60 * mu_e25 + 0.40 * m32_s.mean(axis=0)
                sd_blend = 0.50 * sd_e25 + 0.50 * (m32_s.std(axis=0) + 0.18)
                m32_bw = (m32_s - mu_blend) @ bw_map + m30.mu_t1
                m32_diag = (m32_s - mu_blend) * np.clip(m30.sd_t1 / sd_blend, 0.72, 1.38) + m30.mu_t1
                m32_al = bw_w * m32_bw + (1.0 - bw_w) * m32_diag
                m32_w = ((m32_al - m30.mu_t1) / (0.45 + 0.55 * m30.sd_t1)) * m30._w_spec
                X3 = e24._stack_3tap(m32_w, adjacent=adj_s, lag=4, side_w=0.58)
                f0_q = np.clip(np.log2(np.maximum(out.f0_hz[si], 55.0) / voice.hz), -0.65, 0.65)
                lv_q = np.clip((lv_s - lv_med_s) / 30.0, -0.5, 0.3)
                q_bp = np.clip(out.bap[si, :2], 0.004, 0.85)
                q1 = np.column_stack([X3, 0.42 * f0_q, 0.28 * lv_q, 0.20 * q_bp[:, 0], 0.15 * q_bp[:, 1]]).astype(np.float32)

                logits = (2.0 * q1) @ m30.keys.T + m30.bias_raw
                logits -= logits.max(axis=1, keepdims=True)
                sel = e24v2._viterbi_syllable_aware(np.maximum(logits / m30.temp, -45.0).astype(np.float64), m30.adjacent, m30.adv2, syl_s, restart_pen=restart_p1)

                d2_sel = np.sum((q1 - m30.keys[sel]) ** 2, axis=1)
                conf = np.clip((3.5 * m30.d2_ref - d2_sel) / (2.2 * m30.d2_ref), 0.0, 1.0)
                w_mid = (mid_min + (mid_max - mid_min) * conf) * guard_m
                w_edge = edge_w * (1.0 - (0.48 if is_m else 0.50) * tr_s)

                tgt_513 = env_pool[sel].copy()
                jumps = np.r_[False, (np.diff(sel) != 1) & (np.diff(sel) != 2)]
                jw = gf(jumps.astype(float), j_sigma).clip(0.0, 1.0)[:, None] if jumps.any() else None
                if jw is not None:
                    tgt_513 = tgt_513 + j_smooth * jw * (gf(tgt_513, j_sigma if not is_m else 0.65, axis=0) - tgt_513)

                w_tot = w_edge[:, None] * (1.0 - is_mid) + w_mid[:, None] * is_mid
                fused = (1.0 - w_tot) * env_s + w_tot * tgt_513

                lvl_use = lv_s.copy()
                if w_lvl_tgt > 0.0:
                    tgt_lv = m30.lvl_pool[sel].copy()
                    if jw is not None:
                        tgt_lv = tgt_lv + j_smooth * jw[:, 0] * (gf(tgt_lv, j_sigma) - tgt_lv)
                    lv_tgt_al = lv_med_s + gf(tgt_lv - m30.lvl_med, 1.0 if is_m else 1.2)
                    lvl_use = lvl_use + w_lvl_tgt * np.clip(lv_tgt_al - lvl_use, -4.0 if is_m else -3.5, 3.5 if is_m else 3.0) * guard_m

                f0_use = out.f0_hz[si].copy()
                if f0_pull_w > 0.0:
                    f0_t = m30.f0_pool[sel]
                    f0_use = np.clip(
                        f0_use * np.exp(f0_pull_w * np.clip(np.log(np.maximum(f0_t, 55.0)) - np.log(np.maximum(f0_use, 55.0)), -0.20, 0.20)),
                        max(64.0, voice.hz * 0.60),
                        f0_hi,
                    )

                if len(fused) >= 15:
                    x_lv = np.clip((lvl_use - np.median(lvl_use)) / 10.0, -2.0, 1.5)
                    x_f0 = np.clip(12.0 * np.log2(np.maximum(f0_use, 55.0) / np.median(f0_use)) / 6.0, -2.0, 2.0)
                    d_be = beta_tgt_use - m30.beta_env_src
                    fused = fused + phon_w * (1.0 - w_tot) * (x_lv[:, None] * d_be[0][None, :] + x_f0[:, None] * d_be[1][None, :]).clip(-0.75, 0.75)

                bap_vit = np.clip(bap_pool[sel], 0.004, 0.88)
                if jw is not None:
                    bap_vit = bap_vit + j_smooth * jw * (gf(bap_vit, j_sigma if not is_m else 0.65, axis=0) - bap_vit)
                modal_w = np.clip(((0.62 if is_m else 0.58) - out.bap[si, 1]) / 0.35, 0.0, 1.0)[:, None]
                bw1 = bap_w * modal_w
                bap_fused = np.clip((1.0 - bw1) * out.bap[si] + bw1 * bap_vit, 0.004, 0.90)

                sel_rd = sel
                if pass2_mix > 0.0 and len(fused) >= 12:
                    q2 = m30._make_target_space_query(fused, f0_use, lvl_use, m30.bap_pool[sel], adjacent=adj_s)
                    logits2 = (2.0 * q2) @ m30.p2_keys.T + m30.j_bias_raw
                    logits2 -= logits2.max(axis=1, keepdims=True)
                    sel2 = e24v2._viterbi_syllable_aware(np.maximum(logits2 / m30.p2_temp, -45.0).astype(np.float64), m30.adjacent, m30.adv2, syl_s, restart_pen=restart_p2)

                    t2_513 = env_pool[sel2].copy()
                    t2_bap = np.clip(bap_pool[sel2], 0.004, 0.88)
                    t2_lv = m30.lvl_pool[sel2].copy()
                    j2 = np.r_[False, (np.diff(sel2) != 1) & (np.diff(sel2) != 2)]
                    if j2.any():
                        jw2 = gf(j2.astype(float), j_sigma if not is_m else 0.70).clip(0.0, 1.0)[:, None]
                        sm2 = j_smooth if not is_m else 0.50
                        t2_513 = t2_513 + sm2 * jw2 * (gf(t2_513, j_sigma if not is_m else 0.65, axis=0) - t2_513)
                        t2_bap = t2_bap + sm2 * jw2 * (gf(t2_bap, j_sigma if not is_m else 0.65, axis=0) - t2_bap)
                        t2_lv = t2_lv + sm2 * jw2[:, 0] * (gf(t2_lv, j_sigma if not is_m else 0.70) - t2_lv)

                    d2_p2 = np.sum((q2 - m30.p2_keys[sel2]) ** 2, axis=1)
                    conf2 = np.clip((3.2 * m30.j_d2_ref - d2_p2) / (2.0 * m30.j_d2_ref), 0.15, 1.0)
                    wp2_m = (pass2_mix * pass2_mid_scale * conf2 * guard_m)[:, None]
                    wp2_e = (pass2_mix * (1.0 - (0.48 if is_m else 0.50) * tr_s))[:, None]
                    wp2 = wp2_e * (1.0 - is_mid) + wp2_m * is_mid
                    fused = (1.0 - wp2) * fused + wp2 * t2_513
                    bw2 = (0.65 if is_m else 0.55) * wp2_e * modal_w
                    bap_fused = np.clip((1.0 - bw2) * bap_fused + bw2 * t2_bap, 0.004, 0.90)
                    if is_m and w_lvl_tgt > 0.0:
                        lv2_al = float(np.median(lvl_use)) + gf(t2_lv - m30.lvl_med, 1.0)
                        lvl_use = lvl_use + 0.22 * pass2_mix * np.clip(lv2_al - lvl_use, -3.0, 2.5) * guard_m
                    sel_rd = sel2

                if gv_w > 0.0 and len(fused) >= 20:
                    len_w = float(np.clip((len(fused) - 16) / 160.0, 0.35, 1.0))
                    eff_gv = gv_w * len_w
                    cur_mu = fused.mean(axis=0)
                    cur_sd = fused.std(axis=0) + 1e-4
                    gv_scale = gf(np.clip(std_513_use / cur_sd, 0.86 if is_m else 0.88, gv_cap), 8.0 if is_m else 9.0)
                    fused = cur_mu[None, :] + (fused - cur_mu[None, :]) * (eff_gv * gv_scale + (1.0 - eff_gv))[None, :]

                eff_c = contrast_w * (float(np.clip((310.0 - voice.hz) / 90.0, 0.45 if not is_m else 0.35, 1.0)) if voice.hz >= 230.0 else 1.0)
                fused = fused + eff_c * (fused - gf(fused, 5.0, axis=1))

                if bap_cal_w > 0.0 and len(bap_fused) >= 15:
                    goal_bap = np.clip(bap_mean_use + 0.45 * bap_bias_use, 0.006, 0.82)
                    bap_diff = np.clip(goal_bap - bap_fused.mean(axis=0), -0.10, 0.12 if is_m else 0.10)
                    if voice.hz >= 220.0:
                        bap_diff[0] = min(bap_diff[0], 0.0)
                    bap_fused = np.clip(bap_fused + bap_cal_w * modal_w * bap_diff[None, :], 0.004, 0.90)
                if voice.hz >= 220.0:
                    bap_fused[:, 0] = np.minimum(bap_fused[:, 0], np.maximum(out.bap[si, 0], voice.bap_v[0]))

                env_v[pos_in_v] = fused
                lv_v[pos_in_v] = lvl_use
                out.bap[si] = bap_fused
                out.f0_hz[si] = f0_use

                if rd_traj_w > 0.0 and out.rd is not None:
                    rd_t = gf(m30.rd_pool[sel_rd], 1.8)
                    out.rd[si] = np.clip((1.0 - rd_traj_w) * out.rd[si] + rd_traj_w * rd_t, 0.68, 1.65)

            if ltas_w > 0.0 and len(env_v) >= 12:
                if out.glottal_tilt_db_per_oct is not None:
                    eff_env_v = env_v + out.glottal_tilt_db_per_oct[vi_all, None] * (DB * _OCT[None, :])
                    cur_ltas = e23.power_ltas(shape(eff_env_v))
                else:
                    cur_ltas = e23.power_ltas(env_v)
                goal_ltas = ltas_goal_base + (0.50 if is_m else 0.45) * ltas_bias_use
                corr = gf(goal_ltas - cur_ltas, 7.0).clip(-1.40 if is_m else -1.30, 1.40 if is_m else 1.30)
                w_lt = np.where(ev_mask[vi_all], paraling_ltas_w * ltas_w, ltas_w)[:, None]
                env_v = env_v + w_lt * corr[None, :]

            out.log_env[vi_all] = env_v + DB * (lv_v - rms_db(env_v))[:, None]

            if out.rd is not None:
                rd_med = float(np.median(out.rd[vi_all]))
                rd_shift = float(np.clip((0.60 if is_m else 0.55) * (voice.base_rd - rd_med), -0.35 if is_m else -0.30, 0.35 if is_m else 0.30))
                out.rd[vi_all] = np.clip(out.rd[vi_all] + rd_shift, 0.55, 2.05)

        uv_all = (~out.voiced) & (lv_all > act_th)
        if uv_all.sum() >= 6:
            ui_all = np.flatnonzero(uv_all)
            e_u = shape(out.log_env[ui_all])
            if do_warp:
                pw = np.exp(np.clip(2.0 * e_u, -25.0, 6.0))
                cent_u = (pw @ FREQ) / np.maximum(pw.sum(axis=1), 1e-12)
                sib_soft = np.clip((cent_u - 3600.0) / 1800.0, 0.0, 1.0)
                w_u_vt = np.where(
                    whisper_mask[ui_all],
                    (1.0 if is_m else 0.85) * (1.0 - (0.38 if is_m else 0.50) * sib_soft),
                    np.where(ev_mask[ui_all], paraling_vt_w, (0.45 if is_m else 0.35) * (1.0 - sib_soft)),
                )[:, None]
                e_uw = shape(interp(e_u, FREQ, warped_axis))
                e_u = (1.0 - w_u_vt) * e_u + w_u_vt * e_uw

            wh_only = whisper_mask[ui_all]
            ev_only = ev_mask[ui_all] & (~wh_only)
            nw_sub = ~(wh_only | ev_only)
            sel_w = None

            if is_m and wh_only.sum() >= 8:
                wi_loc = np.flatnonzero(wh_only)
                wi_abs = ui_all[wi_loc]
                adj_w = np.r_[np.diff(wi_abs) == 1, False]
                m32_w0 = e24._m32_from_513(e_u[wi_loc])
                mu_wb = 0.60 * mu_e25 + 0.40 * m32_w0.mean(0)
                sd_wb = 0.50 * sd_e25 + 0.50 * (m32_w0.std(0) + 0.18)
                m32_wa = bw_w * ((m32_w0 - mu_wb) @ bw_map + m30.mu_t1) + (1.0 - bw_w) * ((m32_w0 - mu_wb) * np.clip(m30.sd_t1 / sd_wb, 0.72, 1.38) + m30.mu_t1)
                m32_wn = ((m32_wa - m30.mu_t1) / (0.45 + 0.55 * m30.sd_t1)) * m30._w_spec
                X3_w = e24._stack_3tap(m32_wn, adjacent=adj_w, lag=4, side_w=0.58)
                qw = np.column_stack([X3_w, np.zeros((len(wi_loc), 4), dtype=np.float32)]).astype(np.float32)
                lw = (2.0 * qw) @ m30.keys.T + m30.bias_raw
                lw -= lw.max(axis=1, keepdims=True)
                sel_w = e22d._viterbi_target_513(np.maximum(lw / m30.temp, -45.0).astype(np.float64), m30.adjacent, m30.adv2, restart_pen=2.0)
                tr_w = tr_full[wi_abs][:, None]
                w_cf = np.interp(FREQ, [0, 350, 700, 2600, 3600, 12000], [0.92, 0.92, 0.58, 0.58, 0.85, 0.85])[None, :]
                ww = 0.68 * w_cf * (1.0 - 0.62 * tr_w)
                ew_f = (1.0 - ww) * e_u[wi_loc] + ww * env_pool[sel_w]

                if len(wi_loc) >= 12:
                    m32_w2 = e24._m32_from_513(ew_f)
                    m32_w2n = ((m32_w2 - m30.mu_t1) / (0.45 + 0.55 * m30.sd_t1)) * m30._w_spec
                    X3_w2 = e24._stack_3tap(m32_w2n, adjacent=adj_w, lag=4, side_w=0.58)
                    qw2 = np.column_stack([X3_w2, np.zeros((len(wi_loc), 4), dtype=np.float32)]).astype(np.float32)
                    lw2 = (2.0 * qw2) @ m30.keys.T + m30.bias_raw
                    lw2 -= lw2.max(axis=1, keepdims=True)
                    sel_w2 = e22d._viterbi_target_513(np.maximum(lw2 / (m30.temp * 0.95), -45.0).astype(np.float64), m30.adjacent, m30.adv2, restart_pen=2.2)
                    ww2 = 0.52 * w_cf * (1.0 - 0.65 * tr_w)
                    ew_f = (1.0 - ww2) * ew_f + ww2 * env_pool[sel_w2]
                    sel_w = sel_w2

                if len(ew_f) >= 20:
                    cm = ew_f.mean(0)
                    cs = ew_f.std(0) + 1e-4
                    gs = gf(np.clip(std_513_use / cs, 0.88, 1.32), 9.0)
                    ew_f = cm[None, :] + (ew_f - cm[None, :]) * (0.58 * gs + 0.42)[None, :]
                e_u[wi_loc] = ew_f

            if is_m and m30.br_env is not None and ev_only.sum() >= 6:
                bi_loc = np.flatnonzero(ev_only)
                bi_abs = ui_all[bi_loc]
                adj_b = np.r_[np.diff(bi_abs) == 1, False]
                B_s = e24._m32_from_513(e_u[bi_loc])
                B_al = (B_s - B_s.mean(0)) * np.clip(m30.br_sd / (B_s.std(0) + 0.20), 0.72, 1.38) + m30.br_mu
                B_w = ((B_al - m30.br_mu) / (0.5 + 0.5 * m30.br_sd)) * np.sqrt(e24._UV32_W / e24._UV32_W.sum())[None, :]
                q_b = e24._stack_3tap(B_w, adjacent=adj_b, lag=2, side_w=0.45).astype(np.float32)
                lb = (2.0 * q_b) @ m30.br_keys.T + m30.br_bias
                lb -= lb.max(axis=1, keepdims=True)
                sel_b = e22d._viterbi_target_513(np.maximum(lb / 0.16, -40.0).astype(np.float64), m30.br_adj, m30.br_adv2, restart_pen=1.6)
                w_br_f = np.interp(FREQ, [0, 350, 750, 2600, 3600, 12000], [0.90, 0.90, 0.35, 0.35, 0.80, 0.80])[None, :]
                e_u[bi_loc] = (1.0 - 0.60 * w_br_f) * e_u[bi_loc] + (0.60 * w_br_f) * m30.br_env[sel_b]

            if nw_sub.sum() >= 6:
                ni_loc = np.flatnonzero(nw_sub)
                e_u[ni_loc] = _apply_uv_viterbi(e_u[ni_loc], ui_all[ni_loc], m30, w_uv=0.30)

            if wh_only.sum() >= 6:
                vr = 0.84 if is_m else 0.55
                goal_wh = vr * ltas_goal_base + (1.0 - vr) * ltas_uv_use
                wh_corr = gf(goal_wh - e23.power_ltas(e_u[wh_only]), 11.0).clip(-1.30 if is_m else -0.95, 1.30 if is_m else 0.95)
                e_u[wh_only] = e_u[wh_only] + (0.92 if is_m else 0.75) * wh_corr[None, :]
            if ev_only.sum() >= 6:
                goal_ev = 0.50 * ltas_uv_use + 0.50 * ltas_goal_base
                ev_corr = gf(goal_ev - e23.power_ltas(e_u[ev_only]), 14.0).clip(-1.05, 1.05)
                e_u[ev_only] = e_u[ev_only] + 0.82 * ev_corr[None, :]
            if nw_sub.sum() >= 6:
                uv_corr = gf(ltas_uv_use - e23.power_ltas(e_u[nw_sub]), 18.0).clip(-0.65 if is_m else -0.60, 0.65 if is_m else 0.60)
                e_u[nw_sub] = e_u[nw_sub] + (0.72 if is_m else 0.68) * uv_corr[None, :]

            out.log_env[ui_all] = e_u + DB * (lv_all[ui_all] - rms_db(e_u))[:, None]

            if is_mid_male and sel_w is not None and wh_only.sum() >= 8:
                wh_abs = ui_all[wh_only]
                pw_w = np.exp(np.clip(2.0 * e_u[wh_only], -25.0, 6.0))
                cent_w = (pw_w @ FREQ) / np.maximum(pw_w.sum(axis=1), 1e-12)
                core = (tr_full[wh_abs] < 0.35) & (cent_w < 2300.0) & (lv_all[wh_abs] > float(np.percentile(lv_all[wh_abs], 28)))
                if core.sum() >= 6:
                    ci = wh_abs[core]
                    out.voiced[ci] = True
                    f0_m = gf(m30.f0_pool[sel_w[core]], 2.0) * 0.94
                    out.f0_hz[ci] = np.clip(f0_m, voice.hz * 0.72, voice.hz * 1.15)
                    sg = 0.54
                    b_base = np.array([1.0 - sg, 1.0 - 0.68 * sg, 0.88, 0.93, 0.96, 0.98])
                    out.bap[ci] = np.clip(b_base[None, :], 0.56, 0.98)
                    if out.rd is not None:
                        out.rd[ci] = np.clip(voice.base_rd + 0.42, 1.35, 1.95)

        damp = 0.42 if voice.hz < 145.0 else (0.72 if voice.hz < 185.0 else 1.0)
        exc.constrict *= damp
        exc.irregular *= damp
        exc.excess[:] = 0.0

        rmode = render_mode or "harmonic"
        res = self._act_v4_larynx.render(out, mode=rmode, seed=opts.seed, excitation=exc, phase=None)
        res.wav = apply_f0_adaptive_hpf(res.wav, f0_hz=out.f0_hz, voiced=out.voiced, fallback_hz=voice.hz, factor=0.68)
        res.meta.update(
            dict(
                task="act",
                speaker=voice.name,
                events=[ev.kind for ev in perf.events],
                has_nonmodal=exc.has_nonmodal(),
                engine="cyber_larynx_v4",
            )
        )
        return res, perf
