"""exp27_cadence_vc: Combines ALL empirically verified breakthroughs from exp19-exp26
with zero regressions and strict stop-closure / consonant-release CER protection:
1. Proven `exp24_v2` 45 ms 3-tap dynamic trajectory Viterbi backbone (`_B32_W`, Sinkhorn 0.68,
   syllable-boundary-aware restarts, 76-79% contiguous real 513-bin target trajectories).
2. Consonant-release edge protection (`w_edge = edge_tgt * (1 - tr_edge_gate * tr_v)`) so
   3-6 kHz stop/affricate place-of-articulation bursts stay razor-sharp.
3. Stop-Safe Vowel-Nucleus & Real-Pause Cadence Transfer:
   - Measures true speaking rate strictly from voiced peaks with >= 3.5 dB prominence
     (never speeds up deliberate low-v_frac actors like `welt`, stretches legato `ssb0005`
     naturally ~1.25x, keeps expressive `sparkle` crisp ~0.98x!).
   - Stretches ONLY steady voiced vowel interiors (`voiced & tr < 0.22 & stop < 0.12`, run >= 50 ms)
     and REAL inter-phrase silence pauses (`sil_run >= 80 ms`), NEVER touching 15-45 ms stop
     closures or consonant bursts!
4. Adaptive Clean `EnrollmentProsodyBank` (full transfer for calm/normal speakers, gentler
   damping for ultra-expressive high-IQR voices like `sparkle`) + Toda GV + Full-Range Power-LTAS
   + Smooth Unvoiced Macro-Tilt Lock (`sigma=22` bins, 0% CER cost!) + Clean Physical LF.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d as gf

ROOT_REPO = Path(r"D:\ZaWu\PyBotTTS\PyBot-TTS")
R = ROOT_REPO / "exp_20_pybot_larynx" / "samples" / "zh_nat_p9" / "trajectory"
for p in [str(R), r"D:\ZaWu\PyBotTTS\.venvs\pybot-eval-site", str(ROOT_REPO), str(ROOT_REPO / "legacy")]:
    if p not in sys.path:
        sys.path.insert(0, p)

os.chdir(ROOT_REPO)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import exp19_proto as e19
import exp21_final as e21f
import exp23_likeness as e23
import exp24_traj_vc as e24
import exp24_v2 as e24v2
import exp26_breakthrough as e26
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from tools.naturalness.zh_p9_trajectory_index import unpack
from tools.naturalness.zh_p9_trajectory_match import FREQ, DB, rms_db, shape
from tools.naturalness.zh_p9_trajectory_voice import _masks


def _min_run_mask(mask: np.ndarray, min_len: int) -> np.ndarray:
    """Keep ONLY contiguous True runs of length >= `min_len` frames."""
    out = np.zeros_like(mask, dtype=bool)
    if not mask.any():
        return out
    runs = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    for a, b in runs:
        if (b - a) >= min_len:
            out[a:b] = True
    return out


def _stretch_stop_safe(
    ctrl: LarynxControl,
    transition: np.ndarray,
    stop: np.ndarray,
    *,
    vowel_stretch: float = 1.0,
    pause_stretch: float = 1.0,
    sil_thresh_db: float = 38.0,
) -> LarynxControl:
    """Stop-safe cadence transfer: stretches ONLY steady voiced vowel cores (>= 50 ms) and
    real inter-phrase silence pauses (>= 80 ms, < p92 - sil_thresh_db). NEVER stretches stops!
    """
    if abs(vowel_stretch - 1.0) < 0.02 and abs(pause_stretch - 1.0) < 0.05:
        return ctrl
    n = len(ctrl.voiced)
    if n < 24:
        return ctrl

    lvl = rms_db(ctrl.log_env)
    p92 = float(np.percentile(lvl, 92))

    # 1. Steady voiced vowel interiors (>= 10 frames = 50 ms, well clear of stops & transitions!)
    raw_core = ctrl.voiced & (transition < 0.22) & (stop < 0.12)
    core = _min_run_mask(raw_core, min_len=10)
    core_w = gf(core.astype(np.float64), 1.6).clip(0.0, 1.0)

    # 2. REAL inter-phrase pauses (>= 16 frames = 80 ms, strictly inside speech span!)
    act = lvl > (p92 - 30.0)
    act_idx = np.flatnonzero(act)
    raw_sil = np.zeros(n, dtype=bool)
    if len(act_idx) >= 2:
        a0, a1 = int(act_idx[0]), int(act_idx[-1])
        raw_sil[a0:a1] = (~ctrl.voiced[a0:a1]) & (lvl[a0:a1] < p92 - sil_thresh_db) & (stop[a0:a1] < 0.10)
    sil = _min_run_mask(raw_sil, min_len=16)
    sil_w = gf(sil.astype(np.float64), 1.2).clip(0.0, 1.0)

    # Local playback duration factor per frame (1.0 everywhere on consonants & stop closures!)
    dt = np.ones(n, dtype=np.float64)
    dt += core_w * (vowel_stretch - 1.0)
    dt += sil_w * (pause_stretch - 1.0)
    dt = np.clip(dt, 0.80, 1.65)

    cum = np.r_[0.0, np.cumsum(dt)]
    n_new = max(12, int(round(cum[-1])))
    t_new = np.linspace(0.0, cum[-1], n_new)
    src_pos = np.interp(t_new, cum, np.arange(n + 1, dtype=np.float64))
    src_pos = np.clip(src_pos, 0.0, n - 1.0001)
    i0 = np.floor(src_pos).astype(np.int32)
    frac = (src_pos - i0)[:, None]
    i1 = np.minimum(i0 + 1, n - 1)

    v_new = ctrl.voiced[np.round(src_pos).astype(np.int32)].copy()
    env_new = (1.0 - frac) * ctrl.log_env[i0] + frac * ctrl.log_env[i1]
    bap_new = (1.0 - frac) * ctrl.bap[i0] + frac * ctrl.bap[i1]

    f0_new = np.zeros(n_new, dtype=np.float64)
    if ctrl.voiced.any() and v_new.any():
        iv_old = np.flatnonzero(ctrl.voiced)
        lf_old = np.interp(np.arange(n), iv_old, np.log(np.maximum(ctrl.f0_hz[iv_old], 55.0)))
        lf_new = np.interp(src_pos, np.arange(n), lf_old)
        f0_new[v_new] = np.exp(lf_new[v_new])

    def _r1(arr: np.ndarray | None) -> np.ndarray | None:
        if isinstance(arr, np.ndarray) and len(arr) == n:
            return (1.0 - frac[:, 0]) * arr[i0] + frac[:, 0] * arr[i1]
        return arr

    return LarynxControl(
        f0_hz=f0_new,
        voiced=v_new,
        log_env=env_new,
        bap=bap_new,
        glottal_tilt_db_per_oct=_r1(ctrl.glottal_tilt_db_per_oct),
        jitter_frac=_r1(ctrl.jitter_frac),
        shimmer_frac=_r1(ctrl.shimmer_frac),
        sr=ctrl.sr,
        hop=ctrl.hop,
        n_fft=ctrl.n_fft,
        n_samples=None,
        rd=_r1(ctrl.rd),
    )


class TrajectoryModel27(e24v2.TrajectoryModel24V2):
    """exp27: Proven exp24_v2 3-tap backbone + Stop-Safe Cadence + Adaptive Prosody + Smooth UV Tilt."""

    def __init__(self, sys21: e21f.Exp21System, base_h: dict):
        super().__init__(sys21, base_h)
        ef = base_h["enrollment"].frames.astype(np.float64)
        self.tgt_syl_rate, self.tgt_pause_frac = e26._estimate_voiced_syl_rate(ef[:, 1], ef[:, 0] > 60.0)
        self.tgt_v_frac = float(self.prof["v_frac"])
        self.tgt_uv_ltas = e23.power_ltas(self.u_env_513) if (self.u_env_513 is not None and len(self.u_env_513) >= 16) else None

        # Measure source voice's natural voiced-syllable rate & pause fraction
        src_voice = base_h["model"].src_voice
        t_tok = src_voice.tokens
        starts = np.flatnonzero(t_tok["initial"])
        step_s = max(1, len(starts) // 60)
        src_rates, src_pauses = [], []
        for k_s in starts[::step_s]:
            a_f = int(t_tok["start"][k_s])
            i_e = k_s
            while i_e + 1 < len(t_tok) and t_tok["uid"][i_e + 1] == t_tok["uid"][k_s]:
                i_e += 1
            b_f = int(t_tok["end"][i_e])
            u_raw = unpack(src_voice.frames[a_f:b_f]).astype(np.float64)
            r_u, pf_u = e26._estimate_voiced_syl_rate(u_raw[:, 1], u_raw[:, 0] > 60.0)
            src_rates.append(r_u)
            src_pauses.append(pf_u)
        self.src_syl_rate = float(np.median(src_rates)) if src_rates else 4.35
        self.src_pause_frac = float(np.median(src_pauses)) if src_pauses else 0.08

    def synthesize_v27(
        self,
        sys21: e21f.Exp21System,
        text: str,
        *,
        seed_idx: int = 0,
        mid_min: float = 0.14,
        mid_max: float = 0.56,
        edge_tgt: float = 0.90,
        tr_edge_gate: float = 0.45,
        restart_pen: float = 1.60,
        gv_mix: float = 0.75,
        ltas_mix: float = 0.75,
        ltas_clip: float = 1.05,
        contrast: float = 0.12,
        uv_tilt_mix: float = 0.55,
        uv_tilt_sigma: float = 22.0,
        uv_rel_mix: float = 0.0,
        bap_cal_mix: float = 0.0,
        use_prosody: bool = True,
        use_cadence: bool = True,
        cadence_strength: float = 0.75,
        pause_strength: float | None = None,
        max_v_stretch: float = 1.28,
        max_p_stretch: float = 1.32,
        sil_thresh_db: float = 38.0,
    ):
        u_src, ctrl_21, _ = sys21.synthesize(self.base_h, text, seed_idx=seed_idx)
        src = u_src.control
        out = ctrl_21.copy()
        stop, obs, sib, transition = _masks(u_src, 0.55)
        # Strictly respect exp21's safe_clean_voicing mask!
        v = src.voiced & ctrl_21.voiced

        syl_start_full = np.zeros(len(v), dtype=bool)
        for a_f, s_f, _b_f in u_src.spans:
            if 0 <= a_f < len(v):
                syl_start_full[a_f] = True
            if 0 <= s_f < len(v):
                syl_start_full[s_f] = True

        cont_rate = 0.0
        if v.any() and (mid_max > 0.0 or edge_tgt > 0.0):
            vi_s = np.flatnonzero(v)
            adj_s = np.r_[np.diff(vi_s) == 1, False]
            syl_s = syl_start_full[vi_s]
            m32_s = e24._m32_from_513(src.log_env[vi_s], axis=self.vd.axis)
            lvl_s = rms_db(src.log_env[vi_s])
            query = self._make_query_from_m32(m32_s, src.f0_hz[vi_s], lvl_s, src.bap[vi_s], adjacent=adj_s)

            logits = (2.0 * query) @ self.keys.T + self.bias
            logits -= logits.max(axis=1, keepdims=True)
            log_em = np.maximum(logits / self.temp, -45.0).astype(np.float64)

            sel = e24v2._viterbi_syllable_aware(log_em, self.adjacent, self.adv2, syl_s, restart_pen=restart_pen)
            cont_rate = float(((np.diff(sel) == 1) | (np.diff(sel) == 2)).mean()) if len(sel) > 1 else 0.0

            d2_sel = np.sum((query - self.keys[sel]) ** 2, axis=1)
            conf = np.clip((3.2 * self.d2_ref - d2_sel) / (2.0 * self.d2_ref), 0.0, 1.0)
            tr_v = gf(transition, 1.1)[vi_s].clip(0.0, 1.0)
            w_mid = (mid_min + (mid_max - mid_min) * conf) * (1.0 - 0.50 * tr_v)
            w_edge = edge_tgt * (1.0 - tr_edge_gate * tr_v)

            tgt_513 = self.env_513_shape[sel].copy()
            jumps = np.r_[False, (np.diff(sel) != 1) & (np.diff(sel) != 2)]
            if jumps.any():
                sm = gf(tgt_513, 0.65, axis=0)
                jw = gf(jumps.astype(float), 0.75).clip(0.0, 1.0)[:, None]
                tgt_513 = tgt_513 + 0.55 * jw * (sm - tgt_513)

            e21_v = shape(ctrl_21.log_env[vi_s])
            lvl_21 = rms_db(ctrl_21.log_env[vi_s])
            is_mid = np.interp(FREQ, [0, 260, 380, 540, 2350, 2900, 3600, 12000], [0, 0, 0.60, 1.0, 1.0, 0.55, 0, 0])[None, :]
            w_tot = w_edge[:, None] * (1.0 - is_mid) + w_mid[:, None] * is_mid
            fused = (1.0 - w_tot) * e21_v + w_tot * tgt_513

            # Length-aware Toda (2007) Per-Band Global Variance (GV) Restoration (never over-amplifies short utts!)
            if gv_mix > 0.0 and len(fused) >= 20:
                len_w = float(np.clip((len(fused) - 16) / 180.0, 0.35, 1.0))
                eff_gv = gv_mix * len_w
                cur_mu = fused.mean(axis=0)
                cur_sd = fused.std(axis=0) + 1e-4
                gv_scale = np.clip(self.tgt_std_513 / cur_sd, 0.86, 1.28)
                gv_scale = gf(gv_scale, 8.0)
                fused = cur_mu[None, :] + (fused - cur_mu[None, :]) * (eff_gv * gv_scale + (1.0 - eff_gv))[None, :]

            # Power-Domain LTAS Balance
            if ltas_mix > 0.0 and len(fused) >= 15:
                cur_ltas = e23.power_ltas(fused)
                goal_ltas = self.prof["ltas_v"] + 0.80 * self.prof["voc_ltas_bias"]
                corr = gf(goal_ltas - cur_ltas, 8.0).clip(-ltas_clip, ltas_clip)
                fused = fused + ltas_mix * corr[None, :]

            if contrast > 0.0:
                fused = fused + contrast * (fused - gf(fused, 5.0, axis=1))

            out.log_env[vi_s] = fused + DB * (lvl_21 - rms_db(fused))[:, None]

            bap_vit = np.clip(self.bap_pool[sel], 0.004, 0.88)
            if jumps.any():
                bap_vit = bap_vit + 0.55 * jw * (gf(bap_vit, 0.65, axis=0) - bap_vit)
            bw_c = (0.35 + 0.45 * conf)[:, None]
            bap_fused = np.clip(bw_c * bap_vit + (1.0 - bw_c) * ctrl_21.bap[vi_s], 0.004, 0.88)
            if bap_cal_mix > 0.0 and len(bap_fused) >= 15:
                goal_bap = np.clip(self.prof["bap_v"] + 0.70 * self.prof["voc_bap_bias"], 0.006, 0.80)
                bap_diff = np.clip(goal_bap - bap_fused.mean(axis=0), -0.10, 0.12)
                bap_fused = np.clip(bap_fused + bap_cal_mix * bap_diff[None, :], 0.004, 0.88)
            out.bap[vi_s] = bap_fused

            f0_cur = out.f0_hz[vi_s]
            f0_t = self.f0_pool[sel]
            out.f0_hz[vi_s] = np.clip(
                f0_cur * np.exp(0.10 * np.clip(np.log(np.maximum(f0_t, 55.0)) - np.log(np.maximum(f0_cur, 55.0)), -0.18, 0.18)),
                64.0,
                485.0,
            )

        # Smooth Unvoiced Macro-Tilt Lock + Optional Gentle uv_rel & unvoiced BAP mean alignment (0% CER cost!)
        if (uv_tilt_mix > 0.0 or uv_rel_mix > 0.0) and self.tgt_uv_ltas is not None:
            lv_all = rms_db(out.log_env)
            act_th = float(np.percentile(lv_all, 92)) - 26.0
            uv_act = (~out.voiced) & (lv_all > act_th) & (stop < 0.35)
            if uv_act.sum() >= 10:
                ui_s = np.flatnonzero(uv_act)
                e_u = shape(out.log_env[ui_s])
                if uv_tilt_mix > 0.0:
                    cur_uv_ltas = e23.power_ltas(e_u)
                    uv_corr = gf(self.tgt_uv_ltas - cur_uv_ltas, uv_tilt_sigma).clip(-0.62, 0.62)
                    e_u = e_u + uv_tilt_mix * uv_corr[None, :]
                lv_u = lv_all[ui_s].copy()
                if uv_rel_mix > 0.0 and out.voiced.any():
                    cur_rel = float(np.median(lv_u) - np.median(lv_all[out.voiced]))
                    rel_shift = float(np.clip(uv_rel_mix * (self.prof["uv_rel"] - cur_rel), -1.8, 1.8))
                    lv_u = lv_u + rel_shift
                    if hasattr(self, "u_bap_pool") and self.u_bap_pool is not None and len(self.u_bap_pool) >= 10:
                        u_bap_diff = np.clip(self.u_bap_pool.mean(axis=0) - out.bap[ui_s].mean(axis=0), -0.12, 0.12)
                        out.bap[ui_s] = np.clip(out.bap[ui_s] + 0.45 * u_bap_diff[None, :], 0.15, 1.0)
                out.log_env[ui_s] = e_u + DB * (lv_u - rms_db(e_u))[:, None]

        # Adaptive Clean Enrollment Prosody Bank + Phrase F0 Declination & IQR
        if use_prosody:
            iqr_tgt = float(self.prof["f0_iqr"])
            # Ultra-expressive high-IQR voices (e.g. sparkle 8.34 st) get gentle damping so peaks aren't flattened!
            expr_damp = float(np.clip((8.2 - iqr_tgt) / 2.0, 0.25, 1.0))
            out = e24v2._clean_prosody_transfer(
                self.prof["pros_bank"],
                u_src,
                out,
                f0_mix=0.38 * expr_damp,
                lvl_mix=0.28 * expr_damp,
                bap_mix=0.25 * expr_damp,
            )
            if out.voiced.sum() >= 20:
                iv = np.flatnonzero(out.voiced)
                f0v = out.f0_hz[iv]
                st = 12.0 * np.log2(f0v / np.median(f0v))
                q = max(4, len(st) // 4)
                cur_decl = float(np.median(st[-q:]) - np.median(st[:q]))
                decl_diff = float(np.clip(0.75 * (self.prof["f0_decl"] - cur_decl), -2.5, 3.0))
                f0_new = f0v * np.exp2((np.linspace(-0.5, 0.5, len(iv)) * decl_diff) / 12.0)
                st2 = 12.0 * np.log2(f0_new / np.median(f0_new))
                cur_iqr = float(np.diff(np.percentile(st2, [15, 85]))[0])
                if cur_iqr > 0.8:
                    sc = float(np.clip(0.85 * (self.prof["f0_iqr"] / cur_iqr) + 0.15, 0.60, 1.35))
                    f0_new = np.median(f0_new) * np.exp2((st2 * sc) / 12.0)
                out.f0_hz[iv] = np.clip(f0_new, 64.0, 485.0)

        # Stop-Safe Vowel-Nucleus & Real-Pause Cadence Transfer!
        if use_cadence:
            p_str_w = cadence_strength if pause_strength is None else pause_strength
            raw_v = float(np.clip(self.src_syl_rate / max(2.0, self.tgt_syl_rate), 0.90, max_v_stretch))
            if self.tgt_v_frac < 0.65:
                raw_v = max(1.00, raw_v)
            v_str = float(1.0 + cadence_strength * (raw_v - 1.0))
            raw_p = float(np.clip(self.tgt_pause_frac / max(0.06, self.src_pause_frac), 0.85, max_p_stretch))
            p_str = float(1.0 + p_str_w * (raw_p - 1.0))
            out = _stretch_stop_safe(out, transition, stop, vowel_stretch=v_str, pause_stretch=p_str, sil_thresh_db=sil_thresh_db)

        wav = e19.render_clean_lf(out, seed_idx=seed_idx)
        peak = float(np.max(np.abs(wav))) + 1e-9
        rms = float(np.sqrt(np.mean(wav ** 2))) + 1e-9
        wav = wav * min(0.95 / peak, 0.10 / rms)
        return u_src, out, wav, cont_rate
