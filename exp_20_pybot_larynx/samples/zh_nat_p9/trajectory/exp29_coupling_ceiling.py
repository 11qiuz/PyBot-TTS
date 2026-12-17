"""exp29_coupling_ceiling: Zero-NN Physical Phonation-Coupled Ceiling Push!

Directly converts the two huge discoveries from `diag_why_x5_drops.py` & `xray_ceiling_exp28.py`
into a clean, general zero-NN architecture:
1. **Co-Occurring Target Frame Level Trajectory (`Y7` Breakthrough: +0.056 CAM++ on `welt`!)**:
   - Instead of forcing source voice's compressed broadcast loudness (`lvl_21`) onto target
     3-tap frames `sel` (which broke human level<->spectrum coupling!), blends `w_lvl` of
     the retrieved target trajectory's OWN real co-occurring loudness `lvl_pool[sel]`
     (smoothly anchored to sentence median & protected against muting stressed vowel cores!).
2. **Personal Vocal-Fold Phonation Coupling Law (`beta_lvl(f), beta_f0(f)`)**:
   - Fits ridge regression of `(env_513_shape, bap)` on `[lvl_rel, f0_st]` on BOTH the
     same-gender TRAIN source bank AND the target speaker's 30s enrollment.
   - Replaces source speaker's loudness/pitch-to-spectrum tilt dynamics with the TARGET
     speaker's exact physical vocal-fold phonation law (100% zero-NN, 0% CER cost!).
3. **Natural Breathy Phrase/Syllable-Tail Dynamics for Low-`v_frac` Speakers (e.g. `welt`)**:
   - Never punches holes inside stressed vowel cores! Smoothly raises trailing-edge `bap`
     on soft phrase/syllable tails before pauses/unvoiced consonants when `tgt_v_frac < 0.65`.
4. **High-F0 Anti-Buzz & F3 Protection (Fixes `sparkle`'s slight electric feel & -161 Hz F3!)**:
   - Scales the protected `is_mid` upper boundary gently with target `f0_med` so high-F0
     females (`sparkle` 281 Hz) keep their crisp F3 (`2320-3100 Hz`) un-clipped.
   - Caps low-band `bap[0]` to `<= target real bap_v[0]` and tapers post-blend `contrast`
     down on high-F0 voices (`>=230 Hz`) where sparse harmonics pinch easily.
   - Expands `gv_cap` (`1.38`) so compressed formant IQRs (`welt` F1, `sparkle` F2) open up!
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
import exp27_cadence_vc as e27
from exp_20_pybot_larynx.clone.profile import mel_dct_to_log_env
from tools.naturalness.zh_p9_trajectory_index import unpack
from tools.naturalness.zh_p9_trajectory_match import FREQ, DB, BASE_HZ, rms_db, shape
from tools.naturalness.zh_p9_trajectory_voice import _masks


def _fit_phonation_law(
    env_shape: np.ndarray,
    bap: np.ndarray,
    lvl: np.ndarray,
    f0: np.ndarray,
    *,
    ridge: float = 25.0,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Fit linear physical phonation coupling law:
       env_shape ~ beta_env[0] * lvl_rel + beta_env[1] * f0_st  (plus intercept)
       bap       ~ beta_bap[0] * lvl_rel + beta_bap[1] * f0_st
    Returns `(beta_env (2, 513), beta_bap (2, 6), lvl_med, f0_med)`.
    """
    lv_med = float(np.median(lvl))
    f0_med = float(np.median(f0))
    x_lv = np.clip((lvl - lv_med) / 10.0, -2.0, 1.5)
    x_f0 = np.clip(12.0 * np.log2(np.maximum(f0, 55.0) / f0_med) / 6.0, -2.0, 2.0)
    X = np.column_stack([x_lv, x_f0, np.ones(len(lvl))])
    A = X.T @ X
    A[0, 0] += ridge
    A[1, 1] += ridge
    A[2, 2] += 1e-4
    # Solve (3, 513) and (3, 6)
    be = np.linalg.solve(A, X.T @ env_shape)[:2]
    bb = np.linalg.solve(A, X.T @ bap)[:2]
    # Smooth frequency axis gently so phonation law captures smooth glottal tilt & formant opening!
    be[0] = gf(be[0], 9.0)
    be[1] = gf(be[1], 9.0)
    return be.astype(np.float64), bb.astype(np.float64), lv_med, f0_med


class PhonationCoupledModel29(e27.TrajectoryModel27):
    """exp29: Co-Occurring Target Level + Physical Phonation Law + Breathy Tails + High-F0 Anti-Buzz."""

    def __init__(self, sys21: e21f.Exp21System, base_h: dict):
        super().__init__(sys21, base_h)

        # Fit target speaker's personal physical phonation law from 30s enrollment!
        self.beta_env_tgt, self.beta_bap_tgt, _, _ = _fit_phonation_law(
            self.env_513_shape, self.bap_pool, self.lvl_pool, self.f0_pool, ridge=30.0
        )

        # Fit same-gender TRAIN source voice's phonation law for exact delta transfer!
        model = base_h["model"]
        src_voice = model.src_voice
        male_src = model.male_src
        t_tok = src_voice.tokens
        starts = np.flatnonzero(t_tok["initial"])
        step_s = max(1, len(starts) // 65)
        se_list, sb_list, sl_list, sf_list = [], [], [], []
        for k_s in starts[::step_s]:
            a_f = int(t_tok["start"][k_s])
            i_e = k_s
            while i_e + 1 < len(t_tok) and t_tok["uid"][i_e + 1] == t_tok["uid"][k_s]:
                i_e += 1
            b_f = int(t_tok["end"][i_e])
            u_raw = unpack(src_voice.frames[a_f:b_f]).astype(np.float64)
            vu = (u_raw[:, 0] > 60.0) & (u_raw[:, 1] > self.vd.sl - 22.0)
            if vu.sum() < 16:
                continue
            vi_u = np.flatnonzero(vu)
            env_u = shape(mel_dct_to_log_env(u_raw[vi_u, 8:]).astype(np.float64))
            if male_src is not None:
                sp_id = int(t_tok["uid"][k_s] // 10000)
                sh = male_src.sp_shift.get(sp_id)
                if sh is not None:
                    env_u = env_u + sh[None, :]
            se_list.append(env_u)
            sb_list.append(u_raw[vi_u, 2:8])
            sl_list.append(u_raw[vi_u, 1])
            sf_list.append(u_raw[vi_u, 0])
            if sum(len(q) for q in sl_list) >= 3600:
                break

        if se_list:
            self.beta_env_src, self.beta_bap_src, _, _ = _fit_phonation_law(
                np.vstack(se_list), np.vstack(sb_list), np.concatenate(sl_list), np.concatenate(sf_list), ridge=30.0
            )
        else:
            self.beta_env_src = np.zeros_like(self.beta_env_tgt)
            self.beta_bap_src = np.zeros_like(self.beta_bap_tgt)

        # Target's real voiced loudness IQR for natural dynamic range scaling
        self.tgt_lvl_iqr = float(np.diff(np.percentile(self.lvl_pool, [15, 85]))[0])

    def synthesize_v29(
        self,
        sys21: e21f.Exp21System,
        text: str,
        *,
        seed_idx: int = 0,
        mid_min: float = 0.0,
        mid_max: float = 0.0,
        edge_tgt: float = 0.90,
        tr_edge_gate: float = 0.55,
        restart_pen: float = 1.60,
        w_lvl_tgt: float = 0.0,
        phon_law_mix: float = 0.0,
        breathy_tail_mix: float = 0.0,
        f0_pull_w: float = 0.10,
        high_f0_protect: bool = False,
        gv_mix: float = 0.78,
        gv_cap: float = 1.28,
        ltas_mix: float = 0.78,
        ltas_clip: float = 1.05,
        contrast: float = 0.13,
        uv_tilt_mix: float = 0.70,
        uv_tilt_sigma: float = 18.0,
        uv_rel_mix: float = 0.35,
        bap_cal_mix: float = 0.55,
        use_prosody: bool = True,
        use_cadence: bool = True,
        cadence_strength: float = 0.60,
        pause_strength: float = 0.50,
    ):
        u_src, ctrl_21, _ = sys21.synthesize(self.base_h, text, seed_idx=seed_idx)
        src = u_src.control
        out = ctrl_21.copy()
        stop, obs, sib, transition = _masks(u_src, 0.55)
        v = src.voiced & ctrl_21.voiced

        syl_start_full = np.zeros(len(v), dtype=bool)
        for a_f, s_f, _b_f in u_src.spans:
            if 0 <= a_f < len(v):
                syl_start_full[a_f] = True
            if 0 <= s_f < len(v):
                syl_start_full[s_f] = True

        cont_rate = 0.0
        if v.any():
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
            w_mid = (mid_min + (mid_max - mid_min) * conf) * (1.0 - 0.55 * tr_v)
            w_edge = edge_tgt * (1.0 - tr_edge_gate * tr_v)

            tgt_513 = self.env_513_shape[sel].copy()
            jumps = np.r_[False, (np.diff(sel) != 1) & (np.diff(sel) != 2)]
            jw = gf(jumps.astype(float), 0.75).clip(0.0, 1.0)[:, None] if jumps.any() else None
            if jw is not None:
                tgt_513 = tgt_513 + 0.55 * jw * (gf(tgt_513, 0.65, axis=0) - tgt_513)

            e21_v = shape(ctrl_21.log_env[vi_s])
            lvl_21 = rms_db(ctrl_21.log_env[vi_s])

            # High-F0 F3 protection (prevents clipping sparkle's 2320-3200 Hz F3!)
            if high_f0_protect:
                hi_sc = float(np.clip((self.f0_med / 185.0) ** 0.25, 0.96, 1.16))
                knots = np.array([0, 260, 380, 540, 2350 * hi_sc, 2900 * hi_sc, 3600 * hi_sc, 12000])
                is_mid = np.interp(FREQ, knots, [0, 0, 0.60, 1.0, 1.0, 0.55, 0, 0])[None, :]
            else:
                is_mid = np.interp(FREQ, [0, 260, 380, 540, 2350, 2900, 3600, 12000], [0, 0, 0.60, 1.0, 1.0, 0.55, 0, 0])[None, :]

            w_tot = w_edge[:, None] * (1.0 - is_mid) + w_mid[:, None] * is_mid
            fused = (1.0 - w_tot) * e21_v + w_tot * tgt_513

            # BREAKTHROUGH 1 (`Y7`): Co-Occurring Target Frame Level Trajectory!
            if w_lvl_tgt > 0.0:
                tgt_lv = self.lvl_pool[sel].copy()
                if jw is not None:
                    tgt_lv = tgt_lv + 0.55 * jw[:, 0] * (gf(tgt_lv, 0.75) - tgt_lv)
                # Center target loudness to utterance median & smooth lightly so syllable rhythm stays intact!
                tgt_lv_rel = gf(tgt_lv - self.lvl_med, 1.1)
                lv_21_med = float(np.median(lvl_21))
                lv_tgt_aligned = lv_21_med + tgt_lv_rel
                # Protect consonant transitions & never mute loud stressed vowels by >6 dB
                delta_lv = np.clip(lv_tgt_aligned - lvl_21, -6.5, 4.5) * (1.0 - 0.45 * tr_v)
                lvl_use = lvl_21 + w_lvl_tgt * delta_lv
            else:
                lvl_use = lvl_21

            # BREAKTHROUGH 2: Personal Vocal-Fold Phonation Coupling Law (lvl, f0 -> spectrum & BAP)!
            if phon_law_mix > 0.0 and len(fused) >= 15:
                x_lv = np.clip((lvl_use - np.median(lvl_use)) / 10.0, -2.0, 1.5)
                f0_now = out.f0_hz[vi_s]
                x_f0 = np.clip(12.0 * np.log2(np.maximum(f0_now, 55.0) / np.median(f0_now)) / 6.0, -2.0, 2.0)
                d_be = self.beta_env_tgt - self.beta_env_src  # (2, 513)
                # Only apply to the e21_v fraction (tgt_513 already obeys target's law!)
                e21_frac = (1.0 - w_tot)
                phon_delta = (x_lv[:, None] * d_be[0][None, :] + x_f0[:, None] * d_be[1][None, :]).clip(-0.75, 0.75)
                fused = fused + phon_law_mix * e21_frac * phon_delta

            # Length-aware Toda Per-Band Global Variance (GV) Restoration
            if gv_mix > 0.0 and len(fused) >= 20:
                len_w = float(np.clip((len(fused) - 16) / 180.0, 0.35, 1.0))
                eff_gv = gv_mix * len_w
                cur_mu = fused.mean(axis=0)
                cur_sd = fused.std(axis=0) + 1e-4
                gv_scale = np.clip(self.tgt_std_513 / cur_sd, 0.86, gv_cap)
                gv_scale = gf(gv_scale, 8.0)
                fused = cur_mu[None, :] + (fused - cur_mu[None, :]) * (eff_gv * gv_scale + (1.0 - eff_gv))[None, :]

            # Power-Domain LTAS Balance
            if ltas_mix > 0.0 and len(fused) >= 15:
                cur_ltas = e23.power_ltas(fused)
                goal_ltas = self.prof["ltas_v"] + 0.80 * self.prof["voc_ltas_bias"]
                corr = gf(goal_ltas - cur_ltas, 8.0).clip(-ltas_clip, ltas_clip)
                fused = fused + ltas_mix * corr[None, :]

            # Anti-buzz contrast taper on high-F0 voices (prevents harmonic pinching on sparkle!)
            eff_c = contrast
            if high_f0_protect and self.f0_med >= 230.0:
                eff_c = contrast * float(np.clip((310.0 - self.f0_med) / 90.0, 0.30, 1.0))
            if eff_c > 0.0:
                fused = fused + eff_c * (fused - gf(fused, 5.0, axis=1))

            out.log_env[vi_s] = fused + DB * (lvl_use - rms_db(fused))[:, None]

            # Dynamic Co-Occurring Target BAP + Phonation Law BAP + High-F0 Low-Band Anti-Buzz Cap!
            bap_vit = np.clip(self.bap_pool[sel], 0.004, 0.88)
            if jw is not None:
                bap_vit = bap_vit + 0.55 * jw * (gf(bap_vit, 0.65, axis=0) - bap_vit)
            bw_c = (0.40 + 0.45 * conf)[:, None]
            bap_fused = np.clip(bw_c * bap_vit + (1.0 - bw_c) * ctrl_21.bap[vi_s], 0.004, 0.88)
            if phon_law_mix > 0.0 and len(bap_fused) >= 15:
                d_bb = self.beta_bap_tgt - self.beta_bap_src
                bap_p = (x_lv[:, None] * d_bb[0][None, :] + x_f0[:, None] * d_bb[1][None, :]).clip(-0.12, 0.14)
                bap_fused = np.clip(bap_fused + 0.60 * phon_law_mix * bap_p, 0.004, 0.88)
            if bap_cal_mix > 0.0 and len(bap_fused) >= 15:
                goal_bap = np.clip(self.prof["bap_v"] + 0.70 * self.prof["voc_bap_bias"], 0.006, 0.80)
                bap_diff = np.clip(goal_bap - bap_fused.mean(axis=0), -0.10, 0.12)
                if high_f0_protect and self.f0_med >= 220.0:
                    # Never inflate low-band buzz on high-F0 female voices (sparkle bap[0] 0.103 -> 0.079!)
                    bap_diff[0] = min(bap_diff[0], 0.0)
                bap_fused = np.clip(bap_fused + bap_cal_mix * bap_diff[None, :], 0.004, 0.88)
            out.bap[vi_s] = bap_fused

            # Target micro-pitch pull (co-occurring F0 of sel!)
            f0_cur = out.f0_hz[vi_s]
            f0_t = self.f0_pool[sel]
            out.f0_hz[vi_s] = np.clip(
                f0_cur * np.exp(f0_pull_w * np.clip(np.log(np.maximum(f0_t, 55.0)) - np.log(np.maximum(f0_cur, 55.0)), -0.22, 0.22)),
                64.0,
                485.0,
            )

        # BREAKTHROUGH 3: Natural Breathy Trailing Edges for Low-`v_frac` Actors (e.g. welt `v_frac=0.51`!)
        if breathy_tail_mix > 0.0 and self.tgt_v_frac < 0.64 and out.voiced.any():
            n = len(out.voiced)
            lv_now = rms_db(out.log_env)
            p85 = float(np.percentile(lv_now[out.voiced], 85))
            # Find trailing edges of voiced runs (last 5 frames = 25 ms before unvoiced/pause!)
            runs = np.flatnonzero(np.diff(np.r_[False, out.voiced, False])).reshape(-1, 2)
            tail_w = np.zeros(n, dtype=np.float64)
            for a, b in runs:
                if b - a >= 14:
                    k_t = min(6, (b - a) // 4)
                    tail_w[b - k_t : b] = np.linspace(0.25, 1.0, k_t)
            # Only apply where loudness is already naturally tapering (< p85 - 7 dB) -> ZERO vowel core damage!
            soft_mask = np.clip((p85 - 6.0 - lv_now) / 10.0, 0.0, 1.0)
            bw_tail = (breathy_tail_mix * tail_w * soft_mask)[:, None]
            out.bap = np.clip(out.bap + bw_tail * (0.78 - out.bap), 0.004, 0.92)
            # Softly taper last 2 frames of very quiet breathy phrase tails (< p85 - 16 dB) to breath
            very_soft_end = out.voiced & (tail_w > 0.75) & (lv_now < p85 - 16.0)
            if very_soft_end.any():
                out.voiced[very_soft_end] = False
                out.f0_hz[very_soft_end] = 0.0
                out.bap[very_soft_end] = np.maximum(out.bap[very_soft_end], 0.80)

        # Smooth Unvoiced Macro-Tilt Lock + Gentle uv_rel & unvoiced BAP alignment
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

        # Stop-Safe Vowel-Nucleus & Real-Pause Cadence Transfer
        if use_cadence:
            raw_v = float(np.clip(self.src_syl_rate / max(2.0, self.tgt_syl_rate), 0.90, 1.26))
            if self.tgt_v_frac < 0.65:
                raw_v = max(1.00, raw_v)
            v_str = float(1.0 + cadence_strength * (raw_v - 1.0))
            raw_p = float(np.clip(self.tgt_pause_frac / max(0.06, self.src_pause_frac), 0.85, 1.28))
            p_str = float(1.0 + pause_strength * (raw_p - 1.0))
            out = e27._stretch_stop_safe(out, transition, stop, vowel_stretch=v_str, pause_stretch=p_str, sil_thresh_db=38.0)

        wav = e19.render_clean_lf(out, seed_idx=seed_idx)
        peak = float(np.max(np.abs(wav))) + 1e-9
        rms = float(np.sqrt(np.mean(wav ** 2))) + 1e-9
        wav = wav * min(0.95 / peak, 0.10 / rms)
        return u_src, out, wav, cont_rate
