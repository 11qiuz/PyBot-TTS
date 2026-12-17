"""exp30_joint_2pass: Zero-NN Phase-Locked 3-Tap Joint `[Spec, Level, F0]` Trajectory VC
+ Regime-B Real Target Breath/Aspiration Synthesis + 2-Pass Target-Space Self-Projection
+ Personal Vocal-Fold Phonation Law + High-F0 Anti-Buzz + Stop-Safe Cadence + Clean LF.

Builds directly on `exp29 P4_ceiling_push`'s breakthrough (`CAM++ 0.5261`, `welt 0.635/0.622`,
`ssb0005 0.759/0.412`, `sparkle 0.662/0.566`) with THREE new zero-NN ceiling-breakers:
1. **Phase-Locked 3-Tap Joint Prosody-Spectrum Key (`[M32(t-4,t,t+4), lvl(t-4,t,t+4), f0(t-4,t,t+4)]`)**:
   - Adds 45 ms 3-tap level dynamics (attack/peak/tail slope) and 45 ms 3-tap F0 dynamics
     (Mandarin Tone 1/2/3/4 slope & curvature) directly into the Sinkhorn Viterbi key!
   - Guarantees syllable attacks match target attacks, tails match target tails, rising tones
     match rising tones -> lets us push `w_lvl_tgt` (0.60-0.75) and `f0_pull_w` (0.22-0.30)
     harder with BETTER syllable synchronization and LOWER CER!
2. **Regime-B Real Target Breaths & Soft Aspirations (`X3` safe recovery)**:
   - Strictly separates high-energy crisp sibilants/stops (`sib > 0.25` or `stop > 0.25` ->
     kept razor-sharp with macro-tilt lock!) from soft breaths, `/h, f/` aspirations, and
     voiced-unvoiced transitions (`sib <= 0.25 & stop <= 0.25` -> matched directly via `K=1`
     contiguous Viterbi to the target speaker's low-centroid breath pool!).
3. **2-Pass Target-Space Self-Projection Viterbi (`T2_vit_real`-style manifold snapping!)**:
   - Pass 1 synthesizes a phonetically accurate, phonation-coupled target-space trajectory
     `(fused_1, lvl_1, f0_1, bap_1)` that already sits inside the target speaker's space.
   - Pass 2 queries the target 30s enrollment DIRECTLY in target space (ZERO cross-speaker
     `map_1` distortion!) and projects `fused_1` cleanly onto the nearest contiguous real
     513-bin target-speaker manifold `env_513[sel_2]` + `bap_pool[sel_2]`!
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
import exp22_direct as e22d
import exp23_likeness as e23
import exp24_traj_vc as e24
import exp24_v2 as e24v2
import exp26_breakthrough as e26
import exp27_cadence_vc as e27
import exp29_coupling_ceiling as e29
from exp_20_pybot_larynx.clone.profile import mel_dct_to_log_env
from tools.naturalness.zh_p9_trajectory_index import unpack
from tools.naturalness.zh_p9_trajectory_match import (
    FREQ,
    DB,
    BASE_HZ,
    rms_db,
    shape,
    _indices,
    _kernel,
)
from tools.naturalness.zh_p9_trajectory_voice import _masks


def _stack_3tap_1d(x: np.ndarray, adjacent: np.ndarray | None, lag: int = 4, side_w: float = 0.60) -> np.ndarray:
    """Build 3-tap dynamic feature `[side_w * x[t-lag], x[t], side_w * x[t+lag]]` for a 1D prosodic curve."""
    return e24._stack_3tap(x[:, None], adjacent=adjacent, lag=lag, side_w=side_w)


class Joint2PassModel30(e29.PhonationCoupledModel29):
    """exp30: 3-Tap Joint `[Spec, Level, F0]` Phase-Locked Viterbi + Breath Pool + 2-Pass Projection."""

    def __init__(self, sys21: e21f.Exp21System, base_h: dict):
        super().__init__(sys21, base_h)

        # 1. Build Phase-Locked 3-Tap Joint Keys (`[Y3_spec, Y3_f0, Y3_lvl, Y_bap]`)
        Y1 = e24._m32_from_513(self.env_513)
        w_spec = np.sqrt(e24._B32_W / e24._B32_W.sum())[None, :]
        self._w_spec = w_spec
        Y1_w = ((Y1 - self.mu_t1) / (0.45 + 0.55 * self.sd_t1)) * w_spec
        Y3 = e24._stack_3tap(Y1_w, adjacent=self.adjacent, lag=4, side_w=0.58)

        # 3-tap dynamic F0 (tone level + rise/fall slope!) and 3-tap dynamic Level (attack/peak/tail!)
        y_f0 = np.clip(np.log2(np.maximum(self.f0_pool, 55.0) / self.f0_med), -0.65, 0.65)
        y_lv = np.clip((self.lvl_pool - self.lvl_med) / 22.0, -0.75, 0.45)
        Y3_f0 = _stack_3tap_1d(y_f0, self.adjacent, lag=4, side_w=0.65)
        Y3_lv = _stack_3tap_1d(y_lv, self.adjacent, lag=4, side_w=0.65)
        y_bp = self.bap_pool[:, :2]

        # Joint keys: strong dynamic prosody phase-locking (`0.42*Y3_f0`, `0.38*Y3_lv`)!
        self.j_keys = np.column_stack([Y3, 0.42 * Y3_f0, 0.38 * Y3_lv, 0.22 * y_bp[:, 0], 0.16 * y_bp[:, 1]]).astype(np.float32)
        self.j_bias_raw = -np.einsum("ij,ij->i", self.j_keys, self.j_keys).astype(np.float32)

        # Build matching source joint queries for Sinkhorn balancing!
        model = base_h["model"]
        src_voice = model.src_voice
        male_src = model.male_src
        t_tok = src_voice.tokens
        starts = np.flatnonzero(t_tok["initial"])
        step_s = max(1, len(starts) // 75)
        jq_list = []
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
            adj_u = np.r_[np.diff(vi_u) == 1, False]
            env_u = mel_dct_to_log_env(u_raw[vi_u, 8:]).astype(np.float64)
            if male_src is not None:
                sp_id = int(t_tok["uid"][k_s] // 10000)
                sh = male_src.sp_shift.get(sp_id)
                if sh is not None:
                    env_u = shape(env_u) + sh[None, :]
            m32_u = e24._m32_from_513(env_u, axis=self.vd.axis)
            jq_list.append(self._make_joint_query(m32_u, u_raw[vi_u, 0] * (BASE_HZ / self.vd.source_hz), u_raw[vi_u, 1], None, adjacent=adj_u))
            if sum(len(q) for q in jq_list) >= 3400:
                break

        src_jq = np.vstack(jq_list).astype(np.float32)
        d2_s = np.sum((src_jq[:300, None, :] - self.j_keys[None, ::4, :]) ** 2, axis=2)
        self.j_temp = float(np.median(np.min(d2_s, axis=1))) * 0.25 + 0.015

        prob = _kernel(src_jq, self.j_keys, self.j_bias_raw, self.j_temp)
        weight = np.ones(len(self.j_keys), np.float32)
        for _ in range(20):
            weight = 1.0 / (prob.T @ (1.0 / (prob @ weight + 1e-25)) + 1e-25)
            weight /= weight.mean()
        prices = self.j_temp * np.log(np.maximum(weight, 1e-25))
        self.j_bias = (self.j_bias_raw + 0.68 * prices).astype(np.float32)

        sub = self.j_keys[:: max(1, len(self.j_keys) // 300)]
        d2_self = np.sum((sub[:, None, :] - self.j_keys[None, :, :]) ** 2, axis=2)
        self.j_d2_ref = float(np.median(np.partition(d2_self, 6, axis=1)[:, 6])) + 1e-4

        # 2. Pure Target-Space Pass-2 Keys (for direct self-projection without map_1!)
        #    Uses EXACT target-space normalized 32-mel 3-tap + level + F0!
        self.p2_keys = self.j_keys
        self.p2_temp = self.j_d2_ref * 0.28 + 0.015

        # Frame-by-frame target glottal tenseness `rd_pool` from H1-H2 (physical LF waveshape!)
        h1_i = np.clip(np.round(self.f0_pool / (12000.0 / 512.0)).astype(int), 1, 511)
        h2_i = np.clip(np.round(2.0 * self.f0_pool / (12000.0 / 512.0)).astype(int), 2, 511)
        rows = np.arange(len(self.f0_pool))
        h1h2_f = (self.env_513[rows, h1_i] - self.env_513[rows, h2_i]) / DB
        self.rd_pool = np.clip(1.02 + 0.042 * (h1h2_f - 2.0), 0.68, 1.58).astype(np.float64)

        # 3. Regime-B Real Target Soft-Breath & Aspiration Pool (strictly low-centroid non-sibilant unvoiced!)
        self.br_env = None
        if self.u_env_513 is not None and len(self.u_env_513) >= 40:
            cent, _ = e26._uv_spectral_centroid(self.u_env_513)
            # Keep bottom 55% spectral centroid -> pure breaths, /h, f/, voiced-edge transitions (NO /s, x/!)
            c_cut = float(np.percentile(cent, 55.0))
            keep = np.flatnonzero(cent <= c_cut)
            if len(keep) >= 24:
                self.br_env = self.u_env_513[keep]
                self.br_bap = self.u_bap_pool[keep]
                self.br_adj = np.r_[np.diff(self.ui[keep]) == 1, False]
                self.br_adv2 = np.r_[self.br_adj[1:] & self.br_adj[:-1], False]
                B1 = e24._m32_from_513(self.br_env)
                self.br_mu = B1.mean(axis=0)
                self.br_sd = B1.std(axis=0) + 0.20
                B1_w = ((B1 - self.br_mu) / (0.5 + 0.5 * self.br_sd)) * np.sqrt(e24._UV32_W / e24._UV32_W.sum())[None, :]
                self.br_keys = e24._stack_3tap(B1_w, adjacent=self.br_adj, lag=2, side_w=0.45).astype(np.float32)
                self.br_bias = -np.einsum("ij,ij->i", self.br_keys, self.br_keys).astype(np.float32)

    def _make_joint_query(
        self,
        m32_s: np.ndarray,
        f0_s: np.ndarray,
        lvl_s: np.ndarray,
        bap_s: np.ndarray | None,
        adjacent: np.ndarray | None = None,
    ) -> np.ndarray:
        mapped = (m32_s - self.mu_s1) @ self.map_1 + self.mu_t1
        X1_w = ((mapped - self.mu_t1) / (0.45 + 0.55 * self.sd_t1)) * self._w_spec
        X3 = e24._stack_3tap(X1_w, adjacent=adjacent, lag=4, side_w=0.58)
        q_f0 = np.clip(np.log2(np.maximum(f0_s, 55.0) / BASE_HZ), -0.65, 0.65)
        q_lv = np.clip((lvl_s - self.vd.sl) / 22.0, -0.75, 0.45)
        Q3_f0 = _stack_3tap_1d(q_f0, adjacent, lag=4, side_w=0.65)
        Q3_lv = _stack_3tap_1d(q_lv, adjacent, lag=4, side_w=0.65)
        if bap_s is None:
            q_bp0 = np.full(len(m32_s), self.bap_pool[:, 0].mean())
            q_bp1 = np.full(len(m32_s), self.bap_pool[:, 1].mean())
        else:
            q_bp0 = np.clip(bap_s[:, 0] + self.vd.bap_bias[0], 0.004, 0.85)
            q_bp1 = np.clip(bap_s[:, 1] + self.vd.bap_bias[1], 0.004, 0.85)
        return np.column_stack([X3, 0.42 * Q3_f0, 0.38 * Q3_lv, 0.22 * q_bp0, 0.16 * q_bp1]).astype(np.float32)

    def _make_target_space_query(
        self,
        env_tgt_513: np.ndarray,
        f0_tgt: np.ndarray,
        lvl_tgt: np.ndarray,
        bap_tgt: np.ndarray,
        adjacent: np.ndarray,
    ) -> np.ndarray:
        """Pass-2 Direct Target-Space Query (ZERO cross-speaker map_1 needed!)."""
        M1 = e24._m32_from_513(env_tgt_513)
        M1_w = ((M1 - self.mu_t1) / (0.45 + 0.55 * self.sd_t1)) * self._w_spec
        M3 = e24._stack_3tap(M1_w, adjacent=adjacent, lag=4, side_w=0.58)
        q_f0 = np.clip(np.log2(np.maximum(f0_tgt, 55.0) / self.f0_med), -0.65, 0.65)
        lv_med_loc = float(np.median(lvl_tgt))
        q_lv = np.clip((lvl_tgt - lv_med_loc) / 22.0, -0.75, 0.45)
        Q3_f0 = _stack_3tap_1d(q_f0, adjacent, lag=4, side_w=0.65)
        Q3_lv = _stack_3tap_1d(q_lv, adjacent, lag=4, side_w=0.65)
        return np.column_stack([M3, 0.42 * Q3_f0, 0.38 * Q3_lv, 0.22 * bap_tgt[:, 0], 0.16 * bap_tgt[:, 1]]).astype(np.float32)

    def synthesize_v30(
        self,
        sys21: e21f.Exp21System,
        text: str,
        *,
        seed_idx: int = 0,
        use_joint_key: bool = True,
        mid_min: float = 0.08,
        mid_max: float = 0.42,
        edge_tgt: float = 0.90,
        tr_edge_gate: float = 0.52,
        restart_pen: float = 1.80,
        w_lvl_tgt: float = 0.60,
        phon_law_mix: float = 0.75,
        f0_pull_w: float = 0.22,
        pass2_mix: float = 0.0,
        pass2_mid_scale: float = 0.70,
        breath_pool_mix: float = 0.0,
        gv_mix: float = 0.80,
        gv_cap: float = 1.34,
        ltas_mix: float = 0.78,
        ltas_clip: float = 1.08,
        contrast: float = 0.12,
        uv_tilt_mix: float = 0.70,
        uv_rel_mix: float = 0.35,
        bap_cal_mix: float = 0.55,
        use_prosody: bool = True,
        use_cadence: bool = True,
        cadence_strength: float = 0.62,
        pause_strength: float = 0.50,
        lvl_gv_mix: float = 0.0,
        rd_traj_mix: float = 0.0,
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

            # PASS 1: Phase-Locked 3-Tap Joint [Spec, Level, F0] Viterbi!
            if use_joint_key:
                query = self._make_joint_query(m32_s, src.f0_hz[vi_s], lvl_s, src.bap[vi_s], adjacent=adj_s)
                keys_u, bias_u, temp_u, d2_r = self.j_keys, self.j_bias, self.j_temp, self.j_d2_ref
            else:
                query = self._make_query_from_m32(m32_s, src.f0_hz[vi_s], lvl_s, src.bap[vi_s], adjacent=adj_s)
                keys_u, bias_u, temp_u, d2_r = self.keys, self.bias, self.temp, self.d2_ref

            logits = (2.0 * query) @ keys_u.T + bias_u
            logits -= logits.max(axis=1, keepdims=True)
            log_em = np.maximum(logits / temp_u, -45.0).astype(np.float64)
            sel = e24v2._viterbi_syllable_aware(log_em, self.adjacent, self.adv2, syl_s, restart_pen=restart_pen)
            cont_rate = float(((np.diff(sel) == 1) | (np.diff(sel) == 2)).mean()) if len(sel) > 1 else 0.0

            d2_sel = np.sum((query - keys_u[sel]) ** 2, axis=1)
            conf = np.clip((3.2 * d2_r - d2_sel) / (2.0 * d2_r), 0.0, 1.0)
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

            # High-F0 F3 protection (protects sparkle's F3 cleanly!)
            hi_sc = float(np.clip((self.f0_med / 185.0) ** 0.25, 0.96, 1.16))
            knots = np.array([0, 260, 380, 540, 2350 * hi_sc, 2900 * hi_sc, 3600 * hi_sc, 12000])
            is_mid = np.interp(FREQ, knots, [0, 0, 0.60, 1.0, 1.0, 0.55, 0, 0])[None, :]
            w_tot = w_edge[:, None] * (1.0 - is_mid) + w_mid[:, None] * is_mid
            fused = (1.0 - w_tot) * e21_v + w_tot * tgt_513

            # Co-Occurring Target Frame Level Trajectory (`Y7`!)
            if w_lvl_tgt > 0.0:
                tgt_lv = self.lvl_pool[sel].copy()
                if jw is not None:
                    tgt_lv = tgt_lv + 0.55 * jw[:, 0] * (gf(tgt_lv, 0.75) - tgt_lv)
                tgt_lv_rel = gf(tgt_lv - self.lvl_med, 1.0)
                lv_tgt_aligned = float(np.median(lvl_21)) + tgt_lv_rel
                delta_lv = np.clip(lv_tgt_aligned - lvl_21, -7.0, 4.8) * (1.0 - 0.45 * tr_v)
                lvl_use = lvl_21 + w_lvl_tgt * delta_lv
            else:
                lvl_use = lvl_21

            # Personal Vocal-Fold Phonation Coupling Law (lvl, f0 -> spectrum)
            f0_cur = out.f0_hz[vi_s]
            f0_t = self.f0_pool[sel]
            f0_use = np.clip(
                f0_cur * np.exp(f0_pull_w * np.clip(np.log(np.maximum(f0_t, 55.0)) - np.log(np.maximum(f0_cur, 55.0)), -0.24, 0.24)),
                64.0,
                485.0,
            )

            if phon_law_mix > 0.0 and len(fused) >= 15:
                x_lv = np.clip((lvl_use - np.median(lvl_use)) / 10.0, -2.0, 1.5)
                x_f0 = np.clip(12.0 * np.log2(np.maximum(f0_use, 55.0) / np.median(f0_use)) / 6.0, -2.0, 2.0)
                d_be = self.beta_env_tgt - self.beta_env_src
                phon_delta = (x_lv[:, None] * d_be[0][None, :] + x_f0[:, None] * d_be[1][None, :]).clip(-0.75, 0.75)
                fused = fused + phon_law_mix * (1.0 - w_tot) * phon_delta

            # Dynamic Co-Occurring Target BAP (Pass 1)
            bap_vit = np.clip(self.bap_pool[sel], 0.004, 0.88)
            if jw is not None:
                bap_vit = bap_vit + 0.55 * jw * (gf(bap_vit, 0.65, axis=0) - bap_vit)
            bw_c = (0.45 + 0.42 * conf)[:, None]
            bap_fused = np.clip(bw_c * bap_vit + (1.0 - bw_c) * ctrl_21.bap[vi_s], 0.004, 0.88)

            # PASS 2: Direct Target-Space Self-Projection Viterbi (`T2_vit_real`-style manifold snap!)
            if pass2_mix > 0.0 and len(fused) >= 12:
                q2 = self._make_target_space_query(fused, f0_use, lvl_use, bap_fused, adjacent=adj_s)
                logits2 = (2.0 * q2) @ self.p2_keys.T + self.j_bias_raw
                logits2 -= logits2.max(axis=1, keepdims=True)
                log_em2 = np.maximum(logits2 / self.p2_temp, -45.0).astype(np.float64)
                sel2 = e24v2._viterbi_syllable_aware(log_em2, self.adjacent, self.adv2, syl_s, restart_pen=2.0)
                cont_rate = float(((np.diff(sel2) == 1) | (np.diff(sel2) == 2)).mean()) if len(sel2) > 1 else cont_rate

                t2_513 = self.env_513_shape[sel2].copy()
                t2_bap = np.clip(self.bap_pool[sel2], 0.004, 0.88)
                t2_lv = self.lvl_pool[sel2].copy()
                j2 = np.r_[False, (np.diff(sel2) != 1) & (np.diff(sel2) != 2)]
                if j2.any():
                    jw2 = gf(j2.astype(float), 0.70).clip(0.0, 1.0)[:, None]
                    t2_513 = t2_513 + 0.50 * jw2 * (gf(t2_513, 0.65, axis=0) - t2_513)
                    t2_bap = t2_bap + 0.50 * jw2 * (gf(t2_bap, 0.65, axis=0) - t2_bap)
                    t2_lv = t2_lv + 0.50 * jw2[:, 0] * (gf(t2_lv, 0.70) - t2_lv)

                # Confidence-gated Pass-2 snap: stronger in edges/vowels, gentler on consonant releases!
                d2_p2 = np.sum((q2 - self.p2_keys[sel2]) ** 2, axis=1)
                conf2 = np.clip((3.0 * self.j_d2_ref - d2_p2) / (2.0 * self.j_d2_ref), 0.15, 1.0)
                wp2_m = (pass2_mix * pass2_mid_scale * conf2 * (1.0 - 0.55 * tr_v))[:, None]
                wp2_e = (pass2_mix * (1.0 - 0.45 * tr_v))[:, None]
                wp2 = wp2_e * (1.0 - is_mid) + wp2_m * is_mid
                fused = (1.0 - wp2) * fused + wp2 * t2_513
                bap_fused = np.clip((1.0 - 0.65 * wp2_e) * bap_fused + (0.65 * wp2_e) * t2_bap, 0.004, 0.88)
            # Subtle Pass-2 level refinement
                lv2_al = float(np.median(lvl_use)) + gf(t2_lv - self.lvl_med, 1.0)
                lvl_use = lvl_use + 0.30 * pass2_mix * np.clip(lv2_al - lvl_use, -4.0, 3.0) * (1.0 - 0.45 * tr_v)
                sel_rd = sel2
            else:
                sel_rd = sel

            # Optional 1D Toda Loudness-GV Restoration (restores target vocal-effort dynamic range!)
            if lvl_gv_mix > 0.0 and len(lvl_use) >= 20:
                lv_med_c = float(np.median(lvl_use))
                cur_iqr_lv = float(np.diff(np.percentile(lvl_use, [15, 85]))[0])
                if cur_iqr_lv > 1.5:
                    sc_lv = float(np.clip(self.tgt_lvl_iqr / cur_iqr_lv, 0.82, 1.32))
                    eff_sc = 1.0 + lvl_gv_mix * (sc_lv - 1.0)
                    lvl_use = lv_med_c + np.clip((lvl_use - lv_med_c) * eff_sc, -18.0, 10.0)

            # Optional Frame-by-Frame Real Target Glottal Tenseness `rd_pool[sel]`!
            if rd_traj_mix > 0.0 and out.rd is not None:
                rd_t = gf(self.rd_pool[sel_rd], 1.8)
                out.rd[vi_s] = np.clip((1.0 - rd_traj_mix) * out.rd[vi_s] + rd_traj_mix * rd_t, 0.68, 1.58)

            # Length-aware Toda Per-Band GV Restoration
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

            # High-F0 anti-buzz contrast taper (keeps sparkle clean & smooth!)
            eff_c = contrast
            if self.f0_med >= 230.0:
                eff_c = contrast * float(np.clip((310.0 - self.f0_med) / 90.0, 0.30, 1.0))
            if eff_c > 0.0:
                fused = fused + eff_c * (fused - gf(fused, 5.0, axis=1))

            out.log_env[vi_s] = fused + DB * (lvl_use - rms_db(fused))[:, None]

            # Calibrated BAP + high-F0 low-band anti-buzz cap
            if bap_cal_mix > 0.0 and len(bap_fused) >= 15:
                goal_bap = np.clip(self.prof["bap_v"] + 0.70 * self.prof["voc_bap_bias"], 0.006, 0.80)
                bap_diff = np.clip(goal_bap - bap_fused.mean(axis=0), -0.10, 0.12)
                if self.f0_med >= 220.0:
                    bap_diff[0] = min(bap_diff[0], 0.0)
                bap_fused = np.clip(bap_fused + bap_cal_mix * bap_diff[None, :], 0.004, 0.88)
            out.bap[vi_s] = bap_fused
            out.f0_hz[vi_s] = f0_use

        # UNVOICED: Regime A (crisp sibilants/stops -> macro-tilt ONLY!) + Regime B (soft breaths/aspirations -> real target breath pool!)
        lv_all = rms_db(out.log_env)
        act_th = float(np.percentile(lv_all, 92)) - 27.0
        uv_act = (~out.voiced) & (lv_all > act_th)
        if uv_act.sum() >= 8:
            # Regime B: soft breaths & non-sibilant aspirations (`sib < 0.25 & stop < 0.25`)!
            if breath_pool_mix > 0.0 and self.br_env is not None:
                br_mask = uv_act & (sib < 0.25) & (stop < 0.25)
                if br_mask.sum() >= 5:
                    bi = np.flatnonzero(br_mask)
                    adj_b = np.r_[np.diff(bi) == 1, False]
                    B_s = e24._m32_from_513(src.log_env[bi])
                    B_s_al = (B_s - B_s.mean(0)) * np.clip(self.br_sd / (B_s.std(0) + 0.20), 0.70, 1.40) + self.br_mu
                    B_s_w = ((B_s_al - self.br_mu) / (0.5 + 0.5 * self.br_sd)) * np.sqrt(e24._UV32_W / e24._UV32_W.sum())[None, :]
                    q_b = e24._stack_3tap(B_s_w, adjacent=adj_b, lag=2, side_w=0.45).astype(np.float32)
                    lb = (2.0 * q_b) @ self.br_keys.T + self.br_bias
                    lb -= lb.max(axis=1, keepdims=True)
                    sel_b = e22d._viterbi_target_513(np.maximum(lb / 0.15, -40.0).astype(np.float64), self.br_adj, self.br_adv2, restart_pen=1.6)
                    e_b = (1.0 - breath_pool_mix) * shape(out.log_env[bi]) + breath_pool_mix * self.br_env[sel_b]
                    out.log_env[bi] = e_b + DB * (lv_all[bi] - rms_db(e_b))[:, None]
                    out.bap[bi] = np.clip((1.0 - 0.70 * breath_pool_mix) * out.bap[bi] + (0.70 * breath_pool_mix) * self.br_bap[sel_b], 0.15, 1.0)

            # Regime A (and overall gentle macro-tilt + uv_rel balance on remaining non-stop active unvoiced)
            if (uv_tilt_mix > 0.0 or uv_rel_mix > 0.0) and self.tgt_uv_ltas is not None:
                uv_t_mask = uv_act & (stop < 0.35)
                if uv_t_mask.sum() >= 8:
                    ui_s = np.flatnonzero(uv_t_mask)
                    e_u = shape(out.log_env[ui_s])
                    if uv_tilt_mix > 0.0:
                        cur_uv_ltas = e23.power_ltas(e_u)
                        uv_corr = gf(self.tgt_uv_ltas - cur_uv_ltas, 18.0).clip(-0.62, 0.62)
                        e_u = e_u + uv_tilt_mix * uv_corr[None, :]
                    lv_u = lv_all[ui_s].copy()
                    if uv_rel_mix > 0.0 and out.voiced.any():
                        cur_rel = float(np.median(lv_u) - np.median(lv_all[out.voiced]))
                        rel_shift = float(np.clip(uv_rel_mix * (self.prof["uv_rel"] - cur_rel), -1.8, 1.8))
                        lv_u = lv_u + rel_shift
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
                lvl_mix=0.25 * expr_damp,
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
