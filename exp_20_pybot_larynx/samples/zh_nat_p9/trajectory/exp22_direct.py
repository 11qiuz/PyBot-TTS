"""exp22_direct: Phone-Class-Locked Direct 513-bin Contiguous Target-Speaker Synthesis
+ 30-Second Enrollment Syllable Prosodic-Gesture Bank (Zero NN, Clean Physical LF).

Architectural leap beyond frame-averaged VC (P4 / exp18 / exp21):
1. Pillar 1 (`PhoneLockedTargetSynthesizer`):
   - Uses `exp22_phone_align.MandarinPhoneTemplates` (14 voiced + 4 unvoiced Mandarin acoustic
     classes trained strictly on BZNSYP + Male-5 TRAIN, adapted via 3-step zero-NN MAP-EM to
     the target's 30s enrollment) to obtain exact phone-class posteriors for EVERY frame of
     the target speaker's 30s enrollment.
   - At synthesis time, every frame has a known Mandarin acoustic class `c(t)` from the
     sentence's `(onset, final)`. Emission scores combine acoustic similarity (in `Voiced20`
     Sinkhorn-balanced space) WITH a strong phone-class affinity bonus `+beta_phone * log P(c(t)|j)`.
   - Decodes a **contiguous MAP Viterbi path** directly through the target speaker's REAL,
     UN-AVERAGED 513-bin enrollment frames (`env_513[sel]`, `bap[sel]`) — NO 100-frame
     Gaussian blurring, NO 70% source-onset dilution, AND phone-class-locked target unvoiced
     consonants (`sib_sz`, `ret_sh`, `pal_xj`, `obs_ptkfh`)!
2. Pillar 2 (`EnrollmentProsodyBank`):
   - Segments the 30s enrollment into ~60-120 real voiced syllable prosodic gestures
     `(f0_curve, lvl_curve, bap_curve, dur_ms, slope, curv)` using pure energy-valley DSP.
   - Retrieves the closest real target syllable gesture per synthesized syllable (matching
     planned tone shape) and transfers the target's real pitch inflection shape, loudness
     attack/release shape, breathy tail taper, voicing duty cycle (`v_frac` / `v_run_ms`),
     and phrase declination!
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

import exp17 as ev
import exp18_timbre as e18
import exp19_proto as e19
import exp20_core as e20
import exp20_v2 as e20v2
import exp21_final as e21f
import exp22_phone_align as e22p
from exp_20_pybot_larynx.clone.profile import mel_dct_to_log_env
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from tools.naturalness.zh_p9_trajectory import Utterance
from tools.naturalness.zh_p9_trajectory_match import FREQ, BAND, DB, BASE_HZ, interp, rms_db, shape, _indices
from tools.naturalness.zh_p9_trajectory_voice import _masks, _accent


def _viterbi_target_513(
    log_em: np.ndarray,
    adjacent: np.ndarray,
    adv2: np.ndarray,
    *,
    stay_pen: float = 1.4,
    step_pen: float = 0.0,
    skip_pen: float = 1.2,
    restart_pen: float = 3.2,
) -> np.ndarray:
    """Fast MAP Viterbi decoding contiguous 513-bin trajectories from target's 30s enrollment."""
    n, m = log_em.shape
    if n == 0:
        return np.empty(0, dtype=np.int32)
    dp = log_em[0].copy()
    back = np.zeros((n, m), dtype=np.int32)
    idx_all = np.arange(m, dtype=np.int32)
    adj1 = adjacent[:-1]
    adj2 = adv2[:-2]

    for t in range(1, n):
        best_prev = int(np.argmax(dp))
        best_val = dp[best_prev] - restart_pen
        cand = np.full(m, best_val, dtype=np.float64)
        src = np.full(m, best_prev, dtype=np.int32)

        v_stay = dp - stay_pen
        mask = v_stay > cand
        cand[mask] = v_stay[mask]
        src[mask] = idx_all[mask]

        v_step = np.where(adj1, dp[:-1] - step_pen, -1e18)
        mask = v_step > cand[1:]
        cand[1:][mask] = v_step[mask]
        src[1:][mask] = idx_all[:-1][mask]

        v_skip = np.where(adj2, dp[:-2] - skip_pen, -1e18)
        mask = v_skip > cand[2:]
        cand[2:][mask] = v_skip[mask]
        src[2:][mask] = idx_all[:-2][mask]

        dp = cand + log_em[t]
        back[t] = src

    path = np.empty(n, dtype=np.int32)
    path[-1] = int(np.argmax(dp))
    for t in range(n - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]
    return path


def utterance_phone_classes(utt: Utterance) -> tuple[np.ndarray, np.ndarray]:
    """Map every frame of `utt` to its exact Mandarin voiced class idx (0..13, or -1) and
    unvoiced class idx (0..3, or -1) using the known `(onset, final)` spans!
    """
    n = len(utt.control.voiced)
    vc = np.full(n, -1, dtype=np.int32)
    uc = np.full(n, -1, dtype=np.int32)
    for u, (a_f, s_f, b_f) in zip(utt.units, utt.spans):
        a_f, b_f = max(0, a_f), min(n, b_f)
        s_f = max(a_f, min(b_f, s_f))
        ons = str(u.get("onset", ""))
        fin = str(u.get("final", ""))
        fc = e22p.FINAL_TO_CLASS.get(fin)
        f_idx = e22p.VOICED_C2I[fc] if fc is not None else -1
        ov = e22p.ONSET_V_CLASS.get(ons)
        ov_idx = e22p.VOICED_C2I[ov] if ov is not None else f_idx
        ou = e22p.ONSET_UV_CLASS.get(ons)
        ou_idx = e22p.UV_C2I[ou] if ou is not None else -1
        if s_f > a_f:
            vc[a_f:s_f] = ov_idx
            uc[a_f:s_f] = ou_idx
        if b_f > s_f:
            vc[s_f:b_f] = f_idx
            if ou_idx >= 0:
                uc[s_f : min(b_f, s_f + 2)] = ou_idx
    return vc, uc


class EnrollmentProsodyBank:
    """Zero-NN 30-second Enrollment Syllable Prosodic-Gesture Bank."""

    def __init__(self, ef: np.ndarray):
        f0 = ef[:, 0].astype(np.float64)
        lvl = ef[:, 1].astype(np.float64)
        bap = ef[:, 2:8].astype(np.float64)
        p92 = float(np.percentile(lvl, 92))
        act = lvl > (p92 - 26.0)
        v = (f0 > 60.0) & act
        self.f0_med = float(np.median(f0[v])) if v.any() else 160.0
        self.v_frac = float(v.sum() / max(1, act.sum()))
        self.lvl_iqr = float(np.diff(np.percentile(lvl[v], [15, 85]))[0]) if v.sum() > 20 else 9.0
        self.f0_iqr = float(np.diff(np.percentile(12.0 * np.log2(f0[v] / self.f0_med), [15, 85]))[0]) if v.sum() > 20 else 5.0
        # Target low-energy voicing cutoff (relative to voiced p85)
        self.v_lvl_p85 = float(np.percentile(lvl[v], 85)) if v.any() else -18.0
        self.v_lvl_p08 = float(np.percentile(lvl[v], 8)) if v.any() else -34.0
        self.quiet_rel_db = self.v_lvl_p08 - self.v_lvl_p85  # typically -12 to -18 dB

        # Segment voiced runs into syllable-sized gestures (split long runs at energy valleys!)
        lvl_sm = gf(lvl, 2.2)
        starts_ends = np.flatnonzero(np.diff(np.r_[False, v, False])).reshape(-1, 2)
        gestures = []
        for a, b in starts_ends:
            if b - a < 6:
                continue
            # Split long runs (> 42 frames = 210 ms) at prominent local energy valleys
            cuts = [a]
            if b - a > 42:
                seg_l = lvl_sm[a:b]
                for k in range(10, len(seg_l) - 10):
                    if seg_l[k] <= seg_l[k - 1] and seg_l[k] <= seg_l[k + 1]:
                        left_pk = seg_l[max(0, k - 12) : k].max()
                        right_pk = seg_l[k + 1 : min(len(seg_l), k + 13)].max()
                        if min(left_pk, right_pk) - seg_l[k] >= 3.0 and (a + k) - cuts[-1] >= 12:
                            cuts.append(a + k)
            cuts.append(b)
            for c0, c1 in zip(cuts[:-1], cuts[1:]):
                if c1 - c0 < 6 or c1 - c0 > 95:
                    continue
                st_seg = 12.0 * np.log2(f0[c0:c1] / self.f0_med)
                lv_seg = lvl[c0:c1] - float(np.percentile(lvl[c0:c1], 90))
                bp_seg = bap[c0:c1]
                t_in = np.linspace(0.0, 1.0, c1 - c0)
                t_12 = np.linspace(0.0, 1.0, 12)
                f0_12 = np.interp(t_12, t_in, st_seg)
                lv_12 = np.interp(t_12, t_in, lv_seg)
                bp_12 = np.column_stack([np.interp(t_12, t_in, bp_seg[:, j]) for j in range(6)])
                # Compact tone-shape key: [p20, p50, p80, slope, curv]
                p20, p50, p80 = float(f0_12[2]), float(f0_12[6]), float(f0_12[9])
                key = np.array([p20, p50, p80, p80 - p20, (p20 + p80) * 0.5 - p50], dtype=np.float64)
                gestures.append(dict(key=key, f0_12=f0_12, lv_12=lv_12, bp_12=bp_12, dur=c1 - c0))

        self.gestures = gestures
        self.keys = np.vstack([g["key"] for g in gestures]) if gestures else np.zeros((1, 5))
        self.f0_12 = np.vstack([g["f0_12"] for g in gestures]) if gestures else np.zeros((1, 12))
        self.lv_12 = np.vstack([g["lv_12"] for g in gestures]) if gestures else np.zeros((1, 12))
        self.bp_12 = np.stack([g["bp_12"] for g in gestures], axis=0) if gestures else np.zeros((1, 12, 6))

    def transfer(self, utt: Utterance, ctrl: LarynxControl, *, f0_mix: float = 0.45, lvl_mix: float = 0.40, bap_mix: float = 0.35):
        """Transfer real target syllable prosodic gestures onto every voiced syllable of `ctrl`!"""
        if len(self.gestures) < 8:
            return ctrl
        out = ctrl.copy()
        v = out.voiced
        n = len(v)
        lvl_all = rms_db(out.log_env)
        t_12 = np.linspace(0.0, 1.0, 12)

        for u, (a_f, s_f, b_f) in zip(utt.units, utt.spans):
            a_f, b_f = max(0, a_f), min(n, b_f)
            s_f = max(a_f, min(b_f, s_f))
            sl = slice(s_f, b_f)
            vm = v[sl]
            if vm.sum() < 5:
                continue
            idx_v = np.flatnonzero(vm) + s_f
            f0_seg = out.f0_hz[idx_v]
            st_seg = 12.0 * np.log2(np.maximum(f0_seg, 55.0) / self.f0_med)
            t_loc = np.linspace(0.0, 1.0, len(idx_v))
            f0_cur_12 = np.interp(t_12, t_loc, st_seg)
            p20, p50, p80 = float(f0_cur_12[2]), float(f0_cur_12[6]), float(f0_cur_12[9])
            q_key = np.array([p20, p50, p80, p80 - p20, (p20 + p80) * 0.5 - p50], dtype=np.float64)
            # Match closest real target syllable gesture (emphasize slope & curvature!)
            w_k = np.array([0.8, 0.9, 0.8, 1.4, 1.2])
            d2 = np.sum(((self.keys - q_key[None, :]) * w_k[None, :]) ** 2, axis=1)
            k_best = int(np.argmin(d2))

            # 1. Transfer target syllable F0 inflection shape (centered to preserve sentence intonation!)
            g_f0 = np.interp(t_loc, t_12, self.f0_12[k_best])
            g_f0_aligned = g_f0 - np.mean(g_f0) + np.mean(st_seg)
            st_new = (1.0 - f0_mix) * st_seg + f0_mix * g_f0_aligned
            out.f0_hz[idx_v] = np.clip(self.f0_med * np.exp2(st_new / 12.0), 64.0, 485.0)

            # 2. Transfer target syllable loudness attack/sustain/release shape!
            g_lv = np.interp(t_loc, t_12, self.lv_12[k_best])
            cur_lv = lvl_all[idx_v]
            pk_cur = float(np.percentile(cur_lv, 90))
            lv_tgt = pk_cur + g_lv
            delta_lv = np.clip(lvl_mix * (lv_tgt - cur_lv), -4.5, 3.5)
            out.log_env[idx_v] += (DB * delta_lv)[:, None]

            # 3. Transfer target syllable BAP contour (natural breathy attack & tail!)
            g_bp = np.column_stack([np.interp(t_loc, t_12, self.bp_12[k_best, :, j]) for j in range(6)])
            out.bap[idx_v] = np.clip((1.0 - bap_mix) * out.bap[idx_v] + bap_mix * g_bp, 0.004, 0.90)

        # Smooth F0 gently across syllable joins
        if out.voiced.any():
            iv = np.flatnonzero(out.voiced)
            lf = np.interp(np.arange(n), iv, np.log(out.f0_hz[iv]))
            out.f0_hz[iv] = np.exp(gf(lf, 0.85)[iv])

        # Match target speaker's voicing duty cycle (`v_frac`) cleanly for breathy voices (e.g. welt v_frac=0.55!):
        if self.v_frac < 0.68 and out.voiced.any():
            lv_now = rms_db(out.log_env)
            p85 = float(np.percentile(lv_now[out.voiced], 85))
            # Softly devoice quiet breathy phrase-tail / weak-edge frames where target naturally drops to breath
            weak_tail = out.voiced & (lv_now < p85 + max(-15.5, self.quiet_rel_db + 1.5)) & (out.bap[:, 0] > 0.16)
            # Only devoice edges/tails (avoid punching holes inside loud stressed vowel cores!)
            if weak_tail.any():
                out.voiced[weak_tail] = False
                out.f0_hz[weak_tail] = 0.0
                out.bap[weak_tail] = np.maximum(out.bap[weak_tail], 0.72)

        return out


class PhoneDirectClone22:
    """exp22 Phone-Class-Locked Direct 513-bin Target-Speaker Synthesizer + Prosody Bank."""

    def __init__(self, sys21: e21f.Exp21System, tpl_f: e22p.MandarinPhoneTemplates, tpl_m: e22p.MandarinPhoneTemplates):
        self.sys21 = sys21
        self.tpl_f = tpl_f
        self.tpl_m = tpl_m

    def enroll_speaker(self, enrollment) -> dict:
        base_h = self.sys21.enroll_speaker(enrollment)
        model: e21f.CloneModel21 = base_h["model"]
        ef = enrollment.frames
        is_male = base_h["hz"] < 175.0
        tpl = self.tpl_m if is_male else self.tpl_f
        seg = tpl.segment_enrollment(ef)
        pros_bank = EnrollmentProsodyBank(ef)

        # Align `seg['v_post']` with `Voiced20`'s exact contiguous `ti` pool!
        vd = model.voiced
        ti = _indices(ef, True, np.percentile(ef[:, 1], 95) - 24.0, 6000, contiguous=True)
        env_513 = mel_dct_to_log_env(ef[ti, 8:]).astype(np.float64)
        env_513_shape = shape(env_513)
        bap_pool = ef[ti, 2:8].astype(np.float64)
        f0_pool = ef[ti, 0].astype(np.float64)
        lvl_pool = ef[ti, 1].astype(np.float64)

        # Map `seg['vi']` posteriors onto `ti` (exact frame index lookup!)
        vi_to_row = {int(fi): r for r, fi in enumerate(seg["vi"])}
        n_cls = len(e22p.VOICED_CLASSES)
        ti_post = np.full((len(ti), n_cls), 1.0 / n_cls, dtype=np.float32)
        for r_t, fi in enumerate(ti):
            r_s = vi_to_row.get(int(fi))
            if r_s is not None:
                ti_post[r_t] = seg["v_post"][r_s]
        # Log-posterior matrix [M_ti, 14] with mild smoothing floor so rare classes degrade gracefully
        ti_log_post = np.log(np.clip(ti_post, 0.015, 1.0)).astype(np.float32)
        class_counts = (ti_post.argmax(axis=1)[:, None] == np.arange(n_cls)[None, :]).sum(axis=0)

        # Build phone-class-indexed 513-bin UNVOICED pools from `seg['ui']`!
        uv_pools = {}
        for c_i in range(len(e22p.UV_CLASSES)):
            m_c = seg["u_labels"] == c_i
            if m_c.sum() >= 12:
                e_c = shape(seg["u_env513"][m_c]).astype(np.float32)
                b_c = ef[seg["ui"][m_c], 2:8].astype(np.float32)
                k_c = shape(interp(e_c, FREQ, BAND)).astype(np.float32)
                kn2 = np.einsum("ij,ij->i", k_c, k_c).astype(np.float32)
                uv_pools[c_i] = (k_c, kn2, e_c, b_c)

        base_h.update(
            seg=seg,
            pros_bank=pros_bank,
            ti=ti,
            env_513_shape=env_513_shape,
            bap_pool=bap_pool,
            f0_pool=f0_pool,
            lvl_pool=lvl_pool,
            ti_log_post=ti_log_post,
            class_counts=class_counts,
            uv_pools=uv_pools,
        )
        return base_h

    def synthesize(
        self,
        h: dict,
        text: str,
        *,
        seed_idx: int = 0,
        direct_mix: float = 0.78,
        phone_bonus: float = 2.6,
        uv_phone_lock: bool = True,
        use_pros_bank: bool = False,
        contrast: float = 0.34,
        restart_pen: float = 3.0,
    ):
        """Synthesize with Phone-Class-Locked Direct 513-bin Target Viterbi + optional Prosody Bank."""
        # 1. Start from exp21's clean source trajectory & Stage-2 baseline control
        u_src, ctrl_21, _ = self.sys21.synthesize(h, text, seed_idx=seed_idx)
        model: e21f.CloneModel21 = h["model"]
        vd = model.voiced
        src = u_src.control
        out = ctrl_21.copy()

        vc_arr, uc_arr = utterance_phone_classes(u_src)
        stop, obs, sib, transition = _masks(u_src, 0.55)
        v = src.voiced

        # 2. PILLAR 1A: Phone-Class-Locked Direct 513-bin Contiguous Target Viterbi (Voiced)!
        if v.any() and direct_mix > 0.0:
            warp = interp(src.log_env[v], FREQ, vd.axis)
            lvl_s = rms_db(src.log_env[v])
            x = shape(interp(warp, FREQ, BAND))
            query = vd.query(x, src.f0_hz[v], lvl_s, src.bap[v])

            m_obj = vd.motion
            # Exact Sinkhorn-balanced acoustic log-emission
            logits = (2.0 * query) @ m_obj.keys.T + m_obj.bias
            logits -= logits.max(axis=1, keepdims=True)
            log_em = np.maximum(logits / m_obj.temp, -45.0).astype(np.float64)

            # Add Phone-Class Affinity Bonus! (Locks /a/->/a/, /i/->/i/, /u/->/u/, /m,n/->/m,n/!)
            vc_v = vc_arr[v]
            ti_lp = h["ti_log_post"]  # [M, 14]
            cc = h["class_counts"]
            for t_i in range(len(vc_v)):
                ci = int(vc_v[t_i])
                if ci >= 0 and cc[ci] >= 12:
                    # Only apply strong lock when target 30s enrollment actually has >=12 frames of class `ci`!
                    w_c = phone_bonus * min(1.0, cc[ci] / 35.0)
                    log_em[t_i] += w_c * ti_lp[:, ci]

            sel = _viterbi_target_513(log_em, m_obj.adjacent, m_obj.advance_two, restart_pen=restart_pen)

            # Direct UN-AVERAGED real 513-bin target frames!
            tgt_513 = h["env_513_shape"][sel].copy()
            # Smooth ONLY across non-contiguous Viterbi jump boundaries (0.55 sigma -> preserves crisp `env_spd`!)
            jumps = np.r_[False, (np.diff(sel) != 1) & (np.diff(sel) != 2)]
            if jumps.any():
                sm = gf(tgt_513, 0.70, axis=0)
                jw = gf(jumps.astype(float), 0.80).clip(0.0, 1.0)[:, None]
                tgt_513 = tgt_513 + 0.55 * jw * (sm - tgt_513)

            # Fuse direct 513-bin real target trajectory with exp21 anchor:
            # 100% direct target at <320 Hz (chest) & >3000 Hz (cavity/air),
            # `direct_mix` in mid F1/F2 (slightly gentler on first 20 ms of stop/sonorant release to protect clarity!)
            e21_v = shape(ctrl_21.log_env[v])
            lvl_21_v = rms_db(ctrl_21.log_env[v])
            tr_v = gf(transition, 1.2)[v].clip(0.0, 1.0)
            w_mid = np.clip(direct_mix * (1.0 - 0.35 * tr_v), 0.25, 0.96)
            is_mid = np.interp(FREQ, [0, 240, 360, 520, 2500, 3100, 3800, 12000], [0, 0, 0.6, 1.0, 1.0, 0.55, 0, 0])[None, :]
            w_tot = 0.96 * (1.0 - is_mid) + w_mid[:, None] * is_mid
            fused = (1.0 - w_tot) * e21_v + w_tot * tgt_513

            # Gentle natural contrast (NOT 0.86 needles!)
            if contrast > 0.0:
                fused = fused + contrast * (fused - gf(fused, 5.0, axis=1))
            out.log_env[v] = fused + DB * (lvl_21_v - rms_db(fused))[:, None]

            # Real contiguous target BAP! (restores real bap[1..4] air/breathiness!)
            bap_vit = np.clip(h["bap_pool"][sel], 0.004, 0.88)
            if jumps.any():
                bap_vit = bap_vit + 0.55 * jw * (gf(bap_vit, 0.70, axis=0) - bap_vit)
            out.bap[v] = np.clip(0.75 * bap_vit + 0.25 * ctrl_21.bap[v], 0.004, 0.88)

            # Subtle target micro-pitch pull
            f0_cur = out.f0_hz[v]
            f0_t = h["f0_pool"][sel]
            out.f0_hz[v] = np.clip(f0_cur * np.exp(0.10 * np.clip(np.log(np.maximum(f0_t, 55.0)) - np.log(np.maximum(f0_cur, 55.0)), -0.18, 0.18)), 64.0, 485.0)

        # 3. PILLAR 1B: Phone-Class-Locked Target Unvoiced Consonants (`s/sh/x/ptkfh`)!
        if uv_phone_lock:
            uv_pools = h["uv_pools"]
            lv_all = rms_db(out.log_env)
            act_th = np.percentile(lv_all, 92) - 26.0
            uv_act = (~out.voiced) & (lv_all > act_th)
            if uv_act.any():
                idx_u = np.flatnonzero(uv_act)
                for c_i, pool in uv_pools.items():
                    m_loc = uc_arr[idx_u] == c_i
                    if not m_loc.any():
                        continue
                    frames_c = idx_u[m_loc]
                    K_c, kn2_c, E_c, B_c = pool
                    q_u = shape(interp(src.log_env[frames_c], FREQ, BAND)).astype(np.float32)
                    qn2 = np.einsum("ij,ij->i", q_u, q_u)[:, None]
                    d2 = np.maximum(qn2 + kn2_c[None, :] - 2.0 * (q_u @ K_c.T), 0.0)
                    best = d2.argmin(axis=1)
                    # 80% real target same-class consonant + 20% anchor
                    e_tgt = 0.80 * E_c[best] + 0.20 * shape(out.log_env[frames_c])
                    out.log_env[frames_c] = e_tgt + DB * (lv_all[frames_c] - rms_db(e_tgt))[:, None]
                    out.bap[frames_c] = np.clip(0.80 * B_c[best] + 0.20 * out.bap[frames_c], 0.15, 1.0)

        # 4. PILLAR 2: 30s Enrollment Syllable Prosodic-Gesture Bank!
        if use_pros_bank:
            out = h["pros_bank"].transfer(u_src, out, f0_mix=0.45, lvl_mix=0.40, bap_mix=0.35)

        wav = e19.render_clean_lf(out, seed_idx=seed_idx)
        peak = float(np.max(np.abs(wav))) + 1e-9
        rms = float(np.sqrt(np.mean(wav ** 2))) + 1e-9
        wav = wav * min(0.95 / peak, 0.10 / rms)
        return u_src, out, wav
