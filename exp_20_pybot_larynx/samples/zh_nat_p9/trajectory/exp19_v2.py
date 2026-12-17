"""exp19_v2: Tilt-invariant VTLN + Delta-Formant 513-bin Trajectory VC + Clean LF Source.

Fixes the two core problems reported in human blind listening:
  1. 'welt 电流麦问题严重' -> Clean physical LF glottal source (NO phase_dispersion=4.8 chirp,
     NO ap_glottal_mod=0.55 buzz, NO 0.86 needle-spike contrast, NO bin-random phase crackle,
     morphological V/UV de-flicker, natural F0 floor).
  2. 'clone 仍然不像' ->
     - Unsupervised optimal VTLN warp + tilt-invariant formant cepstra (`c_3..c_20`) +
       30 ms formant velocity `delta(c_3..c_14)` so cross-gender female->male matching
       aligns /a,i,u,e,o/ and diphthong transitions accurately instead of confusing glottal tilt.
     - Direct 513-bin target-speaker Viterbi + Sinkhorn trajectory synthesis (NOT 65% BZNSYP warp!).
     - Exact target-speaker acoustic calibration: `uvRel` (unvoiced-to-voiced softness),
       `F0_iqr` (replaces BZNSYP's exaggerated 1.29x newsreader pitch excursion!),
       `dbIQR`, speaking rate (`cadence.rate`), and 513-bin power-domain `V_LTAS` lock!
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
from scipy.fft import dct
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
import exp17_fresh as fr
import exp18_timbre as e18
import exp19_proto as e19
from exp_20_pybot_larynx.clone.profile import mel_dct_to_log_env
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from tools.naturalness.zh_p9_trajectory_match import (
    FREQ,
    BAND,
    DB,
    BASE_HZ,
    interp,
    rms_db,
    shape,
    _indices,
    _kernel,
    _advance,
    _covariance_map,
)
from tools.naturalness.zh_p9_trajectory_voice import _masks, _accent, base_sample


def _vtln_axis(alpha: float) -> np.ndarray:
    """Smooth piecewise-linear VTLN frequency axis (target freq -> source freq to sample).
    alpha > 1.0 maps female formants DOWN to male (e.g. alpha=1.18: male 1000 Hz samples female 1180 Hz).
    Crucially, preserves F1 cleanly without collapsing 300-500 Hz like P4's `low=0.365`!
    """
    x = np.array([0.0, 200.0, 3200.0, 6800.0, 9800.0, 12000.0])
    y = np.array([
        0.0,
        200.0 * alpha,
        3200.0 * alpha,
        6800.0 * (0.50 + 0.50 * alpha),
        9800.0 * (0.80 + 0.20 * alpha),
        12000.0,
    ])
    y = np.clip(y, 0.0, 12000.0)
    return np.interp(FREQ, x, y)


def _formant_cepstra(env_513: np.ndarray, axis: np.ndarray | None = None) -> np.ndarray:
    """Extract tilt-invariant vocal-tract formant cepstra (c_2..c_21 on 96-band mel grid).

    Drops c_0 (energy) and heavily attenuates c_1 (broad glottal/mic tilt!) so female BZNSYP
    and deep male `welt` match on PURE VOWEL/CONSONANT FORMANT GEOMETRY regardless of F0 or mic EQ!
    """
    e = interp(env_513, FREQ, axis) if axis is not None else env_513
    m96 = interp(e, FREQ, BAND)
    # Focus formant bands (200-4800 Hz carry 95% of Mandarin phonetic distinctions)
    # Use DCT-II across the 96 mel bands
    c = dct(m96, type=2, norm="ortho", axis=1)
    # c[:, 0] = mean level (drop)
    # c[:, 1] = broad spectral tilt (attenuate 0.25x so glottal tilt doesn't hijack vowel matching)
    # c[:, 2:22] = F1/F2/F3/F4 vocal-tract formant structure!
    feat = c[:, 1:22].copy()
    feat[:, 0] *= 0.22  # gentle tilt cue only
    # Weight c_2..c_14 highest (F1/F2/F3), taper c_15..c_21
    w = np.r_[1.0, np.ones(12), np.linspace(0.95, 0.45, 8)]
    return (feat * w[None, :]).astype(np.float64)


def _add_delta(feat: np.ndarray, contiguous_mask: np.ndarray | None = None) -> np.ndarray:
    """Append 30 ms (+/-3 frames) formant velocity delta(c_2..c_13) for diphthong/transition matching."""
    n = len(feat)
    if n < 7:
        return np.hstack([feat, np.zeros((n, 12), dtype=np.float64)])
    # Smooth regression delta across t-3..t+3
    sm = gf(feat[:, 1:13], 1.0, axis=0)
    d = np.zeros_like(sm)
    d[3:-3] = (sm[6:] - sm[:-6]) * 0.55
    if contiguous_mask is not None:
        # Zero out delta across clip boundaries in enrollment
        bad = ~contiguous_mask
        for sh in range(-3, 4):
            if sh == 0:
                continue
            b_sh = np.roll(bad, sh)
            if sh > 0:
                b_sh[:sh] = True
            else:
                b_sh[sh:] = True
            d[b_sh] = 0.0
    return np.hstack([feat, 0.85 * d])


def _power_ltas(env_513: np.ndarray) -> np.ndarray:
    e_norm = env_513 - 0.5 * np.log(np.mean(np.exp(np.clip(2.0 * env_513, -30.0, 20.0)), axis=1, keepdims=True) + 1e-15)
    return 0.5 * np.log(np.mean(np.exp(np.clip(2.0 * e_norm, -30.0, 20.0)), axis=0) + 1e-15)


class SpeakerModel19V2:
    """Unsupervised VTLN + Tilt-Invariant Delta-Formant 513-bin Trajectory VC."""

    def __init__(self, voice, speaker, enrollment):
        self.speaker = speaker
        self.enrollment = enrollment
        ef = enrollment.frames

        # 1. Extract target speaker's contiguous 513-bin voiced pool & real acoustic targets
        ti = _indices(ef, True, np.percentile(ef[:, 1], 95) - 24.0, 6000, contiguous=True)
        self.ti = ti
        self.env_513 = mel_dct_to_log_env(ef[ti, 8:]).astype(np.float64)
        self.env_513_shape = shape(self.env_513)
        self.bap_pool = ef[ti, 2:8].astype(np.float64)
        self.lvl_pool = ef[ti, 1].astype(np.float64)
        self.f0_pool = ef[ti, 0].astype(np.float64)

        self.lvl_med = float(np.median(self.lvl_pool))
        self.lvl_iqr = float(np.diff(np.percentile(self.lvl_pool, [15, 85]))[0])
        self.f0_med = float(np.median(self.f0_pool))
        self.f0_p05 = float(np.percentile(self.f0_pool, 5))
        self.f0_p95 = float(np.percentile(self.f0_pool, 95))
        self.f0_iqr_st = float(np.diff(np.percentile(12.0 * np.log2(self.f0_pool / self.f0_med), [15, 85]))[0])
        self.tgt_pow_ltas = _power_ltas(self.env_513)

        # Measure target speaker's REAL unvoiced-to-voiced relative loudness (`uvRel`)!
        act_th = np.percentile(ef[:, 1], 92) - 24.0
        v_all = (ef[:, 0] > 60.0) & (ef[:, 1] > act_th)
        uv_all = (ef[:, 0] <= 50.0) & (ef[:, 1] > act_th)
        self.tgt_uv_rel = float(np.median(ef[uv_all, 1]) - np.median(ef[v_all, 1])) if uv_all.sum() > 15 else -9.5

        # 2. Sample BZNSYP source voiced frames for unsupervised VTLN & Bures-Wasserstein query alignment
        src_raw = base_sample(voice, 18000)
        si = _indices(src_raw, True, np.percentile(src_raw[:, 1], 95) - 24.0, 3500, contiguous=False)
        src_env = mel_dct_to_log_env(src_raw[si, 8:]).astype(np.float64)
        src_f0 = src_raw[si, 0].astype(np.float64)
        src_lvl = src_raw[si, 1].astype(np.float64)
        self.src_hz = float(np.median(src_f0))
        self.src_lvl_med = float(np.median(src_lvl))

        # Estimate optimal VTLN warp alpha in [0.88, 1.24] directly in tilt-invariant formant cepstra!
        c_tgt = _formant_cepstra(self.env_513)
        mu_t = c_tgt[:, 1:14].mean(0)
        sd_t = c_tgt[:, 1:14].std(0) + 1e-4
        best_alpha, best_err = 1.0, 1e18
        # Physically bounded prior around (src_hz / f0_med)^0.20 so we don't overfit small 22s refs
        a_prior = float(np.clip((self.src_hz / self.f0_med) ** 0.21, 0.92, 1.22))
        for a in np.linspace(max(0.88, a_prior - 0.08), min(1.25, a_prior + 0.08), 9):
            c_s = _formant_cepstra(src_env, _vtln_axis(a))
            mu_s = c_s[:, 1:14].mean(0)
            sd_s = c_s[:, 1:14].std(0) + 1e-4
            err = float(np.mean(((mu_s - mu_t) / sd_t) ** 2 + 0.35 * ((sd_s - sd_t) / sd_t) ** 2))
            if err < best_err:
                best_err = err
                best_alpha = float(a)
        self.vtln_alpha = best_alpha
        self.vtln_axis = _vtln_axis(best_alpha)

        # 3. Build tilt-invariant Formant + Delta-Formant query/key space + Sinkhorn occupancy balance!
        self.adjacent = np.r_[np.diff(ti) == 1, False]
        self.adv2 = np.r_[self.adjacent[1:] & self.adjacent[:-1], False]
        c_src_raw = _formant_cepstra(src_env, self.vtln_axis)

        # Static formant Bures-Wasserstein alignment (aligns source formant covariance to target formant covariance)
        self.f_mu_s = c_src_raw.mean(0)
        self.f_mu_t = c_tgt.mean(0)
        self.f_map = _covariance_map(c_src_raw, c_tgt, 0.08).astype(np.float64)
        self.f_sd = c_tgt.std(0) + 0.25

        # Also build a clean 96-band VTLN Bures-Wasserstein baseline for gentle phonetic formant anchor
        x_b96 = shape(interp(interp(src_env, FREQ, self.vtln_axis), FREQ, BAND))
        y_b96 = shape(interp(self.env_513, FREQ, BAND))
        self.b96_mu_s = x_b96.mean(0)
        self.b96_mu_t = y_b96.mean(0)
        self.b96_map = _covariance_map(x_b96, y_b96, 0.07).astype(np.float64)

        # Construct keys (with delta + relative pitch + relative loudness)
        tgt_cep_n = (c_tgt - self.f_mu_t) / self.f_sd
        tgt_feat_d = _add_delta(tgt_cep_n, contiguous_mask=self.adjacent)
        tgt_rel_f0 = np.clip(np.log2(np.maximum(self.f0_pool, 55.0) / self.f0_med), -0.65, 0.65)
        tgt_rel_lvl = np.clip((self.lvl_pool - self.lvl_med) / 22.0, -0.8, 0.5)
        self.keys = np.column_stack([tgt_feat_d, 0.45 * tgt_rel_f0, 0.35 * tgt_rel_lvl]).astype(np.float32)

        # Estimate Sinkhorn occupancy prices on a contiguous sample of source BZNSYP frames!
        # Take contiguous segments from voice.tokens so source delta-formants are realistic
        src_seg_envs, src_seg_f0, src_seg_lvl = [], [], []
        starts = np.flatnonzero(voice.tokens["initial"])
        for k_s in starts[::35]:
            a_f = int(voice.tokens["start"][k_s])
            i_e = k_s
            while i_e + 1 < len(voice.tokens) and voice.tokens["uid"][i_e + 1] == voice.tokens["uid"][k_s]:
                i_e += 1
            b_f = int(voice.tokens["end"][i_e])
            fr_u = voice.frames[a_f:b_f]
            from tools.naturalness.zh_p9_trajectory_index import unpack
            u_raw = unpack(fr_u).astype(np.float64)
            vu = (u_raw[:, 0] > 60.0) & (u_raw[:, 1] > self.src_lvl_med - 22.0)
            if vu.sum() > 20:
                src_seg_envs.append(mel_dct_to_log_env(u_raw[vu, 8:]))
                src_seg_f0.append(u_raw[vu, 0])
                src_seg_lvl.append(u_raw[vu, 1])
            if sum(len(q) for q in src_seg_f0) >= 3200:
                break
        s_q_list = []
        for se, sf0, slv in zip(src_seg_envs, src_seg_f0, src_seg_lvl):
            s_q_list.append(self._query_features(se, sf0 * (BASE_HZ / self.src_hz), slv))
        src_q = np.vstack(s_q_list).astype(np.float32)

        # Auto-calibrate temperature from median squared distance in query space
        self.bias = -np.einsum("ij,ij->i", self.keys, self.keys).astype(np.float32)
        sample_d2 = np.sum((src_q[:300, None, :] - self.keys[None, ::4, :]) ** 2, axis=2)
        self.temp = float(np.median(np.min(sample_d2, axis=1))) * 0.28 + 0.05

        prob = _kernel(src_q, self.keys, self.bias, self.temp)
        weight = np.ones(len(self.keys), np.float32)
        for _ in range(20):
            weight = 1.0 / (prob.T @ (1.0 / (prob @ weight + 1e-25)) + 1e-25)
            weight /= weight.mean()
        prices = self.temp * np.log(np.maximum(weight, 1e-25))
        self.bias = (self.bias + 0.72 * prices).astype(np.float32)

    def _query_features(self, src_env_513: np.ndarray, src_f0: np.ndarray, src_lvl: np.ndarray) -> np.ndarray:
        c_s = _formant_cepstra(src_env_513, self.vtln_axis)
        c_aligned = (c_s - self.f_mu_s) @ self.f_map + self.f_mu_t
        c_norm = (c_aligned - self.f_mu_t) / self.f_sd
        feat_d = _add_delta(c_norm, contiguous_mask=None)
        rel_f0 = np.clip(np.log2(np.maximum(src_f0, 55.0) / BASE_HZ), -0.65, 0.65)
        rel_lvl = np.clip((src_lvl - self.src_lvl_med) / 22.0, -0.8, 0.5)
        return np.column_stack([feat_d, 0.45 * rel_f0, 0.35 * rel_lvl]).astype(np.float32)

    def convert(
        self,
        utt,
        *,
        phon_anchor: float = 0.42,
        temp_mul: float = 0.75,
        memory: float = 0.90,
        lvl_tgt_mix: float = 0.35,
        contrast: float = 0.16,
        bap_scale: float = 0.85,
        restore_amt: float = 0.60,
        match_uv_rel: bool = True,
        match_f0_iqr: bool = True,
        ltas_lock: float = 0.70,
    ) -> LarynxControl:
        sp = self.speaker
        a = sp.art
        src = utt.control
        out = src.copy()
        stop, obs, sib, transition = _masks(utt, 0.55)
        v = src.voiced

        if v.any():
            lvl = rms_db(src.log_env[v])
            query = self._query_features(src.log_env[v], src.f0_hz[v], lvl)

            logits = (2.0 * query) @ self.keys.T + self.bias
            logits -= logits.max(axis=1, keepdims=True)
            log_em = np.maximum(logits / (self.temp * temp_mul), -60.0)

            # High-continuity Viterbi MAP path + smooth posterior
            sel = e19._viterbi_decode(log_em, self.adjacent, self.adv2)
            w_post = _advance(np.exp(log_em), self.adjacent, self.adv2, memory)

            # Construct directly in target speaker's 513-bin space!
            tgt_vit = self.env_513_shape[sel]
            # Weighted average of top-K 513-bin target frames (no 96-band loss!)
            tgt_post_513 = w_post @ self.env_513_shape
            tgt_env = 0.68 * tgt_vit + 0.32 * tgt_post_513

            # Smooth ONLY at non-contiguous Viterbi jump boundaries
            jumps = np.r_[False, (np.diff(sel) != 1) & (np.diff(sel) != 2)]
            sm_env = gf(tgt_env, 0.85, axis=0)
            jmp_w = gf(jumps.astype(float), 1.0).clip(0.0, 1.0)[:, None]
            tgt_env = tgt_env + 0.60 * jmp_w * (sm_env - tgt_env)

            # Gentle tilt-free formant anchor in 380-2700 Hz using VTLN-aligned Bures-Wasserstein prior
            if phon_anchor > 0.0:
                x_b96 = shape(interp(interp(src.log_env[v], FREQ, self.vtln_axis), FREQ, BAND))
                prior_513 = interp((x_b96 - self.b96_mu_s) @ self.b96_map + self.b96_mu_t, BAND, FREQ)
                diff_p = prior_513 - tgt_env
                diff_p = diff_p - gf(diff_p, 26.0, axis=1)  # strictly formant-scale, ZERO broad tilt shift!
                w_phon = np.interp(
                    FREQ,
                    [0.0, 260.0, 400.0, 620.0, 2200.0, 2850.0, 3600.0, 12000.0],
                    [0.0, 0.0, 0.45, 1.0, 1.0, 0.35, 0.0, 0.0],
                )
                tr_w = np.clip(phon_anchor + 0.25 * gf(transition, 1.5)[v], 0.0, 0.78)
                tgt_env = tgt_env + (tr_w[:, None] * w_phon[None, :]) * diff_p

            # Gentle power-domain LTAS lock to target enrollment (fixes 0-500 Hz boom & ssb0073 mid dip!)
            if ltas_lock > 0.0 and len(tgt_env) >= 10:
                cur_ltas = _power_ltas(tgt_env)
                drift = gf(self.tgt_pow_ltas - cur_ltas, 10.0).clip(-0.55, 0.55)
                tgt_env = tgt_env + ltas_lock * drift[None, :]

            if contrast > 0.0:
                tgt_env = tgt_env + contrast * (tgt_env - gf(tgt_env, 5.0, axis=1))

            # Energy contour: blend source phrasing level with target speaker's natural loudness IQR!
            tgt_lvl = self.lvl_pool[sel] - self.lvl_med + np.median(lvl)
            lvl_use = (1.0 - lvl_tgt_mix) * lvl + lvl_tgt_mix * gf(tgt_lvl, 0.8)
            out.log_env[v] = tgt_env + DB * (lvl_use - rms_db(tgt_env))[:, None]

            # Clean target BAP
            bap_use = 0.65 * self.bap_pool[sel] + 0.35 * (w_post @ self.bap_pool)
            bap_use = np.clip(bap_use * bap_scale, 0.004, 0.85)
            bap_use[:, :2] = np.clip(bap_use[:, :2], 0.004, 0.45)
            out.bap[v] = bap_use

            # F0: match target speaker's REAL median AND REAL IQR (NO 1.29x newsreader inflation!)
            st_src = 12.0 * np.log2(np.maximum(src.f0_hz[v], 60.0) / BASE_HZ)
            st_src_med = float(np.median(st_src))
            st_src_iqr = float(np.diff(np.percentile(st_src, [15, 85]))[0])
            if match_f0_iqr and st_src_iqr > 1.0:
                # Match target speaker's true pitch excursion (blended 80% target IQR, 20% source)
                f0_scale = np.clip(0.82 * (self.f0_iqr_st / st_src_iqr) + 0.18, 0.55, 1.85)
            else:
                f0_scale = sp.voiced.pitch_scale
            st_tgt = (st_src - st_src_med) * f0_scale
            f0 = self.f0_med * np.exp2(st_tgt / 12.0)
            # Soft pull toward retrieved target frame's natural register
            f0 *= np.exp(0.14 * np.clip(np.log(np.maximum(self.f0_pool[sel], 55.0)) - np.log(np.maximum(f0, 55.0)), -0.22, 0.22))
            f0_min = max(64.0, min(self.f0_p05 * 0.90, self.f0_med * 0.72))
            out.f0_hz[v] = np.clip(f0, f0_min, min(485.0, self.f0_p95 * 1.25))
            out.voiced[v] = True

        # Unvoiced frames: target unvoiced manifold + exact target `uvRel` calibration!
        sp.unvoiced.apply(src, out)
        f0_all = out.f0_hz
        f0_all *= np.exp2(_accent(utt, out, self.f0_med) * 0.40 / 12.0)
        f0_min = max(64.0, min(self.f0_p05 * 0.90, self.f0_med * 0.72))
        f0_all[out.voiced] = np.clip(f0_all[out.voiced], f0_min, 485.0)

        uv = ~src.voiced
        lvl_all = rms_db(out.log_env)
        tgt_all = shape(out.log_env)
        wt = gf(0.80 * stop + 0.17 * obs, 0.92).clip(0.0, 1.0) * a.protect
        band_uv = np.interp(FREQ, [0, 420, 1300, 3800, 6500, 10500], [0.2, 0.35, 0.8, 1.0, 1.0, 0.4])
        tgt_all[uv] += wt[uv, None] * band_uv * (shape(src.log_env[uv]) - tgt_all[uv])
        rise = gf(stop * uv * np.clip((rms_db(src.log_env) + 52.0) / 12.0, 0.0, 1.0), 0.72)
        lvl_all += rise * (a.release * 0.65) + sib * uv * a.sibilant

        # Match target speaker's real unvoiced-to-voiced softness (`uvRel`!)
        if match_uv_rel and v.any():
            act_th = np.percentile(lvl_all, 92) - 24.0
            uv_act = uv & (lvl_all > act_th)
            if uv_act.sum() >= 6:
                cur_uv_rel = float(np.median(lvl_all[uv_act]) - np.median(lvl_all[v]))
                uv_shift = np.clip(0.80 * (self.tgt_uv_rel - cur_uv_rel), -5.0, 2.5)
                lvl_all[uv_act] += uv_shift

        out.log_env[:] = tgt_all + DB * (lvl_all - rms_db(tgt_all))[:, None]

        # Morphological V/UV de-flickering (eliminates <=15 ms crackling dropouts!)
        clean_v = e19._clean_voicing_mask(out.voiced, out.f0_hz)
        newly_voiced = clean_v & (~out.voiced)
        if newly_voiced.any() and out.voiced.any():
            idx_v = np.flatnonzero(out.voiced)
            out.f0_hz[newly_voiced] = np.interp(np.flatnonzero(newly_voiced), idx_v, out.f0_hz[idx_v])
            out.bap[newly_voiced] = np.minimum(out.bap[newly_voiced], 0.45)
        out.voiced[:] = clean_v
        out.f0_hz[~clean_v] = 0.0

        if out.voiced.any():
            iv = np.flatnonzero(out.voiced)
            lf = np.interp(np.arange(len(out.voiced)), iv, np.log(out.f0_hz[iv]))
            out.f0_hz[iv] = np.exp(gf(lf, 0.85)[iv])

        if restore_amt > 0.0:
            ev.restore_level(src, out, amount=restore_amt)

        # Clean smooth dynamic Rd (no crackle/static)
        if out.voiced.any():
            db_v = rms_db(out.log_env)
            rel = gf(db_v - np.percentile(db_v[out.voiced], 75.0), 1.6)
            out.rd = np.clip(1.02 - 0.03 * rel, 0.80, 1.30)
            out.jitter_frac = np.full(len(out.voiced), 0.0045)
            out.shimmer_frac = np.full(len(out.voiced), 0.022)
        return out
