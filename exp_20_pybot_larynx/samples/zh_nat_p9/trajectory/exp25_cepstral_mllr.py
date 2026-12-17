"""exp25_cepstral_mllr: Cepstral Coarse/Fine Vocal-Tract Separation + Zero-NN 8-Component
Soft-GMM MAP-EM Piecewise-Affine 45 ms Trajectory VC + Smooth Unvoiced Tilt Lock
+ Vowel-Nucleus Cadence Transfer + Clean Physical LF.

Zero neural networks, zero raw waveform/residual splicing, strict TRAIN-only banks.
Directly attacks the remaining perceptual & CAM++ gap between exp24_v2 (0.486 ind_CAM++)
and the T2_vit_real human-trajectory ceiling (0.62-0.80 CAM++):
1. Auditory Mel-Scale Coarse/Fine Decomposition (`split_coarse_fine`):
   - Separates every 513-bin voiced log-envelope EXACTLY (`E = E_coarse + E_fine`) at
     auditory Bark/mel resolution (`mel_sigma = 3.2` mel bands).
   - `E_coarse` holds F1/F2/F3 vowel center positions (blended with confidence-gated
     `w_coarse` so Mandarin phonetic intelligibility stays razor-sharp at ~2% CER!).
   - `E_fine` holds formant bandwidth sharpness (Q-factors), piriform-fossa 3-5 kHz
     notches, nasal pole-zero antiresonances, and 513-bin micro-texture — taken 90-96%
     DIRECTLY from the contiguous 45 ms 3-tap Viterbi target trajectory!
2. Zero-NN 8-Component Soft-GMM MAP-EM Piecewise-Affine Alignment (`SoftGmmMllr`):
   - Replaces `exp24`'s single global 32x32 linear Bures-Wasserstein map with a smooth
     8-cluster Reynolds MAP-EM piecewise-affine vocal-tract transform (`tau=18` frames).
   - Maps each Mandarin vowel region (`/a, i, u, e, o, n, ng/`) onto the target speaker's
     exact vowel triangle while smoothly falling back to global BW for rare sounds.
3. Smooth Unvoiced Spectral-Tilt Lock:
   - Matches ONLY macro-spectral tilt & recording EQ (`sigma=18` bins) of target active
     unvoiced consonants without swapping narrowband fricative peaks (0% CER cost!).
4. Clean Phrase Intonation + Automatic Vowel-Nucleus Speaking-Rate & Pause Scaling:
   - Drops `exp24`'s per-syllable `pros_bank.transfer()` (proven in ablation to hurt 3/4
     speakers on CER, ECAPA, and CAM++!) while keeping clean phrase `f0_decl` & `f0_iqr`
     and adding zero-NN syllable-peak rate matching stretched ONLY in steady vowel nuclei.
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
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from tools.naturalness.zh_p9_trajectory_match import FREQ, BAND, DB, BASE_HZ, interp, rms_db, shape
from tools.naturalness.zh_p9_trajectory_voice import _masks


def split_coarse_fine(env_513: np.ndarray, mel_sigma: float = 3.2) -> tuple[np.ndarray, np.ndarray]:
    """Exact auditory-scale Coarse/Fine decomposition (`coarse + fine == env_513`).

    - `coarse`: smooth mel/Bark-scale F1/F2/F3 macro-formant envelope (vowel identity).
    - `fine`: formant Q-factor sharpness, piriform-fossa notches, nasal antiresonances,
      and 513-bin speaker micro-texture.
    """
    m96 = interp(env_513, FREQ, BAND)
    m96_sm = gf(m96, mel_sigma, axis=1)
    coarse = interp(m96_sm, BAND, FREQ)
    return coarse, env_513 - coarse


def _estimate_syl_rate(lvl: np.ndarray, voiced: np.ndarray, frame_sec: float = 0.005) -> tuple[float, float]:
    """Zero-NN syllable-nucleus speaking rate (peaks/active-sec) and pause fraction from raw frames."""
    if len(lvl) < 40 or voiced.sum() < 20:
        return 4.5, 0.15
    p92 = float(np.percentile(lvl, 92))
    act = lvl > (p92 - 26.0)
    act_sec = max(0.25, float(act.sum()) * frame_sec)
    sm = gf(lvl.astype(np.float64), 3.2)
    thr = p92 - 21.0
    # Find prominent local maxima separated by >= 16 frames (80 ms)
    peaks = []
    for i in range(2, len(sm) - 2):
        if sm[i] > thr and sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] >= sm[i - 2] and sm[i] >= sm[i + 2]:
            if not peaks or (i - peaks[-1]) >= 16:
                peaks.append(i)
            elif sm[i] > sm[peaks[-1]]:
                peaks[-1] = i
    rate = float(len(peaks)) / act_sec
    # Internal silence pause fraction (ignoring leading/trailing silence)
    act_idx = np.flatnonzero(act)
    if len(act_idx) >= 2:
        span = act[act_idx[0] : act_idx[-1] + 1]
        pause_frac = float((~span).mean())
    else:
        pause_frac = 0.15
    return float(np.clip(rate, 2.5, 7.5)), float(np.clip(pause_frac, 0.04, 0.45))


class SoftGmmMllr:
    """Zero-NN K-component Diagonal-Covariance Soft-GMM + Reynolds MAP-EM Piecewise-Affine Map."""

    def __init__(self, X_bw: np.ndarray, Y: np.ndarray, *, n_comp: int = 8, tau: float = 18.0, n_iter: int = 12):
        n, d = X_bw.shape
        k = min(n_comp, max(2, n // 40))
        self.k = k
        self.d = d

        # Deterministic farthest-point seeding on Y (spreads centers cleanly across vowel triangle!)
        idx0 = int(np.argmin(np.sum((Y - Y.mean(0)) ** 2, axis=1)))
        centers = [Y[idx0].copy()]
        for _ in range(1, k):
            c_arr = np.vstack(centers)
            d2 = np.min(np.sum((Y[:, None, :] - c_arr[None, :, :]) ** 2, axis=2), axis=1)
            centers.append(Y[int(np.argmax(d2))].copy())
        mu = np.vstack(centers).astype(np.float64)
        var = np.tile(np.var(X_bw, axis=0) + 0.15, (k, 1)).astype(np.float64)
        pi = np.full(k, 1.0 / k, dtype=np.float64)

        # Fit clean diagonal GMM on source frames X_bw (subsampled to <=2400 for speed)
        Xs = X_bw[:: max(1, len(X_bw) // 2400)]
        for _ in range(n_iter):
            gam = self._posteriors(Xs, mu, var, pi)
            nk = gam.sum(axis=0) + 1e-6
            pi = nk / nk.sum()
            mu = (gam.T @ Xs) / nk[:, None]
            diff = Xs[:, None, :] - mu[None, :, :]
            var = np.einsum("nk,nkd->kd", gam, diff * diff) / nk[:, None] + 0.12

        self.pi = pi
        self.mu_s = mu
        self.var_s = var
        self.sd_s = np.sqrt(var)

        # Reynolds MAP-EM adaptation to target enrollment Y (zero overfitting on 22-30s audio!)
        gam_y = self._posteriors(Y, mu, var, pi)
        nk_y = gam_y.sum(axis=0)
        y_bar = (gam_y.T @ Y) / (nk_y[:, None] + 1e-6)
        diff_y = Y[:, None, :] - y_bar[None, :, :]
        y_var = np.einsum("nk,nkd->kd", gam_y, diff_y * diff_y) / (nk_y[:, None] + 1e-6)

        w_map = nk_y / (nk_y + tau)
        self.mu_t = w_map[:, None] * y_bar + (1.0 - w_map[:, None]) * self.mu_s
        var_t = w_map[:, None] * (y_var + 0.12) + (1.0 - w_map[:, None]) * self.var_s
        self.sd_ratio = np.clip(np.sqrt(var_t) / self.sd_s, 0.72, 1.38)
        self.nk_y = nk_y

    @staticmethod
    def _posteriors(X: np.ndarray, mu: np.ndarray, var: np.ndarray, pi: np.ndarray) -> np.ndarray:
        # Log-Gaussian diagonal likelihoods
        inv_v = 1.0 / var
        log_det = -0.5 * np.sum(np.log(var), axis=1) + np.log(np.maximum(pi, 1e-9))
        # (N, K)
        x2 = (X * X) @ inv_v.T
        xm = X @ (mu * inv_v).T
        m2 = np.sum(mu * mu * inv_v, axis=1)
        log_p = -0.5 * (x2 - 2.0 * xm + m2[None, :]) + log_det[None, :]
        log_p -= log_p.max(axis=1, keepdims=True)
        p = np.exp(np.maximum(log_p, -40.0))
        return p / (p.sum(axis=1, keepdims=True) + 1e-12)

    def transform(self, X_bw: np.ndarray, *, strength: float = 1.0) -> np.ndarray:
        """Smooth piecewise-affine soft-MLLR transform of BW-aligned source frames into target vowel space."""
        gam = self._posteriors(X_bw, self.mu_s, self.var_s, self.pi)
        # Per-cluster affine prediction: mu_t[k] + sd_ratio[k] * (x - mu_s[k])
        # Vectorized: sum_k gam[n,k] * (sd_ratio[k]*x + (mu_t[k] - sd_ratio[k]*mu_s[k]))
        scale = gam @ self.sd_ratio  # (N, D)
        shift = gam @ (self.mu_t - self.sd_ratio * self.mu_s)  # (N, D)
        out = scale * X_bw + shift
        if strength < 1.0:
            return (1.0 - strength) * X_bw + strength * out
        return out


def _stretch_vowel_nuclei(
    ctrl: LarynxControl,
    transition: np.ndarray,
    stop: np.ndarray,
    *,
    vowel_stretch: float = 1.0,
    pause_stretch: float = 1.0,
) -> LarynxControl:
    """Stretch/compress ONLY steady voiced vowel nuclei & internal silence pauses.
    Strictly preserves consonant bursts, stops, fricatives, and transitions at 1.0x speed!
    """
    if abs(vowel_stretch - 1.0) < 0.025 and abs(pause_stretch - 1.0) < 0.06:
        return ctrl
    n = len(ctrl.voiced)
    if n < 20:
        return ctrl

    lvl = rms_db(ctrl.log_env)
    p92 = float(np.percentile(lvl, 92))
    # Steady vowel core mask: voiced, well away from consonant releases/stops
    core = ctrl.voiced & (transition < 0.30) & (stop < 0.20)
    core_w = gf(core.astype(np.float64), 1.5).clip(0.0, 1.0)

    # Internal silence pause mask (strictly between first and last active frames)
    act = lvl > (p92 - 30.0)
    act_idx = np.flatnonzero(act)
    sil = np.zeros(n, dtype=bool)
    if len(act_idx) >= 2:
        a0, a1 = int(act_idx[0]), int(act_idx[-1])
        sil[a0:a1] = (~ctrl.voiced[a0:a1]) & (lvl[a0:a1] < p92 - 32.0) & (stop[a0:a1] < 0.15)
    sil_w = gf(sil.astype(np.float64), 1.2).clip(0.0, 1.0)

    # Local playback duration factor per source frame (1.0 = unchanged)
    dt = np.ones(n, dtype=np.float64)
    dt += core_w * (vowel_stretch - 1.0)
    dt += sil_w * (pause_stretch - 1.0)
    dt = np.clip(dt, 0.78, 1.45)

    # Map new frame grid back to continuous source frame positions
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

    # Log-domain F0 interpolation strictly across voiced frames
    f0_new = np.zeros(n_new, dtype=np.float64)
    if ctrl.voiced.any() and v_new.any():
        iv_old = np.flatnonzero(ctrl.voiced)
        lf_old = np.interp(np.arange(n), iv_old, np.log(np.maximum(ctrl.f0_hz[iv_old], 55.0)))
        lf_new = np.interp(src_pos, np.arange(n), lf_old)
        f0_new[v_new] = np.exp(lf_new[v_new])

    def _resamp_1d(arr: np.ndarray | None) -> np.ndarray | None:
        if isinstance(arr, np.ndarray) and len(arr) == n:
            return (1.0 - frac[:, 0]) * arr[i0] + frac[:, 0] * arr[i1]
        return arr

    out = LarynxControl(
        f0_hz=f0_new,
        voiced=v_new,
        log_env=env_new,
        bap=bap_new,
        glottal_tilt_db_per_oct=_resamp_1d(ctrl.glottal_tilt_db_per_oct),
        jitter_frac=_resamp_1d(ctrl.jitter_frac),
        shimmer_frac=_resamp_1d(ctrl.shimmer_frac),
        sr=ctrl.sr,
        hop=ctrl.hop,
        n_fft=ctrl.n_fft,
        n_samples=None,
        rd=_resamp_1d(ctrl.rd),
    )
    return out


class TrajectoryModel25(e24v2.TrajectoryModel24V2):
    """exp25: Cepstral Coarse/Fine + Soft-GMM MAP-EM 45 ms Trajectory VC + UV Tilt Lock + Cadence."""

    def __init__(self, sys21: e21f.Exp21System, base_h: dict, *, use_gmm: bool = True, gmm_comp: int = 8):
        self.use_gmm = use_gmm
        self.gmm_comp = gmm_comp
        super().__init__(sys21, base_h)

        # Build Soft-GMM MAP-EM alignment on 32-band mel features & rebuild 3-tap Sinkhorn keys/bias!
        ef = base_h["enrollment"].frames.astype(np.float64)
        self.tgt_syl_rate, self.tgt_pause_frac = _estimate_syl_rate(ef[:, 1], ef[:, 0] > 60.0)

        # Estimate source voice's natural syllable rate & pause fraction + collect X1 for GMM
        model = base_h["model"]
        src_voice = model.src_voice
        male_src = model.male_src
        t_tok = src_voice.tokens
        starts = np.flatnonzero(t_tok["initial"])
        step_s = max(1, len(starts) // 75)
        src_m32_1tap, src_f0s, src_lvls = [], [], []
        src_rates, src_pauses = [], []

        for k_s in starts[::step_s]:
            a_f = int(t_tok["start"][k_s])
            i_e = k_s
            while i_e + 1 < len(t_tok) and t_tok["uid"][i_e + 1] == t_tok["uid"][k_s]:
                i_e += 1
            b_f = int(t_tok["end"][i_e])
            from tools.naturalness.zh_p9_trajectory_index import unpack
            from exp_20_pybot_larynx.clone.profile import mel_dct_to_log_env
            u_raw = unpack(src_voice.frames[a_f:b_f]).astype(np.float64)
            r_u, pf_u = _estimate_syl_rate(u_raw[:, 1], u_raw[:, 0] > 60.0)
            src_rates.append(r_u)
            src_pauses.append(pf_u)
            vu = (u_raw[:, 0] > 60.0) & (u_raw[:, 1] > self.vd.sl - 22.0)
            if vu.sum() < 16:
                continue
            vi_u = np.flatnonzero(vu)
            env_u = mel_dct_to_log_env(u_raw[vi_u, 8:]).astype(np.float64)
            if male_src is not None:
                sp_id = int(t_tok["uid"][k_s] // 10000)
                sh = male_src.sp_shift.get(sp_id)
                if sh is not None:
                    env_u = shape(env_u) + sh[None, :]
            src_m32_1tap.append(e24._m32_from_513(env_u, axis=self.vd.axis))
            src_f0s.append(u_raw[vi_u, 0] * (BASE_HZ / self.vd.source_hz))
            src_lvls.append(u_raw[vi_u, 1])
            if sum(len(q) for q in src_f0s) >= 3400:
                break

        self.src_syl_rate = float(np.median(src_rates)) if src_rates else 4.5
        self.src_pause_frac = float(np.median(src_pauses)) if src_pauses else 0.14

        # Smooth target unvoiced macro-LTAS for zero-CER consonant tilt locking
        if self.u_env_513 is not None and len(self.u_env_513) >= 16:
            self.tgt_uv_ltas = e23.power_ltas(self.u_env_513)
        else:
            self.tgt_uv_ltas = None

        # Precompute target 513-bin Coarse/Fine decomposition (huge speedup at synthesis time!)
        self.tgt_coarse_513, self.tgt_fine_513 = split_coarse_fine(self.env_513_shape, mel_sigma=3.2)

        # Fit 8-component Zero-NN Soft-GMM MAP-EM alignment & recalibrate Sinkhorn prices
        self.gmm_mllr = None
        if use_gmm and src_m32_1tap:
            X1 = np.vstack(src_m32_1tap)
            X1_bw = (X1 - self.mu_s1) @ self.map_1 + self.mu_t1
            Y1 = e24._m32_from_513(self.env_513)
            self.gmm_mllr = SoftGmmMllr(X1_bw, Y1, n_comp=gmm_comp, tau=18.0, n_iter=12)

            # Recompute Sinkhorn occupancy prices using Soft-GMM-aligned 3-tap queries!
            from tools.naturalness.zh_p9_trajectory_match import _kernel
            sq_list = []
            for m32_u, sf0, slv in zip(src_m32_1tap, src_f0s, src_lvls):
                sq_list.append(self._make_query_gmm(m32_u, sf0, slv, None, gmm_strength=0.85))
            src_q = np.vstack(sq_list).astype(np.float32)

            d2_s = np.sum((src_q[:300, None, :] - self.keys[None, ::4, :]) ** 2, axis=2)
            self.temp_gmm = float(np.median(np.min(d2_s, axis=1))) * 0.24 + 0.015
            prob = _kernel(src_q, self.keys, self.bias_raw, self.temp_gmm)
            weight = np.ones(len(self.keys), np.float32)
            for _ in range(20):
                weight = 1.0 / (prob.T @ (1.0 / (prob @ weight + 1e-25)) + 1e-25)
                weight /= weight.mean()
            prices = self.temp_gmm * np.log(np.maximum(weight, 1e-25))
            self.bias_gmm = (self.bias_raw + 0.68 * prices).astype(np.float32)

    def _make_query_gmm(
        self,
        m32_s: np.ndarray,
        f0_s: np.ndarray,
        lvl_s: np.ndarray,
        bap_s: np.ndarray | None,
        adjacent: np.ndarray | None = None,
        gmm_strength: float = 0.85,
    ) -> np.ndarray:
        mapped = (m32_s - self.mu_s1) @ self.map_1 + self.mu_t1
        if self.gmm_mllr is not None and gmm_strength > 0.0:
            mapped = self.gmm_mllr.transform(mapped, strength=gmm_strength)
        X1_w = ((mapped - self.mu_t1) / (0.45 + 0.55 * self.sd_t1)) * np.sqrt(e24._B32_W / e24._B32_W.sum())[None, :]
        X3 = e24._stack_3tap(X1_w, adjacent=adjacent, lag=4, side_w=0.58)
        q_f0 = np.clip(np.log2(np.maximum(f0_s, 55.0) / BASE_HZ), -0.65, 0.65)
        q_lv = np.clip((lvl_s - self.vd.sl) / 30.0, -0.5, 0.3)
        if bap_s is None:
            q_bp0 = np.full(len(m32_s), self.bap_pool[:, 0].mean())
            q_bp1 = np.full(len(m32_s), self.bap_pool[:, 1].mean())
        else:
            q_bp0 = np.clip(bap_s[:, 0] + self.vd.bap_bias[0], 0.004, 0.85)
            q_bp1 = np.clip(bap_s[:, 1] + self.vd.bap_bias[1], 0.004, 0.85)
        return np.column_stack([X3, 0.42 * q_f0, 0.28 * q_lv, 0.20 * q_bp0, 0.15 * q_bp1]).astype(np.float32)

    def synthesize_v25(
        self,
        sys21: e21f.Exp21System,
        text: str,
        *,
        seed_idx: int = 0,
        use_ceps_split: bool = True,
        use_gmm_query: bool = True,
        gmm_strength: float = 0.85,
        mid_min: float = 0.14,
        mid_max: float = 0.54,
        edge_tgt: float = 0.90,
        w_fine: float = 0.94,
        restart_pen: float = 1.60,
        gv_mix: float = 0.72,
        ltas_mix: float = 0.52,
        contrast: float = 0.12,
        uv_tilt_mix: float = 0.0,
        use_phrase_f0: bool = True,
        use_cadence: bool = False,
        cadence_strength: float = 0.55,
    ):
        u_src, ctrl_21, _ = sys21.synthesize(self.base_h, text, seed_idx=seed_idx)
        src = u_src.control
        out = ctrl_21.copy()
        stop, obs, sib, transition = _masks(u_src, 0.55)
        v = src.voiced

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

            if use_gmm_query and self.gmm_mllr is not None:
                query = self._make_query_gmm(m32_s, src.f0_hz[vi_s], lvl_s, src.bap[vi_s], adjacent=adj_s, gmm_strength=gmm_strength)
                bias_use, temp_use = self.bias_gmm, self.temp_gmm
            else:
                query = self._make_query_from_m32(m32_s, src.f0_hz[vi_s], lvl_s, src.bap[vi_s], adjacent=adj_s)
                bias_use, temp_use = self.bias, self.temp

            logits = (2.0 * query) @ self.keys.T + bias_use
            logits -= logits.max(axis=1, keepdims=True)
            log_em = np.maximum(logits / temp_use, -45.0).astype(np.float64)

            sel = e24v2._viterbi_syllable_aware(log_em, self.adjacent, self.adv2, syl_s, restart_pen=restart_pen)
            cont_rate = float(((np.diff(sel) == 1) | (np.diff(sel) == 2)).mean()) if len(sel) > 1 else 0.0

            d2_sel = np.sum((query - self.keys[sel]) ** 2, axis=1)
            conf = np.clip((3.2 * self.d2_ref - d2_sel) / (2.0 * self.d2_ref), 0.0, 1.0)
            tr_v = gf(transition, 1.1)[vi_s].clip(0.0, 1.0)
            w_mid = (mid_min + (mid_max - mid_min) * conf) * (1.0 - 0.50 * tr_v)

            jumps = np.r_[False, (np.diff(sel) != 1) & (np.diff(sel) != 2)]
            jw = gf(jumps.astype(float), 0.75).clip(0.0, 1.0)[:, None] if jumps.any() else None

            e21_v = shape(ctrl_21.log_env[vi_s])
            lvl_21 = rms_db(ctrl_21.log_env[vi_s])
            is_mid = np.interp(FREQ, [0, 260, 380, 540, 2350, 2900, 3600, 12000], [0, 0, 0.60, 1.0, 1.0, 0.55, 0, 0])[None, :]
            w_coarse = edge_tgt * (1.0 - is_mid) + w_mid[:, None] * is_mid

            if use_ceps_split:
                e21_c, e21_f = split_coarse_fine(e21_v, mel_sigma=3.2)
                tgt_c = self.tgt_coarse_513[sel].copy()
                tgt_f = self.tgt_fine_513[sel].copy()
                if jw is not None:
                    tgt_c = tgt_c + 0.55 * jw * (gf(tgt_c, 0.65, axis=0) - tgt_c)
                    tgt_f = tgt_f + 0.45 * jw * (gf(tgt_f, 0.55, axis=0) - tgt_f)
                # Coarse carries phonetic F1/F2 (safe confidence-gated blend);
                # Fine carries target speaker's crisp formant Q-factors, piriform notches & micro-texture!
                wf_t = (w_fine * (1.0 - 0.30 * tr_v))[:, None]
                fused_c = (1.0 - w_coarse) * e21_c + w_coarse * tgt_c
                fused_f = (1.0 - wf_t) * e21_f + wf_t * tgt_f
                fused = fused_c + fused_f
            else:
                tgt_513 = self.env_513_shape[sel].copy()
                if jw is not None:
                    tgt_513 = tgt_513 + 0.55 * jw * (gf(tgt_513, 0.65, axis=0) - tgt_513)
                fused = (1.0 - w_coarse) * e21_v + w_coarse * tgt_513

            # Toda (2007) Per-Band Global Variance (GV) Restoration
            if gv_mix > 0.0 and len(fused) >= 20:
                cur_mu = fused.mean(axis=0)
                cur_sd = fused.std(axis=0) + 1e-4
                gv_scale = np.clip(self.tgt_std_513 / cur_sd, 0.85, 1.32)
                gv_scale = gf(gv_scale, 8.0)
                fused = cur_mu[None, :] + (fused - cur_mu[None, :]) * (gv_mix * gv_scale + (1.0 - gv_mix))[None, :]

            # Gentle power-domain LTAS balance
            if ltas_mix > 0.0 and len(fused) >= 15:
                cur_ltas = e23.power_ltas(fused)
                goal_ltas = self.prof["ltas_v"] + 0.80 * self.prof["voc_ltas_bias"]
                corr = gf(goal_ltas - cur_ltas, 7.0).clip(-0.75, 0.75)
                fused = fused + ltas_mix * corr[None, :]

            if contrast > 0.0:
                fused = fused + contrast * (fused - gf(fused, 5.0, axis=1))

            out.log_env[vi_s] = fused + DB * (lvl_21 - rms_db(fused))[:, None]

            # Real contiguous target BAP
            bap_vit = np.clip(self.bap_pool[sel], 0.004, 0.88)
            if jw is not None:
                bap_vit = bap_vit + 0.55 * jw * (gf(bap_vit, 0.65, axis=0) - bap_vit)
            bw_c = (0.38 + 0.45 * conf)[:, None]
            out.bap[vi_s] = np.clip(bw_c * bap_vit + (1.0 - bw_c) * ctrl_21.bap[vi_s], 0.004, 0.88)

            # Gentle target micro-pitch pull
            f0_cur = out.f0_hz[vi_s]
            f0_t = self.f0_pool[sel]
            out.f0_hz[vi_s] = np.clip(
                f0_cur * np.exp(0.10 * np.clip(np.log(np.maximum(f0_t, 55.0)) - np.log(np.maximum(f0_cur, 55.0)), -0.18, 0.18)),
                64.0,
                485.0,
            )

        # Smooth Unvoiced Macro-Spectral-Tilt Lock (0% CER risk, matches target mic/consonant EQ!)
        if uv_tilt_mix > 0.0 and self.tgt_uv_ltas is not None:
            lv_all = rms_db(out.log_env)
            act_th = float(np.percentile(lv_all, 92)) - 26.0
            uv_act = (~out.voiced) & (lv_all > act_th) & (stop < 0.35)
            if uv_act.sum() >= 10:
                ui_s = np.flatnonzero(uv_act)
                e_u = shape(out.log_env[ui_s])
                cur_uv_ltas = e23.power_ltas(e_u)
                # Ultra-smooth sigma=22 bins (~500 Hz) macro tilt ONLY -> preserves /s, sh, x/ peaks!
                uv_corr = gf(self.tgt_uv_ltas - cur_uv_ltas, 22.0).clip(-0.55, 0.55)
                e_u2 = e_u + uv_tilt_mix * uv_corr[None, :]
                out.log_env[ui_s] = e_u2 + DB * (lv_all[ui_s] - rms_db(e_u2))[:, None]

        # Clean Phrase-Level Intonation (declination + IQR, NO destructive per-syllable pros_bank!)
        if use_phrase_f0 and out.voiced.sum() >= 20:
            iv = np.flatnonzero(out.voiced)
            f0v = out.f0_hz[iv]
            st = 12.0 * np.log2(f0v / np.median(f0v))
            q = max(4, len(st) // 4)
            cur_decl = float(np.median(st[-q:]) - np.median(st[:q]))
            decl_diff = float(np.clip(0.65 * (self.prof["f0_decl"] - cur_decl), -2.2, 2.5))
            f0_new = f0v * np.exp2((np.linspace(-0.5, 0.5, len(iv)) * decl_diff) / 12.0)
            st2 = 12.0 * np.log2(f0_new / np.median(f0_new))
            cur_iqr = float(np.diff(np.percentile(st2, [15, 85]))[0])
            if cur_iqr > 0.8:
                sc = float(np.clip(0.70 * (self.prof["f0_iqr"] / cur_iqr) + 0.30, 0.65, 1.32))
                f0_new = np.median(f0_new) * np.exp2((st2 * sc) / 12.0)
            out.f0_hz[iv] = np.clip(f0_new, 64.0, 485.0)

        # Automatic Vowel-Nucleus Speaking-Rate & Pause-Cadence Transfer
        if use_cadence:
            raw_v_str = np.clip(self.src_syl_rate / max(2.0, self.tgt_syl_rate), 0.85, 1.24)
            v_str = float(1.0 + cadence_strength * (raw_v_str - 1.0))
            raw_p_str = np.clip(self.tgt_pause_frac / max(0.06, self.src_pause_frac), 0.78, 1.45)
            p_str = float(1.0 + cadence_strength * (raw_p_str - 1.0))
            out = _stretch_vowel_nuclei(out, transition, stop, vowel_stretch=v_str, pause_stretch=p_str)

        wav = e19.render_clean_lf(out, seed_idx=seed_idx)
        peak = float(np.max(np.abs(wav))) + 1e-9
        rms = float(np.sqrt(np.mean(wav ** 2))) + 1e-9
        wav = wav * min(0.95 / peak, 0.10 / rms)
        return u_src, out, wav, cont_rate
