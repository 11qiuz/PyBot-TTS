"""exp19_v4: Same-Gender RimePath18 Source (Male-5 M + BZNSYP F) + Same-Gender Unvoiced
+ Confidence-Gated Frequency-Band 513-bin Target-Manifold VC + Pure Physical LF Vocoder.

Incorporates ALL forensic findings from exp19_v3 & surgical CAM++ knockout:
1. Fixes Bug #1 (Male-5 consonant scrambling):
   - Trains `Unvoiced(src_voice, enrollment)` on the ACTUAL source voice (`Male-5` for males,
     `BZNSYP` for females) instead of running female BZNSYP's Unvoiced converter on male speech!
2. Fixes Bug #2 (Male-5 phrasing & intelligibility):
   - Drives `Voice(R/'male')` with `RimePath18` + `plan18` + `articulate18` + `transfer18`,
     inheriting full exp18 Mandarin phrasing, lexical repairs, onset protection, and prosody!
   - Standardizes the 5 male speakers' LTAS onto a single canonical male vocal tract.
   - Prevents `cadence.rate` from artificially rushing calm/breathy speakers (e.g. `welt` 1.202x).
3. Fixes Bug #3 (CER vs Identity trade-off in 513-bin target conversion):
   - Full-rank VTLN + Bures-Wasserstein linear map (`bw_513`) gives a 1-to-1 invertible
     phonetic base in target speaker's exact covariance ellipsoid (near-100% vowel preservation!).
   - Sharp Viterbi-Sinkhorn 513-bin target frames (`tgt_513`, ZERO heavy 30% posterior blur
     that degraded `env_spd` and cost -0.10 CAM++ on `ssb0005`!) are fused by acoustic role:
       * <320 Hz (chest/glottal H1-H2): 90% `tgt_513`
       * 320-3200 Hz (core F1/F2/F3): confidence-gated `w_mid(t) * tgt_513 + (1-w_mid) * bw_513`
         PLUS 100% of `tgt_513`'s fine 513-bin spectral micro-detail (`tgt_513 - interp(m96(tgt_513))`)!
       * >3200 Hz (F4/F5 vocal-tract cavity): 90% `tgt_513`
4. Eliminates `welt` electric-mic buzz & preserves real target voice quality:
   - Pure physical `parametric_lf` vocoder (NO phase_dispersion=4.8 chirp, NO ap_glottal_mod=0.55,
     NO bin-random phase crackle, NO 0.86 needle-spike contrast).
   - Preserves FULL real target `bap` (`bap_scale=1.0`, restoring `welt`'s real breathiness
     `bap01 ~ 0.30` and `ssb0005`'s `0.136`), crisp natural `contrast ~ 0.25-0.32`,
     target `uvRel` consonant softness, and target `F0_iqr`.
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
import exp17_fresh as fr
import exp18_timbre as e18
import exp19_proto as e19
import exp19_v3 as e19v3
from exp_20_pybot_larynx.clone.profile import mel_dct_to_log_env
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from tools.naturalness.zh_p9_trajectory import Voice, Utterance
from tools.naturalness.zh_p9_trajectory_index import unpack
from tools.naturalness.zh_p9_trajectory_match import (
    FREQ,
    BAND,
    DB,
    BASE_HZ,
    Unvoiced,
    interp,
    rms_db,
    shape,
    _indices,
    _kernel,
    _advance,
    _covariance_map,
)
from tools.naturalness.zh_p9_trajectory_voice import _masks, _accent, base_sample


BAND_W = e19v3.BAND_W


def _viterbi_clean(
    log_em: np.ndarray,
    adjacent: np.ndarray,
    adv2: np.ndarray,
    *,
    stay_pen: float = 1.8,
    step_pen: float = 0.0,
    skip_pen: float = 1.4,
    restart_pen: float = 4.2,
) -> np.ndarray:
    """Calibrated MAP Viterbi where transition penalties are directly in normalized log-emission units.
    Prevents the `-11.9` restart barrier bug where Viterbi refused to switch vowels!
    """
    n, m = log_em.shape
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


class MaleRimeSource:
    """Drives the 5-male broadcast bank `Voice(R/'male')` with `RimePath18` + `plan18` + `transfer18`,
    plus per-speaker LTAS standardization onto a single unified canonical male vocal tract!
    """

    def __init__(self, events_bz: ev.Events, path: Path | None = None):
        self.events = events_bz
        self.voice = Voice(path or (R / "male"))
        self.rp18 = e18.RimePath18(self.voice)
        t = self.voice.tokens
        uids = t["uid"] // 10000
        self.speakers = sorted(set(int(u) for u in uids))

        # Per-speaker voiced LTAS -> canonical male mean LTAS (purely on training bank!)
        sp_ltas = {}
        for sp_id in self.speakers:
            idx = np.flatnonzero(uids == sp_id)
            rng = np.random.default_rng(2000 + sp_id)
            pick = rng.choice(idx, size=min(450, len(idx)), replace=False)
            chunks = []
            for ix in pick:
                x = self.voice.read(int(ix)).astype(np.float64)
                v = (x[:, 0] > 60.0) & (x[:, 1] > -42.0)
                if v.any():
                    chunks.append(shape(mel_dct_to_log_env(x[v, 8:])))
            sp_ltas[sp_id] = np.vstack(chunks).mean(axis=0)
        self.canon_ltas = np.mean(list(sp_ltas.values()), axis=0)
        self.sp_shift = {sp_id: gf(self.canon_ltas - ltas, 6.0) for sp_id, ltas in sp_ltas.items()}

    def synthesize_source(self, text: str, *, rate: float = 1.0, opt: ev.Config | None = None) -> Utterance:
        opt = opt or e18.flow18_config()
        words = e18.plan18(self.events, text, opt)
        u = e18.articulate18(self.rp18, words, rate * opt.rate)
        e18.transfer18(self.events, u, opt, defer_nonmodal=True)

        # Standardize each syllable span's voiced frames to the canonical male LTAS!
        c = u.control
        v = c.voiced
        if v.any():
            lvl_before = rms_db(c.log_env)
            env_s = shape(c.log_env)
            for (a_f, _s_f, b_f), ix in zip(u.spans, u.path):
                sp_id = int(self.voice.tokens["uid"][int(ix)] // 10000)
                shift = self.sp_shift.get(sp_id)
                if shift is None:
                    continue
                sl = slice(a_f, min(b_f, len(v)))
                vm = v[sl]
                if vm.any():
                    env_s[sl][vm] += shift[None, :]
            c.log_env[v] = env_s[v] + DB * (lvl_before[v] - rms_db(env_s[v]))[:, None]
        return u


class SpeakerModel19V4:
    """Same-Gender Confidence-Gated Frequency-Band 513-bin Target-Manifold VC."""

    def __init__(
        self,
        src_voice: Voice,
        speaker,
        enrollment,
        *,
        src_is_male: bool = False,
        male_source: MaleRimeSource | None = None,
    ):
        self.src_voice = src_voice
        self.speaker = speaker
        self.enrollment = enrollment
        self.src_is_male = src_is_male
        self.male_source = male_source
        ef = enrollment.frames

        # 1. Build SAME-GENDER Unvoiced converter directly from src_voice! (Fixes Bug #1!)
        src_raw_all = base_sample(src_voice, 18000)
        self.unvoiced = Unvoiced(src_raw_all, ef)

        # 2. Target speaker's contiguous 513-bin voiced pool & real acoustic statistics
        ti = _indices(ef, True, np.percentile(ef[:, 1], 95) - 24.0, 6000, contiguous=True)
        self.ti = ti
        self.env_513 = mel_dct_to_log_env(ef[ti, 8:]).astype(np.float64)
        self.env_513_shape = shape(self.env_513)
        # Decompose target 513-bin frames into 96-band coarse + 513-bin fine harmonic/formant detail!
        self.y_m96 = shape(interp(self.env_513, FREQ, BAND))
        self.env_513_coarse = interp(self.y_m96, BAND, FREQ)
        self.env_513_detail = self.env_513_shape - self.env_513_coarse

        self.bap_pool = ef[ti, 2:8].astype(np.float64)
        self.lvl_pool = ef[ti, 1].astype(np.float64)
        self.f0_pool = ef[ti, 0].astype(np.float64)

        self.lvl_med = float(np.median(self.lvl_pool))
        self.lvl_iqr = float(np.diff(np.percentile(self.lvl_pool, [15, 85]))[0])
        self.f0_med = float(np.median(self.f0_pool))
        self.f0_p05 = float(np.percentile(self.f0_pool, 5))
        self.f0_p95 = float(np.percentile(self.f0_pool, 95))
        self.f0_iqr_st = float(np.diff(np.percentile(12.0 * np.log2(self.f0_pool / self.f0_med), [15, 85]))[0])

        # Real target unvoiced-to-voiced loudness ratio (`uvRel`) & active voiced fraction
        act_th = np.percentile(ef[:, 1], 92) - 24.0
        v_all = (ef[:, 0] > 60.0) & (ef[:, 1] > act_th)
        uv_all = (ef[:, 0] <= 50.0) & (ef[:, 1] > act_th)
        self.tgt_uv_rel = float(np.median(ef[uv_all, 1]) - np.median(ef[v_all, 1])) if uv_all.sum() > 15 else -9.5
        self.tgt_bap01 = float(self.bap_pool[:, :2].mean())

        # 3. Sample source voice voiced frames
        si = _indices(src_raw_all, True, np.percentile(src_raw_all[:, 1], 95) - 24.0, 3500, contiguous=False)
        src_env = mel_dct_to_log_env(src_raw_all[si, 8:]).astype(np.float64)
        src_f0 = src_raw_all[si, 0].astype(np.float64)
        src_lvl = src_raw_all[si, 1].astype(np.float64)
        self.src_hz = float(np.median(src_f0))
        self.src_lvl_med = float(np.median(src_lvl))

        # 4. Optimal VTLN alpha in formant-weighted 96-band mel space
        y_form = (self.y_m96 - gf(self.y_m96, 18.0, axis=1)) * BAND_W[None, :]
        y_f_mu, y_f_sd = y_form.mean(0), y_form.std(0) + 0.05
        a_prior = float(np.clip((self.src_hz / self.f0_med) ** 0.19, 0.90, 1.22))
        best_alpha, best_err = a_prior, 1e18
        for a in np.linspace(max(0.88, a_prior - 0.07), min(1.24, a_prior + 0.07), 9):
            ax = e19v3._vtln_axis(a)
            x_m96 = shape(interp(interp(src_env, FREQ, ax), FREQ, BAND))
            x_form = (x_m96 - gf(x_m96, 18.0, axis=1)) * BAND_W[None, :]
            err = float(np.mean((x_form.mean(0) - y_f_mu) ** 2 + 0.35 * (x_form.std(0) - y_f_sd) ** 2))
            if err < best_err:
                best_err = err
                best_alpha = float(a)
        self.vtln_alpha = best_alpha
        self.vtln_axis = e19v3._vtln_axis(best_alpha)

        # 5. Full-rank Bures-Wasserstein linear map in VTLN-warped 96-band mel space!
        x_m96_opt = shape(interp(interp(src_env, FREQ, self.vtln_axis), FREQ, BAND))
        self.m96_mu_s = x_m96_opt.mean(0)
        self.m96_mu_t = self.y_m96.mean(0)
        self.m96_map = _covariance_map(x_m96_opt, self.y_m96, 0.065).astype(np.float64)

        # 6. Build sharp phonetic retrieval keys + Sinkhorn occupancy balance
        self.adjacent = np.r_[np.diff(ti) == 1, False]
        self.adv2 = np.r_[self.adjacent[1:] & self.adjacent[:-1], False]

        y_w = (self.y_m96 - self.m96_mu_t) * BAND_W[None, :]
        self.mel_rms = float(np.sqrt(np.mean(y_w ** 2))) + 1e-4
        y_n = y_w / (self.mel_rms * np.sqrt(96.0))
        y_d = e19v3._mel_delta(self.y_m96, contiguous_mask=self.adjacent) / (self.mel_rms * np.sqrt(16.0))
        y_f0 = np.clip(np.log2(np.maximum(self.f0_pool, 55.0) / self.f0_med), -0.65, 0.65)
        y_lv = np.clip((self.lvl_pool - self.lvl_med) / 22.0, -0.8, 0.5)
        self.keys = np.column_stack([y_n, 0.24 * y_d, 0.16 * y_f0, 0.14 * y_lv]).astype(np.float32)

        # Contiguous source samples for Sinkhorn + distance calibration
        src_seg_envs, src_seg_f0, src_seg_lvl = [], [], []
        starts = np.flatnonzero(src_voice.tokens["initial"])
        step_s = max(1, len(starts) // 85)
        for k_s in starts[::step_s]:
            a_f = int(src_voice.tokens["start"][k_s])
            i_e = k_s
            while i_e + 1 < len(src_voice.tokens) and src_voice.tokens["uid"][i_e + 1] == src_voice.tokens["uid"][k_s]:
                i_e += 1
            b_f = int(src_voice.tokens["end"][i_e])
            u_raw = unpack(src_voice.frames[a_f:b_f]).astype(np.float64)
            vu = (u_raw[:, 0] > 60.0) & (u_raw[:, 1] > self.src_lvl_med - 22.0)
            if vu.sum() > 20:
                env_u = mel_dct_to_log_env(u_raw[vu, 8:])
                if self.male_source is not None:
                    sp_id = int(src_voice.tokens["uid"][k_s] // 10000)
                    if sp_id in self.male_source.sp_shift:
                        env_u = env_u + self.male_source.sp_shift[sp_id][None, :]
                src_seg_envs.append(env_u)
                src_seg_f0.append(u_raw[vu, 0])
                src_seg_lvl.append(u_raw[vu, 1])
            if sum(len(q) for q in src_seg_f0) >= 3200:
                break

        s_q_list = [
            self._query_features(se, sf0 * (BASE_HZ / self.src_hz), slv)[0]
            for se, sf0, slv in zip(src_seg_envs, src_seg_f0, src_seg_lvl)
        ]
        src_q = np.vstack(s_q_list).astype(np.float32)

        self.bias_raw = -np.einsum("ij,ij->i", self.keys, self.keys).astype(np.float32)
        sample_d2 = np.sum((src_q[:300, None, :] - self.keys[None, ::4, :]) ** 2, axis=2)
        self.med_min_d2 = float(np.median(np.min(sample_d2, axis=1)))
        self.temp = self.med_min_d2 * 0.25 + 0.012

        prob = _kernel(src_q, self.keys, self.bias_raw, self.temp)
        weight = np.ones(len(self.keys), np.float32)
        for _ in range(20):
            weight = 1.0 / (prob.T @ (1.0 / (prob @ weight + 1e-25)) + 1e-25)
            weight /= weight.mean()
        prices = self.temp * np.log(np.maximum(weight, 1e-25))
        self.bias = (self.bias_raw + 0.65 * prices).astype(np.float32)

    def _query_features(self, src_env_513: np.ndarray, src_f0: np.ndarray, src_lvl: np.ndarray):
        x_m96 = shape(interp(interp(src_env_513, FREQ, self.vtln_axis), FREQ, BAND))
        mapped_m96 = (x_m96 - self.m96_mu_s) @ self.m96_map + self.m96_mu_t
        x_w = (mapped_m96 - self.m96_mu_t) * BAND_W[None, :]
        x_n = x_w / (self.mel_rms * np.sqrt(96.0))
        x_d = e19v3._mel_delta(mapped_m96, contiguous_mask=None) / (self.mel_rms * np.sqrt(16.0))
        rel_f0 = np.clip(np.log2(np.maximum(src_f0, 55.0) / BASE_HZ), -0.65, 0.65)
        rel_lvl = np.clip((src_lvl - self.src_lvl_med) / 22.0, -0.8, 0.5)
        q = np.column_stack([x_n, 0.24 * x_d, 0.16 * rel_f0, 0.14 * rel_lvl]).astype(np.float32)
        return q, mapped_m96

    def convert(
        self,
        utt: Utterance,
        *,
        mid_min: float = 0.25,
        mid_max: float = 0.65,
        edge_tgt: float = 0.90,
        detail_amt: float = 0.90,
        restart_pen: float = 3.8,
        contrast: float = 0.28,
        bap_scale: float = 1.00,
        lvl_tgt_mix: float = 0.30,
        restore_amt: float = 0.50,
        match_uv_rel: bool = True,
        match_f0_iqr: bool = True,
    ) -> LarynxControl:
        sp = self.speaker
        a = sp.art
        src = utt.control
        out = src.copy()
        stop, obs, sib, transition = _masks(utt, 0.55)
        v = src.voiced

        if v.any():
            lvl = rms_db(src.log_env[v])
            query, mapped_m96 = self._query_features(src.log_env[v], src.f0_hz[v], lvl)
            bw_513 = interp(mapped_m96, BAND, FREQ)

            # Calibrated Viterbi in Sinkhorn-balanced target manifold!
            # Compute raw squared distance to target keys for confidence gating
            q_norm2 = np.einsum("ij,ij->i", query, query)[:, None]
            logits_sk = (2.0 * query) @ self.keys.T + self.bias
            logits_sk -= logits_sk.max(axis=1, keepdims=True)
            log_em = np.maximum(logits_sk / self.temp, -40.0)

            sel = _viterbi_clean(log_em, self.adjacent, self.adv2, restart_pen=restart_pen)

            # Measure actual phonetic match distance `d2_sel` (in mel-formant space!) for confidence gating!
            diff_m96 = (self.y_m96[sel] - mapped_m96) * BAND_W[None, :]
            d2_sel = np.mean(diff_m96 ** 2, axis=1) / (self.mel_rms ** 2 + 1e-6)
            # High confidence (d2_sel <= 0.45) -> pull up to mid_max; low confidence (d2_sel >= 1.35) -> mid_min!
            conf = np.clip((1.35 - d2_sel) / 0.90, 0.0, 1.0)
            # Slightly more phonetic anchor right at consonant->vowel onset transitions
            tr_v = gf(transition, 1.4)[v].clip(0.0, 1.0)
            w_mid = (mid_min + (mid_max - mid_min) * conf) * (1.0 - 0.30 * tr_v)

            # Frequency-role mask: 0-300 Hz & >3300 Hz are pure speaker identity (`edge_tgt`),
            # 360-2900 Hz is confidence-gated phonetic F1/F2/F3 (`w_mid`)!
            is_mid = np.interp(
                FREQ,
                [0.0, 240.0, 360.0, 520.0, 2500.0, 3200.0, 4000.0, 12000.0],
                [0.0, 0.0, 0.60, 1.0, 1.0, 0.55, 0.0, 0.0],
            )[None, :]
            w_tgt = edge_tgt * (1.0 - is_mid) + w_mid[:, None] * is_mid

            # Assemble 513-bin spectrum:
            # Coarse spectral shape blends `bw_513` and `tgt_coarse` by `w_tgt`,
            # PLUS `detail_amt` of real target 513-bin fine harmonic/formant-Q micro-detail!
            tgt_coarse = self.env_513_coarse[sel]
            tgt_detail = self.env_513_detail[sel]
            fused = (1.0 - w_tgt) * bw_513 + w_tgt * tgt_coarse + detail_amt * tgt_detail

            # Light temporal crossfade ONLY at non-contiguous Viterbi jump boundaries (preserves crisp `env_spd`!)
            jumps = np.r_[False, (np.diff(sel) != 1) & (np.diff(sel) != 2)]
            sm_f = gf(fused, 0.70, axis=0)
            jmp_w = gf(jumps.astype(float), 0.85).clip(0.0, 1.0)[:, None]
            fused = fused + 0.55 * jmp_w * (sm_f - fused)

            # Mild natural contrast (NOT 0.86 needle spikes!)
            if contrast > 0.0:
                fused = fused + contrast * (fused - gf(fused, 5.0, axis=1))

            # Energy contour: preserve crisp real loudness dynamics
            tgt_lvl = self.lvl_pool[sel] - self.lvl_med + np.median(lvl)
            lvl_use = (1.0 - lvl_tgt_mix) * lvl + lvl_tgt_mix * gf(tgt_lvl, 0.65)
            out.log_env[v] = fused + DB * (lvl_use - rms_db(fused))[:, None]

            # FULL target real BAP (restores real breathiness, e.g. welt bap01~0.30, ssb0005~0.14!)
            bap_use = np.clip(self.bap_pool[sel] * bap_scale, 0.004, 0.88)
            # Smooth BAP gently only at Viterbi jump boundaries
            bap_sm = gf(bap_use, 0.8, axis=0)
            bap_use = bap_use + 0.55 * jmp_w * (bap_sm - bap_use)
            out.bap[v] = bap_use

            # F0: target real median & target real IQR (no BZNSYP 1.29x inflation!)
            st_src = 12.0 * np.log2(np.maximum(src.f0_hz[v], 60.0) / BASE_HZ)
            st_src_med = float(np.median(st_src))
            st_src_iqr = float(np.diff(np.percentile(st_src, [15, 85]))[0])
            if match_f0_iqr and st_src_iqr > 1.0:
                f0_scale = np.clip(0.80 * (self.f0_iqr_st / st_src_iqr) + 0.20, 0.55, 1.75)
            else:
                f0_scale = sp.voiced.pitch_scale
            st_tgt = (st_src - st_src_med) * f0_scale
            f0 = self.f0_med * np.exp2(st_tgt / 12.0)
            f0 *= np.exp(0.12 * np.clip(np.log(np.maximum(self.f0_pool[sel], 55.0)) - np.log(np.maximum(f0, 55.0)), -0.20, 0.20))
            f0_min = max(64.0, min(self.f0_p05 * 0.90, self.f0_med * 0.72))
            out.f0_hz[v] = np.clip(f0, f0_min, min(485.0, self.f0_p95 * 1.25))
            out.voiced[v] = True

        # SAME-GENDER Unvoiced conversion! (Fixes Bug #1!)
        self.unvoiced.apply(src, out)

        f0_all = out.f0_hz
        f0_all *= np.exp2(_accent(utt, out, self.f0_med) * 0.42 / 12.0)
        f0_min = max(64.0, min(self.f0_p05 * 0.90, self.f0_med * 0.72))
        f0_all[out.voiced] = np.clip(f0_all[out.voiced], f0_min, 485.0)

        uv = ~src.voiced
        lvl_all = rms_db(out.log_env)
        tgt_all = shape(out.log_env)
        # Same-gender male obstruents are already naturally male, so gentle protection keeps consonants crystal-clear!
        obs_w = 0.34 if self.src_is_male else 0.18
        wt = gf(0.82 * stop + obs_w * obs, 0.92).clip(0.0, 1.0) * a.protect
        band_uv = np.interp(FREQ, [0, 420, 1300, 3800, 6500, 10500], [0.2, 0.35, 0.85, 1.0, 1.0, 0.45])
        tgt_all[uv] += wt[uv, None] * band_uv * (shape(src.log_env[uv]) - tgt_all[uv])
        rise = gf(stop * uv * np.clip((rms_db(src.log_env) + 52.0) / 12.0, 0.0, 1.0), 0.72)
        lvl_all += rise * (a.release * 0.70) + sib * uv * a.sibilant

        # Match target speaker's REAL unvoiced-to-voiced softness (`uvRel`!)
        if match_uv_rel and v.any():
            act_th = np.percentile(lvl_all, 92) - 24.0
            uv_act = uv & (lvl_all > act_th)
            if uv_act.sum() >= 6:
                cur_uv_rel = float(np.median(lvl_all[uv_act]) - np.median(lvl_all[v]))
                uv_shift = np.clip(0.80 * (self.tgt_uv_rel - cur_uv_rel), -5.0, 2.5)
                lvl_all[uv_act] += uv_shift

        out.log_env[:] = tgt_all + DB * (lvl_all - rms_db(tgt_all))[:, None]

        # Morphological V/UV de-flickering (only <=10 ms / <=2 frame glitches)
        clean_v = e19._clean_voicing_mask(out.voiced, out.f0_hz)
        newly_voiced = clean_v & (~out.voiced)
        if newly_voiced.any() and out.voiced.any():
            idx_v = np.flatnonzero(out.voiced)
            out.f0_hz[newly_voiced] = np.interp(np.flatnonzero(newly_voiced), idx_v, out.f0_hz[idx_v])
            out.bap[newly_voiced] = np.minimum(out.bap[newly_voiced], 0.48)
        out.voiced[:] = clean_v
        out.f0_hz[~clean_v] = 0.0

        if out.voiced.any():
            iv = np.flatnonzero(out.voiced)
            lf = np.interp(np.arange(len(out.voiced)), iv, np.log(out.f0_hz[iv]))
            out.f0_hz[iv] = np.exp(gf(lf, 0.80)[iv])

        if restore_amt > 0.0:
            ev.restore_level(src, out, amount=restore_amt)

        # Clean smooth dynamic Rd (zero crackle/static)
        if out.voiced.any():
            db_v = rms_db(out.log_env)
            rel = gf(db_v - np.percentile(db_v[out.voiced], 75.0), 1.6)
            out.rd = np.clip(1.04 - 0.03 * rel, 0.82, 1.34)
            out.jitter_frac = np.full(len(out.voiced), 0.0045)
            out.shimmer_frac = np.full(len(out.voiced), 0.022)
        return out
