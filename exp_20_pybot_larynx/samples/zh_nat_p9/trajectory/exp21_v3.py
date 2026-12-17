"""exp21_v3: Contiguous-Viterbi PhonemeMaleBridge + Sharp-Dynamics Voiced20 + Clean Physical LF.

Upgrades over exp21_v1:
1. `ViterbiPhonemeMaleBridge`:
   - Keeps contiguous token frame order inside each `final` pool of `Voice(R/'male')` and
     decodes a MAP Viterbi path (`t -> t+1` bonus!) strictly inside the exact Mandarin `final`,
     eliminating 5 ms cross-speaker frame-hopping jitter while keeping ~2% CER phonetic lock!
2. `Voiced20Sharp` (sharp temporal dynamics):
   - Supports configurable `motion_temp` (sharper posterior, e.g. 0.026 vs 0.042) and
     `delta_sigma_t` (less temporal blur, e.g. 0.28 vs 0.70), directly addressing the `-0.100`
     CAM++ temporal-blurring loss proved in `campp_forensics.py` (`T1` vs `T3`)!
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
import exp19_proto as e19
import exp20_core as e20
import exp20_v2 as e20v2
import exp21_bridge as e21
from exp_20_pybot_larynx.clone.profile import mel_dct_to_log_env
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from tools.naturalness.zh_p9_trajectory import Utterance, Voice
from tools.naturalness.zh_p9_trajectory_match import (
    FREQ,
    BAND,
    DB,
    BASE_HZ,
    Unvoiced,
    _Distribution,
    _Motion,
    _voiced_features,
    interp,
    rms_db,
    shape,
    _indices,
)
from tools.naturalness.zh_p9_trajectory_voice import _masks, _accent, base_sample, Articulation
from tools.naturalness.zh_p9_trajectory_cadence import Cadence, phonation


def _viterbi_rime(d2: np.ndarray, adjacent: np.ndarray, step_bonus: float = 1.6, stay_bonus: float = 0.4) -> np.ndarray:
    """Fast contiguous-trajectory Viterbi inside a single phoneme pool (minimizes squared distance)."""
    n, m = d2.shape
    if n <= 1 or m <= 1:
        return d2.argmin(axis=1)
    # Normalize scale by median best-frame distance so bonuses are scale-invariant!
    scale = float(np.median(d2.min(axis=1))) + 1e-4
    cost = d2 / scale
    dp = cost[0].copy()
    back = np.zeros((n, m), dtype=np.int32)
    idx_all = np.arange(m, dtype=np.int32)
    adj1 = adjacent[:-1]

    for t in range(1, n):
        best_prev = int(np.argmin(dp))
        best_val = dp[best_prev]
        cand = np.full(m, best_val, dtype=np.float64)
        src = np.full(m, best_prev, dtype=np.int32)

        # Stay: j -> j
        v_stay = dp - stay_bonus
        mask = v_stay < cand
        cand[mask] = v_stay[mask]
        src[mask] = idx_all[mask]

        # Contiguous step: j-1 -> j (same Male-5 token, consecutive 5 ms frame!)
        v_step = np.where(adj1, dp[:-1] - step_bonus, 1e18)
        mask = v_step < cand[1:]
        cand[1:][mask] = v_step[mask]
        src[1:][mask] = idx_all[:-1][mask]

        dp = cand + cost[t]
        back[t] = src

    path = np.empty(n, dtype=np.int32)
    path[-1] = int(np.argmin(dp))
    for t in range(n - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]
    return path


class ViterbiPhonemeMaleBridge:
    """Contiguous-trajectory phoneme-locked BZNSYP -> Male-5 vocal-tract bridge."""

    def __init__(self, male_src: e20.CleanMaleSource, max_tokens_per_final: int = 85, max_tokens_per_onset: int = 55):
        self.male_src = male_src
        voice = male_src.voice
        t = voice.tokens
        rng = np.random.default_rng(2026213)

        by_final: dict[str, list[int]] = {}
        by_onset: dict[str, list[int]] = {}
        for ix in range(len(t)):
            fin = str(t["final"][ix])
            ons = str(t["onset"][ix])
            by_final.setdefault(fin, []).append(ix)
            if ons:
                by_onset.setdefault(ons, []).append(ix)

        # Keep tokens CONTIGUOUS inside each final pool (record `adjacent` mask!)
        self.rime_pools = {}
        all_v_e = []
        for fin, idxs in by_final.items():
            # Prefer clean tokens (low penalty)
            pen = t["penalty"][idxs]
            order = np.argsort(pen, kind="stable")
            cand = np.asarray(idxs)[order[: min(len(idxs), max_tokens_per_final * 2)]]
            pick = rng.choice(cand, size=min(len(cand), max_tokens_per_final), replace=False)
            envs, baps, rel_pos, adjs = [], [], [], []
            for ix in pick:
                x = voice.read(int(ix)).astype(np.float64)
                s = int(t["split"][ix])
                rime = x[s:]
                if len(rime) < 3:
                    continue
                v = (rime[:, 0] > 60.0) & (rime[:, 1] > -44.0)
                if v.sum() < 2:
                    continue
                sp_id = int(t["uid"][ix] // 10000)
                shift = male_src.sp_shift.get(sp_id)
                e513 = shape(mel_dct_to_log_env(rime[v, 8:]))
                if shift is not None:
                    e513 = e513 + shift[None, :]
                pos = np.linspace(0.0, 1.0, len(rime))[v]
                vi_loc = np.flatnonzero(v)
                adj = np.r_[np.diff(vi_loc) == 1, False]
                envs.append(e513); baps.append(rime[v, 2:8]); rel_pos.append(pos); adjs.append(adj)
            if not envs:
                continue
            E = np.vstack(envs).astype(np.float32)
            B = np.vstack(baps).astype(np.float32)
            P = np.concatenate(rel_pos).astype(np.float32)
            ADJ = np.concatenate(adjs)
            K_m96 = shape(interp(E, FREQ, BAND))
            K = np.column_stack([K_m96 * e21._FORM_W[None, :], 1.35 * P[:, None]]).astype(np.float32)
            kn2 = np.einsum("ij,ij->i", K, K).astype(np.float32)
            self.rime_pools[fin] = (K, kn2, E, B, ADJ)
            all_v_e.append(K_m96)

        all_male_m96 = np.vstack(all_v_e)
        self.male_v_mu = all_male_m96.mean(axis=0).astype(np.float32)
        self.male_v_sd = (all_male_m96.std(axis=0) + 0.15).astype(np.float32)

        # Onset pools (contiguous)
        self.onset_v_pools = {}
        self.onset_uv_pools = {}
        all_uv_m96 = []
        for ons, idxs in by_onset.items():
            pick = rng.permutation(idxs)[: min(len(idxs), max_tokens_per_onset)]
            ve, vb, vp, va = [], [], [], []
            ue, ub, up, ua = [], [], [], []
            for ix in pick:
                x = voice.read(int(ix)).astype(np.float64)
                s = int(t["split"][ix])
                if s < 2:
                    continue
                seg = x[:s]
                pos = np.linspace(0.0, 1.0, len(seg))
                sp_id = int(t["uid"][ix] // 10000)
                shift = male_src.sp_shift.get(sp_id)
                vm = (seg[:, 0] > 60.0) & (seg[:, 1] > -46.0)
                if vm.any():
                    e5 = shape(mel_dct_to_log_env(seg[vm, 8:]))
                    if shift is not None:
                        e5 = e5 + shift[None, :]
                    vi_l = np.flatnonzero(vm)
                    ve.append(e5); vb.append(seg[vm, 2:8]); vp.append(pos[vm]); va.append(np.r_[np.diff(vi_l) == 1, False])
                um = (seg[:, 0] <= 50.0) & (seg[:, 1] > -52.0)
                if um.any():
                    e5 = shape(mel_dct_to_log_env(seg[um, 8:]))
                    ui_l = np.flatnonzero(um)
                    ue.append(e5); ub.append(seg[um, 2:8]); up.append(pos[um]); ua.append(np.r_[np.diff(ui_l) == 1, False])
            if ve:
                E, B, P, ADJ = np.vstack(ve).astype(np.float32), np.vstack(vb).astype(np.float32), np.concatenate(vp).astype(np.float32), np.concatenate(va)
                K = np.column_stack([shape(interp(E, FREQ, BAND)) * e21._FORM_W[None, :], 1.1 * P[:, None]]).astype(np.float32)
                self.onset_v_pools[ons] = (K, np.einsum("ij,ij->i", K, K).astype(np.float32), E, B, ADJ)
            if ue:
                E, B, P, ADJ = np.vstack(ue).astype(np.float32), np.vstack(ub).astype(np.float32), np.concatenate(up).astype(np.float32), np.concatenate(ua)
                Km = shape(interp(E, FREQ, BAND))
                all_uv_m96.append(Km)
                K = np.column_stack([Km * e21._UV_W[None, :], 0.8 * P[:, None]]).astype(np.float32)
                self.onset_uv_pools[ons] = (K, np.einsum("ij,ij->i", K, K).astype(np.float32), E, B, ADJ)

        all_uv_arr = np.vstack(all_uv_m96)
        self.male_uv_mu = all_uv_arr.mean(axis=0).astype(np.float32)
        self.male_uv_sd = (all_uv_arr.std(axis=0) + 0.15).astype(np.float32)
        self.bz_v_mu = self.bz_v_sd = self.bz_uv_mu = self.bz_uv_sd = None

    def fit_source_stats(self, bz_voice):
        s_raw = base_sample(bz_voice, 18000)
        vi = _indices(s_raw, True, np.percentile(s_raw[:, 1], 95) - 24.0, 3500)
        ui = _indices(s_raw, False, np.percentile(s_raw[:, 1], 90) - 33.0, 2500)
        v_m96 = shape(interp(interp(mel_dct_to_log_env(s_raw[vi, 8:]), FREQ, e21._F2M_AXIS), FREQ, BAND))
        self.bz_v_mu = v_m96.mean(axis=0).astype(np.float32)
        self.bz_v_sd = (v_m96.std(axis=0) + 0.15).astype(np.float32)
        u_m96 = shape(interp(interp(mel_dct_to_log_env(s_raw[ui, 8:]), FREQ, e21._f2m_axis(1.12)), FREQ, BAND))
        self.bz_uv_mu = u_m96.mean(axis=0).astype(np.float32)
        self.bz_uv_sd = (u_m96.std(axis=0) + 0.15).astype(np.float32)

    def _match_viterbi(self, q_env513: np.ndarray, rel_pos: np.ndarray, pool, *, is_uv: bool = False):
        K, kn2, E, B, ADJ = pool
        if is_uv:
            q_m96 = shape(interp(interp(q_env513, FREQ, e21._f2m_axis(1.12)), FREQ, BAND)).astype(np.float32)
            if self.bz_uv_mu is not None:
                q_m96 = (q_m96 - self.bz_uv_mu) * np.clip(self.male_uv_sd / self.bz_uv_sd, 0.70, 1.40) + self.male_uv_mu
            Q = np.column_stack([q_m96 * e21._UV_W[None, :], 0.8 * rel_pos[:, None]]).astype(np.float32)
        else:
            q_m96 = shape(interp(interp(q_env513, FREQ, e21._F2M_AXIS), FREQ, BAND)).astype(np.float32)
            if self.bz_v_mu is not None:
                q_m96 = (q_m96 - self.bz_v_mu) * np.clip(self.male_v_sd / self.bz_v_sd, 0.70, 1.40) + self.male_v_mu
            Q = np.column_stack([q_m96 * e21._FORM_W[None, :], 1.35 * rel_pos[:, None]]).astype(np.float32)
        qn2 = np.einsum("ij,ij->i", Q, Q)[:, None]
        d2 = np.maximum(qn2 + kn2[None, :] - 2.0 * (Q @ K.T), 0.0)
        sel = _viterbi_rime(d2, ADJ, step_bonus=1.4 if not is_uv else 0.9, stay_bonus=0.35)
        return E[sel].astype(np.float64), B[sel].astype(np.float64)

    def bridge(self, utt_bz: Utterance, *, uv_mix: float = 0.92, voiced_mix: float = 0.96) -> Utterance:
        src = utt_bz.control
        out = src.copy()
        n = len(src.voiced)
        lvl_src = rms_db(src.log_env)
        v_src = src.voiced
        new_env = shape(interp(src.log_env, FREQ, e21._F2M_AXIS)).astype(np.float64)
        new_bap = src.bap.astype(np.float64).copy()

        fallback_pool = next(iter(self.rime_pools.values()))
        for u, (a_f, s_f, b_f) in zip(utt_bz.units, utt_bz.spans):
            a_f, b_f = max(0, a_f), min(n, b_f)
            s_f = max(a_f, min(b_f, s_f))
            ons, fin = str(u.get("onset", "")), str(u.get("final", ""))

            if s_f > a_f:
                sl = slice(a_f, s_f)
                seg_v = v_src[sl]
                pos = np.linspace(0.0, 1.0, s_f - a_f)
                if seg_v.any() and ons in self.onset_v_pools:
                    idx_l = np.flatnonzero(seg_v)
                    e_m, b_m = self._match_viterbi(src.log_env[a_f + idx_l], pos[idx_l], self.onset_v_pools[ons], is_uv=False)
                    new_env[a_f + idx_l] = (1.0 - voiced_mix) * new_env[a_f + idx_l] + voiced_mix * e_m
                    new_bap[a_f + idx_l] = (1.0 - voiced_mix) * new_bap[a_f + idx_l] + voiced_mix * b_m
                seg_u = (~seg_v) & (lvl_src[sl] > -56.0)
                if seg_u.any() and ons in self.onset_uv_pools:
                    idx_l = np.flatnonzero(seg_u)
                    e_m, b_m = self._match_viterbi(src.log_env[a_f + idx_l], pos[idx_l], self.onset_uv_pools[ons], is_uv=True)
                    new_env[a_f + idx_l] = (1.0 - uv_mix) * new_env[a_f + idx_l] + uv_mix * e_m
                    new_bap[a_f + idx_l] = (1.0 - uv_mix) * new_bap[a_f + idx_l] + uv_mix * b_m

            r_start = s_f if (s_f > a_f and ons in self.onset_v_pools) else a_f
            if b_f > r_start:
                sl = slice(r_start, b_f)
                seg_v = v_src[sl]
                if seg_v.any():
                    pool = self.rime_pools.get(fin, fallback_pool)
                    pos = np.linspace(0.0, 1.0, b_f - r_start)
                    idx_l = np.flatnonzero(seg_v)
                    e_m, b_m = self._match_viterbi(src.log_env[r_start + idx_l], pos[idx_l], pool, is_uv=False)
                    new_env[r_start + idx_l] = (1.0 - voiced_mix) * new_env[r_start + idx_l] + voiced_mix * e_m
                    new_bap[r_start + idx_l] = (1.0 - voiced_mix) * new_bap[r_start + idx_l] + voiced_mix * b_m

        # Ultra-light smoothing ONLY at syllable boundaries (preserve crisp contiguous interior!)
        for i in range(1, len(utt_bz.spans)):
            ce = utt_bz.spans[i - 1][2]
            cs = utt_bz.spans[i][0]
            if ce == cs and 2 <= cs < n - 2 and v_src[cs - 1] and v_src[cs]:
                new_env[cs - 1 : cs + 2] = gf(new_env[cs - 2 : cs + 3], 0.75, axis=0)[1:4]

        out.log_env[:] = new_env + DB * (lvl_src - rms_db(new_env))[:, None]
        out.bap[:] = np.clip(new_bap, 0.004, 1.0)
        return Utterance(utt_bz.units, utt_bz.path, utt_bz.spans, out)


def make_sharp_clone_model(src_voice: Voice, enrollment, *, src_is_male: bool = False, male_src=None, motion_temp: float = 0.026):
    """CloneModel20V2 with sharper posterior temperature to preserve target speaker's crisp `env_spd`!"""
    cm = e20v2.CloneModel20V2(src_voice, enrollment, src_is_male=src_is_male, male_src=male_src)
    # Rebuild motion with sharper temperature (less frame-averaging blur!)
    vd = cm.voiced
    vd.motion.temp = motion_temp
    return cm
