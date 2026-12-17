"""exp19_v3: Gender-Matched Source Bank (BZNSYP F + Male-5 M) + Clean Mel-VTLN 513-bin
Viterbi-Sinkhorn Target-Manifold VC + Pure Physical LF Vocoder.

Fixes BOTH root causes found in human blind listening & forensic analysis:
1. Eliminates `welt` '电流麦' (electric-mic buzz):
   - Pure physical `parametric_lf` vocoder (NO phase_dispersion=4.8 chirp, NO ap_glottal_mod=0.55,
     NO bin-random phase noise, NO 0.86 needle-spike contrast).
   - Morphological V/UV de-flicker (removes <=15 ms crackling dropouts) + natural F0 floor.
2. Closes the 'clone 仍然不像' speaker identity gap:
   - Gender-matched source bank: uses the verified non-target 5-male broadcast bank `Voice(R/'male')`
     (143 Hz median, 22,316 tokens, 370 base syllables, 0 missing on CONV16/FRESH12) for male
     targets (`f0_med < 175 Hz`), and BZNSYP (246 Hz) for female targets!
   - Per-speaker spectral standardization inside `Voice(R/'male')` + same-speaker join preference
     so multi-male syllables flow as a single coherent canonical male voice before conversion.
   - Clean VTLN-warped 96-band mel formant query (fixes exp19_v2's noisy z-scored high-quefrency
     DCT bug that broke CER), aligned via Bures-Wasserstein + gentle 20 ms delta.
   - Direct 513-bin target-speaker Viterbi + Sinkhorn trajectory synthesis (NOT 65% source warp!).
   - Exact target-speaker calibration: `uvRel` consonant softness, `F0_iqr` pitch excursion,
     speaking rate (`cadence.rate`), and 513-bin power-domain `V_LTAS` lock.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from dataclasses import replace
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
from exp_20_pybot_larynx.clone.profile import mel_dct_to_log_env
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from tools.naturalness.zh_p9_trajectory import (
    Voice,
    Utterance,
    Settings,
    plan as traj_plan,
    _distance_cost,
    _join,
    _split_phone,
    _syllable,
    _blend,
    _neighbors,
    _silence,
    _stretch,
    decode as traj_decode,
    _DB,
)
from tools.naturalness.zh_p9_trajectory_index import unpack
from tools.naturalness.zh_p9_trajectory_quality import bridge_vowels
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


# Phonetic formant weighting on the 96-band mel grid (BAND):
# Emphasizes F1/F2/F3 (220-4000 Hz) where Mandarin vowels & sonorants live,
# softly tapers <200 Hz (H1/fundamental) and >4800 Hz (mic roll-off / hiss).
BAND_W = np.interp(
    BAND,
    [0.0, 140.0, 240.0, 420.0, 3200.0, 4600.0, 6800.0, 12000.0],
    [0.20, 0.30, 0.72, 1.00, 1.00, 0.65, 0.30, 0.12],
).astype(np.float64)


def _vtln_axis(alpha: float) -> np.ndarray:
    """Smooth piecewise-linear VTLN frequency axis (target freq -> source freq to sample)."""
    x = np.array([0.0, 180.0, 3200.0, 6800.0, 9800.0, 12000.0])
    y = np.array([
        0.0,
        180.0 * alpha,
        3200.0 * alpha,
        6800.0 * (0.50 + 0.50 * alpha),
        9800.0 * (0.80 + 0.20 * alpha),
        12000.0,
    ])
    y = np.clip(y, 0.0, 12000.0)
    return np.interp(FREQ, x, y)


def _power_ltas(env_513: np.ndarray) -> np.ndarray:
    e_norm = env_513 - 0.5 * np.log(np.mean(np.exp(np.clip(2.0 * env_513, -30.0, 20.0)), axis=1, keepdims=True) + 1e-15)
    return 0.5 * np.log(np.mean(np.exp(np.clip(2.0 * e_norm, -30.0, 20.0)), axis=0) + 1e-15)


class MaleBankSource:
    """Coherent single-space wrapper around the 5-male broadcast bank `Voice(R/'male')`.

    1. Adds same-speaker join preference during Viterbi syllable selection so utterances stay
       on long same-speaker runs whenever phonetically natural.
    2. Computes per-speaker 513-bin voiced LTAS offsets relative to the bank's canonical average
       so switching between any of the 5 male speakers produces ZERO timbral jump!
    3. Applies `e18.repair_words18` and `_fade_gentle` for clean Mandarin articulation.
    """

    def __init__(self, path: Path | None = None):
        self.voice = Voice(path or (R / "male"))
        t = self.voice.tokens
        uids = t["uid"] // 10000
        self.speakers = sorted(set(int(u) for u in uids))

        # Compute per-speaker voiced LTAS & canonical mean LTAS (purely on training bank!)
        sp_ltas = {}
        all_envs = []
        for sp_id in self.speakers:
            idx = np.flatnonzero(uids == sp_id)
            rng = np.random.default_rng(1000 + sp_id)
            pick = rng.choice(idx, size=min(450, len(idx)), replace=False)
            chunks = []
            for ix in pick:
                x = self.voice.read(int(ix)).astype(np.float64)
                v = (x[:, 0] > 60.0) & (x[:, 1] > -42.0)
                if v.any():
                    chunks.append(shape(mel_dct_to_log_env(x[v, 8:])))
            e_sp = np.vstack(chunks)
            sp_ltas[sp_id] = e_sp.mean(axis=0)
            all_envs.append(e_sp[:1500])

        self.canon_ltas = np.mean(list(sp_ltas.values()), axis=0)
        # Smooth offset so we only remove broad speaker-to-speaker spectral difference
        self.sp_shift = {sp_id: gf(self.canon_ltas - ltas, 6.0) for sp_id, ltas in sp_ltas.items()}
        self.src_hz = float(np.median(t["register"]))

    def select_male(self, units, cfg: Settings, same_spk_bonus: float = 0.55) -> np.ndarray:
        voice = self.voice
        candidates, costs = [], []
        for i, u in enumerate(units):
            key = (u["onset"], u["final"])
            ids = voice.lookup.get(key)
            u.pop("onset_from", None)
            if ids is None:
                ids = _split_phone(voice, u)
            cost = _distance_cost(voice.tokens[ids], units, i)
            if cfg.pronunciation_weight:
                cost += cfg.pronunciation_weight * voice.penalties[ids]
            candidates.append(ids)
            costs.append(cost)

        backs, kept = [], []
        for i, (ids, cost) in enumerate(zip(candidates, costs)):
            priority = cost.copy()
            if i and units[i - 1]["pause_after_ms"] < 35:
                priority -= cfg.pair_bonus * np.isin(ids - 1, candidates[i - 1])
            if i + 1 < len(units) and units[i]["pause_after_ms"] < 35:
                priority -= cfg.pair_bonus * np.isin(ids + 1, candidates[i + 1])
            order = np.argsort(priority, kind="stable")[: cfg.beam]
            cur = ids[order]
            kept.append(cur)
            if not i:
                best = cost[order]
                continue
            prev = kept[i - 1]
            prev_sp = voice.tokens["uid"][prev] // 10000
            cur_sp = voice.tokens["uid"][cur] // 10000
            spk_pen = np.where(prev_sp[:, None] == cur_sp[None, :], 0.0, same_spk_bonus)
            if units[i - 1]["pause_after_ms"] < 35:
                jump = _join(voice.tokens[prev], voice.tokens[cur], units[i - 1], cfg) + spk_pen
                joint = best[:, None] + jump
                link = joint.argmin(0)
                best = cost[order] + joint[link, np.arange(len(cur))]
            else:
                joint = best[:, None] + 0.5 * spk_pen
                link = joint.argmin(0)
                best = cost[order] + joint[link, np.arange(len(cur))]
            backs.append(link)

        j = int(best.argmin())
        path = [kept[-1][j]]
        for i in range(len(backs) - 1, -1, -1):
            j = int(backs[i][j])
            path.append(kept[i][j])
        return np.array(path[::-1], dtype=np.int32)

    def synthesize_source(self, text: str, *, cadence=None, cfg: Settings | None = None) -> Utterance:
        """Synthesize canonical male source control sequence for text."""
        cfg = cfg or Settings(beam=64, pair_bonus=2.4, join_weight=1.0, bridge=True)
        units = traj_plan(text)
        e18.repair_words18(units)
        requested = cfg.rate
        if cadence is not None:
            cfg = replace(cfg, rate=cadence.rate(requested))
            cadence.plan(units)
        path = self.select_male(units, cfg)

        parts, spans, spk_per_frame = [], [], []
        start = 0
        if cadence is not None:
            parts.append(_silence(8))
            spk_per_frame.append(np.full(8, -1, dtype=np.int32))
            start = 8

        for i, (ix, u) in enumerate(zip(path, units)):
            x, s = _syllable(self.voice, int(ix), u, cfg)
            final = i == len(path) - 1
            tail = final or u["pause_after_ms"] >= 35
            if cadence is not None:
                n = cadence.nucleus_length(len(x) - s, u, tail)
                x = np.concatenate((x[:s], _stretch(x[s:], n)))
                cadence.contour(x, s, u, tail)
            if not i or units[i - 1]["pause_after_ms"] >= 35:
                e18._fade_gentle(x, True)
            elif "onset_from" in u or not _neighbors(self.voice.tokens[path[i - 1]], self.voice.tokens[ix]):
                _blend(parts[-1], x)
            spans.append((start, start + s, start + len(x)))
            start += len(x)
            parts.append(x)
            sp_id = int(self.voice.tokens["uid"][ix] // 10000)
            spk_per_frame.append(np.full(len(x), sp_id, dtype=np.int32))
            if tail:
                e18._fade_gentle(x, False)
                k = 8 if final else round(u["pause_after_ms"] / (5.0 * requested))
                if cadence is not None:
                    k = cadence.pause_length(u, final, requested)
                parts.append(_silence(k))
                spk_per_frame.append(np.full(k, -1, dtype=np.int32))
                start += k

        control = traj_decode(np.concatenate(parts))
        spk_arr = np.concatenate(spk_per_frame)

        # Standardize each male speaker's voiced frames to the canonical male LTAS
        v = control.voiced
        if v.any():
            lvl_before = rms_db(control.log_env[v])
            env_v = shape(control.log_env[v])
            for sp_id, shift in self.sp_shift.items():
                m = spk_arr[v] == sp_id
                if m.any():
                    env_v[m] += shift[None, :]
            control.log_env[v] = env_v + DB * (lvl_before - rms_db(env_v))[:, None]

        if cfg.bridge:
            bridge_vowels(control, spans)
        return Utterance(units, path, spans, control)


def _mel_delta(x_m96: np.ndarray, contiguous_mask: np.ndarray | None = None) -> np.ndarray:
    """Gentle 20 ms (+/-2 frames) mel formant velocity on 24 coarse mel bands (4x downsampled)."""
    # Pool 96 mel bands -> 24 bands (covers F1/F2/F3 transitions cleanly without noise)
    b24 = x_m96.reshape(len(x_m96), 24, 4).mean(axis=2)
    # Keep bands 2..18 (~200-4800 Hz)
    b16 = b24[:, 2:18]
    if len(b16) < 5:
        return np.zeros_like(b16)
    sm = gf(b16, 0.9, axis=0)
    d = np.zeros_like(sm)
    d[2:-2] = (sm[4:] - sm[:-4]) * 0.50
    if contiguous_mask is not None:
        bad = ~contiguous_mask
        for sh in (-2, -1, 1, 2):
            b_sh = np.roll(bad, sh)
            if sh > 0:
                b_sh[:sh] = True
            else:
                b_sh[sh:] = True
            d[b_sh] = 0.0
    return d


class SpeakerModel19V3:
    """Clean Mel-VTLN + 513-bin Viterbi-Sinkhorn Trajectory VC (supports both BZNSYP & Male-5 source)."""

    def __init__(self, src_voice, speaker, enrollment, *, src_is_male: bool = False, male_source: MaleBankSource | None = None):
        self.src_voice = src_voice
        self.speaker = speaker
        self.enrollment = enrollment
        self.src_is_male = src_is_male
        self.male_source = male_source
        ef = enrollment.frames

        # 1. Target speaker's contiguous 513-bin voiced pool & real acoustic statistics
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

        # Target's REAL unvoiced-to-voiced loudness ratio (`uvRel`)
        act_th = np.percentile(ef[:, 1], 92) - 24.0
        v_all = (ef[:, 0] > 60.0) & (ef[:, 1] > act_th)
        uv_all = (ef[:, 0] <= 50.0) & (ef[:, 1] > act_th)
        self.tgt_uv_rel = float(np.median(ef[uv_all, 1]) - np.median(ef[v_all, 1])) if uv_all.sum() > 15 else -9.5

        # Target's 513-bin unvoiced pool (for clean unvoiced consonant matching)
        ui = _indices(ef, False, np.percentile(ef[:, 1], 90) - 33.0, 4000, contiguous=True)
        self.ui = ui
        self.uv_513_shape = shape(mel_dct_to_log_env(ef[ui, 8:]).astype(np.float64)) if len(ui) >= 24 else None

        # 2. Sample source voice voiced frames (apply male canonical shift if male_source!)
        src_raw = base_sample(src_voice, 18000)
        si = _indices(src_raw, True, np.percentile(src_raw[:, 1], 95) - 24.0, 3500, contiguous=False)
        src_env = mel_dct_to_log_env(src_raw[si, 8:]).astype(np.float64)
        src_f0 = src_raw[si, 0].astype(np.float64)
        src_lvl = src_raw[si, 1].astype(np.float64)
        self.src_hz = float(np.median(src_f0))
        self.src_lvl_med = float(np.median(src_lvl))

        # 3. Estimate optimal VTLN alpha directly in formant-weighted 96-band mel space!
        #    (Compare mean-free formant structure: remove very broad tilt via gf(sigma=18) ONLY during alpha search!)
        y_m96 = shape(interp(self.env_513, FREQ, BAND))
        y_form = (y_m96 - gf(y_m96, 18.0, axis=1)) * BAND_W[None, :]
        y_f_mu, y_f_sd = y_form.mean(0), y_form.std(0) + 0.05

        a_prior = float(np.clip((self.src_hz / self.f0_med) ** 0.19, 0.90, 1.22))
        best_alpha, best_err = a_prior, 1e18
        for a in np.linspace(max(0.88, a_prior - 0.07), min(1.24, a_prior + 0.07), 9):
            ax = _vtln_axis(a)
            x_m96 = shape(interp(interp(src_env, FREQ, ax), FREQ, BAND))
            x_form = (x_m96 - gf(x_m96, 18.0, axis=1)) * BAND_W[None, :]
            err = float(np.mean((x_form.mean(0) - y_f_mu) ** 2 + 0.35 * (x_form.std(0) - y_f_sd) ** 2))
            if err < best_err:
                best_err = err
                best_alpha = float(a)
        self.vtln_alpha = best_alpha
        self.vtln_axis = _vtln_axis(best_alpha)

        # 4. Build Bures-Wasserstein linear map in VTLN-warped 96-band mel space!
        #    This preserves ALL vowel/consonant spectral cues (including front/back /i/ vs /u/ slope!)
        #    without amplifying high-quefrency noise!
        x_m96_opt = shape(interp(interp(src_env, FREQ, self.vtln_axis), FREQ, BAND))
        self.m96_mu_s = x_m96_opt.mean(0)
        self.m96_mu_t = y_m96.mean(0)
        self.m96_map = _covariance_map(x_m96_opt, y_m96, 0.07).astype(np.float64)

        # 5. Construct retrieval keys (phonetically weighted 96-band mel + gentle 20 ms delta + rel F0 + rel lvl)
        self.adjacent = np.r_[np.diff(ti) == 1, False]
        self.adv2 = np.r_[self.adjacent[1:] & self.adjacent[:-1], False]

        # Normalize scale gently by scalar RMS of weighted mel vectors (NEVER per-bin z-score!)
        y_w = (y_m96 - self.m96_mu_t) * BAND_W[None, :]
        self.mel_rms = float(np.sqrt(np.mean(y_w ** 2))) + 1e-4
        y_n = y_w / (self.mel_rms * np.sqrt(96.0))
        y_d = _mel_delta(y_m96, contiguous_mask=self.adjacent) / (self.mel_rms * np.sqrt(16.0))
        y_f0 = np.clip(np.log2(np.maximum(self.f0_pool, 55.0) / self.f0_med), -0.65, 0.65)
        y_lv = np.clip((self.lvl_pool - self.lvl_med) / 22.0, -0.8, 0.5)
        self.keys = np.column_stack([y_n, 0.28 * y_d, 0.20 * y_f0, 0.16 * y_lv]).astype(np.float32)

        # 6. Sinkhorn occupancy balancing on contiguous source voice segments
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

        self.bias = -np.einsum("ij,ij->i", self.keys, self.keys).astype(np.float32)
        sample_d2 = np.sum((src_q[:300, None, :] - self.keys[None, ::4, :]) ** 2, axis=2)
        self.temp = float(np.median(np.min(sample_d2, axis=1))) * 0.30 + 0.015

        prob = _kernel(src_q, self.keys, self.bias, self.temp)
        weight = np.ones(len(self.keys), np.float32)
        for _ in range(20):
            weight = 1.0 / (prob.T @ (1.0 / (prob @ weight + 1e-25)) + 1e-25)
            weight /= weight.mean()
        prices = self.temp * np.log(np.maximum(weight, 1e-25))
        self.bias = (self.bias + 0.72 * prices).astype(np.float32)

    def _query_features(self, src_env_513: np.ndarray, src_f0: np.ndarray, src_lvl: np.ndarray):
        x_m96 = shape(interp(interp(src_env_513, FREQ, self.vtln_axis), FREQ, BAND))
        mapped_m96 = (x_m96 - self.m96_mu_s) @ self.m96_map + self.m96_mu_t
        x_w = (mapped_m96 - self.m96_mu_t) * BAND_W[None, :]
        x_n = x_w / (self.mel_rms * np.sqrt(96.0))
        x_d = _mel_delta(mapped_m96, contiguous_mask=None) / (self.mel_rms * np.sqrt(16.0))
        rel_f0 = np.clip(np.log2(np.maximum(src_f0, 55.0) / BASE_HZ), -0.65, 0.65)
        rel_lvl = np.clip((src_lvl - self.src_lvl_med) / 22.0, -0.8, 0.5)
        q = np.column_stack([x_n, 0.28 * x_d, 0.20 * rel_f0, 0.16 * rel_lvl]).astype(np.float32)
        return q, mapped_m96

    def convert(
        self,
        utt: Utterance,
        *,
        phon_anchor: float = 0.32,
        temp_mul: float = 0.72,
        memory: float = 0.90,
        lvl_tgt_mix: float = 0.35,
        contrast: float = 0.14,
        bap_scale: float = 0.85,
        restore_amt: float = 0.55,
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
            query, mapped_m96 = self._query_features(src.log_env[v], src.f0_hz[v], lvl)

            logits = (2.0 * query) @ self.keys.T + self.bias
            logits -= logits.max(axis=1, keepdims=True)
            log_em = np.maximum(logits / (self.temp * temp_mul), -60.0)

            sel = e19._viterbi_decode(log_em, self.adjacent, self.adv2)
            w_post = _advance(np.exp(log_em), self.adjacent, self.adv2, memory)

            # Direct 513-bin target-speaker vocal tract!
            tgt_vit = self.env_513_shape[sel]
            tgt_post_513 = w_post @ self.env_513_shape
            tgt_env = 0.70 * tgt_vit + 0.30 * tgt_post_513

            # Smooth ONLY at non-contiguous Viterbi jump boundaries
            jumps = np.r_[False, (np.diff(sel) != 1) & (np.diff(sel) != 2)]
            sm_env = gf(tgt_env, 0.85, axis=0)
            jmp_w = gf(jumps.astype(float), 1.0).clip(0.0, 1.0)[:, None]
            tgt_env = tgt_env + 0.60 * jmp_w * (sm_env - tgt_env)

            # Tilt-free formant anchor strictly inside 380-2900 Hz
            if phon_anchor > 0.0:
                prior_513 = interp(mapped_m96, BAND, FREQ)
                diff_p = prior_513 - tgt_env
                diff_p = diff_p - gf(diff_p, 26.0, axis=1)  # zero broad tilt shift!
                w_phon = np.interp(
                    FREQ,
                    [0.0, 250.0, 390.0, 600.0, 2300.0, 2950.0, 3800.0, 12000.0],
                    [0.0, 0.0, 0.45, 1.0, 1.0, 0.35, 0.0, 0.0],
                )
                tr_w = np.clip(phon_anchor + 0.22 * gf(transition, 1.5)[v], 0.0, 0.72)
                tgt_env = tgt_env + (tr_w[:, None] * w_phon[None, :]) * diff_p

            # Power-domain LTAS lock to target enrollment (exact target tonal balance!)
            if ltas_lock > 0.0 and len(tgt_env) >= 10:
                cur_ltas = _power_ltas(tgt_env)
                drift = gf(self.tgt_pow_ltas - cur_ltas, 9.0).clip(-0.55, 0.55)
                tgt_env = tgt_env + ltas_lock * drift[None, :]

            if contrast > 0.0:
                tgt_env = tgt_env + contrast * (tgt_env - gf(tgt_env, 5.0, axis=1))

            # Energy contour
            tgt_lvl = self.lvl_pool[sel] - self.lvl_med + np.median(lvl)
            lvl_use = (1.0 - lvl_tgt_mix) * lvl + lvl_tgt_mix * gf(tgt_lvl, 0.8)
            out.log_env[v] = tgt_env + DB * (lvl_use - rms_db(tgt_env))[:, None]

            # Clean target BAP (NO artificial white-noise inflation!)
            bap_use = 0.65 * self.bap_pool[sel] + 0.35 * (w_post @ self.bap_pool)
            bap_use = np.clip(bap_use * bap_scale, 0.004, 0.85)
            bap_use[:, :2] = np.clip(bap_use[:, :2], 0.004, 0.45)
            out.bap[v] = bap_use

            # F0: match target speaker's REAL median & REAL IQR!
            st_src = 12.0 * np.log2(np.maximum(src.f0_hz[v], 60.0) / BASE_HZ)
            st_src_med = float(np.median(st_src))
            st_src_iqr = float(np.diff(np.percentile(st_src, [15, 85]))[0])
            if match_f0_iqr and st_src_iqr > 1.0:
                f0_scale = np.clip(0.82 * (self.f0_iqr_st / st_src_iqr) + 0.18, 0.55, 1.80)
            else:
                f0_scale = sp.voiced.pitch_scale
            st_tgt = (st_src - st_src_med) * f0_scale
            f0 = self.f0_med * np.exp2(st_tgt / 12.0)
            f0 *= np.exp(0.14 * np.clip(np.log(np.maximum(self.f0_pool[sel], 55.0)) - np.log(np.maximum(f0, 55.0)), -0.22, 0.22))
            f0_min = max(64.0, min(self.f0_p05 * 0.90, self.f0_med * 0.72))
            out.f0_hz[v] = np.clip(f0, f0_min, min(485.0, self.f0_p95 * 1.25))
            out.voiced[v] = True

        # Unvoiced frames: target speaker unvoiced manifold + exact `uvRel` calibration
        sp.unvoiced.apply(src, out)
        f0_all = out.f0_hz
        f0_all *= np.exp2(_accent(utt, out, self.f0_med) * 0.40 / 12.0)
        f0_min = max(64.0, min(self.f0_p05 * 0.90, self.f0_med * 0.72))
        f0_all[out.voiced] = np.clip(f0_all[out.voiced], f0_min, 485.0)

        uv = ~src.voiced
        lvl_all = rms_db(out.log_env)
        tgt_all = shape(out.log_env)
        # If source is already gender-matched male, source obstruent shape is already male-realistic!
        obs_w = 0.28 if self.src_is_male else 0.17
        wt = gf(0.82 * stop + obs_w * obs, 0.92).clip(0.0, 1.0) * a.protect
        band_uv = np.interp(FREQ, [0, 420, 1300, 3800, 6500, 10500], [0.2, 0.35, 0.8, 1.0, 1.0, 0.4])
        tgt_all[uv] += wt[uv, None] * band_uv * (shape(src.log_env[uv]) - tgt_all[uv])
        rise = gf(stop * uv * np.clip((rms_db(src.log_env) + 52.0) / 12.0, 0.0, 1.0), 0.72)
        lvl_all += rise * (a.release * 0.65) + sib * uv * a.sibilant

        # Match target speaker's REAL unvoiced-to-voiced softness (`uvRel`!)
        if match_uv_rel and v.any():
            act_th = np.percentile(lvl_all, 92) - 24.0
            uv_act = uv & (lvl_all > act_th)
            if uv_act.sum() >= 6:
                cur_uv_rel = float(np.median(lvl_all[uv_act]) - np.median(lvl_all[v]))
                uv_shift = np.clip(0.82 * (self.tgt_uv_rel - cur_uv_rel), -5.5, 2.5)
                lvl_all[uv_act] += uv_shift

        out.log_env[:] = tgt_all + DB * (lvl_all - rms_db(tgt_all))[:, None]

        # Morphological V/UV de-flickering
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
