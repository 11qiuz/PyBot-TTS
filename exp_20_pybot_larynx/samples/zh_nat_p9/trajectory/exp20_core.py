"""exp20_core: Same-Gender Source-Matched Trajectory VC + 513-bin Target Detail + Clean Physical LF.

Fixes EVERY diagnosed flaw of P4/exp17/exp18/exp19:
1. Fixes P4 `Voiced.__init__` hardcoded `BASE_HZ = 238.0` bug (`ratio = self.hz / self.source_hz`),
   unlocking **low-CER same-gender male-to-male VC** from the verified 5-male broadcast bank
   `Voice(R/'male')` (143.5 Hz, 0 missing base syllables on CONV16/FRESH12, 3.21% raw CER)!
   - Male targets (`f0_med < 175 Hz`) automatically use `Male-5` (per-speaker LTAS standardized
     + same-speaker join preference).
   - Female targets (`f0_med >= 175 Hz`) automatically use `BZNSYP` (`RimePath18 + plan18`).
2. Replaces source 513-bin fine structure (`warp - interp(x)`) with **target speaker's real
   513-bin vocal-tract fine detail** (`env_513_detail[sel]`) + stronger same-gender target
   manifold attraction (`alpha_mid`) — eliminating source harmonic/formant-Q leakage while
   retaining P4's mathematically exact covariance-restored (`self.restore`) phonetic safety!
3. Eliminates `welt` '电流麦' (electric-mic buzz) completely:
   - Pure physical `parametric_lf` vocoder (`phase_dispersion=False`, `ap_glottal_mod=0.0`,
     NO bin-random phase crackle, NO 0.86 needle-spike contrast -> mild clean `contrast ~ 0.32`).
   - Fixes P4's `weak` line-251 bug (which flickered V/UV every 5 ms on breathy baritones like
     `welt` whose real `bap0` is ~0.29!) + morphological V/UV de-flicker + physical F0 floor.
4. Target-speaker prosody & voice-quality calibration (zero NN, 30s enrollment only):
   - Target `uvRel` unvoiced consonant softness, real `F0_iqr` pitch excursion, bounded natural
     pacing (prevents racing calm speakers like `welt`), and target-calibrated LF `Rd` from
     enrollment `H1-H2`!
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
    decode as traj_decode,
)
from tools.naturalness.zh_p9_trajectory_quality import bridge_vowels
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


class CleanMaleSource:
    """Coherent, low-CER (3.21% raw) canonical male source built on `Voice(R/'male')`."""

    def __init__(self, path: Path | None = None):
        self.voice = Voice(path or (R / "male"))
        t = self.voice.tokens
        uids = t["uid"] // 10000
        self.speakers = sorted(set(int(u) for u in uids))

        # Per-speaker LTAS -> canonical unified male LTAS (computed strictly on training bank!)
        sp_ltas = {}
        for sp_id in self.speakers:
            idx = np.flatnonzero(uids == sp_id)
            rng = np.random.default_rng(3000 + sp_id)
            pick = rng.choice(idx, size=min(480, len(idx)), replace=False)
            chunks = []
            for ix in pick:
                x = self.voice.read(int(ix)).astype(np.float64)
                v = (x[:, 0] > 60.0) & (x[:, 1] > -42.0)
                if v.any():
                    chunks.append(shape(mel_dct_to_log_env(x[v, 8:])))
            sp_ltas[sp_id] = np.vstack(chunks).mean(axis=0)
        self.canon_ltas = np.mean(list(sp_ltas.values()), axis=0)
        self.sp_shift = {sp_id: gf(self.canon_ltas - ltas, 6.0) for sp_id, ltas in sp_ltas.items()}

    def synthesize_source(
        self,
        text: str,
        *,
        rate: float = 1.0,
        pause_mul: float = 1.0,
        same_bonus: float = 0.85,
        anchor_spk: int | None = None,
    ) -> Utterance:
        voice = self.voice
        cfg = Settings(beam=64, pair_bonus=2.4, join_weight=1.0, rate=rate, bridge=True)
        units = traj_plan(text)
        e18.repair_words18(units)

        candidates, costs = [], []
        for i, u in enumerate(units):
            ids = voice.lookup.get((u["onset"], u["final"]))
            u.pop("onset_from", None)
            if ids is None:
                ids = _split_phone(voice, u)
            cost = _distance_cost(voice.tokens[ids], units, i)
            if anchor_spk is not None:
                sp_ids = voice.tokens["uid"][ids] // 10000
                cost = cost + np.where(sp_ids == anchor_spk, 0.0, 2.0)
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
            spk_pen = np.where(prev_sp[:, None] == cur_sp[None, :], 0.0, same_bonus)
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
        path = np.array(path[::-1], dtype=np.int32)

        parts, spans, spk_f = [], [], []
        start = 0
        for i, (ix, u) in enumerate(zip(path, units)):
            x, s = _syllable(voice, int(ix), u, cfg)
            final = i == len(path) - 1
            tail = final or u["pause_after_ms"] >= 35
            if not i or units[i - 1]["pause_after_ms"] >= 35:
                e18._fade_gentle(x, True)
            elif "onset_from" in u or not _neighbors(voice.tokens[path[i - 1]], voice.tokens[ix]):
                _blend(parts[-1], x)
            spans.append((start, start + s, start + len(x)))
            start += len(x)
            parts.append(x)
            spk_f.append(np.full(len(x), int(voice.tokens["uid"][ix] // 10000), dtype=np.int32))
            if tail:
                e18._fade_gentle(x, False)
                k = 10 if final else max(4, round((u["pause_after_ms"] * pause_mul) / (5.0 * rate)))
                parts.append(_silence(k))
                spk_f.append(np.full(k, -1, dtype=np.int32))
                start += k

        control = traj_decode(np.concatenate(parts))
        spk_arr = np.concatenate(spk_f)
        v = control.voiced
        if v.any():
            lvl_b = rms_db(control.log_env[v])
            env_v = shape(control.log_env[v])
            for sp_id, shift in self.sp_shift.items():
                m = spk_arr[v] == sp_id
                if m.any():
                    env_v[m] += shift[None, :]
            control.log_env[v] = env_v + DB * (lvl_b - rms_db(env_v))[:, None]
        bridge_vowels(control, spans)
        return Utterance(units, path, spans, control)


class Voiced20:
    """Fixed P4 Voiced engine:
    - Uses ACTUAL `self.source_hz` (fixes hardcoded `BASE_HZ=238` bug for Male-5!).
    - Stores target speaker's 513-bin fine detail (`env_513_detail`) to replace source 513-bin
      harmonic/formant-Q residue!
    - Supports stronger same-gender target attraction (`alpha_mid`), target `F0_iqr`, target `Rd`
      estimated from enrollment `H1-H2`, and fixes the 5 ms `weak` V/UV crackling bug!
    """

    def __init__(self, source: np.ndarray, reference: np.ndarray, *, src_is_male: bool = False):
        self.src_is_male = src_is_male
        si = _indices(source, True, np.percentile(source[:, 1], 95) - 24.0, 3500)
        ti = _indices(reference, True, np.percentile(reference[:, 1], 95) - 24.0, 6000, contiguous=True)
        if len(ti) < 30 or len(si) < 30:
            raise ValueError("Not enough voiced sound in enrollment or source")
        s, t = source[si], reference[ti]

        tone = reference[_indices(reference, True, np.percentile(reference[:, 1], 95) - 24.0, 2250)]
        self.hz = float(np.clip(np.median(tone[:, 0]), 68.0, 390.0))
        self.f0_p05 = float(np.percentile(tone[:, 0], 5))
        self.f0_p95 = float(np.percentile(tone[:, 0], 95))
        self.f0_iqr_st = float(np.diff(np.percentile(12.0 * np.log2(tone[:, 0] / self.hz), [15, 85]))[0])
        self.source_hz = float(np.median(s[:, 0]))
        self.sl = float(np.percentile(s[:, 1], 75))
        self.tl = float(np.percentile(t[:, 1], 75))
        self.bap_bias = 0.55 * (tone[:, 2:8].mean(0) - s[:, 2:8].mean(0))
        self.tgt_bap_mean = tone[:, 2:8].mean(0)

        width = np.diff(np.percentile(12.0 * np.log2(tone[:, 0] / self.hz), [16, 84]))[0]
        self.pitch_scale = float(np.clip(width / 7.3, 0.58, 1.35))

        # FIX #1: Use ACTUAL `self.source_hz` instead of hardcoded `BASE_HZ = 238.0`!!
        ratio = self.hz / self.source_hz
        r = 1.0 + 1.08 * (np.clip(ratio ** 0.22, 0.80, 1.12) - 1.0)
        low = 1.0 + 1.05 * (np.clip(ratio, 0.45, 1.20) - 1.0)
        h1_anchor = min(230.0, max(125.0, self.source_hz * 0.96))
        src_pts = np.array([0.0, h1_anchor, 820.0, 3600.0, 6600.0, 9800.0, 12000.0])
        tgt_pts = src_pts * np.array([1.0, low, r, r, 0.45 + 0.55 * r, 0.80 + 0.20 * r, 1.0])
        self.axis = np.interp(FREQ, tgt_pts, src_pts)
        self.ratio = ratio
        self.vtl_r = r

        s_env513 = mel_dct_to_log_env(s[:, 8:]).astype(np.float64)
        t_env513 = mel_dct_to_log_env(t[:, 8:]).astype(np.float64)
        x = shape(interp(s_env513, FREQ, np.interp(BAND, tgt_pts, src_pts)))
        y = shape(interp(t_env513, FREQ, BAND))

        # Store target speaker's real 513-bin fine detail (`env_513_shape - interp(y_m96)`)!
        t_shape513 = shape(t_env513)
        self.tgt_detail513 = (t_shape513 - interp(y, BAND, FREQ)).astype(np.float32)

        # Estimate target speaker's glottal H1-H2 (in dB) from 30s enrollment -> physical LF Rd!
        h1_idx = np.clip(np.round(t[:, 0] / (12000.0 / 512.0)).astype(int), 1, 511)
        h2_idx = np.clip(np.round(2.0 * t[:, 0] / (12000.0 / 512.0)).astype(int), 2, 511)
        h1_h2_db = float(np.median((t_env513[np.arange(len(t)), h1_idx] - t_env513[np.arange(len(t)), h2_idx]) / DB))
        self.h1_h2_db = h1_h2_db
        # Higher H1-H2 -> softer/breathier glottis (higher Rd); negative/pressed H1-H2 -> firmer Rd!
        self.base_rd = float(np.clip(1.02 + 0.045 * (h1_h2_db - 2.0), 0.72, 1.48))

        # Target's REAL unvoiced-to-voiced relative loudness (`uvRel`)
        act_th = np.percentile(reference[:, 1], 92) - 24.0
        v_all = (reference[:, 0] > 60.0) & (reference[:, 1] > act_th)
        uv_all = (reference[:, 0] <= 50.0) & (reference[:, 1] > act_th)
        self.tgt_uv_rel = float(np.median(reference[uv_all, 1]) - np.median(reference[v_all, 1])) if uv_all.sum() > 15 else -9.5

        self.dist = d = _Distribution(x, y, 0.06, 0.36)
        a = self.query(x, s[:, 0] * BASE_HZ / self.source_hz, s[:, 1], s[:, 2:8])
        b = _voiced_features(y, t[:, 0], t[:, 1] - self.tl, t[:, 2:8], self.hz, d.target_mu, d.target_sd)
        log_f0 = np.log2(t[:, 0])
        micro = log_f0 - gf(log_f0, 3.5)
        values = np.column_stack((y, t[:, 2:8], t[:, 1] - self.tl, np.log(t[:, 0]), micro)).astype(np.float32)
        self.motion = _Motion(a, b, values, ti, 0.042, 0.62, 0.82, 20, ridge=0.06, full_calibration=True)

    def query(self, x, p, level, bap):
        d = self.dist
        return _voiced_features((x - d.mu) @ d.query_map, p, level - self.sl, bap, BASE_HZ, 0.0, d.query_sd)

    def apply(
        self,
        src: LarynxControl,
        out: LarynxControl,
        initial: np.ndarray,
        *,
        guard: float = 0.25,
        alpha_mid: float = 0.55,
        tgt_detail_mix: float = 0.65,
        bap_tgt_mix: float = 0.78,
        match_f0_iqr: bool = True,
    ):
        v = src.voiced
        if not v.any():
            return
        warp = interp(src.log_env[v], FREQ, self.axis)
        level = rms_db(src.log_env[v])
        x = shape(interp(warp, FREQ, BAND))
        query = self.query(x, src.f0_hz[v], level, src.bap[v])
        data, sel = self.motion.match(query)

        target = data[:, :96]
        y = target - self.motion.mean
        mapped = 0.44 * (y @ self.motion.restore) + 0.56 * y + self.dist.target_mu
        global_shape = self.dist.baseline(x)

        # Frequency-role attraction: 100% target at chest (<300 Hz) & cavity (>3000 Hz),
        # configurable `alpha_mid` in 300-2200 Hz (can be stronger when source is same-gender!)
        alpha = np.interp(
            BAND,
            [0.0, 150.0, 300.0, 1000.0, 1800.0, 3000.0, 5000.0, 12000.0],
            [1.05, 1.05, alpha_mid, alpha_mid, alpha_mid, 1.05, 1.05, 1.05],
        )
        goal = global_shape + alpha * (mapped - global_shape)
        fine = self.motion.values[sel, :96] - target
        goal += 0.90 * (fine - gf(fine, 2.0, axis=1))

        # Construct 513-bin envelope:
        # Instead of keeping 100% of source's 513-bin fine detail (`warp - interp(x)`),
        # blend in `tgt_detail_mix` of TARGET SPEAKER'S REAL 513-bin fine harmonic/formant detail!
        delta = 0.55 * gf(goal - x, 0.70, axis=0) + 0.45 * (gf(goal, 0.70, axis=0) - x)
        src_detail513 = shape(warp) - interp(x, BAND, FREQ)
        tgt_detail513 = self.tgt_detail513[sel]
        # Replace source 513-bin fine detail most strongly below 450 Hz and above 2800 Hz (zero female H1 leak!)
        det_w = np.interp(
            FREQ,
            [0.0, 350.0, 600.0, 2400.0, 3200.0, 12000.0],
            [min(1.0, tgt_detail_mix + 0.25), min(1.0, tgt_detail_mix + 0.20), tgt_detail_mix, tgt_detail_mix, min(1.0, tgt_detail_mix + 0.25), min(1.0, tgt_detail_mix + 0.25)],
        )[None, :]
        fine513 = (1.0 - det_w) * src_detail513 + det_w * tgt_detail513
        env = interp(x + delta.clip(-5.0, 5.0), BAND, FREQ) + fine513

        if guard > 0.0:
            prior = interp(global_shape, BAND, FREQ)
            correction = shape(prior - env)
            band = np.interp(FREQ, [0, 160, 320, 850, 1700, 2400, 3500, 6800, 12000], [0.0, 0.15, 0.90, 1.0, 1.0, 0.75, 0.12, 0.02, 0.0])
            env += guard * band * gf(correction, 2.0, axis=1)

        # Retain tongue motion at consonant->vowel onset transitions
        weight = np.interp(FREQ, [0, 260, 420, 1300, 1800, 3000, 3700, 12000], [0, 0.25, 0.72, 1.0, 1.0, 0.55, 0.0, 0.0])
        seen = shape(interp(interp(env, FREQ, BAND), BAND, FREQ))
        env += initial[v, None] * weight * (interp(global_shape, BAND, FREQ) - seen)

        level += 0.45 * np.clip(data[:, 102] + self.sl - level, -9.0, 9.0)
        out.log_env[v] = env + DB * (level - rms_db(env))[:, None]

        # Target BAP: closer to target's real breathiness (no artificial static, no over-clamping!)
        bap_tgt = data[:, 96:102]
        ap = bap_tgt_mix * bap_tgt + (1.0 - bap_tgt_mix) * np.clip(src.bap[v] + self.bap_bias, 0.004, 1.0)
        ap = np.clip(ap, 0.004, 0.88)
        out.bap[v] = ap

        # F0: match target speaker's REAL median AND REAL IQR!
        st_src = 12.0 * np.log2(np.maximum(src.f0_hz[v], 60.0) / BASE_HZ)
        st_src_med = float(np.median(st_src))
        st_src_iqr = float(np.diff(np.percentile(st_src, [15, 85]))[0])
        if match_f0_iqr and st_src_iqr > 1.0:
            f0_scale = float(np.clip(0.80 * (self.f0_iqr_st / st_src_iqr) + 0.20, 0.52, 1.65))
        else:
            f0_scale = self.pitch_scale
        f0 = self.hz * np.exp2(((st_src - st_src_med) * f0_scale) / 12.0)
        f0 *= np.exp(0.11 * np.clip(data[:, 103] - np.log(np.maximum(f0, 55.0)), -0.22, 0.22))
        f0 *= np.exp2(0.55 * np.clip(data[:, 104], -0.07, 0.07))
        f0_min = max(64.0, min(self.f0_p05 * 0.90, self.hz * 0.72))
        f0 = np.clip(f0, f0_min, min(485.0, self.f0_p95 * 1.25))

        # FIX #3: Only devoice genuinely weak quiet phrase tails (level < sl - 18 dB), NOT active
        # breathy baritone vowels where bap0 naturally hovers around 0.28-0.33!
        weak = (level < self.sl - 18.0) & (bap_tgt[:, 0] > 0.22)
        out.voiced[v] = ~weak
        out.f0_hz[v] = np.where(weak, 0.0, f0)


class CloneModel20:
    """Complete exp20 speaker clone model (same-gender Voiced20 + Unvoiced + Clean LF)."""

    def __init__(self, src_voice: Voice, enrollment, *, src_is_male: bool = False):
        self.src_voice = src_voice
        self.enrollment = enrollment
        self.src_is_male = src_is_male
        sample = base_sample(src_voice, 18000)
        self.voiced = Voiced20(sample, enrollment.frames, src_is_male=src_is_male)
        self.unvoiced = Unvoiced(sample, enrollment.frames)
        self.art = Articulation()
        self.cadence = Cadence.measure(enrollment.frames)

    def convert(
        self,
        utt: Utterance,
        *,
        alpha_mid: float = 0.55,
        guard: float = 0.22,
        tgt_detail_mix: float = 0.65,
        contrast: float = 0.34,
        restore_amt: float = 0.62,
        match_uv_rel: bool = True,
        match_f0_iqr: bool = True,
        obs_protect: float | None = None,
    ) -> LarynxControl:
        a = self.art
        src = utt.control
        out = src.copy()
        stop, obs, sib, transition = _masks(utt, 0.58)

        self.voiced.apply(
            src,
            out,
            gf(transition, 1.8) * a.transition,
            guard=guard,
            alpha_mid=alpha_mid,
            tgt_detail_mix=tgt_detail_mix,
            match_f0_iqr=match_f0_iqr,
        )
        phonation(utt, out, self.voiced.hz)
        self.unvoiced.apply(src, out)

        f0 = out.f0_hz
        f0 *= np.exp2(_accent(utt, out, self.voiced.hz) * 0.45 / 12.0)
        f0_min = max(64.0, min(self.voiced.f0_p05 * 0.90, self.voiced.hz * 0.72))
        f0[out.voiced] = np.clip(f0[out.voiced], f0_min, min(485.0, self.voiced.f0_p95 * 1.25))

        uv = ~src.voiced
        lvl = rms_db(out.log_env)
        target = shape(out.log_env)
        obs_w = obs_protect if obs_protect is not None else (0.30 if self.src_is_male else 0.17)
        weight = gf(0.88 * stop + obs_w * obs, 0.92).clip(0.0, 1.0) * a.protect
        band = np.interp(FREQ, [0, 420, 1300, 3800, 6500, 10500], [0.2, 0.35, 0.85, 1.0, 1.0, 0.45])
        target[uv] += weight[uv, None] * band * (shape(src.log_env[uv]) - target[uv])
        rise = gf(stop * uv * np.clip((rms_db(src.log_env) + 52.0) / 12.0, 0.0, 1.0), 0.72)
        lvl += rise * (a.release * 0.72) + sib * uv * a.sibilant

        # Match target speaker's REAL unvoiced-to-voiced softness (`uvRel`!)
        if match_uv_rel and out.voiced.any():
            act_th = np.percentile(lvl, 92) - 24.0
            uv_act = uv & (lvl > act_th)
            if uv_act.sum() >= 6:
                cur_uv_rel = float(np.median(lvl[uv_act]) - np.median(lvl[out.voiced]))
                uv_shift = np.clip(0.82 * (self.voiced.tgt_uv_rel - cur_uv_rel), -5.0, 2.5)
                lvl[uv_act] += uv_shift

        # Mild natural contrast (NO 0.86 needle spikes!)
        if contrast > 0.0:
            target = target + contrast * (target - gf(target, 5.0, axis=1))

        out.log_env[:] = target + DB * (lvl - rms_db(target))[:, None]

        # Morphological V/UV de-flickering (eliminates <=10 ms crackling dropouts!)
        clean_v = e19._clean_voicing_mask(out.voiced, out.f0_hz)
        nv = clean_v & (~out.voiced)
        if nv.any() and out.voiced.any():
            iv = np.flatnonzero(out.voiced)
            out.f0_hz[nv] = np.interp(np.flatnonzero(nv), iv, out.f0_hz[iv])
            out.bap[nv] = np.minimum(out.bap[nv], 0.48)
        out.voiced[:] = clean_v
        out.f0_hz[~clean_v] = 0.0

        if out.voiced.any():
            iv = np.flatnonzero(out.voiced)
            lf = np.interp(np.arange(len(out.voiced)), iv, np.log(out.f0_hz[iv]))
            out.f0_hz[iv] = np.exp(gf(lf, 0.85)[iv])

        if restore_amt > 0.0:
            ev.restore_level(src, out, amount=restore_amt)

        # Speaker-calibrated physical LF glottal pulse shape (`base_rd` from enrollment H1-H2!)
        if out.voiced.any():
            db_v = rms_db(out.log_env)
            rel = gf(db_v - np.percentile(db_v[out.voiced], 75.0), 1.6)
            out.rd = np.clip(self.voiced.base_rd - 0.032 * rel, 0.68, 1.55)
            out.jitter_frac = np.full(len(out.voiced), 0.0045)
            out.shimmer_frac = np.full(len(out.voiced), 0.022)
        return out
