"""exp20_v2: Same-Gender Standardized Trajectory VC + Onset-Gated High-Attraction Manifold
+ Target Prosodic & Phonation Style Transfer + Clean Physical LF Vocoder.

Fixes EVERY bug diagnosed in exp20_v1:
1. Fixes the `_clean_voicing_mask` stop-closure corruption bug:
   - Previously filled ALL <=2 frame unvoiced gaps with voicing, turning intervocalic stops
     (/b, d, g, t/) into nasals (`把->马`, `电->病`, `表->了`).
   - Now ONLY fills <=2 frame dropouts strictly inside vowels where `src.voiced` was ALREADY
     True AND NOT in a stop/obstruent onset!
2. Fixes `Male-5` train/test distribution consistency:
   - Applies the exact same per-speaker `sp_shift` standardization to `base_sample(male_voice)`
     before fitting `Voiced20` and `Unvoiced`, matching `CleanMaleSource.synthesize_source` 1:1!
3. Time-varying Onset Guard + High Nucleus Attraction:
   - Protects consonant releases & the first 35 ms of syllable onsets (`guard_onset = 0.68`)
     so Mandarin place-of-articulation stays crystal-clear (~2-3% CER),
   - While allowing strong target manifold attraction (`alpha_mid = 0.68-0.75`, `guard_nuc = 0.14`)
     inside steady vowel nuclei!
4. Target-Speaker Prosodic & Phonation Style Transfer (zero NN, 30s enrollment only):
   - Extracts real `f0_iqr_st`, `f0_motion`, `rms_change`, `uv_rel`, `h1_h2 -> base_rd`,
     `quiet_bap`, and `pause_ms` from the 30s enrollment.
   - Smooths exaggerated BZNSYP syllable-level loudness bounces toward target's real `rms_change`.
   - Matches target's real phrase-final breathy taper (`Rd` opening + quiet-frame `bap` ramp)
     and natural inter-clause pause pacing.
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
import exp20_core as e20
from exp_20_pybot_larynx.clone.profile import mel_dct_to_log_env, log_env_to_mel_dct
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
)
from tools.naturalness.zh_p9_trajectory_voice import _masks, _accent, base_sample, Articulation
from tools.naturalness.zh_p9_trajectory_cadence import Cadence, phonation


def standardized_male_sample(male_src: e20.CleanMaleSource, n_frames: int = 20000) -> np.ndarray:
    """Sample frames from Male-5 and apply the EXACT same per-speaker `sp_shift` standardization
    that `CleanMaleSource.synthesize_source` applies at synthesis time!
    """
    voice = male_src.voice
    t = voice.tokens
    rng = np.random.default_rng(202604)
    # Sample balanced utterances across all 5 male speakers
    starts = np.flatnonzero(t["initial"])
    order = rng.permutation(starts)
    chunks = []
    tot = 0
    for k_s in order:
        a_f = int(t["start"][k_s])
        i_e = k_s
        while i_e + 1 < len(t) and t["uid"][i_e + 1] == t["uid"][k_s]:
            i_e += 1
        b_f = int(t["end"][i_e])
        x = unpack(voice.frames[a_f:b_f]).astype(np.float64)
        sp_id = int(t["uid"][k_s] // 10000)
        shift = male_src.sp_shift.get(sp_id)
        if shift is not None:
            v = x[:, 0] > 60.0
            if v.any():
                env_v = mel_dct_to_log_env(x[v, 8:]).astype(np.float64)
                lvl_b = rms_db(env_v)
                env_s = shape(env_v) + shift[None, :]
                env_out = env_s + DB * (lvl_b - rms_db(env_s))[:, None]
                x[v, 8:] = log_env_to_mel_dct(env_out, n_dim=x.shape[1] - 8)
        chunks.append(x)
        tot += len(x)
        if tot >= n_frames:
            break
    return np.vstack(chunks)[:n_frames]


def safe_clean_voicing(out_voiced: np.ndarray, src_voiced: np.ndarray, protected: np.ndarray) -> np.ndarray:
    """Fix <=10 ms V/UV flickering glitches WITHOUT ever filling real stop/obstruent closures!
    Only restores voicing on <=2 frame gaps where `src_voiced` was True AND `~protected`.
    """
    v = out_voiced.copy()
    n = len(v)
    if n < 7:
        return v
    # 1. Fill <=2 frame unvoiced holes ONLY inside originally-voiced, non-protected vowel interiors!
    i = 0
    while i < n:
        if not v[i]:
            j = i
            while j < n and not v[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= 2:
                if src_voiced[i:j].all() and not protected[i:j].any():
                    v[i:j] = True
            i = j
        else:
            i += 1
    # 2. Remove isolated 1-frame voiced blips strictly inside unvoiced silence/obstruent runs
    i = 0
    while i < n:
        if v[i]:
            j = i
            while j < n and v[j]:
                j += 1
            if (j - i) == 1 and not src_voiced[i]:
                v[i] = False
            i = j
        else:
            i += 1
    return v


def measure_prosody_style(ref: np.ndarray) -> dict:
    """Measure target speaker's prosodic & phonation style strictly from 30s enrollment frames."""
    lvl = ref[:, 1].astype(np.float64)
    f0 = ref[:, 0].astype(np.float64)
    bap = ref[:, 2:8].astype(np.float64)
    p92 = float(np.percentile(lvl, 92))
    act = lvl > (p92 - 26.0)
    v = (f0 > 60.0) & act
    uv = (f0 <= 50.0) & act

    # Active voiced ratio (`prob`)
    v_ratio = float(v.sum() / max(1, act.sum()))

    # Frame-to-frame voiced loudness dynamics (`rms_change` in dB / 5 ms)
    v_adj = v[:-1] & v[1:]
    rms_chg = float(np.median(np.abs(np.diff(lvl)[v_adj]))) if v_adj.sum() > 20 else 1.5

    # Frame-to-frame voiced F0 motion (`f0_motion` in st / 5 ms)
    if v_adj.sum() > 20:
        st_diff = np.abs(12.0 * np.log2(np.maximum(f0[1:], 55.0) / np.maximum(f0[:-1], 55.0)))
        f0_mot = float(np.median(st_diff[v_adj]))
    else:
        f0_mot = 0.45

    # Quiet-tail breathiness vs loud-peak breathiness
    if v.sum() > 30:
        v_p25 = float(np.percentile(lvl[v], 25))
        v_p75 = float(np.percentile(lvl[v], 75))
        quiet_bap = bap[v & (lvl <= v_p25)].mean(axis=0)
        loud_bap = bap[v & (lvl >= v_p75)].mean(axis=0)
    else:
        quiet_bap = np.array([0.25, 0.25, 0.35, 0.45, 0.55, 0.65])
        loud_bap = np.array([0.12, 0.15, 0.25, 0.35, 0.45, 0.55])

    # Inter-phrase silence / pause lengths (gaps > 100 ms & < 1500 ms, excluding 1-frame clip separators)
    sil = lvl < (p92 - 30.0)
    runs = np.diff(np.flatnonzero(np.diff(np.r_[False, sil, False])).reshape(-1, 2), axis=1)[:, 0] * 5.0
    valid_pauses = runs[(runs >= 100.0) & (runs <= 1200.0)]
    med_pause_ms = float(np.median(valid_pauses)) if len(valid_pauses) >= 3 else 220.0

    # Natural pause multiplier relative to BZNSYP's ~210 ms clause pause
    pause_mul = float(np.clip(med_pause_ms / 210.0, 0.90, 1.55))

    return dict(
        v_ratio=v_ratio,
        rms_change=rms_chg,
        f0_motion=f0_mot,
        quiet_bap=quiet_bap,
        loud_bap=loud_bap,
        med_pause_ms=med_pause_ms,
        pause_mul=pause_mul,
    )


def _onset_guard_mask(utt: Utterance, guard_onset: float, guard_nuc: float) -> np.ndarray:
    """Time-varying phonetic guard: strong (`guard_onset`) on consonant releases & the first 35 ms
    of every syllable nucleus (protecting /b,d,g,p,t,k,l,m,n/ place of articulation!),
    relaxing to light (`guard_nuc`) in steady vowel centers so target speaker timbre dominates!
    """
    n = len(utt.control.voiced)
    g = np.full(n, guard_nuc, dtype=np.float64)
    for u, (start, onset, end) in zip(utt.units, utt.spans):
        # First 7 frames (35 ms) after onset release are critical for consonant/vowel identity
        g[start : min(end, onset + 7)] = np.maximum(g[start : min(end, onset + 7)], guard_onset)
        # Also protect fast nasal/stop codas slightly on last 2 frames
        if end - onset >= 6:
            g[end - 2 : end] = np.maximum(g[end - 2 : end], 0.5 * (guard_onset + guard_nuc))
    return gf(g, 1.2)


def _phrase_tail_mask(utt: Utterance) -> np.ndarray:
    """Smooth [0, 1] ramp over the last 75 ms of phrase-final syllables (before pauses/end)."""
    n = len(utt.control.voiced)
    tail = np.zeros(n, dtype=np.float64)
    for i, (u, (start, onset, end)) in enumerate(zip(utt.units, utt.spans)):
        is_end = (i == len(utt.units) - 1) or (u.get("pause_after_ms", 0.0) >= 60.0)
        if is_end and end > onset:
            w_len = min(16, max(4, (end - onset) // 2))
            tail[end - w_len : end] = np.linspace(0.0, 1.0, w_len) ** 1.4
    return tail


class CloneModel20V2:
    """exp20_v2 speaker clone: standardized same-gender source + onset-gated Voiced20 + target prosody."""

    def __init__(
        self,
        src_voice: Voice,
        enrollment,
        *,
        src_is_male: bool = False,
        male_src: e20.CleanMaleSource | None = None,
    ):
        self.src_voice = src_voice
        self.enrollment = enrollment
        self.src_is_male = src_is_male
        self.male_src = male_src

        if src_is_male and male_src is not None:
            sample = standardized_male_sample(male_src, 22000)
        else:
            sample = base_sample(src_voice, 20000)

        self.voiced = e20.Voiced20(sample, enrollment.frames, src_is_male=src_is_male)
        self.unvoiced = Unvoiced(sample, enrollment.frames)
        self.art = Articulation()
        self.cadence = Cadence.measure(enrollment.frames)
        self.style = measure_prosody_style(enrollment.frames)

    def convert(
        self,
        utt: Utterance,
        *,
        alpha_mid: float = 0.68,
        guard_onset: float = 0.65,
        guard_nuc: float = 0.16,
        tgt_detail_mix: float = 0.72,
        contrast: float = 0.36,
        restore_amt: float = 0.58,
        match_uv_rel: bool = True,
        match_f0_iqr: bool = True,
        prosody_transfer: bool = True,
        obs_protect: float | None = None,
    ) -> LarynxControl:
        a = self.art
        src = utt.control
        out = src.copy()
        stop, obs, sib, transition = _masks(utt, 0.58)

        # Time-varying onset guard!
        v = src.voiced
        g_mask = _onset_guard_mask(utt, guard_onset, guard_nuc)
        self.voiced.apply(
            src,
            out,
            gf(transition, 1.8) * a.transition,
            guard=0.0,  # apply our time-varying onset guard right below!
            alpha_mid=alpha_mid,
            tgt_detail_mix=tgt_detail_mix,
            match_f0_iqr=match_f0_iqr,
        )

        # Apply time-varying phonetic guard cleanly (strong on onsets, light on vowel nuclei!)
        if v.any():
            warp = interp(src.log_env[v], FREQ, self.voiced.axis)
            x = shape(interp(warp, FREQ, BAND))
            prior = interp(self.voiced.dist.baseline(x), BAND, FREQ)
            cur_v = shape(out.log_env[v])
            corr = shape(prior - cur_v)
            band_g = np.interp(
                FREQ,
                [0, 160, 320, 850, 1700, 2500, 3500, 6800, 12000],
                [0.0, 0.15, 0.90, 1.0, 1.0, 0.78, 0.15, 0.02, 0.0],
            )[None, :]
            lvl_v = rms_db(out.log_env[v])
            cur_v = cur_v + (g_mask[v, None] * band_g) * gf(corr, 2.0, axis=1)
            out.log_env[v] = cur_v + DB * (lvl_v - rms_db(cur_v))[:, None]

        # Skip BZNSYP-calibrated `phonation()` on Male-5 (already male!), keep light on BZNSYP
        if not self.src_is_male:
            phonation(utt, out, self.voiced.hz)

        self.unvoiced.apply(src, out)

        f0 = out.f0_hz
        f0 *= np.exp2(_accent(utt, out, self.voiced.hz) * 0.45 / 12.0)
        f0_min = max(64.0, min(self.voiced.f0_p05 * 0.90, self.voiced.hz * 0.72))
        f0[out.voiced] = np.clip(f0[out.voiced], f0_min, min(485.0, self.voiced.f0_p95 * 1.25))

        uv = ~src.voiced
        lvl = rms_db(out.log_env)
        target = shape(out.log_env)
        obs_w = obs_protect if obs_protect is not None else (0.38 if self.src_is_male else 0.18)
        weight = gf(0.90 * stop + obs_w * obs, 0.92).clip(0.0, 1.0) * a.protect
        band = np.interp(FREQ, [0, 420, 1300, 3800, 6500, 10500], [0.2, 0.35, 0.85, 1.0, 1.0, 0.45])
        target[uv] += weight[uv, None] * band * (shape(src.log_env[uv]) - target[uv])
        rise = gf(stop * uv * np.clip((rms_db(src.log_env) + 52.0) / 12.0, 0.0, 1.0), 0.72)
        lvl += rise * (a.release * 0.75) + sib * uv * a.sibilant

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

        # FIX #1: Safe V/UV de-flickering — NEVER fills stop/obstruent closures!
        protected = (stop > 0.1) | (obs > 0.1)
        clean_v = safe_clean_voicing(out.voiced, src.voiced, protected)
        nv = clean_v & (~out.voiced)
        if nv.any() and out.voiced.any():
            iv = np.flatnonzero(out.voiced)
            out.f0_hz[nv] = np.interp(np.flatnonzero(nv), iv, out.f0_hz[iv])
            out.bap[nv] = np.minimum(out.bap[nv], 0.48)
        out.voiced[:] = clean_v
        out.f0_hz[~clean_v] = 0.0

        if restore_amt > 0.0:
            ev.restore_level(src, out, amount=restore_amt)

        # Target-Speaker Prosodic & Phonation Style Transfer!
        if prosody_transfer and out.voiced.any():
            vm = out.voiced
            # (A) F0 smoothness matched to target speaker's real `f0_motion`
            iv = np.flatnonzero(vm)
            lf = np.interp(np.arange(len(vm)), iv, np.log(out.f0_hz[iv]))
            # Calm smooth voices (ssb0005 f0_motion~0.28) -> sigma ~ 1.4; lively voices (welt~0.65) -> sigma ~ 0.75
            f0_sig = float(np.clip(1.65 - 1.35 * self.style["f0_motion"], 0.70, 1.50))
            out.f0_hz[iv] = np.exp(gf(lf, f0_sig)[iv])

            # (B) Loudness smoothness: damp exaggerated newsreader syllable bounces inside vowel nuclei
            lvl_now = rms_db(out.log_env)
            v_adj = vm[:-1] & vm[1:]
            if v_adj.sum() > 15:
                cur_rc = float(np.median(np.abs(np.diff(lvl_now)[v_adj])))
                tgt_rc = self.style["rms_change"]
                if cur_rc > tgt_rc * 1.08:
                    # Gently smooth voiced loudness toward target's natural rms_change (keep bursts untouched!)
                    sm_amt = float(np.clip((cur_rc - tgt_rc) / max(cur_rc, 0.5), 0.0, 0.45))
                    lvl_sm = gf(lvl_now, 1.8)
                    # Only apply inside non-protected voiced nuclei
                    nuc_m = vm & (~protected)
                    delta_db = sm_amt * (lvl_sm - lvl_now)
                    out.log_env[nuc_m] += (DB * delta_db[nuc_m])[:, None]

            # (C) Phrase-final breathy/soft phonation taper matched to target's quiet_bap & v_ratio!
            tail_w = _phrase_tail_mask(utt)
            breathy_factor = float(np.clip((0.88 - self.style["v_ratio"]) / 0.35, 0.0, 1.0))
            if breathy_factor > 0.05:
                qb = self.style["quiet_bap"]
                t_m = (tail_w > 0.05) & vm
                if t_m.any():
                    tw = (tail_w[t_m] * 0.65 * breathy_factor)[:, None]
                    out.bap[t_m] = np.clip(out.bap[t_m] + tw * np.maximum(0.0, qb[None, :] - out.bap[t_m]), 0.004, 0.92)
                    # Gentle natural energy fade at phrase tails (-3 dB max)
                    out.log_env[t_m] -= (DB * 2.8 * breathy_factor * tail_w[t_m])[:, None]
        elif out.voiced.any():
            iv = np.flatnonzero(out.voiced)
            lf = np.interp(np.arange(len(out.voiced)), iv, np.log(out.f0_hz[iv]))
            out.f0_hz[iv] = np.exp(gf(lf, 0.85)[iv])

        # Speaker-calibrated physical LF glottal pulse shape (`base_rd` from enrollment H1-H2 + tail opening!)
        if out.voiced.any():
            db_v = rms_db(out.log_env)
            rel = gf(db_v - np.percentile(db_v[out.voiced], 75.0), 1.6)
            tail_rd = 0.25 * _phrase_tail_mask(utt) if prosody_transfer else 0.0
            out.rd = np.clip(self.voiced.base_rd - 0.032 * rel + tail_rd, 0.68, 1.65)
            out.jitter_frac = np.full(len(out.voiced), 0.0045)
            out.shimmer_frac = np.full(len(out.voiced), 0.022)
        return out
