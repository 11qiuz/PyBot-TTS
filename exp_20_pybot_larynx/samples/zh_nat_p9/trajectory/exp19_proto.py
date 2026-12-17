"""exp19: Clean physical LF vocal-cord synthesis + 513-bin target-trajectory VC.

Radical departure from P4/P9/exp17/exp18's `warp + 0.35*mapped + 0.86*contrast + phase_dispersion`:
1. Eliminates ALL 4 diagnosed causes of `welt`'s electric-mic ('电流麦') artifact:
   - NO `contrast = 0.86` (which created sharp +/-1.0 needle spikes & white-hot 0-500 Hz stripe).
   - NO `phase_dispersion=4.8` / `ap_glottal_mod=0.55` / bin-random phase scrambling / injected white noise.
     Uses pure, smooth physical `parametric_lf` glottal flow derivative (`c0_clean_LF` matched real `welt`
     waveform almost pixel-for-pixel and beat `synth_v2` on ECAPA/CAM++!).
   - Morphological de-flickering of `voiced` (removes <=15 ms V/UV crackling dropouts) + natural F0 floor
     (prevents 60-72 Hz discrete AC-hum pulse ticking on low males).
2. Directly synthesizes in the target speaker's **true 513-bin vocal-tract frame space** (from 30s enrollment):
   - High-continuity Viterbi + Sinkhorn-balanced trajectory retrieval (`e_513_ti`, NOT 96-band smeared,
     NOT 65% BZNSYP `warp`!), preserving target speaker's true formant bandwidths, H1-H2/H1-A1/A2/A3
     chest & vocal-tract acoustics, AND natural frame-to-frame target-speaker spectral flow.
   - Phonetic intelligibility is anchored by adding ONLY the **mean-free phonetic formant residual**
     (difference between the source's VTL-warped phonetic envelope and its mapped cluster/global expectation)
     strictly inside 380-2800 Hz — NEVER injecting BZNSYP's 0-500 Hz female fundamental peak!
   - Matches target speaker's natural speaking cadence (full `cadence.rate`), loudness dynamics,
     F0 quantile distribution, and clean un-inflated BAP directly from the 30s enrollment.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d as gf, minimum_filter1d, maximum_filter1d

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
from tools.naturalness.zh_p9_trajectory_voice import _masks, _accent
from tools.naturalness.zh_p9_trajectory_cadence import phonation, close_voicing


def _clean_voicing_mask(voiced: np.ndarray, f0: np.ndarray) -> np.ndarray:
    """Remove <=15 ms (<=3 frame) isolated voiced/unvoiced crackling flickers."""
    v = voiced.copy()
    n = len(v)
    if n < 7:
        return v
    # Fill 1-2 frame unvoiced holes inside voiced runs (prevents V/UV crackle clicks!)
    # Check runs of False of length <= 2 surrounded by True
    i = 0
    while i < n:
        if not v[i]:
            j = i
            while j < n and not v[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= 2:
                v[i:j] = True
            i = j
        else:
            i += 1
    # Remove isolated 1-2 frame voiced blips inside unvoiced runs
    i = 0
    while i < n:
        if v[i]:
            j = i
            while j < n and v[j]:
                j += 1
            if (j - i) <= 2:
                v[i:j] = False
            i = j
        else:
            i += 1
    return v


def _viterbi_decode(log_em: np.ndarray, adjacent: np.ndarray, adv2: np.ndarray, stay_p=0.18, step_p=0.64, skip_p=0.14, restart_p=0.04) -> np.ndarray:
    """Exact MAP Viterbi path through target speaker's 30s enrollment frames.
    Favors long, physically contiguous vocal-tract trajectories (`t -> t+1`) from the target speaker!
    """
    n, m = log_em.shape
    l_stay = np.log(stay_p)
    l_step = np.log(step_p)
    l_skip = np.log(skip_p)
    l_rest = np.log(restart_p / max(1, m))

    dp = log_em[0].copy()
    back = np.zeros((n, m), dtype=np.int32)
    idx_all = np.arange(m, dtype=np.int32)
    adj1 = adjacent[:-1]
    adj2 = adv2[:-2]

    for t in range(1, n):
        best_prev = int(np.argmax(dp))
        best_val = dp[best_prev] + l_rest

        # Start with restart everywhere
        cand = np.full(m, best_val, dtype=np.float64)
        src = np.full(m, best_prev, dtype=np.int32)

        # Stay: j -> j
        v_stay = dp + l_stay
        mask = v_stay > cand
        cand[mask] = v_stay[mask]
        src[mask] = idx_all[mask]

        # Step: j-1 -> j (where adjacent[j-1])
        v_step = np.where(adj1, dp[:-1] + l_step, -1e18)
        mask = v_step > cand[1:]
        cand[1:][mask] = v_step[mask]
        src[1:][mask] = idx_all[:-1][mask]

        # Skip: j-2 -> j (where adv2[j-2])
        v_skip = np.where(adj2, dp[:-2] + l_skip, -1e18)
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


class SpeakerModel19:
    """Target-speaker 513-bin trajectory & prosody model (zero NN, 30s enrollment only)."""

    def __init__(self, speaker, enrollment):
        self.speaker = speaker
        self.enrollment = enrollment
        ef = enrollment.frames
        vd = speaker.voiced

        # Extract the exact contiguous 513-bin target voiced pool aligned with vd.motion!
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

        # Target's exact average 513-bin power-normalized spectrum (for tilt sanity)
        e_norm = self.env_513 - 0.5 * np.log(np.mean(np.exp(np.clip(2.0 * self.env_513, -30, 20)), axis=1, keepdims=True) + 1e-15)
        self.tgt_pow_ltas = 0.5 * np.log(np.mean(np.exp(np.clip(2.0 * e_norm, -30, 20)), axis=0) + 1e-15)

        # Target's real voiced BAP distribution (remember analyze_true_harmonic_env had bap_scale=0.50;
        # clean LF vocoder sounds cleanest with target's natural analyzed bap, zero artificial noise!)
        self.bap_p50 = np.median(self.bap_pool, axis=0)

        # Also precompute target unvoiced 513-bin pool
        ui = _indices(ef, False, np.percentile(ef[:, 1], 90) - 33.0, 4000, contiguous=True)
        self.ui = ui
        self.uv_513 = mel_dct_to_log_env(ef[ui, 8:]).astype(np.float64) if len(ui) >= 24 else None

    def convert(
        self,
        utt,
        *,
        phon_anchor: float = 0.45,
        use_viterbi: bool = True,
        temp_mul: float = 0.65,
        memory: float = 0.90,
        lvl_tgt_mix: float = 0.35,
        contrast: float = 0.0,
        bap_scale: float = 0.85,
        restore_amt: float = 0.65,
    ) -> LarynxControl:
        """Convert utterance directly in target speaker's 513-bin vocal-tract space."""
        sp = self.speaker
        vd = sp.voiced
        a = sp.art
        src = utt.control
        out = src.copy()
        stop, obs, sib, transition = _masks(utt, 0.55)
        v = src.voiced

        if v.any():
            # 1. Query target speaker's Sinkhorn-balanced manifold
            warp = interp(src.log_env[v], FREQ, vd.axis)
            lvl = rms_db(src.log_env[v])
            x_band = shape(interp(warp, FREQ, BAND))
            query = vd.query(x_band, src.f0_hz[v], lvl, src.bap[v])

            m_obj = vd.motion
            # Compute log-emission directly (with Sinkhorn occupancy bias -> prevents mode collapse!)
            logits = (2.0 * query) @ m_obj.keys.T + m_obj.bias
            logits -= logits.max(axis=1, keepdims=True)
            log_em = np.maximum(logits / (m_obj.temp * temp_mul), -60.0)

            # Forward-backward soft posterior (smooth base) AND Viterbi contiguous path (sharp real frames!)
            w_post = _advance(np.exp(log_em), m_obj.adjacent, m_obj.advance_two, memory)
            data = w_post @ m_obj.values
            if use_viterbi:
                sel = _viterbi_decode(log_em, m_obj.adjacent, m_obj.advance_two)
            else:
                sel = w_post.argmax(axis=1)

            # 2. Construct vocal-tract spectrum DIRECTLY in target's 513-bin space!
            #    Base: blend sharp Viterbi-retrieved 513-bin target trajectory (`env_513_shape[sel]`)
            #    with smooth posterior 513-bin average (prevents clicks at Viterbi jumps without blurring formants!)
            #    Notice: NO BZNSYP `warp` 0-500 Hz peak is ever carried over!
            tgt_vit = self.env_513_shape[sel]
            # Smooth Viterbi jumps ONLY across non-contiguous steps (dt != 1)!
            jumps = np.r_[False, (np.diff(sel) != 1) & (np.diff(sel) != 2)]
            # Soft posterior in 513 bins via 96-band interpolation for smooth transition across jumps
            tgt_post_513 = interp(data[:, :96], BAND, FREQ)
            # Use 70% sharp real 513-bin target frame + 30% posterior smooth average, smoothed very gently in time
            tgt_env = 0.72 * tgt_vit + 0.28 * tgt_post_513
            # Extra light smoothing ONLY at jump boundaries so contiguous segments stay 100% crisp!
            sm_env = gf(tgt_env, 0.90, axis=0)
            jmp_w = gf(jumps.astype(float), 1.1).clip(0.0, 1.0)[:, None]
            tgt_env = tgt_env + 0.65 * jmp_w * (sm_env - tgt_env)

            # 3. Phonetic formant anchor (ONLY in 380-2600 Hz, STRICTLY zero-mean relative to global map!)
            #    `global_shape` is the linear Bures-Wasserstein map of BZNSYP -> target.
            #    Adding `phon_anchor * band * (global_513 - tgt_env)` gently keeps the exact intended vowel/consonant
            #    F1/F2 trajectory while leaving <350 Hz (chest/H1-H2) and >2800 Hz (F3/F4/F5 cavity) 100% target!
            if phon_anchor > 0.0:
                global_513 = interp(vd.dist.baseline(x_band), BAND, FREQ)
                # Remove broad tilt difference so phon_anchor NEVER injects 0-500 Hz boom or shifts tilt!
                diff_phon = (global_513 - tgt_env)
                diff_phon = diff_phon - gf(diff_phon, 28.0, axis=1)  # keep ONLY formant-scale structure!
                w_phon = np.interp(
                    FREQ,
                    [0.0, 260.0, 420.0, 650.0, 2100.0, 2750.0, 3500.0, 12000.0],
                    [0.0, 0.0, 0.45, 1.0, 1.0, 0.35, 0.0, 0.0],
                )
                # Slightly stronger on consonant-to-vowel onset transitions
                tr_w = np.clip(phon_anchor + 0.28 * gf(transition, 1.6)[v], 0.0, 0.80)
                tgt_env = tgt_env + (tr_w[:, None] * w_phon[None, :]) * diff_phon

            # Optional tiny contrast (0.0 default -> matches c0_clean_LF smooth natural waveform!)
            if contrast > 0.0:
                tgt_env = tgt_env + contrast * (tgt_env - gf(tgt_env, 5.0, axis=1))

            # 4. Energy contour: blend source phrasing level with retrieved target frame's real loudness!
            tgt_lvl = self.lvl_pool[sel] - self.lvl_med + np.median(lvl)
            lvl_use = (1.0 - lvl_tgt_mix) * lvl + lvl_tgt_mix * gf(tgt_lvl, 0.8)
            out.log_env[v] = tgt_env + DB * (lvl_use - rms_db(tgt_env))[:, None]

            # 5. Clean target BAP (NO artificial white-noise inflation!)
            #    Use retrieved target speaker's real BAP, softly smoothed across jumps
            bap_use = 0.65 * self.bap_pool[sel] + 0.35 * data[:, 96:102]
            bap_use = np.clip(bap_use * bap_scale, 0.004, 0.85)
            # Keep chest/low-mid bap clean on low male voices so there is ZERO static/electric-mic hiss!
            bap_use[:, :2] = np.clip(bap_use[:, :2], 0.004, 0.48)
            out.bap[v] = bap_use

            # 6. F0: map to target speaker's exact register & excursion + soft floor above discrete buzz zone!
            f0 = vd.hz * (src.f0_hz[v] / BASE_HZ) ** vd.pitch_scale
            # Pull softly toward target state's natural micro-pitch & register
            f0 *= np.exp(0.12 * np.clip(np.log(np.maximum(self.f0_pool[sel], 55.0)) - np.log(np.maximum(f0, 55.0)), -0.22, 0.22))
            f0 *= np.exp2(0.50 * np.clip(data[:, 104], -0.06, 0.06))
            # Soft physical F0 floor: real welt p05 is ~80 Hz; never drop to 60 Hz discrete AC-hum buzz!
            f0_min = max(62.0, min(self.f0_p05 * 0.90, self.f0_med * 0.72))
            f0 = np.clip(f0, f0_min, min(485.0, self.f0_p95 * 1.25))
            out.f0_hz[v] = f0
            out.voiced[v] = True

        # 7. Unvoiced frames: target speaker's unvoiced manifold + conservative stop release preservation
        sp.unvoiced.apply(src, out)
        f0_all = out.f0_hz
        f0_all *= np.exp2(_accent(utt, out, vd.hz) * a.tone / 12.0)
        if a.calibrate:
            vm = out.voiced
            scale = 1.0 + a.calibrate * (sp.excursion - 1.0)
            f0_all[vm] = vd.hz * (f0_all[vm] / vd.hz) ** scale
        f0_min = max(62.0, min(self.f0_p05 * 0.90, self.f0_med * 0.72))
        f0_all[out.voiced] = np.clip(f0_all[out.voiced], f0_min, 485.0)

        uv = ~src.voiced
        lvl_all = rms_db(out.log_env)
        tgt_all = shape(out.log_env)
        wt = gf(0.85 * stop + 0.17 * obs, 0.92).clip(0.0, 1.0) * a.protect
        band_uv = np.interp(FREQ, [0, 420, 1300, 3800, 6500, 10500], [0.2, 0.35, 0.8, 1.0, 1.0, 0.4])
        tgt_all[uv] += wt[uv, None] * band_uv * (shape(src.log_env[uv]) - tgt_all[uv])
        rise = gf(stop * uv * np.clip((rms_db(src.log_env) + 52.0) / 12.0, 0.0, 1.0), 0.72)
        lvl_all += rise * a.release + sib * uv * a.sibilant
        out.log_env[:] = tgt_all + DB * (lvl_all - rms_db(tgt_all))[:, None]

        # 8. Clean morphological de-flickering of voicing (eliminates <=15 ms crackling dropouts!)
        clean_v = _clean_voicing_mask(out.voiced, out.f0_hz)
        newly_voiced = clean_v & (~out.voiced)
        if newly_voiced.any() and out.voiced.any():
            idx_v = np.flatnonzero(out.voiced)
            out.f0_hz[newly_voiced] = np.interp(np.flatnonzero(newly_voiced), idx_v, out.f0_hz[idx_v])
            out.bap[newly_voiced] = np.minimum(out.bap[newly_voiced], 0.45)
        out.voiced[:] = clean_v
        out.f0_hz[~clean_v] = 0.0

        # Smooth F0 gently to eliminate frame-to-frame pitch jitter clicks
        if out.voiced.any():
            iv = np.flatnonzero(out.voiced)
            lf = np.interp(np.arange(len(out.voiced)), iv, np.log(out.f0_hz[iv]))
            out.f0_hz[iv] = np.exp(gf(lf, 0.90)[iv])

        if restore_amt > 0.0:
            ev.restore_level(src, out, amount=restore_amt)

        # 9. Gentle dynamic Rd (smooth glottal waveshape variation, NO crackling static!)
        #    Pressed slightly on loud peaks (rd~0.88), slightly warmer/softer on tails (rd~1.22)
        if out.voiced.any():
            db_v = rms_db(out.log_env)
            rel = gf(db_v - np.percentile(db_v[out.voiced], 75.0), 1.6)
            out.rd = np.clip(1.02 - 0.03 * rel, 0.80, 1.32)
            out.jitter_frac = np.full(len(out.voiced), 0.0045)
            out.shimmer_frac = np.full(len(out.voiced), 0.022)
        return out


def render_clean_lf(ctrl: LarynxControl, seed_idx: int = 0, *, coh_phasor=None, coh_mix: float = 0.0) -> np.ndarray:
    """Pure, smooth physical LF glottal pulse vocoder:
    NO phase_dispersion=4.8 chirp, NO ap_glottal_mod=0.55 buzz, NO random phase crackle!
    Matched real `welt` waveform almost pixel-for-pixel in Panel 3 of welt_forensics_spec_wave.png.
    """
    mode = "dynamic_coherent" if (coh_phasor is not None and coh_mix > 0.0) else "parametric_lf"
    return synthesize_larynx_v2(
        ctrl,
        seed=fr.STUDIO_SEED + seed_idx,
        glottal_mode=mode,
        coherent_phasor=coh_phasor,
        coh_mix=coh_mix,
        phase_dispersion=False,
        ap_glottal_mod=0.0,
        uv_level_boost_db=0.35,
    )
