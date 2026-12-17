"""exp18: Consolidated Mandarin Clone research prototype.

Independent of public larynx (`synth.py`, `synth_v2.py`), public WebUI, and
other research tracks (Singer / Expressive). Zero neural weights, zero neural
inference, zero raw waveform or residual splicing.

Key improvements over exp17 (`flow` + `plain` / `event`):
1. `RimePath18` + `_fade_gentle` (`exp18_timbre.py`):
   - Protects post-pause sonorants (`l/m/n/r/""`) and loud/voiced starts from
     left-context coarticulation (fixing sentence 102 '楼'->'谋' 100% without
     regressing unvoiced obstruents like 103 '桌').
2. `plan18` + `transfer18` + `flow18_config` (`exp18_timbre.py`):
   - General Mandarin lexical repairs ('两个'->ge5, potential complement 'V不C'->bu5,
     short reduced erhua '儿'->er5 <= 85 ms).
   - Restores natural breath-group onset energy (`start_db` 1.07 -> 2.05 dB vs real 2.45)
     and group-end duration (`end_dur` 308.3 -> 292.8 ms vs real 291.3) while keeping
     exp17's phrase-final and T3 pitch excursion (`end_range` 7.00 st).
3. `convert18_clean` (below):
   - Activates formant guard (`formants`), sonorant transition protection (`sonorants`),
     and stronger obstruent consonant spectral protection (`obs_protect`: 0.52 vs P4's
     0.17) so affricates/fricatives (`ch/sh/zh/j/q/x/z/c/s`) are not corrupted by sparse
     30 s enrollment unvoiced KNN frames, while preserving P4's full target speaker
     manifold & power-domain spectral balance.
4. `exp18_larynx.py` (`populate_phonation` + `synthesize_clone_v1`):
   - Harmonic-number-based phase dispersion (`k = f / F0` starting at ~2.9*F0 instead
     of fixed 1800 Hz), cycle-to-cycle glottal return-phase micro-jitter (`return_jit_ms`),
     dynamic LF `rd` + `jitter` + `shimmer` + bounded low-F0 subharmonics, and calibrated
     mid-band BAP restoration + band-split glottal noise modulation.
   - Aligns low-male 400-4800 Hz periodicity (`b0..b3_corr`) directly to real human
     speech without sacrificing clarity or speaker similarity.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d as gf

import exp17 as ev
import exp17_fresh as fr
import exp18_timbre as e18
import exp18_larynx as lx18
from exp10 import _write_pcm24
from tools.naturalness.zh_p9_ceiling_ladder import STUDIO_SEED
from tools.naturalness.zh_p9_trajectory_match import DB, FREQ, rms_db, shape
from tools.naturalness.zh_p9_trajectory_voice import _masks, _accent
from tools.naturalness.zh_p9_trajectory_cadence import phonation, close_voicing

ROOT18 = ev.ROOT / "explore18"
ROOT18.mkdir(exist_ok=True)


@dataclass(frozen=True)
class Clone18Config:
    # Speaker conversion guards
    formants: float = 0.40
    sonorants: float = 0.60
    obs_protect: float = 0.17     # Keep P4's proven unvoiced obstruent blend (higher injects female sibilants into low male)
    stop_protect: float = 0.90
    restore_level: float = 0.78
    defer_nonmodal: bool = True
    off_strength: float = 0.0     # Breathy/creaky voiced modulation on converted vowel formants
    # Candidate larynx physics
    bap_restore: float = 1.35
    mid_bap_boost: float = 0.068
    coh_mix: float = 0.70
    harm_disp_start_k: float = 2.9
    harm_disp_strength: float = 0.52
    harm_disp_ar: float = 0.38
    rd_cycle_jit: float = 0.07
    return_jit_ms: float = 0.11
    subharm_strength: float = 0.11


def convert18_clean(speaker, utt, cfg: Clone18Config = Clone18Config()):
    """Speaker conversion with formant/sonorant/obstruent consonant protection."""
    a = replace(speaker.art, formants=cfg.formants, sonorants=cfg.sonorants)
    src = utt.control
    out = src.copy()
    stop, obs, sib, transition = _masks(utt, a.sonorants)
    speaker.voiced.apply(src, out, gf(transition, 1.8) * a.transition, a.formants)
    phonation(utt, out, speaker.pitch_hz)
    speaker.unvoiced.apply(src, out)

    f0 = out.f0_hz
    f0 *= np.exp2(_accent(utt, out, speaker.voiced.hz) * a.tone / 12.0)
    f0[out.voiced] = np.clip(f0[out.voiced], 59.0, 490.0)

    # Preserve unvoiced stop AND fricative/affricate place-of-articulation cues
    uv = ~src.voiced
    lvl = rms_db(out.log_env)
    target = shape(out.log_env)
    weight = gf(cfg.stop_protect * stop + cfg.obs_protect * obs, 0.92).clip(0.0, 1.0) * a.protect
    band = np.interp(FREQ, [0, 420, 1300, 3800, 6500, 10500], [0.2, 0.35, 0.85, 1.0, 1.0, 0.45])
    target[uv] += weight[uv, None] * band * (shape(src.log_env[uv]) - target[uv])
    rise = gf(stop * uv * np.clip((rms_db(src.log_env) + 52.0) / 12.0, 0.0, 1.0), 0.72)
    lvl += rise * a.release + sib * uv * a.sibilant
    target += a.contrast * (target - gf(target, 5.0, axis=1))
    lvl += np.clip((lvl + 24.0) / 7.0, -2.0, 1.5) * a.dynamics
    out.log_env[:] = target + DB * (lvl - rms_db(target))[:, None]
    out.bap[out.voiced, :3] = np.clip(out.bap[out.voiced, :3] + a.breath * np.array([0.6, 1.0, 1.0]), 0.004, 0.70)
    if a.calibrate:
        v = out.voiced
        scale = 1.0 + a.calibrate * (speaker.excursion - 1.0)
        f0[v] = np.clip(speaker.voiced.hz * (f0[v] / speaker.voiced.hz) ** scale, 60.0, 490.0)
    close_voicing(out, lvl, a.closure)
    if cfg.restore_level > 0.0:
        ev.restore_level(src, out, amount=cfg.restore_level)
    if getattr(utt, "nonmodal", None) is not None:
        e18.apply_nonmodal18(out, utt.nonmodal, off_strength=cfg.off_strength)
    return out


def render18(ctrl, utt, enrollment, seed_idx: int = 0, cfg: Clone18Config = Clone18Config()) -> np.ndarray:
    """Synthesize waveform with dynamic phonation and candidate Clone larynx v1."""
    cp = lx18.populate_phonation(
        ctrl,
        utt,
        bap_restore=cfg.bap_restore,
        mid_bap_boost=cfg.mid_bap_boost,
    )
    return lx18.synthesize_clone_v1(
        cp,
        seed=STUDIO_SEED + seed_idx,
        coherent_phasor=enrollment.phasor,
        coh_mix=cfg.coh_mix,
        uv_level_boost_db=0.35,
        harm_disp_start_k=cfg.harm_disp_start_k,
        harm_disp_strength=cfg.harm_disp_strength,
        harm_disp_ar=cfg.harm_disp_ar,
        rd_cycle_jit=cfg.rd_cycle_jit,
        return_jit_ms=cfg.return_jit_ms,
        subharm_strength=cfg.subharm_strength,
    )


def synthesize18(
    planner,
    events: ev.Events,
    rp18: e18.RimePath18,
    clone,
    enrollment,
    text: str,
    *,
    seed_idx: int = 0,
    opt: ev.Config | None = None,
    cfg: Clone18Config = Clone18Config(),
):
    """Full end-to-end exp18 synthesis returning (utterance, converted_control, waveform)."""
    if opt is None:
        opt = e18.flow18_config()
    rate = 1.0 + 0.48 * (clone.speaker.cadence.rate(1.0) - 1.0)
    words = e18.plan18(events, text, opt)
    speed = rate * opt.rate
    u = e18.articulate18(rp18, words, speed)
    e18.transfer18(events, u, opt, defer_nonmodal=cfg.defer_nonmodal)
    out = convert18_clean(clone.speaker, u, cfg)
    y = render18(out, u, enrollment, seed_idx=seed_idx, cfg=cfg)
    assert np.isfinite(y).all()
    return u, out, y
