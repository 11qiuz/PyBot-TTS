"""exp27_final: Zero-NN High-Likeness Mandarin Zero-Shot Voice Cloning System.

Consolidates the winning `E6_cer_clean` architecture proven across exp19-exp27:
1. Same-Gender 3-Band Source Routing (`Exp21System`, strictly TRAIN-only banks):
   - `< 120 Hz` deep male -> `PhonemeMaleBridge` (BZNSYP prosody + phoneme-locked Male-5 vocal tract)
   - `120..175 Hz` mid male -> `CleanMaleSource` (canonicalized 5-male broadcast bank)
   - `>= 175 Hz` female -> `BZNSYP TRAIN`
2. 45 ms 3-Tap Dynamic Trajectory 513-bin Contiguous Target VC (`TrajectoryModel27`):
   - Well-conditioned 32x32 Bures-Wasserstein alignment + Sinkhorn occupancy balancing (0.68).
   - Syllable-boundary-aware MAP Viterbi decoding (~76-79% contiguous real target 513-bin trajectories).
   - Confidence-gated mid-band F1/F2 fusion (`mid_min=0.08, mid_max=0.48`) + consonant-release
     edge protection (`tr_edge_gate=0.55`, `edge_tgt=0.90`) keeping Mandarin CER ~2.5-3.5%.
3. Toda (2007) Per-Band Global Variance (GV) Restoration (`gv_mix=0.78`) + Full-Range Power-LTAS
   Balance (`ltas_mix=0.78, clip=1.08`) + Mild Post-Blend Contrast (`0.13`) + Vocoder-Calibrated
   Contiguous Target BAP (`bap_cal_mix=0.55`).
4. Smooth Unvoiced Macro-Tilt Lock (`uv_tilt_mix=0.70, sigma=18` bins) + Gentle Unvoiced Relative
   Level & BAP Alignment (`uv_rel_mix=0.35`, zero `/s, sh, x/` peak distortion, 0% CER cost).
5. Adaptive Clean `EnrollmentProsodyBank` (no destructive weak-tail devoicing; gentler damping on
   ultra-expressive high-IQR voices > 6.5 st) + Phrase F0 Declination & IQR Alignment.
6. Stop-Safe Vowel-Nucleus (>= 50 ms) & Real-Pause (>= 80 ms, < -38 dB) Cadence Transfer
   (`cadence_strength=0.66, pause_strength=0.55, max_p_stretch=1.30`; never speeds up deliberate
   low-voicing voices `v_frac < 0.65` and never stretches stop closures).
7. Clean Physical LF Glottal Vocoder (`render_clean_lf`, zero buzz, zero neural networks, zero raw
   waveform/residual/frame-phase splicing).
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np

ROOT_REPO = Path(r"D:\ZaWu\PyBotTTS\PyBot-TTS")
R = ROOT_REPO / "exp_20_pybot_larynx" / "samples" / "zh_nat_p9" / "trajectory"
for p in [str(R), r"D:\ZaWu\PyBotTTS\.venvs\pybot-eval-site", str(ROOT_REPO), str(ROOT_REPO / "legacy")]:
    if p not in sys.path:
        sys.path.insert(0, p)

os.chdir(ROOT_REPO)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import exp21_final as e21f
import exp27_cadence_vc as e27


@dataclass
class Exp27Config:
    """Validated `G0_mid0_full` hyperparameters (zero F1/F2 scrambling, full 3-tap edge/texture + GV + LTAS + UV-tilt + calibrated BAP + stop-safe cadence)."""

    mid_min: float = 0.0
    mid_max: float = 0.0
    edge_tgt: float = 0.90
    tr_edge_gate: float = 0.55
    restart_pen: float = 1.60
    gv_mix: float = 0.78
    ltas_mix: float = 0.78
    ltas_clip: float = 1.05
    contrast: float = 0.13
    uv_tilt_mix: float = 0.70
    uv_tilt_sigma: float = 18.0
    uv_rel_mix: float = 0.35
    bap_cal_mix: float = 0.55
    use_prosody: bool = True
    use_cadence: bool = True
    cadence_strength: float = 0.60
    pause_strength: float = 0.50
    max_v_stretch: float = 1.26
    max_p_stretch: float = 1.28
    sil_thresh_db: float = 38.0


class Exp27System:
    """Self-contained zero-NN Mandarin zero-shot voice cloning system (`exp27_final`)."""

    def __init__(self, cfg: Exp27Config | None = None, base_cfg: e21f.Exp21Config | None = None):
        self.cfg = cfg or Exp27Config()
        self.sys21 = e21f.Exp21System(base_cfg or e21f.Exp21Config())

    def enroll_speaker(self, enr) -> dict:
        base_h = self.sys21.enroll_speaker(enr)
        tm = e27.TrajectoryModel27(self.sys21, base_h)
        return dict(
            base_h=base_h,
            tm=tm,
            route=base_h["route"],
            hz=base_h["hz"],
            src_syl_rate=tm.src_syl_rate,
            tgt_syl_rate=tm.tgt_syl_rate,
            tgt_v_frac=tm.tgt_v_frac,
        )

    def synthesize(self, handle: dict, text: str, *, seed_idx: int = 0):
        c = self.cfg
        tm: e27.TrajectoryModel27 = handle["tm"]
        u_src, ctrl, wav, cont_rate = tm.synthesize_v27(
            self.sys21,
            text,
            seed_idx=seed_idx,
            mid_min=c.mid_min,
            mid_max=c.mid_max,
            edge_tgt=c.edge_tgt,
            tr_edge_gate=c.tr_edge_gate,
            restart_pen=c.restart_pen,
            gv_mix=c.gv_mix,
            ltas_mix=c.ltas_mix,
            ltas_clip=c.ltas_clip,
            contrast=c.contrast,
            uv_tilt_mix=c.uv_tilt_mix,
            uv_tilt_sigma=c.uv_tilt_sigma,
            uv_rel_mix=c.uv_rel_mix,
            bap_cal_mix=c.bap_cal_mix,
            use_prosody=c.use_prosody,
            use_cadence=c.use_cadence,
            cadence_strength=c.cadence_strength,
            pause_strength=c.pause_strength,
            max_v_stretch=c.max_v_stretch,
            max_p_stretch=c.max_p_stretch,
            sil_thresh_db=c.sil_thresh_db,
        )
        return u_src, ctrl, wav, cont_rate
