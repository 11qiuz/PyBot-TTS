"""exp30_final: Zero-NN Physical Phonation-Coupled 2-Pass Joint-Trajectory Mandarin Voice Cloning System.

Consolidates every empirically proven ceiling breakthrough from exp19-exp31 (zero neural
networks, zero raw waveform/residual/frame-phase splicing, strictly TRAIN-only banks):
1. Same-Gender 3-Band Source Routing (`Exp21System`):
   - `<120 Hz` deep male -> `PhonemeMaleBridge`
   - `120..175 Hz` mid male -> `CleanMaleSource`
   - `>=175 Hz` female -> `BZNSYP TRAIN`
2. Phase-Locked 45 ms 3-Tap Joint `[Spec, Level, F0]` Viterbi (`Joint2PassModel30`):
   - Matches 45 ms spectral trajectory TOGETHER with 45 ms loudness attack/peak/tail slope
     and 45 ms Mandarin tone F0 slope (`restart_pen = 1.80`, syllable-boundary aware).
3. Co-Occurring Target Frame Level Trajectory (`w_lvl_tgt = 0.62`, `Y7` breakthrough!) +
   Target Micro-F0 Pull (`f0_pull_w = 0.22`):
   - Restores true human `(level <-> spectrum <-> F0 <-> BAP)` frame-synchronous coupling
     instead of forcing flat broadcast source loudness onto target vocal-tract frames.
4. Personal Vocal-Fold Phonation Coupling Law (`phon_law_mix = 0.75`):
   - Ridge-regresses `(env_513_shape, bap)` on `(lvl_rel, f0_st)` on both TRAIN source
     and target 30s enrollment, swapping source vocal-fold tilt physics (e.g. BZNSYP
     `-2.3 dB/10dB`) for the target speaker's exact physics (e.g. `ssb0005` `-12.7 dB/10dB`).
5. 2-Pass Target-Space Self-Projection Viterbi (`pass2_mix = 0.52`, `pass2_mid_scale = 0.52`):
   - Projects Pass-1's target-space trajectory directly onto the target 30s enrollment
     manifold with zero cross-speaker linear-map distortion.
6. High-F0 Anti-Buzz & F3 Protection (`sparkle` fix):
   - Scales protected F3 boundary upward with target `f0_med`, caps low-band `bap[0]` to
     `<= target real bap_v[0]` on high-F0 voices (`>=220 Hz`), and tapers post-blend contrast
     on high-F0 voices (`>=230 Hz`) to prevent harmonic pinching.
7. Length-Aware Toda Per-Band GV (`gv_mix = 0.80, gv_cap = 1.34`) + Vocoder-Compensated
   Power-LTAS (`0.78`) + Smooth Unvoiced Macro-Tilt Lock (`0.70`) + Adaptive Clean
   `EnrollmentProsodyBank` + Stop-Safe Vowel-Nucleus & Real-Pause Cadence + Clean Physical LF.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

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
import exp30_joint_2pass as e30


@dataclass
class Exp30Config:
    """Winning Q1+Q3 clean ceiling configuration (zero breath_pool/lvl_gv/rd_traj regressions)."""

    use_joint_key: bool = True
    mid_min: float = 0.08
    mid_max: float = 0.42
    edge_tgt: float = 0.90
    tr_edge_gate: float = 0.52
    restart_pen: float = 1.80
    w_lvl_tgt: float = 0.62
    phon_law_mix: float = 0.75
    f0_pull_w: float = 0.22
    pass2_mix: float = 0.52
    pass2_mid_scale: float = 0.52
    breath_pool_mix: float = 0.0
    gv_mix: float = 0.80
    gv_cap: float = 1.34
    ltas_mix: float = 0.78
    ltas_clip: float = 1.08
    contrast: float = 0.12
    uv_tilt_mix: float = 0.70
    uv_rel_mix: float = 0.35
    bap_cal_mix: float = 0.55
    use_prosody: bool = True
    use_cadence: bool = True
    cadence_strength: float = 0.62
    pause_strength: float = 0.50
    lvl_gv_mix: float = 0.0
    rd_traj_mix: float = 0.0


class Exp30System:
    """Self-contained zero-NN Mandarin zero-shot voice cloning system (`exp30_final`)."""

    def __init__(self, cfg: Exp30Config | None = None, base_cfg: e21f.Exp21Config | None = None):
        self.cfg = cfg or Exp30Config()
        self.sys21 = e21f.Exp21System(base_cfg or e21f.Exp21Config())

    def enroll_speaker(self, enr) -> dict:
        base_h = self.sys21.enroll_speaker(enr)
        m30 = e30.Joint2PassModel30(self.sys21, base_h)
        return dict(
            base_h=base_h,
            m30=m30,
            route=base_h["route"],
            hz=base_h["hz"],
        )

    def synthesize(self, handle: dict, text: str, *, seed_idx: int = 0):
        c = self.cfg
        m30: e30.Joint2PassModel30 = handle["m30"]
        return m30.synthesize_v30(
            self.sys21,
            text,
            seed_idx=seed_idx,
            use_joint_key=c.use_joint_key,
            mid_min=c.mid_min,
            mid_max=c.mid_max,
            edge_tgt=c.edge_tgt,
            tr_edge_gate=c.tr_edge_gate,
            restart_pen=c.restart_pen,
            w_lvl_tgt=c.w_lvl_tgt,
            phon_law_mix=c.phon_law_mix,
            f0_pull_w=c.f0_pull_w,
            pass2_mix=c.pass2_mix,
            pass2_mid_scale=c.pass2_mid_scale,
            breath_pool_mix=c.breath_pool_mix,
            gv_mix=c.gv_mix,
            gv_cap=c.gv_cap,
            ltas_mix=c.ltas_mix,
            ltas_clip=c.ltas_clip,
            contrast=c.contrast,
            uv_tilt_mix=c.uv_tilt_mix,
            uv_rel_mix=c.uv_rel_mix,
            bap_cal_mix=c.bap_cal_mix,
            use_prosody=c.use_prosody,
            use_cadence=c.use_cadence,
            cadence_strength=c.cadence_strength,
            pause_strength=c.pause_strength,
            lvl_gv_mix=c.lvl_gv_mix,
            rd_traj_mix=c.rd_traj_mix,
        )
