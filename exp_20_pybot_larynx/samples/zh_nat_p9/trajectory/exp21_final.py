"""exp21_final: Consolidated Zero-NN Mandarin Voice Cloning System (v21).

Completely independent of public larynx (`synth.py`, `synth_v2.py`), public WebUI,
Singer, and Expressive. Zero neural weights, zero neural inference, zero raw waveform
or residual splicing. Strictly trained on verified non-target TRAIN banks (BZNSYP + Male-5).

Key breakthroughs over exp18_final / ref9:
1. Eliminates `welt`'s electric-mic ('电流麦') artifact completely:
   - Pure physical `parametric_lf` glottal vocoder (`phase_dispersion=False`,
     `ap_glottal_mod=0.0`, NO bin-random phase crackle, NO 0.86 needle-spike contrast).
   - Fixes P4 `Voiced` line-251 `weak` V/UV flickering bug + safe morphological voicing
     de-flickering (never overwrites stop/obstruent closures!) + physical F0 floor.
   - Visually verified on 60 ms peak waveforms & spectrograms: matches real `welt`'s
     asymmetric glottal pulse (+0.89/-0.60) + damped F1/F2 vocal-tract ringing.
2. Closes the cross-gender 'clone 仍然不像' speaker identity gap via automatic 3-band
   same-gender source routing (zero NN, determined solely by enrollment median F0):
   - Deep male (`hz < 120 Hz`, e.g. welt 103 Hz): BZNSYP `RimePath18 + plan18` ->
     Stage-1 Tilt-Aligned Top-4 `PhonemeMaleBridge` (mapping every syllable rime & onset
     strictly within the same Mandarin phoneme of the 96.6-minute verified non-target
     `Voice(R/'male')` bank) -> Stage-2 same-gender `CloneModel21` (`ratio = hz/source_hz`).
   - Mid/tenor male (`120 Hz <= hz < 175 Hz`, e.g. ssb0073 135 Hz): `CleanMaleSource`
     (direct 143.5 Hz canonicalized `Voice(R/'male')` trajectories with same-speaker
     cohesion & lexical repairs) -> Stage-2 same-gender `CloneModel21`.
   - Female (`hz >= 175 Hz`, e.g. ssb0005 246 Hz, sparkle 281 Hz): BZNSYP `RimePath18
     + plan18` -> Stage-2 same-gender `CloneModel21`.
3. Target-Speaker Acoustic & Prosodic Identity Calibration (zero NN, 30s enrollment only):
   - Target 513-bin vocal-tract fine detail (`tgt_detail_mix`) + time-varying onset guard
     (strong `guard_onset` on consonant releases / first 35 ms; light `guard_nuc` in vowel
     nuclei for high `alpha_mid` target manifold attraction).
   - Enrollment-derived glottal `H1-H2 -> base_rd`, post-restore `uvRel` consonant softness,
     real `F0_iqr` & `f0_motion`, loudness smoothness (`rms_change`), and breathy phrase-final
     taper.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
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
import exp20_v2 as e20v2
import exp21_bridge as e21
from tools.naturalness.zh_p9_trajectory import Utterance, Voice
from tools.naturalness.zh_p9_trajectory_match import DB, rms_db
from tools.naturalness.zh_p9_trajectory_voice import _masks


@dataclass(frozen=True)
class Exp21Config:
    # Deep male (<120 Hz): PhonemeMaleBridge -> Stage 2
    alpha_mid_deep_male: float = 0.80
    guard_onset_deep_male: float = 0.70
    guard_nuc_deep_male: float = 0.14
    contrast_deep_male: float = 0.40
    # Mid male (120-175 Hz): CleanMaleSource -> Stage 2
    alpha_mid_mid_male: float = 0.45
    guard_onset_mid_male: float = 0.72
    guard_nuc_mid_male: float = 0.35
    contrast_mid_male: float = 0.42
    # Female (>=175 Hz): BZNSYP -> Stage 2
    alpha_mid_female: float = 0.88
    guard_onset_female: float = 0.68
    guard_nuc_female: float = 0.12
    contrast_female: float = 0.42
    # Shared
    tgt_detail_mix_bridge: float = 0.80
    tgt_detail_mix_direct: float = 0.72
    restore_amt: float = 0.56
    uv_rel_mix: float = 0.52
    prosody_transfer: bool = True


class CloneModel21(e20v2.CloneModel20V2):
    """CloneModel20V2 with stop-safe post-restore `uvRel` lock & clean prosody transfer."""

    def convert(
        self,
        utt: Utterance,
        *,
        alpha_mid: float = 0.80,
        guard_onset: float = 0.70,
        guard_nuc: float = 0.14,
        tgt_detail_mix: float = 0.80,
        contrast: float = 0.40,
        restore_amt: float = 0.56,
        uv_rel_mix: float = 0.52,
        match_uv_rel: bool = True,
        match_f0_iqr: bool = True,
        prosody_transfer: bool = True,
        obs_protect: float | None = None,
    ):
        out = super().convert(
            utt,
            alpha_mid=alpha_mid,
            guard_onset=guard_onset,
            guard_nuc=guard_nuc,
            tgt_detail_mix=tgt_detail_mix,
            contrast=contrast,
            restore_amt=restore_amt,
            match_uv_rel=False,
            match_f0_iqr=match_f0_iqr,
            prosody_transfer=prosody_transfer,
            obs_protect=obs_protect,
        )
        # Lock target unvoiced-to-voiced softness AFTER restore_level, protecting stop bursts!
        if match_uv_rel and out.voiced.any():
            stop, _obs, _sib, _tr = _masks(utt, 0.55)
            lvl = rms_db(out.log_env)
            uv = (~out.voiced) & (stop < 0.35)
            act_th = np.percentile(lvl, 92) - 24.0
            uv_act = uv & (lvl > act_th)
            if uv_act.sum() >= 6:
                cur_uv_rel = float(np.median(lvl[uv_act]) - np.median(lvl[out.voiced]))
                uv_shift = float(np.clip(uv_rel_mix * (self.voiced.tgt_uv_rel - cur_uv_rel), -3.2, 2.0))
                out.log_env[uv_act] += DB * uv_shift
        return out


class Exp21System:
    """Unified zero-NN PyBot-Clone v21 synthesis engine (automatic 3-band F0 routing)."""

    def __init__(self, cfg: Exp21Config = Exp21Config()):
        self.cfg = cfg
        self.pl = ev.Planner.load()
        self.events = ev.Events(self.pl)
        self.rp18_bz = e18.RimePath18(self.pl.voice)
        self.opt18 = e18.flow18_config()
        self.male_src = e20.CleanMaleSource()
        self.bridge = e21.PhonemeMaleBridge(self.male_src)
        self.bridge.fit_source_stats(self.pl.voice)

    def enroll_speaker(self, enrollment) -> dict:
        """Automatically routes source pipeline solely from enrollment median F0 (zero NN)."""
        f0 = enrollment.frames[:, 0]
        hz = float(np.median(f0[f0 > 60.0]))
        if hz < 120.0:
            route = "deep_male_bridge"
            model = CloneModel21(self.male_src.voice, enrollment, src_is_male=True, male_src=self.male_src)
        elif hz < 175.0:
            route = "mid_male_direct"
            model = CloneModel21(self.male_src.voice, enrollment, src_is_male=True, male_src=self.male_src)
        else:
            route = "female_bz"
            model = CloneModel21(self.pl.voice, enrollment, src_is_male=False)
        return dict(model=model, route=route, hz=hz, enrollment=enrollment)

    def synthesize(self, spk_handle: dict, text: str, *, seed_idx: int = 0):
        model: CloneModel21 = spk_handle["model"]
        route: str = spk_handle["route"]
        cfg = self.cfg

        if route == "mid_male_direct":
            pm = float(np.clip(model.style["pause_mul"], 0.95, 1.25))
            u_src = self.male_src.synthesize_source(text, rate=1.0, pause_mul=pm, same_bonus=0.85)
            ctrl = model.convert(
                u_src,
                alpha_mid=cfg.alpha_mid_mid_male,
                guard_onset=cfg.guard_onset_mid_male,
                guard_nuc=cfg.guard_nuc_mid_male,
                tgt_detail_mix=cfg.tgt_detail_mix_direct,
                contrast=cfg.contrast_mid_male,
                restore_amt=cfg.restore_amt,
                uv_rel_mix=cfg.uv_rel_mix,
                prosody_transfer=cfg.prosody_transfer,
            )
        else:
            raw_r = model.cadence.rate(1.0)
            rate_bz = float(np.clip(1.0 + 0.40 * (raw_r - 1.0), 0.90, 1.05))
            words = e18.plan18(self.events, text, self.opt18)
            u_bz = e18.articulate18(self.rp18_bz, words, rate_bz * self.opt18.rate)
            e18.transfer18(self.events, u_bz, self.opt18, defer_nonmodal=True)

            if route == "deep_male_bridge":
                u_src = self.bridge.bridge(u_bz, uv_mix=0.92, voiced_mix=0.96)
                ctrl = model.convert(
                    u_src,
                    alpha_mid=cfg.alpha_mid_deep_male,
                    guard_onset=cfg.guard_onset_deep_male,
                    guard_nuc=cfg.guard_nuc_deep_male,
                    tgt_detail_mix=cfg.tgt_detail_mix_bridge,
                    contrast=cfg.contrast_deep_male,
                    restore_amt=cfg.restore_amt,
                    uv_rel_mix=cfg.uv_rel_mix,
                    prosody_transfer=cfg.prosody_transfer,
                )
            else:
                u_src = u_bz
                ctrl = model.convert(
                    u_src,
                    alpha_mid=cfg.alpha_mid_female,
                    guard_onset=cfg.guard_onset_female,
                    guard_nuc=cfg.guard_nuc_female,
                    tgt_detail_mix=cfg.tgt_detail_mix_bridge,
                    contrast=cfg.contrast_female,
                    restore_amt=cfg.restore_amt,
                    uv_rel_mix=cfg.uv_rel_mix,
                    prosody_transfer=cfg.prosody_transfer,
                )

        wav = e19.render_clean_lf(ctrl, seed_idx=seed_idx)
        peak = float(np.max(np.abs(wav))) + 1e-9
        rms = float(np.sqrt(np.mean(wav ** 2))) + 1e-9
        wav = wav * min(0.95 / peak, 0.10 / rms)
        return u_src, ctrl, wav
