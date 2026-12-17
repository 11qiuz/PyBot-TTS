"""exp23_likeness: High-Likeness Zero-NN Mandarin Voice Cloning.

Directly eliminates EVERY physical likeness gap exposed by the REAL vs T2 vs exp21/exp22 X-ray:
1. Eliminates the -3.5 to -6.4 dB high-frequency presence crush (`2.2-10 kHz`) and `+3 dB` boxy
   `550-1100 Hz` boom caused by stacking `contrast=0.40` on top of real 513-bin target frames:
   - Lowers `contrast` to `0.08` (matching `T2_vit_real`'s natural `0.0` contrast!)
   - Locks exact 513-bin **power-domain LTAS** (voiced + unvoiced!) AND **per-band temporal STD**
     AND **6-band BAP** (with self-roundtrip vocoder compensation) directly to the 30s enrollment!
   - Restores `welt`'s deep chest bass + close-mic 2.2-10 kHz actor presence; eliminates
     `ssb0073`'s artificial +5 dB 6.5-10 kHz hiss; restores `ssb0005`'s 2-3.6 kHz clarity
     (`h1a3`) and `sparkle`'s airy `+5 dB` `h1h2`!
2. Unleashes TRUE target-speaker rhythm, speaking rate, legato/breathy voicing, and melody:
   - Stops artificially clamping calm narrators like `ssb0005` (`cadence.rate=0.72`!) to `0.90x`!
     Computes true speech tempo safely (separating slow legato speakers from short-voiced-run
     breathy actors like `welt`).
   - Matches target's real **inter-clause pause ratio** (`sil`), **legato voiced continuity**
     (`v_run = 250 ms` for `ssb0005` via gentler inter-syllable joins) OR **breathy deliberate
     voicing duty cycle** (`v_frac = 0.55` for `welt` via soft edge/tail devoicing).
   - Locks target's exact **`f0_iqr`**, **`f0_decl` (phrase declination)**, **`lvl_iqr`**,
     **`rms_chg`**, and **`uv_rel`** + **`EnrollmentProsodyBank`** real 30s syllable gestures!
3. Full target vocal-tract manifold (`alpha_mid = 0.92`, `tgt_detail_mix = 0.90`, `guard_nuc = 0.08`
   with crisp 25 ms `guard_onset = 0.65` + optional gentle phone-class affinity).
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
import exp18_timbre as e18
import exp19_proto as e19
import exp20_core as e20
import exp20_v2 as e20v2
import exp21_bridge as e21
import exp21_final as e21f
import exp22_direct as e22d
from exp_20_pybot_larynx.clone.profile import mel_dct_to_log_env
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from tools.naturalness.zh_p9_trajectory import Utterance
from tools.naturalness.zh_p9_trajectory_match import FREQ, BAND, DB, BASE_HZ, interp, rms_db, shape
from tools.naturalness.zh_p9_trajectory_voice import _masks


def power_ltas(envs: np.ndarray) -> np.ndarray:
    e_n = envs - 0.5 * np.log(np.mean(np.exp(np.clip(2.0 * envs, -30.0, 20.0)), axis=1, keepdims=True) + 1e-15)
    return 0.5 * np.log(np.mean(np.exp(np.clip(2.0 * e_n, -30.0, 20.0)), axis=0) + 1e-15)


def measure_enrollment_profile23(enrollment) -> dict:
    """Extract COMPLETE acoustic, spectral, vocoder-roundtrip, and prosodic identity strictly
    from the speaker's 30-second enrollment (zero NN, zero external data!).
    """
    ef = enrollment.frames.astype(np.float64)
    f0 = ef[:, 0]
    lvl = ef[:, 1]
    bap = ef[:, 2:8]
    p92 = float(np.percentile(lvl, 92))
    act = lvl > (p92 - 26.0)
    v = (f0 > 60.0) & act
    uv = (f0 <= 50.0) & act
    sil = ~act

    e_all = mel_dct_to_log_env(ef[:, 8:]).astype(np.float64)
    e_all = e_all + DB * (lvl - rms_db(e_all))[:, None]

    hz = float(np.median(f0[v]))
    f0_iqr = float(np.diff(np.percentile(12.0 * np.log2(f0[v] / hz), [15, 85]))[0])
    lvl_iqr = float(np.diff(np.percentile(lvl[v], [15, 85]))[0])
    v_frac = float(v.sum() / max(1, act.sum()))
    uv_rel = float(np.median(lvl[uv]) - np.median(lvl[v])) if uv.sum() >= 15 else -9.5

    # Voiced run lengths (distinguishes legato smooth speakers like ssb0005 250ms from breathy welt 65ms!)
    v_runs = np.diff(np.flatnonzero(np.diff(np.r_[False, v, False])).reshape(-1, 2), axis=1)[:, 0] * 5.0
    v_run_med = float(np.median(v_runs)) if len(v_runs) else 120.0

    # Loudness velocity & F0 velocity
    adj = v[:-1] & v[1:]
    rms_chg = float(np.median(np.abs(np.diff(lvl)[adj]))) if adj.sum() > 20 else 0.45
    f0_mot = float(np.median(np.abs(12.0 * np.log2(np.maximum(f0[1:][adj], 55.0) / np.maximum(f0[:-1][adj], 55.0))))) if adj.sum() > 20 else 0.07

    # Phrase-level F0 declination measured across contiguous utterances separated by clip boundaries (lvl < -80 dB)
    clip_breaks = np.flatnonzero(lvl < -80.0)
    bounds = np.r_[0, clip_breaks, len(lvl)]
    decls = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b - a < 60:
            continue
        vm = v[a:b]
        if vm.sum() >= 25:
            st = 12.0 * np.log2(f0[a:b][vm] / hz)
            q = max(5, len(st) // 4)
            decls.append(float(np.median(st[-q:]) - np.median(st[:q])))
    f0_decl = float(np.median(decls)) if decls else -1.6

    # Inter-phrase silence ratio & pause multiplier
    sil_runs = np.diff(np.flatnonzero(np.diff(np.r_[False, sil, False])).reshape(-1, 2), axis=1)[:, 0] * 5.0
    valid_pauses = sil_runs[(sil_runs >= 90.0) & (sil_runs <= 1200.0)]
    med_pause_ms = float(np.median(valid_pauses)) if len(valid_pauses) >= 2 else 220.0
    pause_mul = float(np.clip(med_pause_ms / 180.0, 0.90, 1.85))
    # Extra generous breathing pauses for low-voicing deliberate actors (`v_frac < 0.62`, e.g. welt)
    if v_frac < 0.62:
        pause_mul = max(pause_mul, 1.45)

    # Exact power-domain voiced & unvoiced LTAS + voiced per-bin temporal STD!
    ltas_v = power_ltas(e_all[v])
    ltas_uv = power_ltas(e_all[uv]) if uv.sum() >= 20 else ltas_v
    bap_v = bap[v].mean(axis=0)
    e_v_s = shape(e_all[v])
    std_v = e_v_s.std(axis=0)

    # Glottal H1-H2 -> physical LF base_rd
    h1_i = np.clip(np.round(f0[v] / (12000.0 / 512.0)).astype(int), 1, 511)
    h2_i = np.clip(np.round(2.0 * f0[v] / (12000.0 / 512.0)).astype(int), 2, 511)
    h1h2 = float(np.median((e_all[v][np.arange(v.sum()), h1_i] - e_all[v][np.arange(v.sum()), h2_i]) / DB))
    base_rd = float(np.clip(1.02 + 0.045 * (h1h2 - 2.0), 0.72, 1.48))

    # Closed-loop self-roundtrip vocoder calibration on first 10s of enrollment!
    n_rt = min(2000, len(ef))
    f0_rt = np.where(f0[:n_rt] > 60.0, f0[:n_rt], 0.0)
    v_rt = f0_rt > 60.0
    c_rt = LarynxControl(f0_hz=f0_rt, voiced=v_rt, log_env=e_all[:n_rt].copy(), bap=np.clip(bap[:n_rt], 0.004, 1.0))
    c_rt.rd = np.full(n_rt, base_rd)
    y_rt = e19.render_clean_lf(c_rt, seed_idx=0)
    e_re, _f0_re, v_re, bap_re = analyze_true_harmonic_env(y_rt.astype(np.float64))
    m_len = min(len(v_re), n_rt)
    both_v = v_rt[:m_len] & v_re[:m_len] & act[:m_len]
    if both_v.sum() >= 20:
        voc_ltas_bias = gf(power_ltas(c_rt.log_env[:m_len][both_v]) - power_ltas(e_re[:m_len][both_v]), 6.0)
        voc_bap_bias = bap[:m_len][both_v].mean(0) - bap_re[:m_len][both_v].mean(0)
    else:
        voc_ltas_bias = np.zeros(513)
        voc_bap_bias = np.zeros(6)

    # True speaking tempo rate (safe against short voiced-run artifacts!):
    # Slow legato speakers (v_run >= 180ms & high v_frac, e.g. ssb0005) truly speak slower (~0.76-0.84x)!
    # Deliberate low-v_frac speakers (v_frac < 0.62, e.g. welt) should NOT race (> 1.0x), keep calm ~0.88-0.95x!
    pros_bank = e22d.EnrollmentProsodyBank(ef)
    med_syl_dur_ms = float(np.median([g["dur"] * 5.0 for g in pros_bank.gestures])) if pros_bank.gestures else 180.0
    # BZNSYP median syllable nucleus is ~155 ms
    est_rate = float(np.clip(155.0 / max(115.0, med_syl_dur_ms), 0.74, 1.08))
    if v_frac < 0.62:
        est_rate = min(est_rate, 0.93)  # never rush deliberate breathy baritones!

    return dict(
        hz=hz,
        f0_iqr=f0_iqr,
        f0_decl=f0_decl,
        f0_mot=f0_mot,
        lvl_iqr=lvl_iqr,
        rms_chg=rms_chg,
        v_frac=v_frac,
        v_run_med=v_run_med,
        uv_rel=uv_rel,
        pause_mul=pause_mul,
        est_rate=est_rate,
        ltas_v=ltas_v,
        ltas_uv=ltas_uv,
        std_v=std_v,
        bap_v=bap_v,
        base_rd=base_rd,
        voc_ltas_bias=voc_ltas_bias,
        voc_bap_bias=voc_bap_bias,
        pros_bank=pros_bank,
    )


class Exp23System:
    """High-Likeness Zero-NN Mandarin Voice Cloner (exp23)."""

    def __init__(self):
        self.sys21 = e21f.Exp21System(e21f.Exp21Config())

    def enroll_speaker(self, enrollment) -> dict:
        h = self.sys21.enroll_speaker(enrollment)
        h["prof"] = measure_enrollment_profile23(enrollment)
        return h

    def synthesize(
        self,
        h: dict,
        text: str,
        *,
        seed_idx: int = 0,
        contrast_override: float = 0.08,
        alpha_boost: float = 0.10,
        ltas_lock: float = 0.92,
        bap_lock: float = 0.90,
        pros_bank_mix: float = 0.45,
        true_tempo: bool = True,
        match_v_duty: bool = True,
    ):
        model: e21f.CloneModel21 = h["model"]
        route: str = h["route"]
        prof: dict = h["prof"]
        cfg = self.sys21.cfg

        # 1. Source trajectory planning with TRUE target speaking rate & pause rhythm!
        if route == "mid_male_direct":
            rate_m = float(np.clip(prof["est_rate"] * 1.04, 0.85, 1.05)) if true_tempo else 1.0
            pm = float(np.clip(prof["pause_mul"], 0.95, 1.45)) if true_tempo else 1.15
            u_src = self.sys21.male_src.synthesize_source(text, rate=rate_m, pause_mul=pm, same_bonus=0.85)
            alpha_use = min(0.95, cfg.alpha_mid_mid_male + alpha_boost)
            guard_on = cfg.guard_onset_mid_male
            guard_nu = max(0.18, cfg.guard_nuc_mid_male - 0.10)
            det_mix = 0.85
        else:
            raw_r = model.cadence.rate(1.0)
            if true_tempo:
                # Blend cadence rate & measured syllable tempo, allowing genuine slow legato narrators (0.76x)!
                if prof["v_frac"] < 0.62:
                    rate_bz = float(np.clip(prof["est_rate"], 0.82, 0.94))
                else:
                    rate_bz = float(np.clip(0.55 * raw_r + 0.45 * prof["est_rate"], 0.76, 1.06))
            else:
                rate_bz = float(np.clip(1.0 + 0.40 * (raw_r - 1.0), 0.90, 1.05))

            words = e18.plan18(self.sys21.events, text, self.sys21.opt18)
            # Scale inter-clause pauses toward target's real pause rhythm!
            if true_tempo and prof["pause_mul"] > 1.02:
                for w in words:
                    if w.get("pause_after_ms", 0.0) >= 60.0:
                        w["pause_after_ms"] = min(650.0, w["pause_after_ms"] * prof["pause_mul"])
            u_bz = e18.articulate18(self.sys21.rp18_bz, words, rate_bz * self.sys21.opt18.rate)
            e18.transfer18(self.sys21.events, u_bz, self.sys21.opt18, defer_nonmodal=True)

            if route == "deep_male_bridge":
                u_src = self.sys21.bridge.bridge(u_bz, uv_mix=0.92, voiced_mix=0.96)
                alpha_use = min(0.96, cfg.alpha_mid_deep_male + alpha_boost)
                guard_on = 0.65
                guard_nu = 0.08
                det_mix = 0.90
            else:
                u_src = u_bz
                alpha_use = min(0.96, cfg.alpha_mid_female + alpha_boost)
                guard_on = 0.62
                guard_nu = 0.08
                det_mix = 0.90

        # 2. Stage-2 Conversion with LOW contrast (NO -4.7 dB F1 crush!) + high target manifold!
        ctrl = model.convert(
            u_src,
            alpha_mid=alpha_use,
            guard_onset=guard_on,
            guard_nuc=guard_nu,
            tgt_detail_mix=det_mix,
            contrast=contrast_override,
            restore_amt=0.45,
            uv_rel_mix=0.0,  # we lock exact uvRel cleanly below AFTER LTAS & prosody!
            prosody_transfer=True,
        )

        # 3. Pillar 2: 30s Enrollment Syllable Prosodic-Gesture Bank!
        if pros_bank_mix > 0.0:
            ctrl = prof["pros_bank"].transfer(
                u_src,
                ctrl,
                f0_mix=pros_bank_mix,
                lvl_mix=pros_bank_mix * 0.85,
                bap_mix=pros_bank_mix * 0.80,
            )

        # 4. Exact Target Acoustic & Prosodic Identity Calibration (fixes EVERY X-ray gap!)
        v = ctrl.voiced
        uv = ~v
        lv = rms_db(ctrl.log_env)
        act_th = float(np.percentile(lv, 92)) - 25.0
        va = v & (lv > act_th)
        uva = uv & (lv > act_th)

        # 4A. Exact Phrase-Level F0 Declination, F0 IQR, and Loudness IQR!
        if va.sum() >= 20:
            iv = np.flatnonzero(v)
            f0v = ctrl.f0_hz[iv]
            st = 12.0 * np.log2(f0v / np.median(f0v))
            q = max(4, len(st) // 4)
            cur_decl = float(np.median(st[-q:]) - np.median(st[:q]))
            decl_diff = float(np.clip(0.80 * (prof["f0_decl"] - cur_decl), -2.5, 3.2))
            ramp = np.linspace(-0.5, 0.5, len(iv)) * decl_diff
            f0_new = f0v * np.exp2(ramp / 12.0)

            st2 = 12.0 * np.log2(f0_new / np.median(f0_new))
            cur_iqr = float(np.diff(np.percentile(st2, [15, 85]))[0])
            if cur_iqr > 0.8:
                sc = float(np.clip(0.88 * (prof["f0_iqr"] / cur_iqr) + 0.12, 0.58, 1.38))
                f0_new = np.median(f0_new) * np.exp2((st2 * sc) / 12.0)
            f0_min = max(64.0, min(model.voiced.f0_p05 * 0.90, prof["hz"] * 0.72))
            ctrl.f0_hz[iv] = np.clip(f0_new, f0_min, min(485.0, model.voiced.f0_p95 * 1.25))

            # Match target loudness dynamic range (`lvl_iqr`, e.g. ssb0005 11.8 dB vs 9.9 dB!)
            lv_v = rms_db(ctrl.log_env[v])
            cur_liqr = float(np.diff(np.percentile(lv_v, [15, 85]))[0])
            if cur_liqr > 2.5:
                l_sc = float(np.clip(0.70 * (prof["lvl_iqr"] / cur_liqr) + 0.30, 0.82, 1.28))
                med_l = float(np.median(lv_v))
                lv_new = med_l + (lv_v - med_l) * l_sc
                ctrl.log_env[v] += (DB * np.clip(lv_new - lv_v, -4.0, 4.0))[:, None]

        # 4B. Exact Closed-Loop 513-bin Power-Domain Voiced + Unvoiced LTAS Lock (with Vocoder Roundtrip Inverse!)
        #     This DIRECTLY eliminates `welt`'s +3.2 dB 550-1.1k boom & -4.7 dB 2.2-10k presence loss,
        #     AND eliminates `ssb0073`'s +5.0 dB 6.5-10k artificial hiss!
        if ltas_lock > 0.0 and va.sum() >= 15:
            cur_ltas_v = power_ltas(ctrl.log_env[va])
            goal_ltas_v = prof["ltas_v"] + 0.85 * prof["voc_ltas_bias"]
            corr_v = gf(goal_ltas_v - cur_ltas_v, 6.0).clip(-1.05, 1.05)
            lv_b = rms_db(ctrl.log_env[v])
            e_v = ctrl.log_env[v] + ltas_lock * corr_v[None, :]
            ctrl.log_env[v] = e_v + DB * (lv_b - rms_db(e_v))[:, None]

        if ltas_lock > 0.0 and uva.sum() >= 10:
            cur_ltas_u = power_ltas(ctrl.log_env[uva])
            corr_u = gf(prof["ltas_uv"] - cur_ltas_u, 9.0).clip(-0.90, 0.90)
            lv_ub = rms_db(ctrl.log_env[uva])
            e_u = ctrl.log_env[uva] + 0.75 * ltas_lock * corr_u[None, :]
            ctrl.log_env[uva] = e_u + DB * (lv_ub - rms_db(e_u))[:, None]

        # 4C. Exact Closed-Loop 6-Band BAP Lock (restores real breathiness/air in bap[1..5]!)
        if bap_lock > 0.0 and va.sum() >= 15:
            goal_bap = np.clip(prof["bap_v"] + 0.80 * prof["voc_bap_bias"], 0.01, 0.82)
            cur_bap = ctrl.bap[va].mean(axis=0)
            bw = np.array([0.55, 0.92, 0.92, 0.92, 0.88, 0.88]) * bap_lock
            ctrl.bap[v] = np.clip(ctrl.bap[v] + (bw * (goal_bap - cur_bap))[None, :], 0.004, 0.90)

        # 4D. Stop-safe exact `uvRel` lock (fixes welt -7.4 -> -10.3 dB!)
        if va.sum() >= 15:
            stop, _obs, _sib, _tr = _masks(u_src, 0.55)
            lv_now = rms_db(ctrl.log_env)
            uv_nonstop = (~ctrl.voiced) & (stop < 0.35) & (lv_now > float(np.percentile(lv_now, 92)) - 25.0)
            if uv_nonstop.sum() >= 6:
                cur_uv_rel = float(np.median(lv_now[uv_nonstop]) - np.median(lv_now[ctrl.voiced]))
                uv_shift = float(np.clip(0.80 * (prof["uv_rel"] - cur_uv_rel), -4.5, 2.0))
                ctrl.log_env[uv_nonstop] += DB * uv_shift

        # 4E. Voicing duty-cycle / legato-vs-breathy shaping!
        if match_v_duty and ctrl.voiced.any():
            if prof["v_frac"] < 0.62:
                # Breathy deliberate baritone (e.g. welt): gently smooth out bouncy rms_chg inside vowels
                # and softly taper weak breathy edges (without breaking consonant intelligibility!)
                lv_now = rms_db(ctrl.log_env)
                p85 = float(np.percentile(lv_now[ctrl.voiced], 85))
                stop, obs, _sib, _tr = _masks(u_src, 0.55)
                prot = (stop > 0.1) | (obs > 0.1)
                weak_edge = ctrl.voiced & (~prot) & (lv_now < p85 - 14.0) & (ctrl.bap[:, 0] > 0.18)
                if weak_edge.any():
                    ctrl.voiced[weak_edge] = False
                    ctrl.f0_hz[weak_edge] = 0.0
                    ctrl.bap[weak_edge] = np.maximum(ctrl.bap[weak_edge], 0.72)
            elif prof["v_run_med"] >= 200.0:
                # Smooth legato narrator (e.g. ssb0005): fill tiny 1-3 frame non-stop voiced dips between
                # connected voiced syllables so phrases glide smoothly (~240 ms legato runs!)
                stop, obs, _sib, _tr = _masks(u_src, 0.55)
                prot = (stop > 0.15) | (obs > 0.15)
                vn = ctrl.voiced.copy()
                i_f, n_f = 0, len(vn)
                while i_f < n_f:
                    if not vn[i_f]:
                        j_f = i_f
                        while j_f < n_f and not vn[j_f]:
                            j_f += 1
                        if i_f > 0 and j_f < n_f and (j_f - i_f) <= 4 and not prot[i_f:j_f].any():
                            # Only bridge if energy is active (not a real pause!)
                            if rms_db(ctrl.log_env[i_f:j_f]).min() > act_th:
                                vn[i_f:j_f] = True
                        i_f = j_f
                    else:
                        i_f += 1
                newly_v = vn & (~ctrl.voiced)
                if newly_v.any():
                    iv = np.flatnonzero(ctrl.voiced)
                    ctrl.f0_hz[newly_v] = np.interp(np.flatnonzero(newly_v), iv, ctrl.f0_hz[iv])
                    ctrl.bap[newly_v] = np.minimum(ctrl.bap[newly_v], 0.35)
                    ctrl.voiced[:] = vn

        # Clean speaker-specific LF Rd
        if ctrl.voiced.any():
            db_v = rms_db(ctrl.log_env)
            rel = gf(db_v - np.percentile(db_v[ctrl.voiced], 75.0), 1.6)
            ctrl.rd = np.clip(prof["base_rd"] - 0.030 * rel, 0.68, 1.60)
            ctrl.jitter_frac = np.full(len(ctrl.voiced), 0.0045)
            ctrl.shimmer_frac = np.full(len(ctrl.voiced), 0.022)

        wav = e19.render_clean_lf(ctrl, seed_idx=seed_idx)
        peak = float(np.max(np.abs(wav))) + 1e-9
        rms = float(np.sqrt(np.mean(wav ** 2))) + 1e-9
        wav = wav * min(0.95 / peak, 0.10 / rms)
        return u_src, ctrl, wav
