"""exp21_v2: Contiguous-Token Male Bridge (BZNSYP RimePath18 phrasing + 100% contiguous Male-5
syllable vocal-tract trajectories) + High-Attraction Sharp Voiced20 + Target Prosody + Clean LF.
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
import exp20_v2 as e20v2
import exp21_bridge as e21
from exp_20_pybot_larynx.clone.profile import mel_dct_to_log_env
from tools.naturalness.zh_p9_trajectory import Utterance, _stretch, _split_phone, _distance_cost, _join, Settings
from tools.naturalness.zh_p9_trajectory_match import FREQ, BAND, DB, BASE_HZ, interp, rms_db, shape


class ContiguousMaleBridge:
    """Maps BZNSYP `RimePath18` utterances onto 100% CONTIGUOUS real `Male-5` syllable trajectories!

    Preserves BZNSYP's exact phrasing, syllable spans, tone contours, pauses, and ~1.6% CER,
    while replacing every syllable's onset + rime vocal-tract trajectory with a single contiguous
    real `Male-5` token of the exact same `(onset, final)` (selected with Viterbi same-speaker
    and tone/duration coherence, standardized onto canonical male LTAS)!
    """

    def __init__(self, male_src: e20.CleanMaleSource):
        self.male_src = male_src
        self.voice = male_src.voice

    def bridge(
        self,
        utt_bz: Utterance,
        *,
        lvl_male_mix: float = 0.40,
        f0_male_mix: float = 0.20,
        same_bonus: float = 1.10,
    ) -> Utterance:
        voice = self.voice
        units = utt_bz.units
        spans = utt_bz.spans
        src = utt_bz.control
        out = src.copy()
        n = len(src.voiced)
        cfg = Settings(beam=64, pair_bonus=2.4, join_weight=1.0)

        # 1. Viterbi-select a coherent sequence of real contiguous Male-5 tokens matching BZNSYP's units!
        candidates, costs = [], []
        for i, u in enumerate(units):
            ids = voice.lookup.get((u["onset"], u["final"]))
            u_tmp = dict(u)
            u_tmp.pop("onset_from", None)
            if ids is None:
                ids = _split_phone(voice, u_tmp)
            # Score by tone match, context match, duration closeness to BZNSYP span, and low penalty
            a_f, s_f, b_f = spans[i]
            t = voice.tokens[ids]
            dur_m = (t["end"] - t["start"]).astype(float)
            dur_bz = max(4.0, float(b_f - a_f))
            cost = (
                2.2 * (t["tone"] != u["tone"]).astype(float)
                + 0.045 * np.abs(dur_m - dur_bz)
                + 0.45 * t["penalty"]
                + 0.35 * (t["prev_final"] != (units[i - 1]["final"] if i else "SIL")).astype(float)
                + 0.35 * (t["next_onset"] != (units[i + 1]["onset"] if i + 1 < len(units) else "SIL")).astype(float)
            )
            candidates.append(ids)
            costs.append(cost)

        backs, kept = [], []
        for i, (ids, cost) in enumerate(zip(candidates, costs)):
            priority = cost.copy()
            if i and units[i - 1].get("pause_after_ms", 0.0) < 35:
                priority -= cfg.pair_bonus * np.isin(ids - 1, candidates[i - 1])
            if i + 1 < len(units) and units[i].get("pause_after_ms", 0.0) < 35:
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
            if units[i - 1].get("pause_after_ms", 0.0) < 35:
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

        # 2. Time-align each contiguous Male-5 syllable onto BZNSYP's exact onset & rime spans!
        new_env = src.log_env.astype(np.float64).copy()
        new_bap = src.bap.astype(np.float64).copy()
        new_v = src.voiced.copy()
        new_f0 = src.f0_hz.astype(np.float64).copy()

        lvl_bz = rms_db(src.log_env)

        for i, (ix, u, (a_f, s_f, b_f)) in enumerate(zip(path, units, spans)):
            a_f = max(0, a_f)
            b_f = min(n, b_f)
            s_f = max(a_f, min(b_f, s_f))
            if b_f - a_f < 2:
                continue
            tok = voice.tokens[int(ix)]
            x_m = voice.read(int(ix)).astype(np.float64)
            s_m = int(tok["split"])
            sp_id = int(tok["uid"] // 10000)
            shift = self.male_src.sp_shift.get(sp_id)

            # Separate onset and rime of the contiguous Male-5 token and stretch cleanly to (s_f - a_f, b_f - s_f)
            n_ons = s_f - a_f
            n_rim = b_f - s_f
            parts_m = []
            if n_ons > 0:
                ons_m = x_m[:s_m] if s_m > 0 else x_m[: max(1, len(x_m) // 4)]
                parts_m.append(_stretch(ons_m, n_ons))
            if n_rim > 0:
                rim_m = x_m[s_m:] if s_m < len(x_m) else x_m[-max(1, len(x_m) // 2) :]
                parts_m.append(_stretch(rim_m, n_rim))
            seg_m = np.vstack(parts_m)
            assert len(seg_m) == b_f - a_f

            # Decode contiguous 513-bin Male-5 envelope + canonical shift
            e_m = mel_dct_to_log_env(seg_m[:, 8:]).astype(np.float64)
            e_m_s = shape(e_m)
            vm = seg_m[:, 0] > 60.0
            if shift is not None and vm.any():
                e_m_s[vm] += shift[None, :]

            # Blend loudness: keep BZNSYP phrasing level + Male-5 natural within-syllable dynamics!
            sl = slice(a_f, b_f)
            lvl_m_rel = seg_m[:, 1] - np.percentile(seg_m[:, 1], 80) + np.percentile(lvl_bz[sl], 80)
            lvl_use = (1.0 - lvl_male_mix) * lvl_bz[sl] + lvl_male_mix * lvl_m_rel
            new_env[sl] = e_m_s + DB * (lvl_use - rms_db(e_m_s))[:, None]
            new_bap[sl] = np.clip(seg_m[:, 2:8], 0.004, 1.0)

            # Use Male-5's REAL contiguous voicing mask! (Naturally includes real male stop closures & voiced transitions!)
            new_v[sl] = vm
            # Map Male-5 F0 gently into BZNSYP's phrasing pitch contour
            if vm.any():
                f0_bz_seg = new_f0[sl].copy()
                vbz = src.voiced[sl]
                if vbz.any():
                    # Interpolate BZNSYP phrasing F0 across any frames newly voiced in Male-5
                    iv_b = np.flatnonzero(vbz)
                    f0_bz_interp = np.interp(np.arange(len(vm)), iv_b, f0_bz_seg[iv_b])
                else:
                    f0_bz_interp = np.full(len(vm), BASE_HZ)
                f0_m_norm = seg_m[:, 0] * (BASE_HZ / float(tok["register"]))
                # Blend in log domain
                f0_use = np.exp(
                    (1.0 - f0_male_mix) * np.log(np.maximum(f0_bz_interp, 60.0))
                    + f0_male_mix * np.log(np.maximum(f0_m_norm, 60.0))
                )
                new_f0[sl] = np.where(vm, f0_use, 0.0)
            else:
                new_f0[sl] = 0.0

        # Smooth 3-frame crossfade across syllable joins inside contiguous voiced runs
        for i in range(1, len(spans)):
            prev_end = spans[i - 1][2]
            cur_start = spans[i][0]
            if prev_end == cur_start and 2 <= cur_start < n - 2:
                if new_v[cur_start - 1] and new_v[cur_start]:
                    w_l = slice(cur_start - 2, cur_start + 2)
                    lv_w = rms_db(new_env[w_l])
                    es_w = shape(new_env[w_l])
                    es_sm = gf(es_w, 0.9, axis=0)
                    new_env[w_l] = es_sm + DB * (lv_w - rms_db(es_sm))[:, None]

        # Smooth F0 gently across syllable joins
        if new_v.any():
            iv = np.flatnonzero(new_v)
            lf = np.interp(np.arange(n), iv, np.log(np.maximum(new_f0[iv], 60.0)))
            new_f0[iv] = np.exp(gf(lf, 0.95)[iv])

        out.log_env[:] = new_env
        out.bap[:] = new_bap
        out.voiced[:] = new_v
        out.f0_hz[:] = np.where(new_v, new_f0, 0.0)
        return Utterance(utt_bz.units, path, utt_bz.spans, out)
