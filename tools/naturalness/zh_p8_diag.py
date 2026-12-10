"""Stage P8 Phase 0: Unpatched Production Error Attribution & 4-Band Spectral Residual Diagnostics.

Compares unpatched production (`exp_20_pybot_larynx`) on `ZH_DEV10` across all 4 targets
(`welt`, `ssb0073`, `sparkle`, `ssb0005`) for:
  1. `bare_routed_base`: `imitation_strength=0.0` on the routed base bank
  2. `p7_clean_traj`: production default `zh_p7_preset="clean_traj"` (`imitation_strength=0.90`)
  3. `p7_manifold_traj`: production `zh_p7_preset="manifold_traj"` (`imitation_strength=0.92`)

Computes:
  - Target/source/foil ECAPA cosine similarity & `CER_norm` decomposition (`base_bank` vs `P7 conversion`)
  - Phonological ASR error breakdown (initials, finals, sibilants, front `-n` vs back `-ng` nasals,
    diphthongs, tones, homophone vs phonetic substitutions, deletions, insertions)
  - 4-band LTAS & voiced spectral residuals (`80-1000`, `1000-2100`, `2200-4500`, `4500-7800 Hz`)
    versus target human reference WAVs
  - Saves structured report to `exp_20_pybot_larynx/samples/zh_nat_p8/p8_phase0_diag.json`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.clone.profile import extract_clone_profile_from_wavs
from exp_20_pybot_larynx.clone.zh_p7_runtime import enroll_zh_p7_speaker
from exp_20_pybot_larynx.frontend.prosody_rules import predict_prosody_rules
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine

from .en_nat_step1 import STUDIO_SEED
from .en_nat_step2_clone_ab import _l2_norm, _to_16k
from .m15_lj_data import write_json
from .zh_nat_p6_bank import _read_24k_pcm, load_p6_zh_eval_texts, normalize_zh_cer_text
from .zh_p7_highorder_clone import _materialize_p7_refs
from .zh_p7_phase3_eval import TARGET_SPECS, _build_source_base_embeddings

P8_OUT_ROOT = EXP_DIR / "samples" / "zh_nat_p8"

PHASE0_ARMS: tuple[tuple[str, float, str], ...] = (
    ("bare_routed_base", 0.0, "clean_traj"),
    ("p7_clean_traj", 0.90, "clean_traj"),
    ("p7_manifold_traj", 0.92, "manifold_traj"),
)

SPECTRAL_BANDS_HZ: tuple[tuple[str, float, float], ...] = (
    ("80_1000", 80.0, 1000.0),
    ("1000_2100", 1000.0, 2100.0),
    ("2200_4500", 2200.0, 4500.0),
    ("4500_7800", 4500.0, 7800.0),
)

_FREQS = np.fft.rfftfreq(N_FFT, 1.0 / SR)
_FULL_BAND_MASK = (_FREQS >= 80.0) & (_FREQS <= 7800.0)
_BAND_MASKS: dict[str, np.ndarray] = {
    name: (_FREQS >= lo) & (_FREQS < hi if name != "4500_7800" else _FREQS <= hi)
    for name, lo, hi in SPECTRAL_BANDS_HZ
}

_DIGIT_TO_ZH: dict[str, str] = {
    "0": "零", "1": "一", "2": "二", "3": "三", "4": "四",
    "5": "五", "6": "六", "7": "七", "8": "八", "9": "九",
}

_SIBILANT_ONSETS = frozenset({"z", "c", "s", "zh", "ch", "sh", "j", "q", "x"})
_ALVEOLAR_SIBS = frozenset({"z", "c", "s"})
_RETROFLEX_SIBS = frozenset({"zh", "ch", "sh"})
_PALATAL_SIBS = frozenset({"j", "q", "x"})
_ASPIRATED_PAIRS: dict[str, str] = {
    "b": "p", "p": "b",
    "d": "t", "t": "d",
    "g": "k", "k": "g",
    "z": "c", "c": "z",
    "zh": "ch", "ch": "zh",
    "j": "q", "q": "j",
}
_DIPHTHONG_FINALS = frozenset({
    "ai", "ei", "ao", "ou",
    "ia", "ie", "ua", "uo", "ve", "ue",
    "iao", "iou", "iu", "uai", "uei", "ui",
})


def _is_front_nasal(final: str) -> bool:
    return final.endswith("n") and not final.endswith("ng")


def _is_back_nasal(final: str) -> bool:
    return final.endswith("ng")


def _char_pinyin_units(seq: list[str]) -> list[tuple[str, str, str, int]]:
    """Map normalized character sequence `seq` 1-to-1 to `(char, onset, final, tone)`."""
    if not seq:
        return []
    mapped = "".join(_DIGIT_TO_ZH.get(ch, ch) for ch in seq)
    pro = predict_prosody_rules(mapped, None)
    units = list(pro.get("units") or [])
    if len(units) == len(seq):
        return [
            (
                ch,
                str(u.get("onset") or ""),
                str(u.get("final") or ""),
                int(u.get("tone") or 0),
            )
            for ch, u in zip(seq, units)
        ]

    out: list[tuple[str, str, str, int]] = []
    for ch in seq:
        ch_m = _DIGIT_TO_ZH.get(ch, ch)
        p_one = predict_prosody_rules(ch_m, None)
        u_one = list(p_one.get("units") or [])
        if u_one:
            u = u_one[0]
            out.append((ch, str(u.get("onset") or ""), str(u.get("final") or ""), int(u.get("tone") or 0)))
        else:
            out.append((ch, "", "", 0))
    return out


def _align_ops(seq_a: list[str], seq_b: list[str]) -> list[tuple[str, int | None, int | None]]:
    """Levenshtein DP alignment returning `(op, idx_a, idx_b)` in `{'eq', 'sub', 'del', 'ins'}`."""
    n, m = len(seq_a), len(seq_b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ai = seq_a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j - 1] + cost, dp[i - 1][j] + 1, dp[i][j - 1] + 1)

    ops: list[tuple[str, int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                ops.append(("eq" if cost == 0 else "sub", i - 1, j - 1))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", i - 1, None))
            i -= 1
        else:
            ops.append(("ins", None, j - 1))
            j -= 1
    ops.reverse()
    return ops


def compute_asr_error_breakdown(utt_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Break ASR CER edits down into phonological categories using Mandarin G2P alignment."""
    counts: dict[str, int] = {
        "ref_chars": 0,
        "total_edits": 0,
        "substitutions": 0,
        "deletions": 0,
        "insertions": 0,
        "homophone_subs": 0,
        "phonetic_subs": 0,
        "initial_err": 0,
        "initial_sub": 0,
        "final_err": 0,
        "final_sub": 0,
        "tone_err": 0,
        "sibilant_err": 0,
        "retroflex_alveolar_swap": 0,
        "palatal_err": 0,
        "aspiration_err": 0,
        "front_nasal_err": 0,
        "back_nasal_err": 0,
        "nasal_front_back_swap": 0,
        "diphthong_err": 0,
        "ref_sibilants": 0,
        "ref_front_nasals": 0,
        "ref_back_nasals": 0,
        "ref_diphthongs": 0,
    }
    confusions: dict[str, int] = {}

    for row in utt_rows:
        r_seq = normalize_zh_cer_text(str(row.get("ref") or ""))
        h_seq = normalize_zh_cer_text(str(row.get("hyp") or ""))
        r_units = _char_pinyin_units(r_seq)
        h_units = _char_pinyin_units(h_seq)
        counts["ref_chars"] += len(r_units)
        for _, ro, rf, _ in r_units:
            if ro in _SIBILANT_ONSETS:
                counts["ref_sibilants"] += 1
            if _is_front_nasal(rf):
                counts["ref_front_nasals"] += 1
            if _is_back_nasal(rf):
                counts["ref_back_nasals"] += 1
            if rf in _DIPHTHONG_FINALS:
                counts["ref_diphthongs"] += 1

        for op, ia, ib in _align_ops(r_seq, h_seq):
            if op == "eq":
                continue
            counts["total_edits"] += 1
            if op == "ins":
                counts["insertions"] += 1
                continue
            assert ia is not None
            rc, ro, rf, rt = r_units[ia]
            if op == "del":
                counts["deletions"] += 1
                if ro:
                    counts["initial_err"] += 1
                if rf:
                    counts["final_err"] += 1
                if ro in _SIBILANT_ONSETS:
                    counts["sibilant_err"] += 1
                if ro in _PALATAL_SIBS:
                    counts["palatal_err"] += 1
                if _is_front_nasal(rf):
                    counts["front_nasal_err"] += 1
                if _is_back_nasal(rf):
                    counts["back_nasal_err"] += 1
                if rf in _DIPHTHONG_FINALS:
                    counts["diphthong_err"] += 1
                pair_key = f"{rc}({ro}{rf}{rt})->DEL"
                confusions[pair_key] = confusions.get(pair_key, 0) + 1
                continue

            # Substitution
            assert ib is not None
            hc, ho, hf, ht = h_units[ib]
            counts["substitutions"] += 1
            same_syllable = (ro == ho) and (rf == hf)
            if same_syllable:
                counts["homophone_subs"] += 1
            else:
                counts["phonetic_subs"] += 1
            if rt != ht and rt > 0 and ht > 0:
                counts["tone_err"] += 1

            init_diff = ro != ho
            fin_diff = rf != hf
            if init_diff:
                counts["initial_err"] += 1
                counts["initial_sub"] += 1
                if (ro in _SIBILANT_ONSETS) or (ho in _SIBILANT_ONSETS):
                    counts["sibilant_err"] += 1
                if ((ro in _RETROFLEX_SIBS) and (ho in _ALVEOLAR_SIBS)) or (
                    (ro in _ALVEOLAR_SIBS) and (ho in _RETROFLEX_SIBS)
                ):
                    counts["retroflex_alveolar_swap"] += 1
                if (ro in _PALATAL_SIBS) or (ho in _PALATAL_SIBS):
                    counts["palatal_err"] += 1
                if _ASPIRATED_PAIRS.get(ro) == ho:
                    counts["aspiration_err"] += 1

            if fin_diff:
                counts["final_err"] += 1
                counts["final_sub"] += 1
                if _is_front_nasal(rf):
                    counts["front_nasal_err"] += 1
                if _is_back_nasal(rf):
                    counts["back_nasal_err"] += 1
                if (_is_front_nasal(rf) and _is_back_nasal(hf)) or (
                    _is_back_nasal(rf) and _is_front_nasal(hf)
                ):
                    counts["nasal_front_back_swap"] += 1
                if rf in _DIPHTHONG_FINALS:
                    counts["diphthong_err"] += 1

            pair_key = f"{rc}({ro}{rf}{rt})->{hc}({ho}{hf}{ht})"
            confusions[pair_key] = confusions.get(pair_key, 0) + 1

    n_ref = max(1, counts["ref_chars"])
    rates = {
        "cer_norm": round(counts["total_edits"] / n_ref, 4),
        "phonetic_sub_rate": round(counts["phonetic_subs"] / n_ref, 4),
        "homophone_sub_rate": round(counts["homophone_subs"] / n_ref, 4),
        "initial_err_rate": round(counts["initial_err"] / n_ref, 4),
        "final_err_rate": round(counts["final_err"] / n_ref, 4),
        "sibilant_err_rate_on_sibs": round(counts["sibilant_err"] / max(1, counts["ref_sibilants"]), 4),
        "front_nasal_err_rate": round(counts["front_nasal_err"] / max(1, counts["ref_front_nasals"]), 4),
        "back_nasal_err_rate": round(counts["back_nasal_err"] / max(1, counts["ref_back_nasals"]), 4),
        "diphthong_err_rate": round(counts["diphthong_err"] / max(1, counts["ref_diphthongs"]), 4),
    }
    top_conf = sorted(confusions.items(), key=lambda kv: (-kv[1], kv[0]))[:12]
    return {
        "counts": counts,
        "rates": rates,
        "top_confusions": [{"pair": k, "count": int(v)} for k, v in top_conf],
    }


def compute_4band_spectral_stats(wavs_24k: list[np.ndarray]) -> dict[str, Any]:
    """Compute normalized 4-band LTAS, voiced spectral envelope, and F0 distribution stats."""
    active_envs: list[np.ndarray] = []
    voiced_envs: list[np.ndarray] = []
    unvoiced_envs: list[np.ndarray] = []
    voiced_f0s: list[np.ndarray] = []
    tot_frames = 0
    tot_voiced = 0

    for w in wavs_24k:
        arr = np.asarray(w, dtype=np.float64)
        if arr.size < 480:
            continue
        le, f0, v, _ = analyze_true_harmonic_env(arr, sr=SR)
        if len(le) == 0:
            continue
        tot_frames += len(le)
        peak_le = np.max(le, axis=1)
        thr = max(-11.0, float(np.percentile(peak_le, 25)))
        active = peak_le > thr
        vm = np.asarray(v, dtype=bool) & (np.asarray(f0, dtype=np.float64) > 40.0)
        tot_voiced += int(np.count_nonzero(vm))
        uvm = active & (~vm)

        if np.any(active):
            active_envs.append(le[active])
        if np.any(vm):
            voiced_envs.append(le[vm])
            voiced_f0s.append(f0[vm])
        if np.any(uvm):
            unvoiced_envs.append(le[uvm])

    def _band_summary(frames_list: list[np.ndarray]) -> tuple[dict[str, float], np.ndarray]:
        if not frames_list:
            return {name: 0.0 for name, _, _ in SPECTRAL_BANDS_HZ}, np.zeros(N_BINS, dtype=np.float64)
        mat = np.vstack(frames_list)
        pwr = np.mean(np.exp(2.0 * np.clip(mat, -16.0, 5.0)), axis=0)
        ref_pwr = max(float(np.mean(pwr[_FULL_BAND_MASK])), 1e-18)
        curve_db = 10.0 * np.log10(np.maximum(pwr / ref_pwr, 1e-18))
        bands = {
            name: round(10.0 * math.log10(max(float(np.mean(pwr[mask])), 1e-18) / ref_pwr), 3)
            for name, mask in _BAND_MASKS.items()
        }
        return bands, curve_db

    ltas_bands, ltas_curve = _band_summary(active_envs)
    voiced_bands, voiced_curve = _band_summary(voiced_envs)
    uv_bands, uv_curve = _band_summary(unvoiced_envs)

    if voiced_f0s:
        f0_all = np.concatenate(voiced_f0s)
        f0_med = float(np.median(f0_all))
        st_rel = 12.0 * np.log2(np.maximum(f0_all, 40.0) / max(f0_med, 40.0))
        f0_stats = {
            "f0_med_hz": round(f0_med, 2),
            "f0_std_st": round(float(np.std(st_rel)), 3),
            "f0_iqr_st": round(float(np.percentile(st_rel, 75) - np.percentile(st_rel, 25)), 3),
            "f0_p10_p90_st": round(float(np.percentile(st_rel, 90) - np.percentile(st_rel, 10)), 3),
        }
    else:
        f0_stats = {"f0_med_hz": 0.0, "f0_std_st": 0.0, "f0_iqr_st": 0.0, "f0_p10_p90_st": 0.0}

    return {
        "n_frames": int(tot_frames),
        "n_voiced": int(tot_voiced),
        "voiced_frac": round(float(tot_voiced / max(1, tot_frames)), 4),
        "ltas_4band_db": ltas_bands,
        "voiced_4band_db": voiced_bands,
        "unvoiced_4band_db": uv_bands,
        "ltas_curve_db": ltas_curve,
        "voiced_curve_db": voiced_curve,
        "unvoiced_curve_db": uv_curve,
        "f0_stats": f0_stats,
    }


def compute_4band_residuals(syn_stats: dict[str, Any], tgt_stats: dict[str, Any]) -> dict[str, Any]:
    """Compute signed 4-band LTAS / voiced / unvoiced level deltas and within-band shape RMSE (dB)."""
    ltas_delta = {
        name: round(float(syn_stats["ltas_4band_db"][name] - tgt_stats["ltas_4band_db"][name]), 3)
        for name, _, _ in SPECTRAL_BANDS_HZ
    }
    voiced_delta = {
        name: round(float(syn_stats["voiced_4band_db"][name] - tgt_stats["voiced_4band_db"][name]), 3)
        for name, _, _ in SPECTRAL_BANDS_HZ
    }
    uv_delta = {
        name: round(float(syn_stats["unvoiced_4band_db"][name] - tgt_stats["unvoiced_4band_db"][name]), 3)
        for name, _, _ in SPECTRAL_BANDS_HZ
    }

    diff_v = np.asarray(syn_stats["voiced_curve_db"], dtype=np.float64) - np.asarray(
        tgt_stats["voiced_curve_db"], dtype=np.float64
    )
    voiced_shape_rmse = {}
    voiced_raw_rmse = {}
    for name, mask in _BAND_MASKS.items():
        seg = diff_v[mask]
        voiced_raw_rmse[name] = round(float(np.sqrt(np.mean(seg * seg))), 3)
        seg_zm = seg - float(np.mean(seg))
        voiced_shape_rmse[name] = round(float(np.sqrt(np.mean(seg_zm * seg_zm))), 3)

    return {
        "ltas_delta_db": ltas_delta,
        "voiced_delta_db": voiced_delta,
        "unvoiced_delta_db": uv_delta,
        "voiced_raw_rmse_db": voiced_raw_rmse,
        "voiced_shape_rmse_db": voiced_shape_rmse,
        "f0_delta_std_st": round(float(syn_stats["f0_stats"]["f0_std_st"] - tgt_stats["f0_stats"]["f0_std_st"]), 3),
        "f0_delta_iqr_st": round(float(syn_stats["f0_stats"]["f0_iqr_st"] - tgt_stats["f0_stats"]["f0_iqr_st"]), 3),
    }


def run_phase0_diag(*, out_root: Path = P8_OUT_ROOT, log=print) -> dict[str, Any]:
    """Run unpatched Stage P7 Phase 0 error attribution on `ZH_DEV10` (4 targets x 3 arms)."""
    from tools.judge.judge_cli import JudgeModels, _edit_distance, load_audio_16k_mono

    out_root.mkdir(parents=True, exist_ok=True)
    dev10, _ = load_p6_zh_eval_texts()
    ref_map = _materialize_p7_refs()
    ref_wavs_24k = {sp: [_read_24k_pcm(p)[0] for p in ref_map[sp]] for sp in TARGET_SPECS}

    eng = LarynxStudioEngine()
    eng.ensure_ready()

    profs: dict[str, Any] = {}
    with eng._clone_lock:
        profs["welt"] = eng._clone_profiles["hsr_welt_zh"]
        profs["sparkle"] = eng._clone_profiles["hsr_sparkle_zh"]
    ssb73_prof = extract_clone_profile_from_wavs(ref_map["ssb0073"], name="p8_diag_ssb0073", profile_id="p7_eval_ssb0073")
    ssb5_prof = extract_clone_profile_from_wavs(ref_map["ssb0005"], name="p8_diag_ssb0005", profile_id="p7_eval_ssb0005")
    profs["ssb0073"] = ssb73_prof
    profs["ssb0005"] = ssb5_prof
    for sp, prof in profs.items():
        if getattr(prof, "p7_data", None) is None:
            prof.p7_data = enroll_zh_p7_speaker(ref_wavs_24k[sp], prof)
    with eng._clone_lock:
        for prof in profs.values():
            eng._clone_profiles[prof.profile_id] = prof

    log("[P8-Phase0] Computing human reference 4-band LTAS & voiced spectral baselines...", flush=True)
    human_spec_stats = {sp: compute_4band_spectral_stats(ref_wavs_24k[sp]) for sp in TARGET_SPECS}

    judge_jobs: list[tuple[str, str, str, np.ndarray]] = []
    arm_meta: dict[str, dict[str, Any]] = {}
    arm_wavs_24k: dict[str, list[np.ndarray]] = {}

    for sp, ts in TARGET_SPECS.items():
        prof = profs[sp]
        for arm_name, strength, preset in PHASE0_ARMS:
            key = f"{sp}/{arm_name}"
            wavs_out: list[np.ndarray] = []
            banks_used: set[str] = set()
            f0s: list[float] = []
            for uid, txt in dev10:
                rec = eng.synthesize_segment(
                    txt,
                    {
                        "engine_mode": "multilingual_s13",
                        "quality_tier": "realtime",
                        "base_voice_policy": ts["policy"],
                        "clone_profile_id": prof.profile_id,
                        "imitation_strength": float(strength),
                        "habit_imitation_strength": 0.0,
                        "deep_habit": False,
                        "clone_f0": True,
                        "clone_rate": False,
                        "zh_p7_preset": preset,
                        "seed": STUDIO_SEED,
                    },
                )
                if not check_wav_sanity(rec.samples, SR, expected_sr=SR)["ok"]:
                    raise RuntimeError(f"WAV sanity failed for {key}/{uid}")
                if rec.zh_p7_bank:
                    banks_used.add(str(rec.zh_p7_bank))
                if float(rec.f0_median_hz) > 40.0:
                    f0s.append(float(rec.f0_median_hz))
                wavs_out.append(np.asarray(rec.samples, dtype=np.float64))
                judge_jobs.append((key, uid, txt, _to_16k(rec.samples)))

            syn_f0 = float(np.median(f0s)) if f0s else 0.0
            tgt_f0 = float(human_spec_stats[sp]["f0_stats"]["f0_med_hz"])
            df0 = round(12.0 * math.log2(syn_f0 / tgt_f0), 2) if (syn_f0 > 40.0 and tgt_f0 > 40.0) else 0.0
            src_bank = sorted(banks_used)[0] if banks_used else ts["default_bank"]
            arm_wavs_24k[key] = wavs_out
            arm_meta[key] = {
                "speaker": sp,
                "foil": ts["foil"],
                "arm": arm_name,
                "imitation_strength": float(strength),
                "zh_p7_preset": preset,
                "src_bank": src_bank,
                "banks_used": sorted(banks_used),
                "f0_med_hz": round(syn_f0, 2),
                "delta_f0_st": df0,
            }
            log(f"[P8-Phase0] {key}: bank={src_bank} f0={syn_f0:.1f}Hz", flush=True)

    log(f"[P8-Phase0] Scoring {len(judge_jobs)} WAVs with Judge (ECAPA + Whisper ASR)...", flush=True)
    jm = JudgeModels(load_asr=True)
    src_embs = _build_source_base_embeddings(jm)
    centroids = {
        sp: _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in ps], axis=0), axis=0))
        for sp, ps in ref_map.items()
    }
    embs = {(k, uid): jm.embed(w16) for k, uid, _, w16 in judge_jobs}
    with ThreadPoolExecutor(max_workers=6) as pool:
        asrs = dict(pool.map(lambda j: ((j[0], j[1]), jm.transcribe(j[3], "zh")), judge_jobs))

    arm_results: dict[str, Any] = {}
    for key, meta in arm_meta.items():
        sp = meta["speaker"]
        foil = meta["foil"]
        src_bank = meta["src_bank"]
        tot_ed, tot_ref = 0, 0
        s_tgt, s_fl, s_src = [], [], []
        utt_rows: list[dict[str, Any]] = []
        for jk, uid, ref_txt, _ in judge_jobs:
            if jk != key:
                continue
            hyp_txt = asrs[(jk, uid)]
            r_seq = normalize_zh_cer_text(ref_txt)
            h_seq = normalize_zh_cer_text(hyp_txt)
            ed = _edit_distance(r_seq, h_seq)
            tot_ed += ed
            tot_ref += len(r_seq)
            st = float(np.dot(embs[(jk, uid)], centroids[sp]))
            sfv = float(np.dot(embs[(jk, uid)], centroids[foil]))
            ssb = float(np.dot(embs[(jk, uid)], src_embs[src_bank]))
            s_tgt.append(st)
            s_fl.append(sfv)
            s_src.append(ssb)
            utt_rows.append({"id": uid, "ref": ref_txt, "hyp": hyp_txt, "edits": int(ed), "ref_chars": len(r_seq)})

        mt, mf, ms = float(np.mean(s_tgt)), float(np.mean(s_fl)), float(np.mean(s_src))
        asr_bd = compute_asr_error_breakdown(utt_rows)
        syn_spec = compute_4band_spectral_stats(arm_wavs_24k[key])
        res_4b = compute_4band_residuals(syn_spec, human_spec_stats[sp])
        arm_results[key] = {
            **meta,
            "cer": round(float(tot_ed / max(1, tot_ref)), 4),
            "total_edits": int(tot_ed),
            "total_ref_chars": int(tot_ref),
            "sim_target": round(mt, 4),
            "sim_src_base": round(ms, 4),
            "margin_src": round(mt - ms, 4),
            "sim_foil": round(mf, 4),
            "margin_foil": round(mt - mf, 4),
            "asr_breakdown": asr_bd,
            "spectral_4band": {
                k: v for k, v in syn_spec.items() if k not in ("ltas_curve_db", "voiced_curve_db", "unvoiced_curve_db")
            },
            "residuals_vs_human": res_4b,
            "utterances": sorted(utt_rows, key=lambda x: (-x["edits"], x["id"])),
        }

    cer_attribution: dict[str, Any] = {}
    for sp in TARGET_SPECS:
        b = arm_results[f"{sp}/bare_routed_base"]
        c = arm_results[f"{sp}/p7_clean_traj"]
        m = arm_results[f"{sp}/p7_manifold_traj"]
        clean_delta = round(float(c["cer"] - b["cer"]), 4)
        man_delta = round(float(m["cer"] - b["cer"]), 4)
        cer_attribution[sp] = {
            "routed_bank": b["src_bank"],
            "base_cer": b["cer"],
            "clean_traj_cer": c["cer"],
            "clean_delta_cer_from_base": clean_delta,
            "clean_base_share_pct": round(100.0 * b["cer"] / max(1e-6, c["cer"]), 1) if c["cer"] > 0 else 0.0,
            "manifold_traj_cer": m["cer"],
            "manifold_delta_cer_from_base": man_delta,
            "clean_sim_gain_over_base": round(float(c["sim_target"] - b["sim_target"]), 4),
            "manifold_sim_gain_over_base": round(float(m["sim_target"] - b["sim_target"]), 4),
        }

    human_out = {
        sp: {k: v for k, v in st.items() if k not in ("ltas_curve_db", "voiced_curve_db", "unvoiced_curve_db")}
        for sp, st in human_spec_stats.items()
    }
    doc: dict[str, Any] = {
        "schema": "zh-nat-p8-phase0-diag-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "arms_tested": [a[0] for a in PHASE0_ARMS],
        "human_reference": human_out,
        "cer_attribution": cer_attribution,
        "arms": arm_results,
    }
    out_json = out_root / "p8_phase0_diag.json"
    write_json(out_json, doc)
    log(f"[P8-Phase0] Wrote {out_json}", flush=True)
    return doc


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage P8 Phase 0 unpatched production diagnostic.")
    ap.add_argument("--out-root", type=Path, default=P8_OUT_ROOT)
    args = ap.parse_args()
    doc = run_phase0_diag(out_root=args.out_root)
    print("\n## Phase 0 CER Attribution (Bare Routed Base vs P7 clean_traj vs P7 manifold_traj)")
    for sp, row in doc["cer_attribution"].items():
        print(
            f"- {sp} ({row['routed_bank']}): base_cer={row['base_cer']:.4f} ({row['clean_base_share_pct']}% of P7) -> "
            f"clean_traj={row['clean_traj_cer']:.4f} (Δ={row['clean_delta_cer_from_base']:+.4f}, Δsim={row['clean_sim_gain_over_base']:+.4f}) | "
            f"manifold_traj={row['manifold_traj_cer']:.4f} (Δ={row['manifold_delta_cer_from_base']:+.4f}, Δsim={row['manifold_sim_gain_over_base']:+.4f})"
        )


if __name__ == "__main__":
    main()
