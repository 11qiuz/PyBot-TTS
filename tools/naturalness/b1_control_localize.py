"""B1 Control-Side Region & Source Localization on M17 ``reference_control`` probe sentences.

Swaps true ``ref.log_env`` separately on articulatory/boundary/voicing masks and splits
``full_source`` into F0-only vs voicing-only, while computing objective region control
errors (spectral envelope, level, cepstral bands, voicing mismatch, F0, BAP).

Run (offline evaluation env):
    PYTHONPATH = D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-eval-site;D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-ruler-site
    HF_HUB_OFFLINE = 1
    python -X utf8 -B -m tools.naturalness.b1_control_localize
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import math
import os
from pathlib import Path

import numpy as np

from exp_20_pybot_larynx import N_CEP, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_english_envelope import log_level
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.crossling.en_articulation import (
    NEW_EN_OBSTRUENTS,
    VOICELESS_OBSTRUENTS,
    VOWEL_IPAS,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl, log_env_to_cep

from .m14_probe import put_on_clock, seed_for
from .m14_ruler import decode
from .m15_lj import align, analyze, load_aligner, save_wave, speech_file
from .m15_lj_data import read_json, write_json
from .m15_lj_model import base_control, render
from .m16_study import pcm_distance
from .ruler_r1_data import SAMPLES, file_sha
from .ruler_r2_diag import _factor_cases, _factor_wav_path

OUT = SAMPLES / "b1_control_localize"
CACHE = REPO_ROOT.parent / ".cache"
DB_PER_NEPER = 20.0 / math.log(10.0)

OBSTRUENT_IPAS = VOICELESS_OBSTRUENTS | NEW_EN_OBSTRUENTS | frozenset({"g", "ɡ", "ɾ"})

ENV_SWAP_MODES = (
    ("env_vowels", "vowels"),
    ("env_sonorants", "sonorants"),
    ("env_obstruents", "obstruents"),
    ("env_consonants", "consonants"),
    ("env_pauses", "pauses"),
    ("env_speech_only", "speech"),
    ("env_boundaries_25ms", "boundaries"),
    ("env_interiors", "interiors"),
    ("env_voiced_frames", "voiced_frames"),
    ("env_unvoiced_frames", "unvoiced_frames"),
)
NEW_MODES = tuple(m for m, _ in ENV_SWAP_MODES) + ("src_f0_only", "src_voicing_only")
ANCHOR_MODES = (
    "c0",
    "full_envelope",
    "baseline",
    "full_shape",
    "clock",
    "full_f0_voicing",
    "full_source",
    "full_bap",
)
ERROR_REGIONS = (
    "all",
    "speech",
    "vowels",
    "sonorants",
    "obstruents",
    "consonants",
    "boundaries",
    "interiors",
    "pauses",
)


def build_region_masks(
    n_fr: int,
    phones: list[dict],
    spans: np.ndarray,
    ref_voiced: np.ndarray,
    boundary_half_frames: int = 5,
) -> dict[str, np.ndarray]:
    """Partition utterance frames into disjoint articulatory, boundary, and voicing masks."""
    spans_arr = np.asarray(spans, dtype=int)
    if len(spans_arr) != len(phones):
        raise ValueError(f"Expected {len(phones)} spans, got {len(spans_arr)}")
    voiced_arr = np.asarray(ref_voiced, dtype=bool).ravel()
    if len(voiced_arr) != n_fr:
        raise ValueError(f"Expected {n_fr} ref_voiced frames, got {len(voiced_arr)}")

    speech = np.zeros(n_fr, dtype=bool)
    vowels_raw = np.zeros(n_fr, dtype=bool)
    obstruents_raw = np.zeros(n_fr, dtype=bool)
    boundaries_raw = np.zeros(n_fr, dtype=bool)

    for ph, (a, b) in zip(phones, spans_arr):
        a_i = max(0, min(n_fr, int(a)))
        b_i = max(a_i, min(n_fr, int(b)))
        if b_i <= a_i:
            continue
        speech[a_i:b_i] = True
        norm_ipa = str(ph.get("ipa", "")).replace("_coda", "").strip()
        if norm_ipa in VOWEL_IPAS:
            vowels_raw[a_i:b_i] = True
        elif norm_ipa in OBSTRUENT_IPAS:
            obstruents_raw[a_i:b_i] = True
        for edge in (a_i, b_i):
            lo = max(0, edge - boundary_half_frames)
            hi = min(n_fr, edge + boundary_half_frames)
            boundaries_raw[lo:hi] = True

    vowels = speech & vowels_raw
    obstruents = speech & (~vowels) & obstruents_raw
    sonorants = speech & (~vowels) & (~obstruents)
    consonants = sonorants | obstruents
    pauses = ~speech
    boundaries = speech & boundaries_raw
    interiors = speech & (~boundaries)
    voiced_frames = voiced_arr.copy()
    unvoiced_frames = ~voiced_frames

    return {
        "all": np.ones(n_fr, dtype=bool),
        "speech": speech,
        "vowels": vowels,
        "sonorants": sonorants,
        "obstruents": obstruents,
        "consonants": consonants,
        "pauses": pauses,
        "boundaries": boundaries,
        "interiors": interiors,
        "voiced_frames": voiced_frames,
        "unvoiced_frames": unvoiced_frames,
    }


def build_source_splits(clock: LarynxControl, ref: LarynxControl) -> tuple[LarynxControl, LarynxControl]:
    """Split ``full_source`` into F0-only (keeping clock voicing) and voicing-only (keeping clock F0)."""
    f0_only = clock.copy()
    jv = clock.voiced & ref.voiced & (clock.f0_hz > 40.0) & (ref.f0_hz > 40.0)
    f0_only.f0_hz[jv] = ref.f0_hz[jv]

    voicing_only = clock.copy()
    ref_v = np.asarray(ref.voiced, dtype=bool).copy()
    voicing_only.voiced = ref_v
    voicing_only.f0_hz[~ref_v] = 0.0
    need = ref_v & ((~clock.voiced) | (clock.f0_hz <= 40.0))
    if np.any(need):
        existing_idx = np.flatnonzero(clock.voiced & (clock.f0_hz > 40.0))
        if existing_idx.size > 0:
            need_idx = np.flatnonzero(need)
            voicing_only.f0_hz[need_idx] = np.interp(need_idx, existing_idx, clock.f0_hz[existing_idx])
        else:
            voicing_only.f0_hz[need] = 200.0
    return f0_only, voicing_only


def compute_control_errors(
    clock: LarynxControl, ref: LarynxControl, masks: dict[str, np.ndarray]
) -> tuple[dict[str, dict], dict[str, float | None]]:
    """Compute objective control differences between ``clock`` and ``ref`` by region."""
    n_fr = len(ref.voiced)
    cep_clock = log_env_to_cep(clock.log_env, n_cep=N_CEP)
    cep_ref = log_env_to_cep(ref.log_env, n_cep=N_CEP)
    lvl_clock = log_level(clock.log_env)[:, 0]
    lvl_ref = log_level(ref.log_env)[:, 0]

    jv_all = clock.voiced & ref.voiced & (clock.f0_hz > 40.0) & (ref.f0_hz > 40.0)

    regions: dict[str, dict] = {}
    for name in ERROR_REGIONS:
        m = masks[name]
        cnt = int(np.sum(m))
        if cnt == 0:
            regions[name] = {
                "n_frames": 0,
                "frame_frac": 0.0,
                "env_rmse_db": None,
                "level_rmse_db": None,
                "cep_low_rmse": None,
                "cep_mid_rmse": None,
                "cep_high_rmse": None,
                "voicing_mismatch": None,
                "false_voiced": None,
                "false_unvoiced": None,
                "bap_mae": None,
                "f0_rmse_st": None,
            }
            continue
        jv = m & jv_all
        f0_err = (
            float(12.0 * np.sqrt(np.mean(np.log2(clock.f0_hz[jv] / ref.f0_hz[jv]) ** 2)))
            if np.any(jv)
            else None
        )
        regions[name] = {
            "n_frames": cnt,
            "frame_frac": float(cnt / n_fr) if n_fr > 0 else 0.0,
            "env_rmse_db": float(DB_PER_NEPER * np.sqrt(np.mean((clock.log_env[m] - ref.log_env[m]) ** 2))),
            "level_rmse_db": float(DB_PER_NEPER * np.sqrt(np.mean((lvl_clock[m] - lvl_ref[m]) ** 2))),
            "cep_low_rmse": float(np.sqrt(np.mean((cep_clock[m, 1:10] - cep_ref[m, 1:10]) ** 2))),
            "cep_mid_rmse": float(np.sqrt(np.mean((cep_clock[m, 10:24] - cep_ref[m, 10:24]) ** 2))),
            "cep_high_rmse": float(np.sqrt(np.mean((cep_clock[m, 24:64] - cep_ref[m, 24:64]) ** 2))),
            "voicing_mismatch": float(np.mean(clock.voiced[m] != ref.voiced[m])),
            "false_voiced": float(np.mean(clock.voiced[m] & (~ref.voiced[m]))),
            "false_unvoiced": float(np.mean((~clock.voiced[m]) & ref.voiced[m])),
            "bap_mae": float(np.mean(np.abs(clock.bap[m] - ref.bap[m]))),
            "f0_rmse_st": f0_err,
        }

    n_jv = int(np.sum(jv_all))
    if n_jv >= 2:
        clk_st = 12.0 * np.log2(clock.f0_hz[jv_all])
        ref_st = 12.0 * np.log2(ref.f0_hz[jv_all])
        ref_sd = float(np.std(ref_st))
        clk_sd = float(np.std(clk_st))
        f0_summary: dict[str, float | None] = {
            "n_joint_voiced": n_jv,
            "f0_rmse_st": float(np.sqrt(np.mean((clk_st - ref_st) ** 2))),
            "f0_corr": float(np.corrcoef(clk_st, ref_st)[0, 1]) if (ref_sd > 1e-9 and clk_sd > 1e-9) else None,
            "f0_std_ratio": float(clk_sd / ref_sd) if ref_sd > 1e-9 else None,
            "f0_bias_st": float(np.mean(clk_st - ref_st)),
        }
    else:
        f0_summary = {
            "n_joint_voiced": n_jv,
            "f0_rmse_st": None,
            "f0_corr": None,
            "f0_std_ratio": None,
            "f0_bias_st": None,
        }

    return regions, f0_summary


def run(out: Path = OUT, log=print):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TORCH_HOME", str(CACHE / "ruler_r1/torch"))

    from .ruler_r1_judges import UTMOS22

    r2 = {r["id"]: r["utmos22"] for r in read_json(SAMPLES / "ruler_r2_diag/factor_utmos22.json")["rows"]}
    ref_rows = {
        r["id"]: r
        for r in read_json(SAMPLES / "m17_vowel_trajectory/reference_control/result.json")["rows"]
    }
    short, long = _factor_cases()
    cases = short + long

    aligner = load_aligner()
    judge = UTMOS22()
    rows = []

    for uid in cases:
        text = ref_rows[uid]["text"]
        seed = seed_for(uid)
        original = decode(speech_file(uid))
        ref = analyze(original)
        phones, spans, base, subharm = base_control(text, seed)
        ref_spans = align(aligner, original, ref, phones)
        clock = put_on_clock(base, spans, ref, ref_spans)

        masks = build_region_masks(len(ref.voiced), phones, ref_spans, ref.voiced)
        reg_err, f0_err = compute_control_errors(clock, ref, masks)

        ctrls: dict[str, LarynxControl] = {}
        for mode, mask_key in ENV_SWAP_MODES:
            c = clock.copy()
            m = masks[mask_key]
            c.log_env[m] = ref.log_env[m]
            ctrls[mode] = c
        ctrls["src_f0_only"], ctrls["src_voicing_only"] = build_source_splits(clock, ref)

        mel_ref = mel_frames(visible_wave(decode(_factor_wav_path(uid, "human"))), SR)
        utmos_scores = {m: float(r2[uid][m]) for m in ANCHOR_MODES}
        mel_scores = {m: float(pcm_distance(mel_ref, _factor_wav_path(uid, m))) for m in ANCHOR_MODES}

        folder = out / "wavs" / uid
        wav_shas = {}
        for mode, ctrl in ctrls.items():
            wav = render(ctrl, seed, subharm)
            if len(wav) != len(original):
                raise ValueError(f"{uid}/{mode}: sample length {len(wav)} != {len(original)}")
            dst = folder / f"{mode}.wav"
            save_wave(dst, wav)
            wav_shas[mode] = file_sha(dst)
            val = float(judge(dst, {"ref": None, "group": "b1_control"}))
            if not np.isfinite(val):
                raise ValueError(f"Non-finite UTMOS22 for {uid}/{mode}")
            lsd = float(pcm_distance(mel_ref, dst))
            if not np.isfinite(lsd):
                raise ValueError(f"Non-finite Mel-LSD for {uid}/{mode}")
            utmos_scores[mode] = val
            mel_scores[mode] = lsd

        rows.append({
            "id": uid,
            "stratum": "short" if uid in short else "long",
            "utmos22": utmos_scores,
            "mel_lsd_db": mel_scores,
            "region_errors": reg_err,
            "f0_summary": f0_err,
            "wav_sha256": wav_shas,
        })
        log(
            f"{uid}: full_env={utmos_scores['full_envelope']:.3f} clock={utmos_scores['clock']:.3f} | "
            f"vow={utmos_scores['env_vowels']:.3f} cons={utmos_scores['env_consonants']:.3f} "
            f"(son={utmos_scores['env_sonorants']:.3f} obs={utmos_scores['env_obstruents']:.3f}) | "
            f"bnd={utmos_scores['env_boundaries_25ms']:.3f} intr={utmos_scores['env_interiors']:.3f}"
        )

    clock_mean = float(np.mean([r["utmos22"]["clock"] for r in rows]))
    full_env_mean = float(np.mean([r["utmos22"]["full_envelope"] for r in rows]))
    env_gain = full_env_mean - clock_mean

    summary = []
    for mode in (*ANCHOR_MODES, *NEW_MODES):
        u_vals = [r["utmos22"][mode] for r in rows]
        m_vals = [r["mel_lsd_db"][mode] for r in rows]
        u_mean = float(np.mean(u_vals))
        summary.append({
            "mode": mode,
            "utmos22_mean": u_mean,
            "utmos22_sd": float(np.std(u_vals, ddof=1)),
            "delta_vs_clock": u_mean - clock_mean,
            "pct_of_full_envelope_gain": 100.0 * (u_mean - clock_mean) / env_gain if env_gain > 0 else None,
            "mel_lsd_mean": float(np.mean(m_vals)),
        })
    summary.sort(key=lambda s: s["utmos22_mean"], reverse=True)

    err_keys = (
        "frame_frac",
        "env_rmse_db",
        "level_rmse_db",
        "cep_low_rmse",
        "cep_mid_rmse",
        "cep_high_rmse",
        "voicing_mismatch",
        "false_voiced",
        "false_unvoiced",
        "f0_rmse_st",
        "bap_mae",
    )
    region_summary = {}
    for reg in ERROR_REGIONS:
        region_summary[reg] = {}
        for k in err_keys:
            vals = [r["region_errors"][reg][k] for r in rows if r["region_errors"][reg][k] is not None]
            region_summary[reg][k] = float(np.mean(vals)) if vals else None

    f0_agg = {}
    for k in ("f0_rmse_st", "f0_corr", "f0_std_ratio", "f0_bias_st"):
        vals = [r["f0_summary"][k] for r in rows if r["f0_summary"][k] is not None]
        f0_agg[k] = float(np.mean(vals)) if vals else None

    lines = [
        "### 1. UTMOS22 + Mel-LSD Region & Source Swap (8 Probe Sentences)",
        "",
        "| Mode | UTMOS22 Mean (SD) | Δ vs Clock | % of `full_envelope` Gain | Mel-LSD ↓ |",
        "|---|---:|---:|---:|---:|",
    ]
    for s in summary:
        lines.append(
            f"| {s['mode']} | {s['utmos22_mean']:.3f} ({s['utmos22_sd']:.3f}) | "
            f"{s['delta_vs_clock']:+.3f} | {s['pct_of_full_envelope_gain']:+.1f}% | {s['mel_lsd_mean']:.3f} |"
        )
    lines += [
        "",
        "### 2. Objective Control Error (`clock` vs `ref`, Mean Across 8 Sentences)",
        "",
        "| Region | Frame% | Env RMSE (dB) | Lvl RMSE (dB) | Cep1-9 (np) | Cep10-23 (np) | Cep24-63 (np) | V-Err% | False-V% | False-UV% | F0 (st) | BAP MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for reg in ERROR_REGIONS:
        rs = region_summary[reg]
        f0_s = "—" if rs["f0_rmse_st"] is None else f"{rs['f0_rmse_st']:.2f}"
        lines.append(
            f"| {reg} | {100 * rs['frame_frac']:.1f}% | {rs['env_rmse_db']:.2f} | {rs['level_rmse_db']:.2f} | "
            f"{rs['cep_low_rmse']:.3f} | {rs['cep_mid_rmse']:.3f} | {rs['cep_high_rmse']:.3f} | "
            f"{100 * rs['voicing_mismatch']:.1f}% | {100 * rs['false_voiced']:.1f}% | {100 * rs['false_unvoiced']:.1f}% | "
            f"{f0_s} | {rs['bap_mae']:.3f} |"
        )
    lines += [
        "",
        f"- Utterance Joint-Voiced F0: RMSE **{f0_agg['f0_rmse_st']:.2f} st**, Corr **{f0_agg['f0_corr']:.3f}**, "
        f"Std Ratio **{f0_agg['f0_std_ratio']:.3f}**, Bias **{f0_agg['f0_bias_st']:+.2f} st**",
    ]

    payload = {
        "schema": "b1-control-localize-v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "clock_mean": clock_mean,
        "full_envelope_mean": full_env_mean,
        "summary": summary,
        "region_summary": region_summary,
        "f0_summary": f0_agg,
        "rows": rows,
    }
    write_json(out / "result.json", payload)
    text_md = "\n".join(lines)
    (out / "result.md").write_text(text_md + "\n", encoding="utf-8")
    log("\n" + text_md)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.out)


if __name__ == "__main__":
    main()
