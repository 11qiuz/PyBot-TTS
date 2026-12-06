"""M19 Phase 1b: isolate low- vs high-quefrency, seam continuity, and temporal resolution of 5-bin loss.

Evaluates 7 controlled conditions on the same 8 ``reference_control`` probe sentences:
1. ``split_low_frame_high_5bin``: frame-level cep[0:24] + 5-bin cep[24:64]
2. ``split_low_5bin_high_frame``: 5-bin cep[0:24] + frame-level cep[24:64]
3. ``cep64_5bin_smooth_seams``: 5-bin cep[0:64] smoothed along time (sigma=1.0) per speech run
4. ``cep64_10bin``: 10-bin per-phone sampling + cubic/linear interpolation
5. ``cep64_frame_smooth_15ms``: frame cep[0:64] smoothed along time (sigma=1.5) per speech run
6. ``cep16_frame_plus_base_high``: frame cep[0:16] from ref + cep[16:64] from Stage 10 clock
7. ``cep24_frame_plus_base_high``: frame cep[0:24] from ref + cep[24:64] from Stage 10 clock

Run (evaluation env):
    PYTHONPATH = pybot-eval-site;pybot-ruler-site
    HF_HUB_OFFLINE = 1
    python -X utf8 -B -m tools.naturalness.m19_diag_1b
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx import N_BINS, N_CEP, REPO_ROOT, SR
from exp_20_pybot_larynx.acoustics.knowledge import _interp_phase_bins
from exp_20_pybot_larynx.acoustics.knowledge_stage5 import _interp_phase_bins_cubic
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.crossling.align_en_stage10 import _bin_segment
from exp_20_pybot_larynx.crossling.knowledge_en_stage10 import _EN_BIN_CENTERS
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep

from .m14_probe import put_on_clock, seed_for
from .m14_ruler import decode
from .m15_lj import align, analyze, load_aligner, save_wave, speech_file
from .m15_lj_data import read_json, write_json
from .m15_lj_model import base_control, render
from .m16_study import pcm_distance
from .ruler_r1_data import SAMPLES, file_sha
from .ruler_r2_diag import _factor_cases, _factor_wav_path

OUT = SAMPLES / "m19_coupled_envelope/diag_1b"
CACHE = REPO_ROOT.parent / ".cache"

MODES = (
    "split_low_frame_high_5bin",
    "split_low_5bin_high_frame",
    "cep64_5bin_smooth_seams",
    "cep64_10bin",
    "cep64_frame_smooth_15ms",
    "cep16_frame_plus_base_high",
    "cep24_frame_plus_base_high",
)
ANCHOR_MODES = ("full_envelope", "true_cep64_frame", "baseline", "true_cep64_5bin", "full_shape", "clock")
BIN_CENTERS_10 = (np.arange(10, dtype=np.float64) + 0.5) / 10.0


def _reconstruct_nbin_cep(cep_n: np.ndarray, nf: int, centers: np.ndarray) -> np.ndarray:
    u_ph = np.linspace(0.0, 1.0, nf, dtype=np.float64) if nf > 1 else np.array([0.5], dtype=np.float64)
    out = np.empty((nf, N_CEP), dtype=np.float64)
    out[:, :24] = _interp_phase_bins_cubic(cep_n[:, :24], u_ph, centers)
    out[:, 24:] = _interp_phase_bins(cep_n[:, 24:], u_ph, centers)
    return out


def _speech_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.r_[False, mask, False]
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def _smooth_runs(arr: np.ndarray, runs: list[tuple[int, int]], sigma: float) -> np.ndarray:
    out = arr.copy()
    for s, e in runs:
        if e - s >= 2:
            out[s:e] = gaussian_filter1d(arr[s:e], sigma=sigma, axis=0, mode="nearest")
    return out


def _to_log_env(cep: np.ndarray, speech_mask: np.ndarray) -> np.ndarray:
    env = np.full((len(cep), N_BINS), -16.0, dtype=np.float64)
    env[speech_mask] = np.clip(cep_to_log_env(cep[speech_mask], n_bins=N_BINS), -16.0, 6.0)
    return env


def run(out: Path = OUT, log=print):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TORCH_HOME", str(CACHE / "ruler_r1/torch"))

    from .ruler_r1_judges import UTMOS22

    diag1 = read_json(SAMPLES / "m19_coupled_envelope/diag/result.json")
    diag1_by_id = {r["id"]: r for r in diag1["rows"]}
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

        n_fr = len(ref.voiced)
        speech_mask = np.zeros(n_fr, dtype=bool)
        for a, b in ref_spans:
            if b > a:
                speech_mask[a:b] = True
        runs = _speech_runs(speech_mask)

        cep_ref = log_env_to_cep(ref.log_env, n_cep=N_CEP)
        cep_clock = log_env_to_cep(clock.log_env, n_cep=N_CEP)
        cep_5bin = np.zeros((n_fr, N_CEP), dtype=np.float64)
        cep_10bin = np.zeros((n_fr, N_CEP), dtype=np.float64)

        for a, b in ref_spans:
            if b <= a:
                continue
            nf = b - a
            cep_5bin[a:b] = _reconstruct_nbin_cep(_bin_segment(cep_ref[a:b], 5), nf, _EN_BIN_CENTERS)
            cep_10bin[a:b] = _reconstruct_nbin_cep(_bin_segment(cep_ref[a:b], 10), nf, BIN_CENTERS_10)

        cep_low_fr_high_5 = np.concatenate([cep_ref[:, :24], cep_5bin[:, 24:]], axis=1)
        cep_low_5_high_fr = np.concatenate([cep_5bin[:, :24], cep_ref[:, 24:]], axis=1)
        cep_5bin_smooth = _smooth_runs(cep_5bin, runs, sigma=1.0)
        cep_fr_smooth = _smooth_runs(cep_ref, runs, sigma=1.5)
        cep_16_plus_base = np.concatenate([cep_ref[:, :16], cep_clock[:, 16:]], axis=1)
        cep_24_plus_base = np.concatenate([cep_ref[:, :24], cep_clock[:, 24:]], axis=1)

        cep_variants = {
            "split_low_frame_high_5bin": cep_low_fr_high_5,
            "split_low_5bin_high_frame": cep_low_5_high_fr,
            "cep64_5bin_smooth_seams": cep_5bin_smooth,
            "cep64_10bin": cep_10bin,
            "cep64_frame_smooth_15ms": cep_fr_smooth,
            "cep16_frame_plus_base_high": cep_16_plus_base,
            "cep24_frame_plus_base_high": cep_24_plus_base,
        }

        mel_ref = mel_frames(visible_wave(decode(_factor_wav_path(uid, "human"))), SR)
        d1 = diag1_by_id[uid]
        utmos_scores = {m: d1["utmos22"][m] for m in ANCHOR_MODES}
        mel_scores = {m: d1["mel_lsd_db"][m] for m in ANCHOR_MODES}

        folder = out / "wavs" / uid
        wav_shas = {}
        for mode, cep_mat in cep_variants.items():
            ctrl = clock.copy()
            ctrl.log_env = _to_log_env(cep_mat, speech_mask)
            wave = render(ctrl, seed, subharm)
            if len(wave) != len(original):
                raise ValueError(f"Length mismatch for {uid}/{mode}: {len(wave)} != {len(original)}")
            dst = folder / f"{mode}.wav"
            save_wave(dst, wave)
            wav_shas[mode] = file_sha(dst)
            val = float(judge(dst, {"ref": None, "group": "m19_diag_1b"}))
            if not np.isfinite(val):
                raise ValueError(f"Non-finite UTMOS22 score for {uid}/{mode}")
            utmos_scores[mode] = val
            mel_scores[mode] = pcm_distance(mel_ref, dst)

        rows.append({
            "id": uid,
            "stratum": "short" if uid in short else "long",
            "utmos22": utmos_scores,
            "mel_lsd_db": mel_scores,
            "wav_sha256": wav_shas,
        })
        log(
            f"{uid}: lo_fr={utmos_scores['split_low_frame_high_5bin']:.3f} "
            f"lo_5b={utmos_scores['split_low_5bin_high_frame']:.3f} "
            f"sm_seam={utmos_scores['cep64_5bin_smooth_seams']:.3f} "
            f"10bin={utmos_scores['cep64_10bin']:.3f} "
            f"sm15={utmos_scores['cep64_frame_smooth_15ms']:.3f} "
            f"c16={utmos_scores['cep16_frame_plus_base_high']:.3f} "
            f"c24={utmos_scores['cep24_frame_plus_base_high']:.3f}"
        )

    clock_mean = float(np.mean([r["utmos22"]["clock"] for r in rows]))
    env_gap = float(np.mean([r["utmos22"]["full_envelope"] for r in rows])) - clock_mean

    summary = []
    for mode in (*ANCHOR_MODES, *MODES):
        u_vals = [r["utmos22"][mode] for r in rows]
        m_vals = [r["mel_lsd_db"][mode] for r in rows]
        u_mean = float(np.mean(u_vals))
        summary.append({
            "mode": mode,
            "utmos22_mean": u_mean,
            "utmos22_sd": float(np.std(u_vals, ddof=1)),
            "delta_vs_clock": u_mean - clock_mean,
            "pct_of_full_env_gain": 100.0 * (u_mean - clock_mean) / env_gap if env_gap > 0 else None,
            "mel_lsd_mean": float(np.mean(m_vals)),
        })
    summary.sort(key=lambda s: s["utmos22_mean"], reverse=True)

    payload = {
        "schema": "m19-phase1b-diag-v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "full_env_minus_clock": env_gap,
        "summary": summary,
        "rows": rows,
    }
    write_json(out / "result.json", payload)

    lines = [
        "| Mode | UTMOS22 Mean (SD) | Δ vs Clock | % of `full_envelope` Gain | Mel-LSD ↓ |",
        "|---|---:|---:|---:|---:|",
    ]
    for s in summary:
        lines.append(
            f"| {s['mode']} | {s['utmos22_mean']:.3f} ({s['utmos22_sd']:.3f}) | "
            f"{s['delta_vs_clock']:+.3f} | {s['pct_of_full_env_gain']:+.1f}% | {s['mel_lsd_mean']:.3f} |"
        )
    text_md = "\n".join(lines)
    (out / "result.md").write_text(text_md + "\n", encoding="utf-8")
    log("\n" + text_md)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)


if __name__ == "__main__":
    main()
