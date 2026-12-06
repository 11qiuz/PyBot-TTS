"""M19 Phase 1: Stage 10 representation ceiling, Ridge-blurring, gap-floor, and oracle corpus audit.

Evaluates 6 diagnostic conditions on the 8 ``m17_vowel_trajectory/reference_control`` probes:
1. ``s10_no_ridge_text``: Stage 10 baseline on text clock with Ridge overwrite disabled (taper=0).
2. ``s10_no_ridge_clock``: ``s10_no_ridge_text`` placed on the recorded phone clock.
3. ``true_cep64_frame``: ``clock`` with frame-level 64-dim ortho DCT reconstruction of ``ref.log_env``.
4. ``true_cep64_5bin``: ``clock`` with Stage 10 5-bin cep64 reconstruction on speech spans & -16.0 gaps.
5. ``true_cep64_5bin_realgaps``: same as ``true_cep64_5bin`` but keeping ``ref.log_env`` on gap frames.
6. ``oracle_corpus_5bin``: single closest real unblurred ``cep_5`` token per phone from the 126k
   training corpus (zero overlap verified), reconstructed via Stage 10 interpolation + -16.0 gaps.

Run (evaluation env):
    PYTHONPATH = pybot-eval-site;pybot-ruler-site
    HF_HUB_OFFLINE = 1
    python -X utf8 -B -m tools.naturalness.m19_diag
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import os
from pathlib import Path
import pickle
from unittest.mock import patch

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, N_BINS, N_CEP, REPO_ROOT, SR
from exp_20_pybot_larynx.acoustics.knowledge import _interp_phase_bins
from exp_20_pybot_larynx.acoustics.knowledge_stage5 import _interp_phase_bins_cubic
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.crossling import en_stage10_renderer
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

OUT = SAMPLES / "m19_coupled_envelope/diag"
CACHE = REPO_ROOT.parent / ".cache"
TRAIN_TOKENS = EXP_DIR / "crossling_data/en_stage10_train_tokens.pkl"

NEW_MODES = (
    "s10_no_ridge_text",
    "s10_no_ridge_clock",
    "true_cep64_frame",
    "true_cep64_5bin",
    "true_cep64_5bin_realgaps",
    "oracle_corpus_5bin",
)
REF_MODES = ("human", "c0", "full_envelope", "baseline", "full_shape", "clock", "full_level")


def _reconstruct_5bin_span(cep5: np.ndarray, nf: int) -> np.ndarray:
    """Reconstruct `(nf, 513)` log_env from a `(5, 64)` Stage 10 cepstral bin array."""
    u_ph = np.linspace(0.0, 1.0, nf, dtype=np.float64) if nf > 1 else np.array([0.5], dtype=np.float64)
    cep_fr = np.empty((nf, N_CEP), dtype=np.float64)
    cep_fr[:, :24] = _interp_phase_bins_cubic(cep5[:, :24], u_ph, _EN_BIN_CENTERS)
    cep_fr[:, 24:] = _interp_phase_bins(cep5[:, 24:], u_ph, _EN_BIN_CENTERS)
    return cep_to_log_env(cep_fr, n_bins=N_BINS)


def _utt_log_ref(ref) -> float:
    """Exact Stage 10 `utt_log_ref` definition from `align_en_stage10.py`."""
    v_mask = ref.voiced & (ref.f0_hz > 50.0)
    if np.any(v_mask):
        return float(np.median(np.mean(ref.log_env[v_mask, 1:257], axis=1)))
    return 0.0


def _load_corpus_cep5(probe_ids: set[str]) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Load real training `(N, 5, 64)` float32 tokens grouped by IPA after verifying zero leakage."""
    with TRAIN_TOKENS.open("rb") as fh:
        data = pickle.load(fh)
    train_ids = set(data.get("train_ids") or [])
    leak = train_ids & probe_ids
    if leak:
        raise AssertionError(f"Probe IDs leaked into Stage 10 training set: {sorted(leak)}")

    grouped: dict[str, list[np.ndarray]] = defaultdict(list)
    total = 0
    for tok in data["tokens"]:
        if tok.get("utt_id") in probe_ids:
            raise AssertionError(f"Probe token {tok.get('utt_id')} leaked into training tokens")
        cep5 = tok.get("cep_5")
        if cep5 is None or cep5.shape != (5, N_CEP) or not np.all(np.isfinite(cep5)):
            continue
        grouped[str(tok["ipa"])].append(np.asarray(cep5, dtype=np.float32))
        total += 1
    pools = {ipa: np.stack(arrs, axis=0) for ipa, arrs in grouped.items()}
    return pools, {"utterances": len(train_ids), "tokens": total, "ipas": len(pools)}


def run(out: Path = OUT, log=print):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TORCH_HOME", str(CACHE / "ruler_r1/torch"))

    from .ruler_r1_judges import UTMOS22

    short, long = _factor_cases()
    cases = short + long
    probe_set = set(cases)
    ref_rows = {
        r["id"]: r
        for r in read_json(SAMPLES / "m17_vowel_trajectory/reference_control/result.json")["rows"]
    }
    r3_utmos = {r["id"]: r["utmos22"] for r in read_json(SAMPLES / "ruler_r3_envelope/utmos22.json")["rows"]}

    pools, pool_stats = _load_corpus_cep5(probe_set)
    log(f"Loaded {pool_stats['tokens']} training tokens across {pool_stats['ipas']} IPAs (zero probe overlap verified)")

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

        # 1 & 2: Stage 10 with Ridge overwrite disabled (taper_vec = 0)
        with patch.object(en_stage10_renderer, "_NATIVE_LJSPEECH_TAPER_24", np.zeros(24, dtype=np.float64)):
            _, spans_nr, base_nr, subharm_nr = base_control(text, seed)
        clock_nr = put_on_clock(base_nr, spans_nr, ref, ref_spans)

        # 3: Frame-level 64-dim ortho DCT of ref.log_env
        c_frame = clock.copy()
        c_frame.log_env = np.clip(cep_to_log_env(log_env_to_cep(ref.log_env, n_cep=N_CEP), n_bins=N_BINS), -16.0, 6.0)

        # 4 & 5: Exact Stage 10 5-bin cep64 reconstruction (with -16.0 gaps vs real ref gaps)
        n_fr = len(ref.voiced)
        log_ref = _utt_log_ref(ref)
        cep_ref_norm = log_env_to_cep(ref.log_env - log_ref, n_cep=N_CEP)
        cep_ref_raw = log_env_to_cep(ref.log_env, n_cep=N_CEP)

        env_5bin = np.full((n_fr, N_BINS), -16.0, dtype=np.float64)
        env_5bin_real = ref.log_env.copy()
        env_oracle = np.full((n_fr, N_BINS), -16.0, dtype=np.float64)

        for ph, (a, b) in zip(phones, ref_spans):
            if b <= a:
                continue
            nf = b - a
            target_5_raw = _bin_segment(cep_ref_raw[a:b], 5)
            recon_raw = np.clip(_reconstruct_5bin_span(target_5_raw, nf), -16.0, 6.0)
            env_5bin[a:b] = recon_raw
            env_5bin_real[a:b] = recon_raw

            target_5_norm = _bin_segment(cep_ref_norm[a:b], 5).astype(np.float32)
            cand_pool = pools.get(str(ph["ipa"]))
            if cand_pool is None or len(cand_pool) == 0:
                raise KeyError(f"No training tokens for IPA {ph['ipa']!r}")
            # Minimize exact 5-bin (5, 64) cepstral MSE (equivalent to 5-bin cep64-band log_env MSE)
            diff = cand_pool - target_5_norm[None, :, :]
            best_idx = int(np.argmin(np.sum(diff * diff, axis=(1, 2))))
            best_cep5 = cand_pool[best_idx].astype(np.float64)
            env_oracle[a:b] = np.clip(_reconstruct_5bin_span(best_cep5, nf) + log_ref, -16.0, 6.0)

        c_5bin = clock.copy()
        c_5bin.log_env = env_5bin
        c_5bin_real = clock.copy()
        c_5bin_real.log_env = env_5bin_real
        c_oracle = clock.copy()
        c_oracle.log_env = env_oracle

        variants = {
            "s10_no_ridge_text": (base_nr, subharm_nr, False),
            "s10_no_ridge_clock": (clock_nr, subharm, True),
            "true_cep64_frame": (c_frame, subharm, True),
            "true_cep64_5bin": (c_5bin, subharm, True),
            "true_cep64_5bin_realgaps": (c_5bin_real, subharm, True),
            "oracle_corpus_5bin": (c_oracle, subharm, True),
        }

        human_wav = _factor_wav_path(uid, "human")
        mel_ref = mel_frames(visible_wave(decode(human_wav)), SR)

        utmos_scores = dict(r3_utmos[uid])
        mel_scores = {
            "baseline": pcm_distance(mel_ref, _factor_wav_path(uid, "baseline")),
            "clock": pcm_distance(mel_ref, _factor_wav_path(uid, "clock")),
            "full_shape": pcm_distance(mel_ref, _factor_wav_path(uid, "full_shape")),
            "full_envelope": pcm_distance(mel_ref, _factor_wav_path(uid, "full_envelope")),
            "c0": pcm_distance(mel_ref, _factor_wav_path(uid, "c0")),
            "full_level": pcm_distance(mel_ref, SAMPLES / "ruler_r3_envelope/wavs" / uid / "full_level.wav"),
        }

        folder = out / "wavs" / uid
        wav_shas = {}
        for mode, (ctrl, sh, match_len) in variants.items():
            wave = render(ctrl, seed, sh)
            if match_len and len(wave) != len(original):
                raise ValueError(f"Length mismatch for {uid}/{mode}: {len(wave)} != {len(original)}")
            dst = folder / f"{mode}.wav"
            save_wave(dst, wave)
            wav_shas[mode] = file_sha(dst)
            val = float(judge(dst, {"ref": None, "group": "m19_diag"}))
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
            f"{uid}: clock={utmos_scores['clock']:.3f} no_ridge_clk={utmos_scores['s10_no_ridge_clock']:.3f} "
            f"cep64_fr={utmos_scores['true_cep64_frame']:.3f} 5bin={utmos_scores['true_cep64_5bin']:.3f} "
            f"realgap={utmos_scores['true_cep64_5bin_realgaps']:.3f} oracle={utmos_scores['oracle_corpus_5bin']:.3f} "
            f"full_env={utmos_scores['full_envelope']:.3f}"
        )

    clock_mean = float(np.mean([r["utmos22"]["clock"] for r in rows]))
    env_gap = float(np.mean([r["utmos22"]["full_envelope"] for r in rows])) - clock_mean

    all_modes = (*REF_MODES, *NEW_MODES)
    summary = []
    for mode in all_modes:
        u_vals = [r["utmos22"][mode] for r in rows]
        m_vals = [r["mel_lsd_db"][mode] for r in rows if mode in r["mel_lsd_db"]]
        u_mean = float(np.mean(u_vals))
        summary.append({
            "mode": mode,
            "utmos22_mean": u_mean,
            "utmos22_sd": float(np.std(u_vals, ddof=1)),
            "delta_vs_clock": u_mean - clock_mean,
            "pct_of_full_env_gain": 100.0 * (u_mean - clock_mean) / env_gap if env_gap > 0 else None,
            "mel_lsd_mean": float(np.mean(m_vals)) if m_vals else None,
        })
    summary.sort(key=lambda s: s["utmos22_mean"], reverse=True)

    by_mode = {s["mode"]: s for s in summary}
    ret_5bin = by_mode["true_cep64_5bin"]["pct_of_full_env_gain"]
    ret_frame = by_mode["true_cep64_frame"]["pct_of_full_env_gain"]
    gap_effect = by_mode["true_cep64_5bin_realgaps"]["utmos22_mean"] - by_mode["true_cep64_5bin"]["utmos22_mean"]
    ridge_text_effect = by_mode["s10_no_ridge_text"]["utmos22_mean"] - by_mode["baseline"]["utmos22_mean"]
    ridge_clock_effect = by_mode["s10_no_ridge_clock"]["utmos22_mean"] - by_mode["clock"]["utmos22_mean"]
    oracle_pct = by_mode["oracle_corpus_5bin"]["pct_of_full_env_gain"]

    if ret_5bin is not None and ret_5bin >= 75.0:
        branch = "Branch A: 5-bin cep64 retains >= 75% of full_envelope gain -> proceed with 5-bin coupled DP"
    elif gap_effect >= 0.15 and (by_mode["true_cep64_5bin_realgaps"]["pct_of_full_env_gain"] or 0.0) >= 75.0:
        branch = "Branch C: -16.0 hard gap cut causes major loss -> fix gap/pause envelope first, then 5-bin coupled DP"
    else:
        branch = "Branch B: 5-bin compression loses >25% of full_envelope gain -> upgrade knot/transition representation before DP"

    diagnostics = {
        "true_cep64_5bin_pct_of_full_env": ret_5bin,
        "true_cep64_frame_pct_of_full_env": ret_frame,
        "gap_floor_effect_realgaps_minus_5bin": gap_effect,
        "no_ridge_minus_baseline_text": ridge_text_effect,
        "no_ridge_minus_clock": ridge_clock_effect,
        "oracle_corpus_5bin_pct_of_full_env": oracle_pct,
        "branch": branch,
    }

    payload = {
        "schema": "m19-phase1-diag-v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "pool_stats": pool_stats,
        "full_env_minus_clock": env_gap,
        "diagnostics": diagnostics,
        "summary": summary,
        "rows": rows,
    }
    write_json(out / "result.json", payload)

    lines = [
        "| Mode | UTMOS22 Mean (SD) | Δ vs Clock | % of `full_envelope` Gain | Mel-LSD ↓ |",
        "|---|---:|---:|---:|---:|",
    ]
    for s in summary:
        pct = "—" if s["pct_of_full_env_gain"] is None else f"{s['pct_of_full_env_gain']:+.1f}%"
        mel = "—" if s["mel_lsd_mean"] is None else f"{s['mel_lsd_mean']:.3f}"
        lines.append(
            f"| {s['mode']} | {s['utmos22_mean']:.3f} ({s['utmos22_sd']:.3f}) | "
            f"{s['delta_vs_clock']:+.3f} | {pct} | {mel} |"
        )
    lines += [
        "",
        f"- `true_cep64_5bin` retains **{ret_5bin:.1f}%** of `(full_envelope - clock)` (frame cep64: **{ret_frame:.1f}%**)",
        f"- Gap floor (`realgaps - 5bin`): **{gap_effect:+.3f}**",
        f"- Removing 88% Ridge (`no_ridge - default`): text **{ridge_text_effect:+.3f}**, clock **{ridge_clock_effect:+.3f}**",
        f"- `oracle_corpus_5bin` (126k real tokens): **{oracle_pct:+.1f}%** of `(full_envelope - clock)`",
        f"- **Decision**: {branch}",
    ]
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
