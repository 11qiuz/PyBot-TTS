"""Post-hoc, text-paired audit of the saved BDL/RMS test renderings.

Run from the repository root with python -m exp_20_pybot_larynx.clone.verify_paired_timbre.
The test audio is used exclusively as a scoring reference. No fitting occurs here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.paired_timbre_carrier import align_reference
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames, score
from exp_20_pybot_larynx.clone.probe_p3_xling import _decode_24k
from exp_20_pybot_larynx.clone.probe_paired_timbre import OUT, carrier_for, visible_wave, write_json
from exp_20_pybot_larynx.clone.probe_timbre_coupling_native import mel_contour, paired_rms


COMPARISONS = (("learned_3", "p3c_3"), ("learned_12", "p3c_12"),
               ("learned_12", "wrong_descriptor_12"))
SHARED_CLOCK = {label for pair in COMPARISONS for label in pair} | {"same_clock_oracle"}
CONTRAST_PAIRS = (("personal_half_3", "p3c_3"), ("personal_half_12", "p3c_12"),
                  ("personal_half_12", "wrong_descriptor_half_12"))
METRICS = ("mel_lsd_db", "clock_shape_db", "target_sim", "margin")


def index_rows(rows):
    result = {(row["uid"], row["speaker"], row["variant"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate utterance/speaker/variant")
    return result


def paired_estimate(deltas, draws):
    delta = np.asarray(deltas, dtype=np.float64)
    return {
        "n_texts": len(delta), "delta": float(np.mean(delta)),
        "ci95": np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist(),
        "decreased_texts": int(np.sum(delta < 0)), "increased_texts": int(np.sum(delta > 0)),
        "tied_texts": int(np.sum(delta == 0)),
    }


def audit(directory: Path, contrast: Path | None = None):
    def load(folder, name):
        return json.loads((folder / name).read_text(encoding="utf8"))

    manifest = load(directory, "manifest.json")
    files = index_rows(manifest["items"])
    acoustics = index_rows(load(directory, "acoustic.json"))
    comparisons_to_score = COMPARISONS
    if contrast is not None:
        extra = load(contrast, "manifest.json")
        if extra["references"] != manifest["references"] or extra["enrollment_ids"] != manifest["enrollment_ids"]:
            raise ValueError("Contrast run used different references or enrollment")
        for key, item in index_rows(extra["items"]).items():
            if key in files and item != files[key]:
                raise ValueError(f"Contrast run changed base render {key}")
            files[key] = {**item, "wav": str((contrast / item["wav"]).resolve())}
        for key, item in index_rows(load(contrast, "acoustic.json")).items():
            if key in acoustics and item != acoustics[key]:
                raise ValueError(f"Contrast run changed base acoustic score {key}")
            acoustics[key] = item
        comparisons_to_score += CONTRAST_PAIRS
    common_clock = SHARED_CLOCK | {v for pair in comparisons_to_score for v in pair}
    speakers = sorted(manifest["references"])
    uids = sorted({uid for uid, _, _ in files})
    variants = sorted({variant for _, _, variant in files})
    grid = {(u, s, v) for u in uids for s in speakers for v in variants}
    if set(files) != grid or set(acoustics) != grid or not common_clock <= set(variants):
        raise ValueError("Test files must have a complete matched grid and both enrollment budgets")

    identity = index_rows(load(directory, "identity.json")["items"])
    identity_replay_error = 0.0
    if contrast is not None:
        for key, item in index_rows(load(contrast, "identity.json")["items"]).items():
            if key in identity:
                # The GPU judge writes six decimals; identical WAVs can cross a rounding boundary.
                diff = max(abs(item[m] - identity[key][m]) for m in ("target_sim", "margin"))
                if diff > 0.000002:
                    raise ValueError(f"Contrast run changed baseline identity {key}: {diff}")
                identity_replay_error = max(identity_replay_error, diff)
            else:
                identity[key] = item
    if set(identity) != grid:
        raise ValueError("Identity results do not cover the full acoustic test grid")

    rows, dtw_check = {}, {}
    max_peak = 0.0
    rail_samples = 0
    for uid in uids:
        texts = {files[uid, s, v]["text"] for s in speakers for v in variants}
        if len(texts) != 1:
            raise ValueError(f"Inconsistent transcripts for {uid}")
        carrier = carrier_for(uid, texts.pop())
        ctrl = carrier.control
        for s in speakers:
            original = _decode_24k(directory.parent / "data" / "wav" / s / f"{uid}.wav")
            _, mask = align_reference(carrier, original)
            valid_count = int(mask.sum())
            ref_mel = mel_frames(visible_wave(original), SR) if uid == uids[0] else None
            contours = {}
            for v in variants:
                key = uid, s, v
                if not valid_count or valid_count != acoustics[key].get("aligned_voiced_frames", valid_count):
                    raise ValueError(f"Alignment failed to replicate for {key}")
                wav, sr = sf.read(directory / files[key]["wav"], dtype="float64")
                if sr != SR or wav.ndim != 1 or not np.isfinite(wav).all():
                    raise ValueError(f"Invalid test WAV for {key}")
                if v in common_clock:
                    if len(wav) != ctrl.n_samples:
                        raise ValueError(f"Mismatched clock for {key}")
                    contours[v] = mel_contour(wav, ctrl, mask)
                peak = float(np.max(np.abs(wav)))
                max_peak = max(max_peak, peak)
                rail_samples += int(np.count_nonzero((wav == -1) | (wav == 32767 / 32768)))
                rows[key] = dict(mel_lsd_db=acoustics[key]["mel_lsd_db"], aligned_voiced_frames=valid_count)
                if ref_mel is not None:
                    error = score(ref_mel, visible_wave(wav)) - rows[key]["mel_lsd_db"]
                    dtw_check[f"{uid}/{s}/{v}"] = error
            for v, contour in contours.items():
                rows[uid, s, v]["clock_shape_db"] = paired_rms(contour, contours["same_clock_oracle"])

    for key, item in rows.items():
        item.update({k: identity[key][k] for k in ("target_sim", "margin")})
    draws = np.random.default_rng(20261202).integers(0, len(uids), size=(10000, len(uids)))
    groups = {s: [s] for s in speakers}
    groups["all"] = speakers
    estimates, comparisons = {}, {}
    for group, members in groups.items():
        estimates[group] = {}
        for v in variants:
            estimates[group][v] = {
                m: float(np.mean([rows[u, s, v][m] for u in uids for s in members]))
                for m in METRICS if m in rows[uids[0], members[0], v]
            }
        comparisons[group] = {}
        for new, base in comparisons_to_score:
            comparisons[group][f"{new}-minus-{base}"] = {
                m: paired_estimate([np.mean([rows[u, s, new][m] - rows[u, s, base][m] for s in members])
                                    for u in uids], draws) for m in METRICS
            }

    return {
        "protocol": {
            "dtw_db": "Same real take; trim each clip separately, active-sample RMS target -20 dBFS and linear peak cap 0.89. Retain active 25 ms frames at 10 ms hop. Center each frame in 40 log-Mel bands, then average frame RMS on each variant's own DTW path.",
            "clock_shape_db": "Read the full saved PCM16 render. No crop or rewarping between renders. Recover a single reference-derived voiced mask from the carrier and real take per reader/text. On the 5 ms clock, center each 25 ms frame in the first 30 of the shared 40 log-Mel bands. RMS over all matched frames and bands against that reader's same_clock_oracle WAV.",
            "delta": "Candidate minus comparator. Lower is better for dB, higher for identity. For all, average readers within each text before resampling texts. Percentile bootstrap: 10000 draws, seed 20261202; intervals condition on these speakers and references.",
        },
        "baseline_identity_replay_max_abs_diff": identity_replay_error if contrast else None,
        "pcm_check": {"max_peak": max_peak, "pcm16_rail_samples": rail_samples,
                      "dtw_replay_uid": uids[0], "pcm_minus_original_dtw_db": dtw_check},
        "means": estimates, "comparisons": comparisons,
        "rows": [dict(uid=u, speaker=s, variant=v, **r) for (u, s, v), r in rows.items()],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=OUT / "test")
    parser.add_argument("--contrast", type=Path, help="Include the matched personal-half test directory")
    opts = parser.parse_args()
    result = audit(opts.directory, opts.contrast)
    write_json((opts.contrast or opts.directory) / "paired_audit.json", result)
    print(json.dumps(result["comparisons"], indent=2))


if __name__ == "__main__":
    main()
