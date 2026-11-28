"""Separate time and frequency compression on exactly the same English phone frames."""

from __future__ import annotations

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import zlib

import numpy as np

from exp_20_pybot_larynx import N_CEP, SR
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import (
    active_recording,
    assert_matched,
    write_listening_wavs,
)
from exp_20_pybot_larynx.clone.probe_english_envelope import exchange_envelope, log_level
from exp_20_pybot_larynx.clone.probe_english_phone_coverage import (
    aligned_envelope,
    fitted_phone_envelopes,
    voicing_runs,
)
from exp_20_pybot_larynx.clone.probe_english_resynthesis_gap import ANCHOR, ENROLLMENT, SPEAKERS
from exp_20_pybot_larynx.clone.probe_english_vowel_rules import capture_with_context
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.clone.verify_studio_pairs import Recording
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v5_eval.metrics import check_wav_sanity, compute_spectral_distances
from pybot_webui import engine

TIME_GRID = np.linspace(0, 1, 9)
DB_PER_NEPER = 20 / np.log(10)


def lean_fit(values, positions, centers):
    basis = np.column_stack([np.interp(positions, centers, column) for column in np.eye(len(centers))])
    points, _, rank, _ = np.linalg.lstsq(basis, values, rcond=None)
    return basis @ points if rank == len(centers) else None


def flexible_three(values, valid, uniform):
    """Keep the number of anchors, choosing their times using measured shape only."""
    samples = int(valid.sum())
    count = min(3, max(1, samples // 3))
    if count == 1:
        return uniform
    positions = ((np.arange(len(valid)) + 0.5) / len(valid))[valid]
    best = uniform
    bound = float(np.sum((values - uniform) ** 2))
    for centers in combinations(TIME_GRID, count):
        decoded = lean_fit(values, positions, centers)
        if decoded is None:
            continue
        cost = float(np.sum((values - decoded) ** 2))
        if cost < bound:
            best, bound = decoded, cost
    return best


def detail_variants(base, spans, donor, valid):
    compressed, mask = fitted_phone_envelopes(donor, valid, base, spans)
    expanded, repeated = fitted_phone_envelopes(donor, valid, base, spans, n_cep=donor.shape[1])
    np.testing.assert_array_equal(mask, repeated)
    shape = log_env_to_cep(donor, n_cep=N_CEP)
    shape[:, 0] = 0.0
    dense = cep_to_log_env(shape, n_bins=donor.shape[1])
    flexible = compressed.copy()
    edges = np.zeros_like(mask)
    centers = np.zeros_like(mask)
    for span in spans:
        for run in voicing_runs(span, base.voiced):
            selected = mask[run]
            count = int(selected.sum())
            if count == 0:
                continue
            uniform = log_env_to_cep(compressed[run][selected], n_cep=N_CEP)
            result = flexible_three(shape[run][selected], selected, uniform)
            flexible[run][selected] = cep_to_log_env(result, n_bins=donor.shape[1])
            # Restore the same number of measured frames per segment in both comparisons.
            frames = np.flatnonzero(selected) + run.start
            side = min(4, len(frames) // 4)
            if side:
                edges[frames[:side]] = True
                edges[frames[-side:]] = True
                center = len(frames) // 2
                centers[frames[center - side : center + side]] = True
    np.testing.assert_equal(edges.sum(), centers.sum())
    if np.any(edges & centers):
        raise ValueError("The edge and center controls use overlapping frames")
    patches = {
        "edges64": np.where(edges[:, None], dense, compressed),
        "centers64": np.where(centers[:, None], dense, compressed),
    }
    options = {
        "three64": compressed,
        "three_full": expanded,
        "frame64": dense,
        "frame_full": donor,
        "flex64": flexible,
        **patches,
    }
    controls = {}
    for key, envelope in options.items():
        control = exchange_envelope(base, envelope, mask)
        assert_matched(base, control, mask)
        controls[key] = control
    return controls, mask, edges, centers


def on_clock_error(control, target, frames):
    current = control.log_env[frames]
    reference = target[frames]
    delta = DB_PER_NEPER * ((current - log_level(current)) - (reference - log_level(reference)))
    return float(np.sqrt(np.mean(delta**2)))


def run(previous_dir, coverage_dir, generation_dir, output):
    initial = json.loads((previous_dir / "text_vowel_controls.json").read_text("utf-8"))["rows"]
    known = {
        row["id"]: row["scores"]
        for row in json.loads((coverage_dir / "phone_coverage.json").read_text("utf-8"))["rows"]
    }
    later = json.loads((generation_dir / "phone_generation.json").read_text("utf-8"))["rows"]
    old_rows = [(row, previous_dir) for row in initial if row["speaker"] in SPEAKERS]
    new_rows = [
        (row, generation_dir)
        for row in later
        if row["speaker"] in ("bdl", "aew") and (generation_dir / f"{row['id']}_joint.wav").is_file()
    ]
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    output.mkdir(parents=True, exist_ok=True)
    profiles = {}
    rows = []
    for row, folder in (*old_rows, *new_rows):
        uid, speaker = row["id"], row["speaker"]
        inputs = folder / "inputs"
        sources = [inputs / f"{speaker}_{name}.wav" for name in ENROLLMENT]
        if speaker not in profiles:
            profiles[speaker] = studio.extract_and_save_clone_profile(
                speaker,
                [path.read_bytes() for path in sources],
                profile_id=f"paired_{speaker}",
                save_to_disk=False,
            )
        record = Recording(uid, row["text"], inputs / f"{uid}.wav")
        params = {
            "clone_profile_id": profiles[speaker].profile_id,
            "seed": zlib.crc32(record.text.encode("utf-8")) % 1000000,
            "imitation_strength": 0.90,
        }
        wav, base, kwargs, spans = capture_with_context(studio, record, params, vowels_only=False)
        active = _active_slice(wav, None, None)
        begin = (active.ctypes.data - wav.ctypes.data) // wav.itemsize
        cut = slice(begin, begin + len(active))
        v8 = _rms_norm(active, target_dbfs=-20)
        if uid in known and hashlib.sha256(engine.encode_wav_bytes(v8)).hexdigest() != row["v8_sha256"]:
            raise ValueError(f"The V8 control changed for {uid}")
        ref = active_recording(record)
        donor, valid, _, _ = aligned_envelope(ref, wav, base)
        options, mask, edges, centers = detail_variants(base, spans, donor, valid)
        tracks = {"v8": v8}
        scores = {}
        for key, ctrl in options.items():
            audio = _rms_norm(synthesize_larynx_v2(ctrl, **kwargs)[cut], target_dbfs=-20)
            if len(v8) != len(audio) or not check_wav_sanity(audio, SR, expected_sr=SR)["ok"]:
                raise ValueError(f"Invalid waveform {uid}/{key}")
            scores[key] = compute_spectral_distances(ref, audio, sr=SR)
            scores[key]["envelope_db"] = on_clock_error(ctrl, donor, mask)
            tracks[key] = audio
        if uid in known:
            for key, older in (("three64", "phone_three"), ("frame_full", "phone_frames")):
                if not np.isclose(
                    scores[key]["mel_lsd_db"], known[uid][older]["mel_lsd_db"], atol=1e-7, rtol=0
                ):
                    raise ValueError(f"Failed to reproduce {uid}/{older}")
        if uid == ANCHOR or (uid not in known and speaker == "bdl"):
            voice = active_recording(Recording(speaker, "", sources[0]))
            write_listening_wavs(output, uid, {"voice": voice, "real": ref, **tracks})
        rows.append(
            {
                "id": uid,
                "speaker": speaker,
                "text": row["text"],
                "reproduced": uid in known,
                "frame_count": int(mask.sum()),
                "repair_frame_count": int(edges.sum()),
                "scores": scores,
            }
        )
        print(uid, *(f"{k}={v['mel_lsd_db']:.3f}" for k, v in scores.items()), flush=True)
    (output / "phone_detail.json").write_text(
        json.dumps({"rows": rows}, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous_dir", type=Path)
    parser.add_argument("coverage_dir", type=Path)
    parser.add_argument("generation_dir", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
