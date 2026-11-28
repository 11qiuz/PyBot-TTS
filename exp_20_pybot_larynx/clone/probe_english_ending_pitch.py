"""Test the final pitch movement on the exact new BDL and AEW listening text."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import zlib

import numpy as np
from scipy.ndimage import median_filter

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import active_recording, write_listening_wavs
from exp_20_pybot_larynx.clone.probe_english_envelope import alignment_features, capture, frame_map
from exp_20_pybot_larynx.clone.probe_english_resynthesis_gap import ENROLLMENT
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice
from exp_20_pybot_larynx.clone.verify_studio_pairs import Recording
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from pybot_webui import engine

ENDING_FRAMES = round(0.300 * SR / HOP)


def replace_ending(base, real, mapping, matched):
    measured = 12 * mapping.sample(np.log2(np.maximum(real.f0_hz, 1.0)))
    predicted = 12 * np.log2(np.maximum(base.f0_hz, 1.0))
    accepted = np.flatnonzero(matched)
    if len(accepted) < ENDING_FRAMES:
        raise ValueError("Not enough voiced speech to estimate the speaker's pitch offset")
    offset = np.median(predicted[accepted] - measured[accepted])
    ending = accepted[accepted >= accepted[-1] - ENDING_FRAMES + 1]
    correction = measured + offset - predicted
    ctrl = base.copy()
    for block in np.split(ending, np.flatnonzero(np.diff(ending) > 1) + 1):
        if len(block) < 5:
            continue
        edge = np.minimum(np.arange(1, len(block) + 1), np.arange(len(block), 0, -1))
        delta = np.clip(median_filter(correction[block], size=3, mode="nearest"), -8.0, 8.0)
        ctrl.f0_hz[block] *= 2 ** (delta * np.minimum(1.0, edge / 5.0) / 12)
    before = np.mean(np.abs(correction[ending]))
    after = np.mean(np.abs(12 * np.log2(ctrl.f0_hz[ending]) - (measured[ending] + offset)))
    return ctrl, [float(before), float(after)]


def run(generation_dir, output):
    report = json.loads((generation_dir / "phone_generation.json").read_text("utf-8"))
    recordings = generation_dir / "inputs"
    output.mkdir(parents=True, exist_ok=True)
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    rows = []
    for uid in ("bdl_a0230", "aew_a0230"):
        row = next(item for item in report["rows"] if item["id"] == uid)
        speaker = row["speaker"]
        prompts = [recordings / f"{speaker}_{key}.wav" for key in ENROLLMENT]
        profile = studio.extract_and_save_clone_profile(
            speaker, [path.read_bytes() for path in prompts], profile_id=f"paired_{speaker}", save_to_disk=False
        )
        target = Recording(uid, row["text"], recordings / f"{uid}.wav")
        params = {
            "clone_profile_id": profile.profile_id,
            "seed": zlib.crc32(target.text.encode("utf-8")) % 1000000,
            "imitation_strength": 0.90,
        }
        wav, base, kwargs = capture(studio, target, params)
        active = _active_slice(wav, None, None)
        begin = (active.ctypes.data - wav.ctypes.data) // wav.itemsize
        cut = slice(begin, begin + len(active))
        ref = active_recording(target)
        env, f0, voiced, bap = analyze_true_harmonic_env(ref, bap_scale=1.0)
        real = LarynxControl(f0, voiced, env, bap, n_samples=len(ref))
        a, a_active = alignment_features(wav, base)
        b, b_active = alignment_features(ref, real)
        ix, iy = _dtw_align_path(a, b)
        mapping = frame_map(base, real, ix, iy)
        use = base.voiced & mapping.valid & a_active & b_active[mapping.lo] & b_active[mapping.hi]
        ending, errors = replace_ending(base, real, mapping, use)
        raw_base = synthesize_larynx_v2(base, **kwargs)[cut]
        comparable = raw_base * (np.linalg.norm(active) / np.linalg.norm(raw_base))
        if not np.allclose(comparable, active, rtol=0, atol=1e-9):
            raise ValueError(f"The paired control does not reproduce the V8 waveform for {uid}")
        tracks = {
            "v8": active,
            "pitch": synthesize_larynx_v2(ending, **kwargs)[cut],
            "voice": active_recording(Recording(speaker, "", prompts[0])),
        }
        if len(tracks["v8"]) != len(tracks["pitch"]):
            raise ValueError("Pitch swap changed duration")
        write_listening_wavs(output, uid, tracks)
        length = len(active) / SR
        focus = {"label": "句尾", "times": [max(0.0, length - 0.60), length]}
        rows.append(
            {"id": uid, "speaker": speaker, "text": row["text"], "pitch_mae_st": errors, "focus": focus}
        )
        print(uid, errors, flush=True)
    (output / "ending_pitch.json").write_text(
        json.dumps({"rows": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generation_dir", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
