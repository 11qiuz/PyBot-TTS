"""Compare vowel and consonant envelope resolutions with the same text-only rules."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import zlib

import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import (
    active_recording,
    assert_matched,
    write_listening_wavs,
)
from exp_20_pybot_larynx.clone.probe_english_envelope import exchange_envelope
from exp_20_pybot_larynx.clone.probe_english_phone_coverage import aligned_envelope
from exp_20_pybot_larynx.clone.probe_english_phone_generation import (
    examples_for_speech,
    generated_controls,
    phone_runs,
    relative_errors,
)
from exp_20_pybot_larynx.clone.probe_english_resynthesis_gap import ENROLLMENT
from exp_20_pybot_larynx.clone.probe_english_vowel_motion import read_sets
from exp_20_pybot_larynx.clone.probe_english_vowel_rules import capture_with_context
from exp_20_pybot_larynx.clone.probe_english_vowel_state import canonical
from exp_20_pybot_larynx.clone.probe_text_vowel_controls import fit_rules, voice_color
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.clone.verify_studio_pairs import Recording
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v5_eval.metrics import check_wav_sanity, compute_spectral_distances
from pybot_webui import engine

RESOLUTIONS = {
    "three64": (3, 64),
    "three128": (3, 128),
    "five64": (5, 64),
    "five128": (5, 128),
}
LISTEN = {"bdl_a0230", "rms_a0230", "aew_a0230"}


def run(generation_dir, output):
    report = json.loads((generation_dir / "phone_generation.json").read_text("utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    arctic, lj = read_sets()
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()

    def enroll(speaker, prompts):
        return studio.extract_and_save_clone_profile(
            speaker, [p.path.read_bytes() for p in prompts], profile_id=f"paired_{speaker}", save_to_disk=False
        )

    def capture(profile, target):
        params = {
            "clone_profile_id": profile.profile_id,
            "seed": zlib.crc32(target.text.encode("utf-8")) % 1000000,
            "imitation_strength": 0.90,
        }
        return capture_with_context(studio, target, params, vowels_only=False)

    training = {name: [] for name in RESOLUTIONS}
    train_texts = set()
    for speaker, (prompts, targets) in arctic.items():
        profile = enroll(speaker, prompts)
        color = voice_color(profile)
        for target in targets:
            if target.uid[-4:] not in report["train_ids"]:
                continue
            train_texts.add(canonical(target.text))
            wav, base, _, spans = capture(profile, target)
            donor, _, _, both_active = aligned_envelope(active_recording(target), wav, base)
            for name, (points, bins) in RESOLUTIONS.items():
                units, cep, plan = phone_runs(base, spans, n_points=points, n_cep=bins)
                training[name].extend(
                    examples_for_speech(target, speaker, base, units, cep, donor, both_active & plan, color)
                )
        print("Fitted through", speaker, {k: len(v) for k, v in training.items()}, flush=True)

    rows, models = [], {}
    for speaker, fold in report["models"].items():
        inputs = generation_dir / "inputs"
        if speaker == "ljspeech":
            prompts = lj[speaker][0]
        else:
            prompts = [
                Recording(f"{speaker}_{item}", "", inputs / f"{speaker}_{item}.wav") for item in ENROLLMENT
            ]
        profile = enroll(speaker, prompts)
        color = voice_color(profile)
        models[speaker] = {}
        tables = {}
        for name, examples in training.items():
            selected = [item for item in examples if item.speaker != speaker]
            tables[name] = fit_rules(selected)
            models[speaker][name] = {"tokens": len(selected), "rules": len(tables[name][0])}
            if name == "three64" and len(selected) != fold["tokens"]:
                raise ValueError(f"Original training support changed for {speaker}")

        for former in report["rows"]:
            if former["speaker"] != speaker:
                continue
            uid = former["id"]
            target = Recording(uid, former["text"], inputs / f"{uid}.wav")
            if canonical(target.text) in train_texts:
                raise ValueError(f"The held-out text appeared in training: {uid}")
            wav, base, kwargs, spans = capture(profile, target)
            active = _active_slice(wav, None, None)
            begin = (active.ctypes.data - wav.ctypes.data) // wav.itemsize
            cut = slice(begin, begin + len(active))

            controls, support = {}, {}
            tracks = {"v8": _rms_norm(active, target_dbfs=-20)}
            for name, (points, bins) in RESOLUTIONS.items():
                units, _, _ = phone_runs(base, spans, n_points=points, n_cep=bins)
                proposals, mask = generated_controls(base, units, color, tables[name])
                proposal = proposals["joint"]
                if name != "three64":
                    # Keep the three-point model's gain and fall back to it outside shared support.
                    mask &= support["three64"]
                    proposal = exchange_envelope(controls["three64"], proposal.log_env, mask)
                    assert_matched(controls["three64"], proposal, mask)
                controls[name] = proposal
                support[name] = mask
                tracks[name] = _rms_norm(synthesize_larynx_v2(proposal, **kwargs)[cut], target_dbfs=-20)

            # A held-out recording is only used below for scoring and as an audition reference.
            ref = active_recording(target)
            donor, _, _, both_active = aligned_envelope(ref, wav, base)
            same_clock = support["three64"] & both_active
            scores = {"v8": former["scores"]["v8"]}
            for key, ctrl in controls.items():
                audio = tracks[key]
                if len(audio) != len(active) or not check_wav_sanity(audio, SR, expected_sr=SR)["ok"]:
                    raise ValueError(f"Invalid waveform {uid}/{key}")
                scores[key] = compute_spectral_distances(ref, audio, sr=SR)
                scores[key]["same_clock"] = relative_errors(ctrl.log_env, donor, same_clock)
            if not np.isclose(
                scores["three64"]["mel_lsd_db"], former["scores"]["joint"]["mel_lsd_db"], atol=1e-8, rtol=0
            ):
                raise ValueError(f"The previous text-only waveform changed for {uid}")
            if uid in LISTEN:
                write_listening_wavs(
                    output, uid, {"voice": active_recording(prompts[0]), "real": ref, **tracks}
                )
            rows.append(
                {
                    "id": uid,
                    "speaker": speaker,
                    "text": target.text,
                    "split": former["split"],
                    "fractions": {
                        name: float(mask.sum() / support["three64"].sum()) for name, mask in support.items()
                    },
                    "scores": scores,
                }
            )
        print("Re-scored", speaker, flush=True)
    (output / "text_resolution.json").write_text(
        json.dumps({"models": models, "rows": rows}, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generation_dir", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
