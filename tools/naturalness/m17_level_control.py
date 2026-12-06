"""Retain the text spectrum and source while varying frame energy on an independent sample."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_english_envelope import log_level
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave

from .m14_probe import put_on_clock, seed_for
from .m14_ruler import decode
from .m15_lj import align, analyze, load_aligner, save_wave, speech_file
from .m15_lj_data import write_json
from .m15_lj_model import base_control, render
from .m16_check import quality
from .m16_study import pcm_distance
from .m17_study import OUT, freeze


MODES = ("clock", "level_all", "level_speech", "level_gaps", "level_voiced", "level_unvoiced", "level_histogram", "c0", "human")


def level_variations(base, ref, ref_spans):
    speaking = np.zeros(len(ref.voiced), dtype=np.float64)
    for start, end in ref_spans:
        speaking[start:end] = 1.
    speech = gaussian_filter1d(speaking, .70, mode="nearest")
    voiced = gaussian_filter1d(speaking * ref.voiced, .70, mode="nearest")
    old = log_level(base.log_env)[:, 0]
    target = log_level(ref.log_env)[:, 0]
    delta = target - old
    ranked = np.empty_like(old)
    ranked[np.argsort(old, kind="stable")] = np.sort(target)
    corrections = {"level_all": delta, "level_speech": speech*delta, "level_gaps": (1.-speech)*delta,
                   "level_voiced": voiced*delta, "level_unvoiced": (speech-voiced)*delta,
                   "level_histogram": ranked-old}
    result = {"clock": base}
    for name, offset in corrections.items():
        ctrl = base.copy()
        ctrl.log_env += offset[:, None]
        result[name] = ctrl
    result["c0"] = ref
    return result


def run(root=OUT):
    target = root / "level_control"
    ordered = freeze(root)["heldout"]
    # The first four per length stratum were used for the previous diagnostic.
    cases = ordered[4:10] + ordered[16:22]
    aligner = load_aligner()
    rows = []
    for case in cases:
        uid = case["id"]
        seed = seed_for(uid)
        phones, spans, base, subharm = base_control(case["text"], seed)
        original = decode(speech_file(uid))
        ref = analyze(original)
        ref_spans = align(aligner, original, ref, phones)
        clock = put_on_clock(base, spans, ref, ref_spans)
        controls = level_variations(clock, ref, ref_spans)
        folder = target / "wavs" / uid
        for name, ctrl in controls.items():
            wave = render(ctrl, seed, subharm)
            if len(wave) != len(original):
                raise ValueError("M17 level intervention changed the recorded sample count")
            save_wave(folder / f"{name}.wav", wave)
        save_wave(folder / "human.wav", original)
        mel = mel_frames(visible_wave(original), SR)
        rows.append({**case, "db": {name: pcm_distance(mel, folder / f"{name}.wav") for name in controls}})
    write_json(target / "result.json", {"scope": "Twelve texts disjoint from the eight reference-control probes, same recorded clock.", "rows": rows})
    quality(target, modes=MODES)


def partition(root=OUT):
    target = root / "unvoiced_partition"
    ordered = freeze(root)["heldout"]
    cases = ordered[4:10] + ordered[16:22]
    aligner = load_aligner()
    rows = []
    variants = ("clock", "jointly_unvoiced", "text_still_voiced", "inside_unvoiced_phone")
    for case in cases:
        uid = case["id"]
        seed = seed_for(uid)
        phones, spans, base, subharm = base_control(case["text"], seed)
        original = decode(speech_file(uid))
        ref = analyze(original)
        ref_spans = align(aligner, original, ref, phones)
        clock = put_on_clock(base, spans, ref, ref_spans)
        speaking = np.zeros(len(ref.voiced), dtype=bool)
        fully_unvoiced_phone = speaking.copy()
        for (a, b), (start, end) in zip(spans, ref_spans):
            speaking[start:end] = True
            if b-a >= 4 and not base.voiced[a:b].any():
                fully_unvoiced_phone[start:end] = True
        uv = speaking & ~ref.voiced
        masks = {"jointly_unvoiced": uv & ~clock.voiced, "text_still_voiced": uv & clock.voiced,
                 "inside_unvoiced_phone": uv & fully_unvoiced_phone}
        wanted = (log_level(ref.log_env) - log_level(clock.log_env))[:, 0]
        folder = target / "wavs" / uid
        save_wave(folder / "clock.wav", render(clock, seed, subharm))
        for name, use in masks.items():
            ctrl = clock.copy()
            smooth = gaussian_filter1d(use.astype(float), .70, mode="nearest")
            ctrl.log_env += (smooth * wanted)[:, None]
            save_wave(folder / f"{name}.wav", render(ctrl, seed, subharm))
        mel = mel_frames(visible_wave(original), SR)
        rows.append({**case, "frames": {k: int(mask.sum()) for k, mask in masks.items()},
                     "db": {name: pcm_distance(mel, folder / f"{name}.wav") for name in variants}})
    write_json(target / "result.json", {"scope": "Partitions of true unvoiced frames in the same twelve level probes.",
                                        "rows": rows})
    quality(target, modes=variants)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=OUT, type=Path)
    parser.add_argument("--partition", action="store_true")
    args = parser.parse_args()
    (partition if args.partition else run)(args.out)
