"""Compare F5 and M14 controls on the same clock and with the same HQ vocoder settings."""

from __future__ import annotations

import numpy as np

from exp_20_pybot_larynx import HOP, REPO_ROOT
from exp_20_pybot_larynx.clone.probe_english_envelope import exchange_envelope
from exp_v11_align_gmm.gmm_hmm_aligner import _train_and_align_gmm

from .m14_candidate import apply, enroll, load_model
from .m14_data import Case, ReferenceAlignmentError, _features, analyze, corpus, reference_spans
from .m14_f5_replay import same_clock_error
from .m14_localize import phone_components
from .m14_probe import (
    OUT, load_aligner, pair_on_spans, profile_for, render, render_baseline, seed_for, write_json,
)
from .m14_ruler import DEFAULT_OUT, level_match, read_json


def mandarin_aligner(data):
    records = []
    profiles = {}
    for case in data.train:
        if case.lang != "zh":
            continue
        base = render_baseline(case.text, case.lang, enroll(profiles, data, case.speaker), seed_for(case.key),
                               controls_only=True)
        wave, ctrl = analyze(case)
        try:
            spans = reference_spans(case, data, None, wave, ctrl, base.events)
        except ReferenceAlignmentError:
            continue
        start, stop = spans[0, 0], spans[-1, 1]
        clip = wave[start * HOP:stop * HOP]
        bounds = [(int(a - start), int((a + b) // 2 - start), int(b - start)) for a, b in spans]
        records.append({
            "id": case.key, "wav": clip, "feats": _features(clip, ctrl, start, stop),
            "ipas": [e.ipa for e in base.events], "init_bounds": bounds,
        })
    if len(records) < 30:
        raise ValueError("Insufficient Mandarin recordings with onset/rime labels")
    print(f"Mandarin aligner fitting {len(records)} labeled clips", flush=True)
    return _train_and_align_gmm(records, n_em=1)[0]


def conditions(pair):
    ctrl, target, matched = pair.carrier, pair.real, pair.matched
    delta = target.log_env - ctrl.log_env
    mean, motion = phone_components(delta, pair.spans, matched, target.voiced)
    vowel = matched & pair.vowel & target.voiced
    pitch = ctrl.copy()
    pitch.f0_hz[pair.speech] = target.f0_hz[pair.speech]
    pitch.voiced[pair.speech] = target.voiced[pair.speech]
    bap = ctrl.copy()
    bap.bap[matched] = target.bap[matched]
    return {
        "m14": ctrl,
        "vowel_mean": exchange_envelope(ctrl, ctrl.log_env + mean, vowel),
        "phone_mean": exchange_envelope(ctrl, ctrl.log_env + mean, matched),
        "phone_motion": exchange_envelope(ctrl, ctrl.log_env + motion, matched),
        "shape": exchange_envelope(ctrl, target.log_env, matched),
        "pitch": pitch,
        "bap": bap,
        "f5_controls": target,
    }


def study():
    data = corpus()
    aligners = {"en": load_aligner(data), "zh": mandarin_aligner(data)}
    manifest = read_json(DEFAULT_OUT / "manifest.json")
    selection = read_json(OUT / "locked/selection.json")
    models = load_model(OUT / "locked/correction.npz")
    profiles = {
        speaker: profile_for(speaker, [REPO_ROOT / path for path in paths])
        for speaker, paths in manifest["enrollment"].items()
    }
    rows = []
    skipped = []
    for trial in manifest["trials"]:
        key = trial["key"]
        lang, speaker = trial["lang"], trial["speaker"]
        base = render_baseline(trial["text"], lang, profiles[speaker], seed_for(key), controls_only=True)
        base.control = apply(base, models[lang], selection["variant"])
        f5 = Case(lang, speaker, trial["uid"], trial["text"], DEFAULT_OUT / "audio" / key / "f5.flac", "GMM")
        wave, ctrl = analyze(f5)
        try:
            spans = reference_spans(f5, data, aligners[lang], wave, ctrl, base.events, force_align=True)
            paired = pair_on_spans(wave, ctrl, spans, base, key)
        except ReferenceAlignmentError as error:
            skipped.append({"key": key, "error": str(error)})
            continue
        results = {}
        for name, control in conditions(paired).items():
            replay, _ = level_match(render(control, base.kwargs))
            if len(replay) != len(wave):
                raise ValueError(f"Length mismatch for {key}/{name}")
            results[name] = same_clock_error(wave, replay)
        rows.append({
            "key": key, "lang": lang, "speaker": speaker, "shape_lsd_db": results,
            "matched_fraction": float(paired.matched.sum() / paired.speech.sum()),
            "matched_vowel_frames": int(np.count_nonzero(paired.matched & paired.vowel & ctrl.voiced)),
        })
        if len(rows) % 10 == 0:
            print(f"{len(rows)} matched F5 control sets", flush=True)

    summary = {}
    for lang in ("zh", "en"):
        group = [row for row in rows if row["lang"] == lang]
        if not group:
            raise ValueError(f"No aligned F5 controls for {lang}")
        summary[lang] = {
            "n": len(group),
            "f5_clock_m14_mean_db": float(np.mean([row["shape_lsd_db"]["m14"] for row in group])),
            "matched_fraction_mean": float(np.mean([row["matched_fraction"] for row in group])),
            "mean_gain_db": {
                name: float(np.mean([row["shape_lsd_db"]["m14"] - row["shape_lsd_db"][name] for row in group]))
                for name in group[0]["shape_lsd_db"] if name != "m14"
            },
        }
    write_json(DEFAULT_OUT / "same_renderer_controls.json", {"summary": summary, "rows": rows, "skipped": skipped})
    print(summary, flush=True)


if __name__ == "__main__":
    study()
