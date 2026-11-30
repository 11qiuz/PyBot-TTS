"""Isolate the F0 gate on the four formant warp anchors in Mandarin clone audio.

Run from the repository root with
python -m exp_20_pybot_larynx.clone.probe_sparkle_formant_gate
"""
from collections import defaultdict
from dataclasses import replace
import json
from unittest.mock import patch

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.clone import adapter
from exp_20_pybot_larynx.clone import probe_zh_final_coverage as coverage
from exp_20_pybot_larynx.clone.probe_sparkle_control_swap import TRAIN
from exp_20_pybot_larynx.clone.probe_sparkle_rime_motion import evaluate
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from pybot_webui.engine import encode_wav_bytes


OUTPUT = EXP_DIR / "samples" / "sparkle_formant_gate"
WARP_KNOTS = adapter._build_4formant_knots


def full_gate_knots(source, target, strength, *, sr=SR):
    # Only this knot builder sees the temporary F0. It uses F0 solely for its
    # gate, which saturates at 4.5 semitones. The actual pitch track is reused.
    gate_only_target = replace(target, f0_median_hz=source.f0_median_hz * 2)
    return WARP_KNOTS(source, gate_only_target, strength, sr=sr)


def render(clip, profile, assets, agreed_formants):
    ctrl, spans, settings, baseline = coverage.plan(clip, profile, *assets)

    def agreed_knots(source, target, strength, *, sr=SR):
        return full_gate_knots(source, replace(target, true_f14_hz=agreed_formants), strength, sr=sr)

    waves = {"v10": baseline}
    for name, knot_builder in (("ungated", full_gate_knots), ("agreement", agreed_knots)):
        with patch.object(adapter, "_build_4formant_knots", knot_builder):
            candidate, _, _, _ = coverage.plan(clip, profile, *assets)
        moved = ctrl.copy()
        voiced = ctrl.voiced
        moved.log_env[voiced] = coverage.restore_power(ctrl.log_env[voiced], candidate.log_env[voiced])
        coverage.check_controls(ctrl, moved)
        assert np.array_equal(moved.log_env[~voiced], ctrl.log_env[~voiced])
        wave = synthesize_larynx_v2(moved, **settings)
        assert wave.size == baseline.size and np.isfinite(wave).all()
        if name == "ungated":
            assert not np.allclose(baseline, wave, rtol=0, atol=1e-8)
        waves[name] = wave
    return ctrl, spans, waves


def summarise(rows, metric, candidate):
    grouped = defaultdict(list)
    for row in rows:
        pair = [row["scores"][mode][metric] for mode in ("v10", candidate)]
        if None not in pair:
            grouped[row["source"]].append(pair)
    pairs = np.vstack(list(grouped.values()))
    source_means = np.stack([np.mean(v, axis=0) for v in grouped.values()])
    return dict(v10=float(source_means[:, 0].mean()), candidate=float(source_means[:, 1].mean()),
                improved_clips=int(sum(pairs[:, 1] < pairs[:, 0])), clips=len(pairs),
                improved_sources=int(sum(source_means[:, 1] < source_means[:, 0])),
                sources=len(grouped), by_source={s: np.mean(v, axis=0).tolist() for s, v in grouped.items()})


def run():
    bank = {c.uid: c for c in coverage.load_clips(coverage.DEMO / "sparkle_manifest.json")}
    base = coverage.load_base_speaker_profile()
    phase = coverage.load_speaker_assets_v15()["glottal_bank"].coherent_phasor
    assets = (coverage.AcousticKnowledgeStage7.load(coverage.STAGE7_KNOWLEDGE_PATH), base, phase)
    profiles, single_formants = {}, {}
    rows, folds = [], []
    OUTPUT.mkdir(exist_ok=True, parents=True)
    for source in sorted({c.source for c in bank.values()}):
        ids = tuple(k if bank[k].source != source else "s1_a" for k in TRAIN)
        if ids not in profiles:
            profiles[ids] = coverage.extract_clone_profile(
                [coverage._rms_norm(bank[k].wav) for k in ids], name="Sparkle", profile_id="test_0")
        profile = profiles[ids]
        for uid in ids:
            if uid not in single_formants:
                single = coverage.extract_clone_profile([coverage._rms_norm(bank[uid].wav)],
                                                        name="Sparkle", profile_id="single")
                single_formants[uid] = single.true_f14_hz
        observed = np.asarray([single_formants[uid] for uid in ids])
        assert observed.shape == (3, 4) and np.isfinite(observed).all()
        # Move each anchor only through the distance shared by all three recordings.
        agreed = np.clip(base.true_f14_hz, observed.min(axis=0), observed.max(axis=0)).tolist()
        held = [c for c in bank.values() if c.source == source]
        assert source not in {bank[k].source for k in ids}
        assert not ({c.text for c in held} & {bank[k].text for k in ids})
        normal, src = WARP_KNOTS(base, profile, .90)
        full, _ = full_gate_knots(base, profile, .90)
        folds.append(dict(source=source, enroll=ids, f0_hz=profile.f0_median_hz,
                          base_formants=src[1:5].tolist(), target_formants=profile.true_f14_hz,
                          single_formants=observed.tolist(), agreed_formants=agreed,
                          normal_shift_hz=(normal-src)[1:5].tolist(), full_shift_hz=(full-src)[1:5].tolist()))
        for clip in held:
            ctrl, spans, waves = render(clip, profile, assets, agreed)
            scores = {}
            measures = evaluate(clip, ctrl, spans, waves, set())
            for mode, metrics in measures.items():
                vowel = [v["db"] for v in metrics["vowels"]]
                scores[mode] = dict(mel=metrics["mel"], vowel=float(np.mean(vowel)) if vowel else None)
            rows.append(dict(uid=clip.uid, source=source, scores=scores))
            if clip.uid == "s1_c":
                # Preselected listening example. The recording is used only after generation.
                listening = coverage.listen_levels({"reference": clip.wav, **waves})
                for name, samples in listening.items():
                    (OUTPUT / f"{clip.uid}_{name}.wav").write_bytes(encode_wav_bytes(samples, SR))
        print("completed source", source, flush=True)
    result = dict(base_f0_hz=base.f0_median_hz, folds=folds, rows=rows,
                  summary={name: {axis: summarise(rows, axis, name) for axis in ("mel", "vowel")}
                           for name in ("ungated", "agreement")})
    (OUTPUT / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(result["summary"]), flush=True)


if __name__ == "__main__":
    run()
