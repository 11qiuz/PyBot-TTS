"""Render a same-pitch-distribution control for the Sparkle excitation experiment.

From repository root, run python -m exp_20_pybot_larynx.clone.probe_sparkle_pitch_range.
All variants share the reference clock and energy. The real F0 distribution is an oracle input.
"""
import json

import numpy as np

from exp_20_pybot_larynx import EXP_DIR

from exp_20_pybot_larynx.acoustics.knowledge_stage7 import AcousticKnowledgeStage7, STAGE7_KNOWLEDGE_PATH
from exp_20_pybot_larynx.clone.probe_sparkle_control_swap import TRAIN, prepare_controls
from exp_20_pybot_larynx.clone.probe_sparkle_excitation_factors import change_control, distance, fixed_mel
from exp_20_pybot_larynx.clone.probe_zh_final_coverage import DEMO, load_clips, listen_levels
from exp_20_pybot_larynx.clone.profile import extract_clone_profile, load_base_speaker_profile
from exp_20_pybot_larynx.clone.verify_clone_melcd import _rms_norm
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v15_bznsyp_tts.index_bznsyp_v15 import load_speaker_assets_v15


def probe(clip, profile, kb, base, phase):
    ref, mapped, shape, settings, _ = prepare_controls(clip, profile, kb, base, phase)
    carrier = change_control("000", ref, mapped, shape)
    mask = mapped.voiced & ref.voiced
    tts_pitch, real_pitch = mapped.f0_hz[mask], ref.f0_hz[mask]
    rank_matched = np.empty_like(tts_pitch)
    rank_matched[np.argsort(tts_pitch, kind="stable")] = np.sort(real_pitch)
    assert np.array_equal(np.sort(rank_matched), np.sort(real_pitch))
    shifted = tts_pitch * np.median(real_pitch) / np.median(tts_pitch)
    waves = {"ref": clip.wav}
    for name, pitch in (("v10", tts_pitch), ("median", shifted), ("rank", rank_matched), ("ordered", real_pitch)):
        ctrl = carrier.copy()
        ctrl.f0_hz[mask] = pitch
        waves[name] = synthesize_larynx_v2(ctrl, **settings)
    levels = listen_levels(waves)
    target, power = fixed_mel(levels.pop("ref"))
    mask_active = power >= power.max() * .001
    scores = {key: distance(fixed_mel(wav)[0], target, mask_active) for key, wav in levels.items()}
    return {"uid": clip.uid, "source": clip.source, "common_voiced": int(mask.sum()), "scores": scores}


def run():
    clips = load_clips(DEMO / "sparkle_manifest.json")
    by_uid = {clip.uid: clip for clip in clips}
    kb = AcousticKnowledgeStage7.load(STAGE7_KNOWLEDGE_PATH)
    base = load_base_speaker_profile()
    phase = load_speaker_assets_v15()["glottal_bank"].coherent_phasor
    rows = []
    for source in sorted({clip.source for clip in clips}):
        enroll = [uid if by_uid[uid].source != source else "s1_a" for uid in TRAIN]
        assert all(by_uid[uid].source != source for uid in enroll)
        profile = extract_clone_profile([_rms_norm(by_uid[uid].wav) for uid in enroll], name="花火", profile_id="test_0")
        for clip in clips:
            if clip.source == source:
                rows.append(probe(clip, profile, kb, base, phase))
    groups = sorted({row["source"] for row in rows})
    summary = {
        key: float(np.mean([np.mean([row["scores"][key] for row in rows if row["source"] == src]) for src in groups]))
        for key in ("v10", "median", "rank", "ordered")
    }
    return {"records": rows, "source_equal_mean": summary}


if __name__ == "__main__":
    report = run()
    output = EXP_DIR / "samples" / "sparkle_excitation_factors" / "pitch_range.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(report["source_equal_mean"])
