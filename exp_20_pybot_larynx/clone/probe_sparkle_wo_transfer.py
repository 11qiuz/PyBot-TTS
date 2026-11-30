"""Apply an external boundary/continuation shift to every previously scoreable Sparkle 我 wo3.

Run python -m exp_20_pybot_larynx.clone.probe_sparkle_wo_transfer. One signed half
centroid difference per group; no fit to Sparkle, no tuning, no new alignment.
"""
import json
import unicodedata

import numpy as np
from scipy.io import wavfile

from exp_20_pybot_larynx.clone import probe_zh_final_coverage as cov
from exp_20_pybot_larynx.clone.probe_sparkle_matched_dispersion import OUTPUT, rms
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from pybot_webui.engine import encode_wav_bytes

DEST = cov.EXP_DIR / "samples" / "sparkle_wo_transfer"
MODES = ("v10", "position", "reversed")


def external_shift():
    pilot = cov.EXP_DIR / "samples" / "bznsyp_wo_position" / "pilot.json"
    rows = json.loads(pilot.read_text(encoding="utf8"))["rows"]
    groups = [[r["shape"] for r in rows if r["group"] == g] for g in ("boundary", "continuing")]
    assert [len(g) for g in groups] == [26, 26] and len({r["uid"] for r in rows}) == 52
    half = (np.mean(groups[0], axis=0) - np.mean(groups[1], axis=0)) / 2
    assert half.shape == (30,)
    clipped = np.clip(half, -6., 6.)
    # As in frame_shape, knots lie on the geometric grid and interpolation uses frequency in Hz.
    curve = np.interp(cov.FREQ, np.geomspace(250, 4500, 30), clipped) / cov.DB
    return np.repeat(curve[None, :], 3, axis=0), half


def trial(clip, token, profile, assets, anchors):
    text_only = cov.Clip(clip.uid, clip.source, clip.text, np.empty(0))
    ctrl, spans, settings, native = cov.plan(text_only, profile, *assets)
    span = spans[token["index"]]
    letters = [i for i, c in enumerate(clip.text) if "\u4e00" <= c <= "\u9fff"]
    p = letters[span.index]
    assert (clip.text[p], span.hanzi, span.onset, span.final, span.tone) == ("我", "我", "", "uo", 3)
    boundary = p + 1 == len(clip.text) or unicodedata.category(clip.text[p+1]).startswith("P")
    sign = 1 if boundary else -1
    waves = {"v10": native}
    edited_frames = np.zeros(len(ctrl.voiced), dtype=bool)
    edited_frames[span.split_fr:span.end_fr] = ctrl.voiced[span.split_fr:span.end_fr]
    for mode, multiplier in (("position", sign), ("reversed", -sign)):
        edited = cov.residual_control(ctrl, [span], {span.final: (multiplier * anchors, 26)})
        cov.check_controls(ctrl, edited)
        assert np.array_equal(edited.log_env[~edited_frames], ctrl.log_env[~edited_frames])
        waves[mode] = synthesize_larynx_v2(edited, **settings)
        assert len(waves[mode]) == len(native) and np.isfinite(waves[mode]).all()

    old_path = OUTPUT / f"{clip.uid}_v10.wav"
    sr, pcm = wavfile.read(old_path)
    assert sr == cov.SR and pcm.dtype == np.int16 and len(native) == len(pcm)
    # Recover the shared prior playback scale (sub-LSB uncertainty) with no target recording.
    gain = float(np.dot(native, pcm.astype(float)) / (32767 * np.dot(native, native)))
    curves = {}
    for mode, w in waves.items():
        assert np.max(np.abs(gain * w)) < .9999
        dest = DEST / f"{clip.uid}_{mode}.wav"
        dest.write_bytes(encode_wav_bytes(gain * w, sr))
        if mode == "v10":
            delta = int(np.max(np.abs(wavfile.read(dest)[1].astype(int) - pcm)))
            assert delta <= 1
        curves[mode] = cov.frame_shape(cov.analyse(cov._read_wav(dest))[0])
    # The held recording enters only now. Freeze the same saved V10 alignment for all three.
    real = cov.analyse(clip.wav)
    emitted = cov.analyse(cov._read_wav(old_path))
    ((_, r, t),) = cov.matched_frames(real, emitted, ctrl, [span])
    phase = (t - span.split_fr + .5) / (span.end_fr - span.split_fr)
    middle = (.35 <= phase) & (phase <= .65)
    r, t = r[middle], t[middle]
    assert len(t) == token["synth_frames"] and len(np.unique(r)) == token["reference_frames"]
    target = np.median(cov.frame_shape(real[0])[r], axis=0)
    stored_native = np.median(cov.frame_shape(emitted[0])[t], axis=0)
    assert np.allclose(target, token["shape"]["real"]) and np.allclose(stored_native, token["shape"]["v10"])
    estimates = {m: np.median(c[t], axis=0) for m, c in curves.items()}
    return dict(uid=clip.uid, text=clip.text, source=clip.source, index=span.index, boundary=boundary,
                frames=len(t), edited_frames=int(edited_frames.sum()), v10_prior_max_pcm_units=delta,
                db={m: rms(v - target) for m, v in estimates.items()},
                emitted_delta_db=rms(estimates["position"] - estimates["v10"]),
                shapes={m: v.tolist() for m, v in {"natural": target, **estimates}.items()})


def run():
    DEST.mkdir(parents=True, exist_ok=True)
    prior = json.loads((OUTPUT / "matched_dispersion.json").read_text(encoding="utf8"))["tokens"]
    selected = [t for t in prior if t["char"] == "我" and t["key"] == ["", "uo", 3]]
    folds = json.loads((OUTPUT / "scores.json").read_text(encoding="utf8"))["folds"]
    clips = {c.uid: c for c in cov.load_clips(cov.DEMO / "sparkle_manifest.json")}
    assets = (cov.AcousticKnowledgeStage7.load(cov.STAGE7_KNOWLEDGE_PATH), cov.load_base_speaker_profile(),
              cov.load_speaker_assets_v15()["glottal_bank"].coherent_phasor)
    anchors, half = external_shift()
    rows = []
    for fold in folds:
        members = [t for t in selected if t["source"] == fold["held"]]
        if not members:
            continue
        enroll = [clips[k] for k in fold["enrolled"]]
        assert len({c.source for c in enroll}) == 3 and all(c.source != fold["held"] for c in enroll)
        profile = cov.extract_clone_profile([cov._rms_norm(c.wav) for c in enroll], name="花火", profile_id="test_0")
        rows.extend(trial(clips[t["uid"]], t, profile, assets, anchors) for t in members)
    means = {m: float(np.mean([r["db"][m] for r in rows])) for m in MODES}
    gaps = {m: np.mean([r["shapes"][m] for r in rows if r["boundary"]], axis=0)
            - np.mean([r["shapes"][m] for r in rows if not r["boundary"]], axis=0)
            for m in ("natural", *MODES)}
    result = dict(external_counts={"boundary": 26, "continuing": 26}, external_signed_half_db=half.tolist(),
                  cap_db=6, clipped_knots=int((np.abs(half)>6).sum()), token_mean_db=means,
                  position_contrast_error_db={m: rms(gaps[m] - gaps["natural"]) for m in MODES}, rows=rows)
    (DEST / "scores.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    return result


if __name__ == "__main__":
    result = run()
    print(result["token_mean_db"], result["position_contrast_error_db"])
