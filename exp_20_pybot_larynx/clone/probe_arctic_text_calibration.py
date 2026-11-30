"""Fit BDL/RMS calibration on enrollment only and measure its text-only Studio output."""
from __future__ import annotations

import argparse
import json
import zlib
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.signal import resample_poly

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.arctic_spectral_calibration import ArcticCalibration, acoustic_features, centered
from exp_20_pybot_larynx.clone.probe_english_envelope import alignment_features, frame_map
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls, pcm16
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile, extract_clone_profile_from_wavs
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from exp_v5_eval.metrics import _dtw_mean_l2, _extract_mfcc_and_logmel, _mel_filterbank
from pybot_webui import engine


OUT = data.OUT.parent / "arctic_text_calibration"
AUDIT = data.OUT.parent / "bdl_rms_route_audit"
PARAMS = {"dynamic": ("dynamic", 1.), "dynamic75": ("dynamic", .75),
          "dynamic125": ("dynamic", 1.25), "static": ("static", 1.), "bandwidth": ("bandwidth", 1.)}


def load_json(path):
    return json.loads(path.read_text("utf8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def studio_control(studio, profile, item):
    sid, line = item["sentence"], item["text"]
    seed = zlib.crc32(line.encode("utf8")) % 1_000_000
    slot = "route_profile"
    with studio._clone_lock:
        studio._clone_profiles[slot] = replace(profile, profile_id=slot)
    with patch.object(engine, "synthesize_larynx_v2", wraps=synthesize_larynx_v2) as vocoder, patch.object(
        engine, "soften_mixed_onset_levels", wraps=engine.soften_mixed_onset_levels
    ) as post:
        clip = studio.synthesize_segment(line, {"seed": seed, "clone_profile_id": slot}, clip_id=sid)
    assert clip.n_en and not clip.n_zh and vocoder.call_count == post.call_count == 1
    ctrl, settings = vocoder.call_args.args[0], vocoder.call_args.kwargs
    return clip, ctrl, settings, post.call_args.args[2]


def reference(item):
    return _rms_norm(data.active_region(data.read_wav_24k(data.REPO / item["path"])), target_dbfs=-20)


def output_shape(wav, nframes):
    """Measure the audio's log-mel shape on the 5 ms synthesis control clock."""
    width, hop, nfft = 600, 120, 2048
    padded = np.pad(wav, (width // 2, width))
    frames = np.lib.stride_tricks.sliding_window_view(padded, width)[::hop][:nframes]
    assert len(frames) == nframes
    frames = (frames - frames.mean(axis=1, keepdims=True)) * np.hamming(width)
    power = np.abs(np.fft.rfft(frames, n=nfft)) ** 2
    bands = _mel_filterbank(SR, nfft, 40)
    mel = .5 * np.log(np.maximum(power @ bands.T, 1e-12))
    return mel - mel[:, :30].mean(axis=1, keepdims=True)


def build_model(studio, profile, items, speaker, ids, objective, fit=ArcticCalibration.fit, *,
                read_reference=reference, capture=studio_control):
    examples = []
    for i, sid in enumerate(ids):
        item = items[speaker, sid]
        clip, ctrl, *_ = capture(studio, profile, item)
        real = read_reference(item)
        target = measured_controls(real)
        native, active = alignment_features(clip.samples, ctrl)
        observed, _ = alignment_features(real, target)
        a, b = _dtw_align_path(native, observed)
        mapping = frame_map(ctrl, target, a, b)
        keep = mapping.valid & active
        keep[1::2] = False
        if objective == "envelope":
            delta = centered(mapping.sample(target.log_env)) - centered(ctrl.log_env)
        else:
            actual = output_shape(_rms_norm(clip.samples, target_dbfs=-20), len(ctrl.voiced))
            wanted = mapping.sample(output_shape(real, len(target.voiced)))
            bank = _mel_filterbank(SR, 2048, 40)
            centers = np.fft.rfftfreq(2048, 1 / SR)[bank.argmax(1)]
            hz = np.fft.rfftfreq(ctrl.n_fft, 1 / SR)
            delta = np.array([np.interp(hz, centers, d) for d in wanted - actual])
        examples.append((acoustic_features(ctrl)[keep], delta[keep], ctrl.voiced[keep]))
        if (i+1) % 10 == 0:
            print(speaker, "fit", i+1, "/", len(ids), flush=True)
    return fit(examples)


def mel_frames(audio, sr):
    _, mel = _extract_mfcc_and_logmel(audio, sr=sr)
    return mel - mel.mean(1, keepdims=True)


def score(ref, wav, sr=SR):
    features = mel_frames(wav, sr)
    return float(_dtw_mean_l2(ref, features) / np.sqrt(features.shape[1]))


def evaluate(studio, profile, items, sp, ids, model, names, part, output=None, params=None):
    params = PARAMS if params is None else params
    rows = []
    for sid in ids:
        item = items[sp, sid]
        clip, ctrl, settings, onsets = studio_control(studio, profile, item)
        baseline = _active_slice(clip.samples, None, None)
        start = (baseline.ctypes.data - clip.samples.ctypes.data) // clip.samples.itemsize
        cut = slice(start, start + len(baseline))
        wavs = {"studio": _rms_norm(baseline, target_dbfs=-20)}
        if part in ("test", "swap"):
            old = AUDIT / "renders" / "n200" / f"{sp}_{sid}.wav"
            if old.exists():
                assert np.max(np.abs(pcm16(clip.wav_bytes) - pcm16(old.read_bytes()))) <= 1
        for name in names:
            candidate = model.apply(ctrl, *params[name])
            out = synthesize_larynx_v2(candidate, **settings)
            engine.soften_mixed_onset_levels(out, candidate, onsets)
            wavs[name] = _rms_norm(engine.normalize_audio(out, target_dbfs=clip.params["target_dbfs"])[cut], target_dbfs=-20)
        # Candidate generation above takes only transcript, profile, and enrollment model.
        ref = reference(item)
        target = mel_frames(ref, SR)
        scores = {name: score(target, wav) for name, wav in wavs.items()}
        row = dict(speaker=sp, sid=sid, text=item["text"], scores=scores)
        if part in ("test", "swap"):
            mid = mel_frames(resample_poly(ref, 1, 2), SR//2)
            row["below_6khz_db"] = {name: score(mid, resample_poly(wav, 1, 2), SR//2) for name, wav in wavs.items()}
            if part == "test":
                for name, wav in wavs.items():
                    destination = output if output is not None else OUT
                    (destination / f"{sp}_{sid}_{name}.wav").write_bytes(engine.encode_wav_bytes(wav))
        rows.append(row)
    return rows


def run(part, sp, objective):
    OUT.mkdir(parents=True, exist_ok=True)
    items = data.by_key(data.load_manifest())
    split = data.load_split()
    enroll = list(split["enroll_indices"])
    rng = np.random.default_rng(20261129)
    shuffled = [enroll[i] for i in rng.permutation(len(enroll))]
    dev = shuffled[:8]
    final_train = shuffled[8:72] + dev
    test = split["test_indices"]
    assert set(enroll).isdisjoint(test) and len(enroll) == 200
    assert {items[sp, s]["text"].strip().casefold() for s in test}.isdisjoint(
        items[sp, s]["text"].strip().casefold() for s in enroll)
    if part == "dev":
        train = shuffled[8:48]
        assert set(train).isdisjoint(dev)
        profile = extract_clone_profile_from_wavs([data.REPO / items[sp, sid]["path"] for sid in train[:12]],
                                                  name=sp, profile_id=sp)
        evaluation = dev
        names = list(PARAMS)
    else:
        choice = load_json(OUT / "locked.json")
        train = final_train
        profile = VoiceCloneProfile.from_json((data.OUT / "profiles" / f"{sp}_n200.json").read_text("utf8"))
        evaluation = test
        names = list(dict.fromkeys([choice["mode"], "bandwidth", "static"]))
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    if part == "swap":
        other = next(s for s in data.SPEAKERS if s != sp)
        model_file = OUT / f"test_{other}.npz"
        names = [choice["mode"]]
    else:
        model_file = OUT / f"{part}_{sp}.npz"
        model = build_model(studio, profile, items, sp, train, objective)
        model.save(model_file)
    rows = evaluate(studio, profile, items, sp, evaluation, ArcticCalibration.load(model_file), names, part)
    means = {name: np.mean([r["scores"][name] for r in rows]) for name in rows[0]["scores"]}
    write_json(OUT / f"{part}_{sp}.json", dict(part=part, speaker=sp, profile_size=profile.n_clips,
               correction_model=model_file.name, train_texts=train, evaluated_texts=evaluation, means=means, rows=rows))
    print(part, sp, means, flush=True)


def summarize(objective):
    mode = load_json(OUT / "locked.json")["mode"]
    experiments = [load_json(OUT / f"test_{s}.json") for s in data.SPEAKERS]
    swapped = [load_json(OUT / f"swap_{s}.json") for s in data.SPEAKERS]
    texts = experiments[0]["evaluated_texts"]
    assert all(doc["evaluated_texts"] == texts for doc in experiments + swapped)
    assert len(set(texts)) == len(texts) == 40
    indices = np.random.default_rng(20261129).integers(len(texts), size=(8000, len(texts)))
    report = dict(objective=objective, choice=mode, test_texts=len(texts), speakers=data.SPEAKERS,
                  method="Studio outputs rendered without test recordings. Official target profile from 200 sentences. "
                         "Separate correction model learned from 72 of the 200. Per speaker and voicing class, "
                         "a ridge regression uses timbre, pitch, level and temporal context of generated controls "
                         "plus local radial basis functions. Correction preserves frame envelope energy and source settings.",
                  uncertainty="Paired bootstrap of text IDs (same resampled texts for both speakers), 8000 draws; fixed voices.",
                  limits="Two English male readers with one recording per sentence. Acoustic replication and voice-specific "
                         "effects can include recording chain properties; these do not establish listener identification.")
    for metric in ("scores", "below_6khz_db"):
        conditions = {name: np.array([[r[metric][name] for r in d["rows"]] for d in experiments])
                      for name in ("studio", mode, "static", "bandwidth")}
        wrong = np.array([[r[metric][mode] for r in d["rows"]] for d in swapped])
        delta = conditions["studio"] - conditions[mode]
        report[metric] = dict(means={k: float(v.mean()) for k, v in conditions.items()},
                              wrong_model_mean=float(wrong.mean()),
                              mean_gain_db=float(delta.mean()), improved=int((delta > 0).sum()),
                              paired_mean_gain_ci95=np.quantile(delta.mean(0)[indices].mean(1), [.025, .975]).tolist(),
                              own_better_than_wrong=int((conditions[mode] < wrong).sum()),
                              own_better_base_better_wrong=int(((conditions[mode] < conditions["studio"]) &
                                                                 (conditions["studio"] < wrong)).sum()))
    write_json(OUT / "summary.json", report)
    print(report["scores"], report["below_6khz_db"])


def render_new_text(text, speaker, output):
    """Render arbitrary text using saved enrollment statistics, with no evaluation dataset access."""
    profile = VoiceCloneProfile.from_json((data.OUT / "profiles" / f"{speaker}_n200.json").read_text("utf8"))
    model = ArcticCalibration.load(OUT / f"test_{speaker}.npz")
    mode = load_json(OUT / "locked.json")["mode"]
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    clip, ctrl, settings, onsets = studio_control(studio, profile, dict(text=text, sentence="new_text"))
    candidate = model.apply(ctrl, *PARAMS[mode])
    wav = synthesize_larynx_v2(candidate, **settings)
    engine.soften_mixed_onset_levels(wav, candidate, onsets)
    wav = engine.normalize_audio(wav, target_dbfs=clip.params["target_dbfs"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(engine.encode_wav_bytes(wav))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("dev", "lock", "test", "swap", "summary", "render"))
    parser.add_argument("--speaker", choices=data.SPEAKERS)
    parser.add_argument("--objective", choices=("envelope", "output"), default="envelope")
    parser.add_argument("--text")
    parser.add_argument("--wav", type=Path)
    args = parser.parse_args()
    if args.objective == "output":
        OUT = data.OUT.parent / "arctic_output_calibration"
    if args.part == "render":
        if not args.speaker or not args.text or not args.wav:
            parser.error("render requires --speaker, --text, and --wav")
        render_new_text(args.text, args.speaker, args.wav)
    elif args.part == "summary":
        summarize(args.objective)
    elif args.part == "lock":
        rows = [r for sp in data.SPEAKERS for r in load_json(OUT / f"dev_{sp}.json")["rows"]]
        means = {name: np.mean([r["scores"][name] for r in rows]) for name in PARAMS}
        chosen = min(means, key=means.get)
        write_json(OUT / "locked.json", dict(mode=chosen, dev_means=means, selection="lowest pooled enrollment-dev mean"))
        print(chosen, means)
    else:
        run(args.part, args.speaker, args.objective)
