"""Separate text control errors from resynthesis errors on paired Arctic recordings.

Run from the repository root with python -m exp_20_pybot_larynx.clone.probe_studio_en_base_floor.
Only the Studio baseline is a text-only candidate. The other conditions use held-out audio.
"""
from __future__ import annotations

import hashlib
import io
import json
import wave
import zlib
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import assert_matched
from exp_20_pybot_larynx.clone.probe_english_envelope import alignment_features, exchange_envelope, frame_map
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from exp_v5_eval.metrics import compute_spectral_distances
from pybot_webui import engine


AUDIT = data.OUT.parent / "bdl_rms_route_audit"
OUT = data.OUT.parent / "studio_en_base_floor"


def measured_controls(wav):
    env, pitch, voiced, bap = analyze_true_harmonic_env(wav, bap_scale=1.0)
    return LarynxControl(pitch, voiced, env, bap, n_samples=len(wav))


def pcm16(wav_bytes):
    with wave.open(io.BytesIO(wav_bytes)) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (SR, 1, 2)
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.int32)


def measure(studio, profile, sid, line, target, references):
    seed = zlib.crc32(line.encode("utf8")) % 1_000_000
    slot = "route_profile"
    with studio._clone_lock:
        studio._clone_profiles[slot] = replace(profile, profile_id=slot)
    with patch.object(engine, "synthesize_larynx_v2", wraps=synthesize_larynx_v2) as vocoder, patch.object(
        engine, "soften_mixed_onset_levels", wraps=engine.soften_mixed_onset_levels
    ) as post:
        clip = studio.synthesize_segment(line, {"seed": seed, "clone_profile_id": slot}, clip_id=sid)
    assert vocoder.call_count == post.call_count == 1 and clip.n_en and not clip.n_zh
    original = (AUDIT / "renders" / "n200" / f"{target}_{sid}.wav").read_bytes()
    cached, current = pcm16(original), pcm16(clip.wav_bytes)
    assert cached.shape == current.shape
    peak_lsb = int(np.abs(cached - current).max())
    assert peak_lsb <= 1, f"Studio baseline changed by {peak_lsb} PCM units for {target}/{sid}"
    base = vocoder.call_args.args[0]
    settings = vocoder.call_args.kwargs
    onset_spans = post.call_args.args[2]

    def replay(ctrl):
        raw = synthesize_larynx_v2(ctrl, **settings)
        engine.soften_mixed_onset_levels(raw, ctrl, onset_spans)
        return engine.normalize_audio(raw, target_dbfs=clip.params["target_dbfs"])

    assert engine.encode_wav_bytes(replay(base)) == clip.wav_bytes
    base_features, active = alignment_features(clip.samples, base)
    mappings = {}
    for speaker, (_, control, features) in references.items():
        dest_ix, src_ix = _dtw_align_path(base_features, features)
        mappings[speaker] = frame_map(base, control, dest_ix, src_ix)
    common = np.logical_and.reduce([m.valid for m in mappings.values()])
    assert np.any(common & active)
    real, own_control, _ = references[target]
    active_wav = _active_slice(clip.samples, None, None)
    offset = (active_wav.ctypes.data - clip.samples.ctypes.data) // clip.samples.itemsize
    cut = slice(offset, offset + len(active_wav))
    sounds = {"studio": active_wav}
    for donor, (_, control, _) in references.items():
        mapped = mappings[donor].sample(control.log_env)
        hybrid = exchange_envelope(base, mapped, common)
        assert_matched(base, hybrid, common)
        label = "own_shape" if donor == target else "other_shape"
        sounds[label] = replay(hybrid)[cut]
    sounds["c0_studio_settings"] = synthesize_larynx_v2(own_control, **settings)
    sounds["c0"] = synthesize_larynx_v2(own_control, seed=seed)
    scores = {}
    for label, wav in sounds.items():
        wav = _rms_norm(wav, target_dbfs=-20)
        assert np.isfinite(wav).all() and np.ptp(wav) > 0
        scores[label] = compute_spectral_distances(real, wav, sr=SR)["mel_lsd_db"]
    return dict(speaker=target, sentence=sid, text=line, scores_db=scores,
                matched_active_fraction=float(common[active].mean()),
                studio_sha256=hashlib.sha256(clip.wav_bytes).hexdigest(), cached_max_pcm_delta=peak_lsb)


def main():
    split = data.load_split()
    items = data.by_key(data.load_manifest())
    audit = json.loads((AUDIT / "partial_manifest.json").read_text(encoding="utf8"))
    old_trials = json.loads((AUDIT / "listening_01" / "key.json").read_text(encoding="utf8"))
    # Include both previous listening texts; fill in original split order before inspecting scores.
    sentences = list(dict.fromkeys([t["sentence"] for t in old_trials["trials"]] + audit["complete_ids"]))[:8]
    assert len(sentences) == 8 and set(sentences) <= set(split["test_indices"])
    assert not set(sentences).intersection(split["enroll_indices"])
    profiles = {s: VoiceCloneProfile.from_json((data.OUT / "profiles" / f"{s}_n200.json").read_text("utf8"))
                for s in data.SPEAKERS}
    assert all(p.n_clips == 200 for p in profiles.values())
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    rows = []
    for sid in sentences:
        assert items["bdl", sid]["text"] == items["rms", sid]["text"]
        line = items["bdl", sid]["text"]
        refs = {}
        for speaker in data.SPEAKERS:
            path = data.REPO / items[speaker, sid]["path"]
            real = _rms_norm(data.active_region(data.read_wav_24k(path)), target_dbfs=-20)
            ctrl = measured_controls(real)
            features, _ = alignment_features(real, ctrl)
            refs[speaker] = (real, ctrl, features)
        for speaker in data.SPEAKERS:
            row = measure(studio, profiles[speaker], sid, line, speaker, refs)
            rows.append(row)
            print(sid, speaker, {k: round(v, 3) for k, v in row["scores_db"].items()}, flush=True)
    labels = list(rows[0]["scores_db"])
    summary = {key: float(np.mean([r["scores_db"][key] for r in rows])) for key in labels}
    result = dict(
        selection="Two prior listening texts, then first remaining texts of the original completed split, eight unique.",
        metric="Project DTW Mel-LSD, centered 40-band spectral shape in dB. Arithmetic means, equal weight per rendition.",
        intervention="Native Studio 200-clip defaults. Both donors read identical text. DTW donor controls to the fixed "
                     "Studio clock; replace only spectral shape on the same supported frames for both donors, preserving "
                     "each frame's envelope energy, F0, voicing, excitation and renderer settings. Unmatched frames "
                     "retain Studio controls. All text-clock branches share one trim. C0 uses the target recording's "
                     "full measured controls and clock; c0_studio_settings also keeps Studio's vocoder settings.",
        limits="One take per speaker/text. Right-donor advantage includes agreement with that particular take and timing "
               "alignment. Measures acoustic reconstruction only. This is not a blind listener score or a deployable fix.",
        means_db=summary, rows=rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
