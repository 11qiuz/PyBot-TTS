"""Enroll a local English voice or render English text with its saved calibration."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import wave
import zlib

import numpy as np

from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.arctic_spectral_calibration import ArcticCalibration, BroadRegression, StateRegression
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import build_model
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile, extract_clone_profile_from_wavs, load_wav_file_to_24k_mono
from exp_20_pybot_larynx.clone.verify_clone_melcd import _rms_norm
from pybot_webui.engine import LarynxStudioEngine
from pybot_webui.splitter import detect_lang_tag


def english(text):
    if not isinstance(text, str) or not text.strip() or detect_lang_tag(text) != "en":
        raise ValueError("Expected an English transcript or sentence.")
    return text.strip()


def read_examples(manifest):
    rows = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError('Expected a JSON list of {"wav":"...","text":"..."} entries.')
    examples = {}
    seen = set()
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("wav"), str) or not row["wav"].strip():
            raise ValueError(f"Missing WAV path in entry {i + 1}.")
        path = (manifest.parent / row["wav"]).resolve(strict=True)
        if path in seen:
            raise ValueError(f"Repeated recording in entry {i + 1}: {path.name}")
        seen.add(path)
        sid = str(i)
        examples["local", sid] = {"sentence": sid, "text": english(row.get("text")), "path": path}
    return examples


def reference(item):
    path = item["path"]
    # Preserve the 16-bit benchmark reader's resampling, and decode other WAV formats normally.
    try:
        with wave.open(str(path), "rb") as wav:
            pcm16 = wav.getsampwidth() == 2 and wav.getcomptype() == "NONE"
    except wave.Error:
        pcm16 = False
    wav = data.read_wav_24k(path) if pcm16 else load_wav_file_to_24k_mono(path)[0]
    if not np.isfinite(wav).all() or not len(wav) or np.max(np.abs(wav)) < 1e-7:
        raise ValueError(f"Invalid or silent recording: {path.name}")
    return _rms_norm(data.active_region(wav), target_dbfs=-20)


def register(studio, profile):
    with studio._clone_lock:
        studio._clone_profiles[profile.profile_id] = profile


def render_clip(studio, profile, text, transform):
    seed = zlib.crc32(text.encode("utf8")) % 1_000_000
    return studio.synthesize_segment(text, {"seed": seed, "clone_profile_id": profile.profile_id},
                                     spectral_envelope_transform=transform)


def capture(studio, profile, item):
    control = []
    def remember(original):
        control.append(original)
        return original.log_env

    clip = render_clip(studio, profile, item["text"], remember)
    if not clip.n_en or clip.n_zh or len(control) != 1:
        raise ValueError(f"Cannot synthesize enrollment transcript: {item['text']}")
    return clip, control[0]


def enroll(manifest, folder, mode, name):
    examples = read_examples(manifest)
    ids = [sid for _, sid in examples]
    regression = {"few": BroadRegression, "rich": StateRegression}[mode]
    profile = extract_clone_profile_from_wavs([r["path"] for r in examples.values()], name=name)
    studio = LarynxStudioEngine()
    studio.ensure_ready()
    register(studio, profile)

    def fit(blocks):
        voiced = np.concatenate([block[2] for block in blocks])
        if not voiced.any() or voiced.all():
            raise ValueError("Recordings need both voiced and unvoiced speech.")
        return ArcticCalibration.fit(blocks, regression=regression)

    calibration = build_model(studio, profile, examples, "local", ids, "output", fit=fit,
                              read_reference=reference, capture=capture)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / "voice.npz"
    with NamedTemporaryFile(dir=folder, suffix=".npz", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        calibration.save(temporary, profile_json=profile.to_json())
        os.replace(temporary, dest)
    finally:
        temporary.unlink(missing_ok=True)
    return dest


def render(folder, text):
    text = english(text)
    with (folder / "voice.npz").open("rb") as stream:
        with np.load(stream, allow_pickle=False) as archive:
            if int(archive["format_version"]) != 1:
                raise ValueError("Unsupported voice format.")
            profile = VoiceCloneProfile.from_json(str(archive["profile"]))
        stream.seek(0)
        model = ArcticCalibration.load(stream)
    studio = LarynxStudioEngine()
    studio.ensure_ready()
    register(studio, profile)
    return render_clip(studio, profile, text, lambda control: model.apply(control).log_env).wav_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    make = sub.add_parser("enroll")
    make.add_argument("--manifest", type=Path, required=True)
    make.add_argument("--voice", type=Path, required=True, help="Destination speaker folder")
    make.add_argument("--mode", choices=("few", "rich"), required=True,
                      help="few was tested on 3 clips; rich was tested on 12 and 72")
    make.add_argument("--name", default="Local voice")
    speak = sub.add_parser("render")
    speak.add_argument("--voice", type=Path, required=True)
    speak.add_argument("--text", required=True)
    speak.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    if opts.operation == "enroll":
        print(enroll(opts.manifest, opts.voice, opts.mode, opts.name))
    else:
        wav = render(opts.voice, opts.text)
        opts.out.parent.mkdir(parents=True, exist_ok=True)
        opts.out.write_bytes(wav)
        print(opts.out)


if __name__ == "__main__":
    main()
