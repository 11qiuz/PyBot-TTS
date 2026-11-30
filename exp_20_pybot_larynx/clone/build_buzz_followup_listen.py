"""Build an offline, sample-synchronous blind listening page from a JSON manifest.

Paths are relative to the manifest. Each trial has speaker, sentence, text, reference
and versions (object mapping private condition names to WAV paths). Provide 2–5
versions, all mono PCM16 on the same 24 kHz timeline. Reference audio has its own clock.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from exp_20_pybot_larynx.clone.build_bdl_rms_enrollment_listen import RATE, REPO, active_rms, digest, uri

PAGE = REPO / "docs/buzz-followup-listen.html"
TEMPLATE = Path(__file__).with_name("buzz_followup_template.html")


def read(path, reference=False):
    blob = path.read_bytes()
    with wave.open(io.BytesIO(blob)) as audio:
        rate, frames = audio.getframerate(), audio.getnframes()
        if audio.getnchannels() != 1 or audio.getsampwidth() != 2 or rate not in ((16000, RATE) if reference else (RATE,)):
            raise ValueError(f"Unexpected WAV format: {path}")
        signal = np.frombuffer(audio.readframes(frames), "<i2").astype(float) / 32768
    if len(signal) != frames or frames < rate * .2 or np.max(np.abs(signal)) < 1e-6:
        raise ValueError(f"Empty, silent or truncated WAV: {path}")
    if rate != RATE:
        signal = resample_poly(signal, 3, 2)
    return signal, digest(blob)


def build(manifest, output, key_path):
    config = json.loads(manifest.read_text("utf-8-sig"))
    rng = random.Random(config["seed"])
    groups, normalized, key = [], [], []
    for trial in config["trials"]:
        versions = list(trial["versions"].items())
        if not 2 <= len(versions) <= 5:
            raise ValueError("Each trial needs 2–5 versions")
        reveal = trial["descriptions"]
        if set(reveal) != set(trial["versions"]) or any(not isinstance(v, str) or not v.strip() for v in reveal.values()):
            raise ValueError(f"Missing reveal description for {trial['sentence']}")
        rng.shuffle(versions)
        audio, hashes, mapping = [], [], {}
        for index, (name, file) in enumerate(versions):
            signal, sha = read(manifest.parent / file)
            if audio and len(signal) != len(audio[0]):
                raise ValueError(f"Frame count mismatch for {trial['sentence']}/{name}")
            unit = signal / active_rms(signal)
            if any(np.allclose(unit, v, rtol=0, atol=1e-7) for v in audio):
                raise ValueError(f"Duplicate versions in {trial['sentence']}")
            audio.append(unit)
            hashes.append(sha)
            mapping[chr(65 + index)] = dict(condition=name, source_sha256=sha)
        real, sha = read(manifest.parent / trial["reference"], reference=True)
        audio.append(real / active_rms(real))
        normalized.extend(audio)
        key.append(dict(speaker=trial["speaker"], sentence=trial["sentence"], versions=mapping,
                        reference_sha256=sha, frames=len(audio[0])))
        groups.append((trial, audio))
    if not groups:
        raise ValueError("Listening manifest has no trials")
    level = min(10 ** (-21 / 20), .88 / max(np.max(abs(s)) for s in normalized))
    data = []
    for trial, audio in groups:
        pcm = [np.rint(x * level * 32767).astype("<i2") for x in audio]
        for y in pcm:
            if abs(20*np.log10(active_rms(y.astype(float) / 32767) / level)) > .03:
                raise ValueError("Encoded active RMS does not match")
        urls = [uri(y) for y in pcm]
        data.append(dict(speaker=trial["speaker"], sentence=trial["sentence"], text=trial["text"],
                         note=trial.get("note",""),
                         reveal=[trial["descriptions"][entry["condition"]] for entry in key[len(data)]["versions"].values()],
                         versions=urls[:-1], ref=urls[-1], frames=len(pcm[0]), rate=RATE))
    public = json.dumps(dict(round=config["round"], trials=data), separators=(",", ":"), ensure_ascii=False).replace("<","\\u003c")
    page = TEMPLATE.read_text("utf8").replace("__AUDIO_DATA__", public)
    output.parent.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf8")
    key_path.write_text(json.dumps(dict(round=config["round"], seed=config["seed"], active_dbfs=20*np.log10(level),
                                        page_sha256=digest(output.read_bytes()), trials=key),
                                   ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=PAGE)
    parser.add_argument("--key", type=Path)
    args = parser.parse_args()
    build(args.manifest, args.output, args.key or args.manifest.with_name("blind-key.json"))
