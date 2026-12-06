"""Render and measure the same-text, same-language naturalness benchmark."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, REPO_ROOT, SR
from exp_v6_vocoder.vocoder import _extract_f0_padded

from .m14_candidate import load_model, render_candidate
from .m14_data import PAIRED, normalized
from .m14_probe import OUT, profile_for, render_baseline, seed_for, write_json


SCHEMA = "pybottts-nat-01"
DEFAULT_OUT = OUT / "ruler"
DEFAULT_EXT = REPO_ROOT.parent / ".cache/cloud_out/m10_ext_out/m10_ext_out.zip"
SYSTEMS = {
    "human": "真人原录",
    "c0": "C0 同句重合成",
    "m12": "PyBot M12",
    "m14": "PyBot M14",
    "piper": "Piper 固定音色",
    "f5": "F5-TTS 克隆",
}
QUICK = {
    "ascend_2": ("train_02273", "train_03075", "train_04512"),
    "ascend_17": ("test_00484", "test_00563", "test_01253"),
    "bdl": ("a0523", "a0185", "a0317"),
    "rms": ("a0523", "a0185", "a0317"),
}


@dataclass(frozen=True)
class Trial:
    speaker: str
    lang: str
    uid: str
    text: str
    human: str
    c0: str
    piper: str
    f5: str

    @property
    def key(self):
        return f"{self.speaker}_{self.uid}"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan(archive):
    members = set(archive.namelist())
    manifest, = [name for name in members if name.endswith("/ext_manifest.json")]
    prefix = manifest.rsplit("/", 1)[0]
    ext = {}
    for row in json.loads(archive.read(manifest))["items"]:
        key = (row["system"], row["subset"], row["id"])
        if key in ext:
            raise ValueError(f"Duplicate external result {key}")
        ext[key] = row

    def external(system, subset, item_id, speaker, lang, text):
        row = ext[system, subset, item_id]
        if (row["speaker"], row["lang"], normalized(row["text"])) != (speaker, lang, normalized(text)):
            raise ValueError(f"External manifest mismatch for {system}/{item_id}")
        key = f"{prefix}/{row['wav']}"
        if key not in members:
            raise FileNotFoundError(key)
        return key

    references = {}
    trials = []
    p0 = EXP_DIR / "samples/p0_baseline"
    c0 = {row["id"]: row for row in read_json(p0 / "manifest.json")["items"] if row["kind"] == "c0"}
    xling = read_json(EXP_DIR / "eval_sets/xling_v1.json")["targets"]
    for speaker in ("ascend_2", "ascend_17"):
        target = xling[speaker]
        references[speaker] = [r["wav"] for r in target["enroll_zh"][:12]]
        recorded = {r["id"]: r for r in target["heldout_real_zh"]}
        for row in target["synth_texts_zh"]:
            uid, text = row["id"], row["text"]
            real, copy = recorded[uid], c0[f"{speaker}_c0_zh_{uid}"]
            if any(normalized(r["text"]) != normalized(text) for r in (real, copy)):
                raise ValueError(f"Reference transcript mismatch for {speaker}/{uid}")
            item_id = f"{speaker}_zh_{uid}"
            trials.append(Trial(
                speaker, "zh", uid, text, real["wav"], copy["wav"],
                external("piper", "xling_120", item_id, speaker, "zh", text),
                external("f5_tts", "xling_120", item_id, speaker, "zh", text),
            ))

    paired = read_json(PAIRED / "split.json")
    paired_test = PAIRED.parent / "test"
    paired_wavs = paired_test / "wavs"
    for speaker in ("bdl", "rms"):
        references[speaker] = [
            (PAIRED / "wav" / speaker / f"{uid}.wav").relative_to(REPO_ROOT).as_posix()
            for uid in paired["ids"]["test_enroll"]
        ]
        for uid in paired["ids"]["test"]:
            text = paired["texts"][uid]
            item_id = f"pt_{speaker}_{uid}"
            trials.append(Trial(
                speaker, "en", uid, text,
                (paired_wavs / "recorded" / speaker / f"{uid}.wav").relative_to(REPO_ROOT).as_posix(),
                (paired_wavs / "c0" / speaker / f"{uid}.wav").relative_to(REPO_ROOT).as_posix(),
                external("piper", "paired_timbre", item_id, speaker, "en", text),
                external("f5_tts", "paired_timbre", item_id, speaker, "en", text),
            ))
    if len({t.key for t in trials}) != len(trials) or len(trials) != 60:
        raise ValueError("Expected 60 unique speaker/text trials")
    for trial in trials:
        for wav in (trial.human, trial.c0):
            if not (REPO_ROOT / wav).is_file():
                raise FileNotFoundError(wav)
            if wav in references[trial.speaker]:
                raise ValueError(f"Enrollment and test overlap for {trial.key}")
    return trials, references


def decode(source):
    audio, sr = sf.read(source, dtype="float64", always_2d=True)
    wave = audio.mean(axis=1)
    if sr != SR:
        ratio = Fraction(SR, sr)
        wave = resample_poly(wave, ratio.numerator, ratio.denominator)
    return wave


def speech_frames(wave):
    hop, width = SR // 100, SR // 40
    padded = np.pad(wave, (width // 2, width // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, width)[::hop]
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    active = np.flatnonzero(rms >= np.quantile(rms, .95) * 10 ** (-30 / 20))
    if not len(active):
        raise ValueError("No speech-like energy in the clip")
    return rms, active


def level_match(wave):
    if len(wave) < SR / 3 or not np.all(np.isfinite(wave)) or not np.any(wave):
        raise ValueError("Invalid or silent WAV")
    rms, active = speech_frames(wave)
    active_rms = np.sqrt(np.mean(rms[active] ** 2))
    gain = min(10 ** (-23 / 20) / active_rms, .96 / np.max(np.abs(wave)))
    return wave * gain, float(20 * np.log10(gain * active_rms))


def measures(wave):
    _, active = speech_frames(wave)
    hop = SR // 100
    f0, voiced = _extract_f0_padded(
        np.pad(wave, (480, 480)), 1 + (len(wave) - 1) // hop, 480,
        sr=SR, hop=hop, fmin=55, fmax=450,
    )
    f0 = f0[voiced]
    f0_span = None
    if len(f0) >= 20:
        lo, hi = np.quantile(f0, (.1, .9))
        f0_span = float(12 * np.log2(hi / lo))
    gaps = np.diff(active) - 1
    return {
        "file_seconds": len(wave) / SR,
        "speech_span_seconds": float((active[-1] - active[0] + 1) / 100),
        "internal_quiet_seconds": float(gaps[gaps >= 10].sum() / 100),
        "voiced_frames": len(f0),
        "f0_span_semitones": f0_span,
    }


def bootstrap(rows, extract, random):
    values_by_text = {}
    for row in rows:
        value = extract(row["measures"]["human"], row["variant"])
        if value is not None:
            values_by_text.setdefault(normalized(row["text"]), []).append(value)
    if not values_by_text:
        return None
    groups = list(values_by_text.values())
    # English repeats identical texts across speakers. Resample those as one cluster.
    indices = random.integers(len(groups), size=(2000, len(groups)))
    estimates = [np.median([v for i in sample for v in groups[i]]) for sample in indices]
    values = [v for group in groups for v in group]
    return {
        "median": float(np.median(values)),
        "ci95": np.quantile(estimates, (.025, .975)).tolist(),
        "n": len(values),
    }


def paired_measures(rows):
    rng = np.random.default_rng(2026)
    output = {}
    for lang in ("zh", "en"):
        output[lang] = {}
        for name in SYSTEMS:
            group = [dict(row, variant=row["measures"][name]) for row in rows if row["lang"] == lang]

            def duration(a, b):
                return 100 * (b["speech_span_seconds"] / a["speech_span_seconds"] - 1)

            def pitch(a, b):
                key = "f0_span_semitones"
                return None if a[key] is None or b[key] is None else b[key] - a[key]

            def quiet(a, b):
                return b["internal_quiet_seconds"] - a["internal_quiet_seconds"]

            output[lang][name] = {
                "duration_pct": bootstrap(group, duration, rng),
                "duration_abs_pct": bootstrap(group, lambda a, b: abs(duration(a, b)), rng),
                "f0_span_st": bootstrap(group, pitch, rng),
                "silence_s": bootstrap(group, quiet, rng),
            }
    return output


def render_set(ext_zip, out):
    with ZipFile(ext_zip) as archive:
        trials, references = plan(archive)
        models = load_model(OUT / "locked/correction.npz")
        variant = read_json(OUT / "locked/selection.json")["variant"]
        manifest = {
            "schema": SCHEMA,
            "trial_count": len(trials),
            "systems": SYSTEMS,
            "m14_variant": variant,
            "m14_weights_sha256": sha256((OUT / "locked/correction.npz").read_bytes()).hexdigest(),
            "m10_archive_sha256": sha256(ext_zip.read_bytes()).hexdigest(),
            "enrollment": references,
            "trials": [dict(asdict(t), key=t.key, quick=t.uid in QUICK[t.speaker]) for t in trials],
        }
        write_json(out / "manifest.json", manifest)
        profiles = {
            speaker: profile_for(speaker, [REPO_ROOT / wav for wav in paths])
            for speaker, paths in references.items()
        }
        rows = []
        for i, (trial, item) in enumerate(zip(trials, manifest["trials"]), 1):
            baseline = render_baseline(trial.text, trial.lang, profiles[trial.speaker], seed_for(trial.key))
            candidate, _ = render_candidate(baseline, models[trial.lang], variant)
            waves = {
                "human": decode(REPO_ROOT / trial.human),
                "c0": decode(REPO_ROOT / trial.c0),
                "m12": baseline.wave,
                "m14": candidate,
                "piper": decode(BytesIO(archive.read(trial.piper))),
                "f5": decode(BytesIO(archive.read(trial.f5))),
            }
            folder = out / "audio" / trial.key
            folder.mkdir(parents=True, exist_ok=True)
            metrics = {}
            for label, wave in waves.items():
                matched, active_dbfs = level_match(wave)
                metrics[label] = dict(measures(matched), active_rms_dbfs=active_dbfs)
                sf.write(folder / f"{label}.flac", matched, SR, subtype="PCM_16")
            rows.append(dict(item, measures=metrics))
            if i % 10 == 0:
                print(f"{i}/{len(trials)} trials rendered", flush=True)
    report = {"schema": SCHEMA, "systems": SYSTEMS, "aggregate": paired_measures(rows), "trials": rows}
    write_json(out / "acoustics.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m10-zip", type=Path, default=DEFAULT_EXT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    render_set(args.m10_zip, args.out)


if __name__ == "__main__":
    main()
