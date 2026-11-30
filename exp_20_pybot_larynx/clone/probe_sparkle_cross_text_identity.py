"""Cross-text, three-speaker spectral identification on actual Mandarin waveforms.

The observer only sees PCM. Catalog text, clip ID and source are used to select
disjoint references. A positive margin means the intended voice is nearer than
both other speakers, in this observer's feature space.
"""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict
from dataclasses import dataclass
import io
import json
from pathlib import Path
import re
import wave
import zlib

import numpy as np
from scipy.fft import dct, irfft, rfft

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.clone import probe_zh_final_coverage as coverage
from exp_20_pybot_larynx.clone.probe_zh_final_coverage import DEMO, load_clips
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _read_wav, _rms_norm
from exp_20_pybot_larynx.clone.verify_studio_pairs import recordings_by_speaker
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
from exp_v15_bznsyp_tts.index_bznsyp_v15 import load_speaker_assets_v15


SPARKLE = "花火"
SPEAKERS = (SPARKLE, "SSB0502", "SSB1593")
TRAIN = ("s2_a", "s4_g", "s6_d")
MODES = ("v10", "static", "dynamic", "reverse")
SAMPLES = EXP_DIR / "samples"


@dataclass
class Recording:
    speaker: str
    uid: str
    source: str
    text: str
    wave: np.ndarray


def catalog():
    clips = [Recording(SPARKLE, c.uid, str(c.source), c.text, c.wav)
             for c in load_clips(DEMO / "sparkle_manifest.json")]
    aishell = recordings_by_speaker()
    for actor in SPEAKERS[1:]:
        for c in aishell["zh", actor]:
            w = _active_slice(_read_wav(c.path), c.start, c.stop)
            clips.append(Recording(actor, c.uid, c.uid, c.text, w))
    return clips


def descriptor(waveform):
    """Quartiles of voiced-frame cepstra 2 through 13. Neither pitch nor level is a feature."""
    width = round(.032 * SR)
    frames = np.lib.stride_tricks.sliding_window_view(np.asarray(waveform), width)[::round(.010 * SR)]
    frames = frames - frames.mean(axis=1, keepdims=True)
    fft_size = 2 ** int(np.ceil(np.log2(2 * width)))
    corr = irfft(np.abs(rfft(frames, fft_size)) ** 2, fft_size)
    power = corr[:, 0]
    periodicity = corr[:, round(SR / 550):round(SR / 65) + 1].max(axis=1) / np.maximum(power, 1e-12)
    active = (power > power.max() * 10 ** (-30 / 10)) & (periodicity > .38)
    if active.sum() < 3:
        raise ValueError("Fewer than three periodic frames in a recording")
    spectrum = np.abs(rfft(frames[active] * np.hanning(width), 1024)) ** 2
    freq = np.fft.rfftfreq(1024, 1 / SR)
    hz = 700 * np.expm1(np.linspace(np.log1p(120 / 700), np.log1p(6250 / 700), 34))
    weights = np.maximum(0, np.minimum(
        (freq - hz[:-2, None]) / (hz[1:-1] - hz[:-2])[:, None],
        (hz[2:, None] - freq) / (hz[2:] - hz[1:-1])[:, None],
    ))
    mel = spectrum @ (weights / weights.sum(axis=1, keepdims=True)).T
    db = 10 * np.log10(np.maximum(mel, spectrum.max() * 1e-10))
    cep = dct(db, axis=1, norm="ortho")[:, 2:14]
    return np.quantile(cep, [.25, .50, .75], axis=0)


def key(text):
    return "".join(c for c in text if c.isalnum()).casefold()


def galleries(clips, query, blocked, split):
    # Choose two independent sources per speaker before looking at any waveform scores.
    # A source contributes its longest eligible clip, with stable ID-based tie breaking.
    by_actor = {actor: defaultdict(list) for actor in SPEAKERS}
    for item in clips:
        if key(item.text) == key(query.text) or item.source in blocked.get(item.speaker, set()):
            continue
        by_actor[item.speaker][item.source].append(item)
    selected = {}
    for actor, sources in by_actor.items():
        ordered = sorted(sources, key=lambda s: (zlib.crc32(f"{split}|{actor}|{s}".encode()), s))
        if len(ordered) < 2:
            raise ValueError(f"Need two independent reference recordings for {actor}")
        selected[actor] = [
            sorted(sources[s], key=lambda item: (-len(item.wave), item.uid))[0].uid for s in ordered[:2]
        ]
    return selected


def identify(feature, truth, refs, natural):
    distances = {}
    for actor, ids in refs.items():
        centroid = np.mean([natural[uid] for uid in ids], axis=0)
        distances[actor] = float(np.sqrt(np.mean((feature - centroid) ** 2)))
    rival = min((actor for actor in refs if actor != truth), key=distances.__getitem__)
    return dict(distances=distances, nearest=min(distances, key=distances.__getitem__),
                margin=distances[rival] - distances[truth], nearest_wrong=rival)


def blocked_training(source):
    return {("s1_a" if uid.split("_")[0][1:] == source else uid).split("_")[0][1:] for uid in TRAIN}


def summarize(rows):
    output = {}
    for actor in sorted({row["speaker"] for row in rows}):
        relevant = [r for r in rows if r["speaker"] == actor]
        summary = {}
        for mode in relevant[0]["scores"]:
            by_source = defaultdict(list)
            for row in relevant:
                by_source[row["source"]].append(row["scores"][mode]["margin"])
            margins = [r["scores"][mode]["margin"] for r in relevant]
            summary[mode] = {
                "correct": sum(v > 0 for v in margins), "n": len(margins),
                "source_equal_margin": float(np.mean([np.mean(m) for m in by_source.values()])),
                "sources_positive": sum(bool(np.mean(v) > 0) for v in by_source.values()),
                "n_sources": len(by_source),
            }
        output[actor] = summary
    return output


def listened_trials(clips, natural, path):
    if not path.exists():
        return None
    with (SAMPLES / "voice_identity_check" / "design.json").open(encoding="utf8") as f:
        design = json.load(f)
    html = path.read_text(encoding="utf8")
    data = re.findall(r'<audio[^>]*src="data:audio/wav;base64,([^"]+)"', html)
    if len(data) != 8:
        raise ValueError("Expected two reference recordings followed by six trials")
    bank = {c.uid: c for c in clips}
    result = []
    for i, ((actor, mode), encoded) in enumerate(zip(design["order"], data[2:], strict=True), 1):
        meta = design["metadata"][actor]
        with wave.open(io.BytesIO(base64.b64decode(encoded))) as w:
            if (w.getframerate(), w.getsampwidth(), w.getnchannels()) != (SR, 2, 1):
                raise ValueError("Unexpected listening-page PCM format")
            wav = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float) / 32768
        query = Recording(actor, str(i), "novel", meta["v10"], wav) if mode == "v10" else bank[meta[mode]]
        banned = {a: {bank[uid].source for uid in m["enroll"]} for a, m in design["metadata"].items()}
        banned[actor].add(query.source)
        refs = galleries(clips, query, banned, "listened")
        result.append(dict(trial=i, speaker=actor, mode=mode, gallery=refs,
                           score=identify(descriptor(wav), actor, refs, natural)))
    return result


def same_text_controls(clips, natural, training, renders, phase):
    bank = {clip.uid: clip for clip in clips}
    anchors = {
        "SSB0502": ["SSB05020005", "SSB05020122", "SSB05020352"],
        "SSB1593": sorted(clip.uid for clip in clips if clip.speaker == "SSB1593")[:3],
    }
    profiles = {actor: coverage.extract_clone_profile([_rms_norm(bank[k].wave) for k in ids],
                                                      name=actor, profile_id=f"test_{i}")
                for i, (actor, ids) in enumerate(anchors.items(), start=1)}
    assets = (coverage.AcousticKnowledgeStage7.load(coverage.STAGE7_KNOWLEDGE_PATH),
              coverage.load_base_speaker_profile(), phase)
    rows = []
    for clip in clips:
        if clip.speaker != SPARKLE:
            continue
        banned = {actor: {bank[k].source for k in ids} for actor, ids in anchors.items()}
        banned[SPARKLE] = training[clip.source] | {clip.source}
        refs = galleries(clips, clip, banned, clip.source)
        query = coverage.Clip(clip.uid, 0, clip.text, np.empty(0))
        for actor in SPEAKERS:
            if actor == SPARKLE:
                wav = _read_wav(renders / f"{clip.uid}_v10.wav")
            else:
                if any(key(clip.text) == key(bank[k].text) for k in anchors[actor]):
                    raise ValueError("Test transcript occurs in wrong-profile training")
                _, _, _, wav = coverage.plan(query, profiles[actor], *assets)
            rows.append(dict(speaker=actor, source=clip.source, uid=clip.uid, gallery=refs,
                             scores={"v10": identify(descriptor(wav), actor, refs, natural)}))
    confusion = {actor: {candidate: sum(
        r["speaker"] == actor and r["scores"]["v10"]["nearest"] == candidate for r in rows
    ) for candidate in SPEAKERS} for actor in SPEAKERS}
    return dict(other_enrollment=anchors, rows=rows, confusion=confusion)


def run(renders: Path | None):
    clips = catalog()
    natural = {clip.uid: descriptor(clip.wave) for clip in clips}
    calibration, candidates = [], []
    sources = {c.uid: c.source for c in clips}
    held_sources = {c.source for c in clips if c.speaker == SPARKLE}
    training = {s: blocked_training(s) for s in held_sources}
    if renders is not None:
        folds = json.loads((renders / "scores.json").read_text(encoding="utf8"))["folds"]
        training = {str(f["held"]): {sources[k] for k in f["enrolled"]} for f in folds}
        if set(training) != held_sources or any(len(v) != 3 or s in v for s, v in training.items()):
            raise ValueError("Each held origin must have three separate training origins")
    phase = load_speaker_assets_v15()["glottal_bank"].coherent_phasor
    for clip in clips:
        banned = {clip.speaker: {clip.source}}
        if clip.speaker == SPARKLE:
            banned[SPARKLE].update(training[clip.source])
        refs = galleries(clips, clip, banned, clip.source)
        env, f0, voiced, bap = analyze_true_harmonic_env(_rms_norm(clip.wave), bap_scale=1.)
        ctrl = LarynxControl(f0, voiced, env, bap, n_samples=len(clip.wave))
        oracle = synthesize_larynx_v2(ctrl, coherent_phasor=phase, seed=123)
        base = dict(uid=clip.uid, source=clip.source, speaker=clip.speaker, gallery=refs)
        calibration.append(dict(**base, scores={
            "real": identify(natural[clip.uid], clip.speaker, refs, natural),
            "c0": identify(descriptor(oracle), clip.speaker, refs, natural),
        }))
        if renders is not None and clip.speaker == SPARKLE:
            candidates.append(dict(**base, excluded_enroll_sources=sorted(training[clip.source]), scores={
                mode: identify(descriptor(_read_wav(renders / f"{clip.uid}_{mode}.wav")), SPARKLE, refs, natural)
                for mode in MODES
            }))
    result = dict(description="Spectral observation only. Real and C0 are calibration controls.",
                  calibration=calibration, calibration_summary=summarize(calibration),
                  listened=listened_trials(clips, natural, EXP_DIR.parent.parent / "PyBotTTS-Voice-Identity-Check.html"))
    if candidates:
        deltas = {}
        for mode in MODES[1:]:
            by_source = defaultdict(list)
            for row in candidates:
                by_source[row["source"]].append(row["scores"][mode]["margin"] - row["scores"]["v10"]["margin"])
            values = [v for differences in by_source.values() for v in differences]
            deltas[mode] = dict(clips_improved=sum(v > 0 for v in values),
                                mean_margin_change=float(np.mean([np.mean(x) for x in by_source.values()])),
                                sources_improved=sum(bool(np.mean(x) > 0) for x in by_source.values()),
                                source_mean={s: float(np.mean(x)) for s, x in by_source.items()})
        result.update(candidates=candidates, candidate_summary=summarize(candidates), contrast=deltas,
                      same_text_profiles=same_text_controls(clips, natural, training, renders, phase))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--renders", type=Path, help="Strict three-recording V10/static/dynamic/reverse WAV folder")
    cli.add_argument("-o", type=Path, default=SAMPLES / "sparkle_cross_text_identity" / "scores.json")
    args = cli.parse_args()
    result = run(args.renders)
    args.o.parent.mkdir(parents=True, exist_ok=True)
    args.o.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(result["calibration_summary"], ensure_ascii=False))
    if "contrast" in result:
        print(json.dumps(result["contrast"], ensure_ascii=False))
