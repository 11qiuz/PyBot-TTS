"""Check the behavior of the DNSMOS P.808 recording-quality predictor on NAT-01."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.signal import get_window, resample_poly

from .m14_probe import SR, write_json
from .m14_ruler import DEFAULT_OUT, SYSTEMS, _extract_f0_padded, decode, level_match, read_json


RATE = 16000
SIZE = 321
HOP = 160
WINDOW = get_window("hann", SIZE)
SOURCE = "https://github.com/microsoft/DNS-Challenge/blob/master/DNSMOS/DNSMOS/model_v8.onnx"


def mel_filter():
    step = np.log(6.4) / 27
    m = np.linspace(0, 15 + np.log(8) / step, 122)
    hz = np.where(m < 15, m * (200 / 3), 1000 * np.exp(step * (m - 15)))
    f = np.fft.rfftfreq(SIZE, 1 / RATE)[None, :]
    lower = (f - hz[:-2, None]) / np.diff(hz)[:-1, None]
    upper = (hz[2:, None] - f) / np.diff(hz)[1:, None]
    return np.maximum(0, np.minimum(lower, upper)) * (2 / (hz[2:] - hz[:-2]))[:, None]


MEL = mel_filter()


def features(wave):
    padded = np.pad(wave, (SIZE // 2, SIZE // 2))
    frames = np.lib.stride_tricks.sliding_window_view(padded, SIZE)[::HOP]
    power = np.abs(np.fft.rfft(frames * WINDOW, axis=-1)) ** 2
    mel = np.maximum(power @ MEL.T, 1e-10)
    db = 10 * np.log10(mel / mel.max())
    return np.asarray((np.maximum(db, -80) + 40) / 40, dtype=np.float32)


def predict(model, wave):
    audio = resample_poly(wave, 2, 3)
    window_len = 9 * RATE + HOP
    while len(audio) < window_len:
        audio = np.tile(audio, 2)
    scores = []
    for start in range(0, len(audio) - window_len + 1, RATE):
        window = audio[start:start + window_len - HOP]
        inp = features(window)[None, :, :]
        score, = model.run(None, {model.get_inputs()[0].name: inp})
        scores.append(float(score.item()))
    return float(np.mean(scores))


def mid_vowel_breaks(wave):
    hop = SR // 100
    _, voiced = _extract_f0_padded(
        np.pad(wave, (480, 480)), 1 + (len(wave) - 1) // hop, 480,
        sr=SR, hop=hop, fmin=55, fmax=450,
    )
    # Use periodic regions at least 70 ms long so both sides contain voiced speech.
    centers = np.flatnonzero(np.convolve(voiced.astype(int), np.ones(7, dtype=int), mode="same") == 7) * hop
    positions = []
    for fraction in (1 / 3, 2 / 3):
        valid = centers[(centers > len(wave) * (fraction - .14)) & (centers < len(wave) * (fraction + .14))]
        if len(valid):
            positions.append(int(valid[np.argmin(np.abs(valid - fraction * len(wave)))]))
    if len(positions) != 2:
        return None
    out = []
    fade = np.linspace(0, 1, SR // 100)
    for i, chunk in enumerate(np.split(wave, positions)):
        chunk = chunk.copy()
        if i:
            chunk[:len(fade)] *= fade
        if i != len(positions):
            chunk[-len(fade):] *= fade[::-1]
        out.append(chunk)
        if i != len(positions):
            out.append(np.zeros(SR // 4))
    return np.concatenate(out)


def load_model(weights):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(weights), sess_options=opts, providers=["CPUExecutionProvider"])


def audit(out, weights):
    model = load_model(weights)
    manifest = read_json(out / "manifest.json")
    rng = np.random.default_rng(2026)
    records = []
    for i, trial in enumerate(manifest["trials"], 1):
        folder = out / "audio" / trial["key"]
        waves = {label: decode(folder / f"{label}.flac") for label in SYSTEMS}
        human = waves["human"]
        noise = rng.normal(size=len(human)) * np.sqrt(np.mean(human ** 2)) * 10 ** (-12 / 20)
        waves["human_noise_12db"] = level_match(human + noise)[0]
        breaks = mid_vowel_breaks(human)
        if breaks is not None:
            waves["human_broken_rhythm"] = level_match(breaks)[0]
        scores = {label: predict(model, wave) for label, wave in waves.items()}
        if not np.all(np.isfinite(list(scores.values()))):
            raise ValueError(f"Invalid prediction for {trial['key']}")
        records.append({"key": trial["key"], "lang": trial["lang"], "scores": scores})
        if i % 20 == 0:
            print(f"{i}/{len(manifest['trials'])} DNSMOS trials", flush=True)
    output = {"source": SOURCE, "sha256": sha256(weights.read_bytes()).hexdigest(), "records": records}
    for lang in ("zh", "en"):
        group = [row["scores"] for row in records if row["lang"] == lang]
        output[lang] = {}
        for label in (*SYSTEMS, "human_noise_12db", "human_broken_rhythm"):
            values = [row[label] for row in group if label in row]
            deltas = [row[label] - row["human"] for row in group if label in row]
            output[lang][label] = {
                "n": len(deltas),
                "mean": float(np.mean(values)) if values else None,
                "median_delta_vs_human": float(np.median(deltas)) if deltas else None,
                "higher_than_human": sum(x > 0 for x in deltas),
            }
    write_json(out / "dnsmos_audit.json", output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    audit(args.out, args.weights)


if __name__ == "__main__":
    main()
