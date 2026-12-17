"""Derive a small, speaker-normalized tone interaction table from Chang et al. (2023).

Source: Experiment 1, S4, https://doi.org/10.1371/journal.pone.0283635.s004
CC BY 4.0. No network requests, RTF interpreter, macros, or audio.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np

from . import OUT
from .measure import write_report

SOURCE = "https://doi.org/10.1371/journal.pone.0283635.s004"
SHA256 = "888b25ceb89100398692b947b4dbc11f5cf13ef52fdfb00c52991b1f459c5492"
EMOTIONS = ("Neutral", "Anger", "Fear", "Happines", "Sadness")
METRICS = ("f0_st", "ln_relative_span", "level_db", "ln_duration")


def read_experiment():
    path = OUT / "chang_s4.rtf"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Use the pinned S4 table from " + SOURCE)
    with path.open("rb") as fp:
        data = fp.read(5_000_000)
    table = data[data.index(b"Experiment 1"):data.index(b"Supporting Information 4-2")]
    raw = table.split(b"\\row")[1:-1]
    values = np.full((8, 5, 4, 3, 2, 4), np.nan)
    for row in raw:
        fields = [re.sub(rb"\\[a-z]+(?:-?\d+)? ?", b"", c)
                  .replace(b"{", b"").replace(b"}", b"").strip().decode("ascii")
                  for c in row.split(b"\\cell}")[:-1]]
        speaker, _, emotion, tone, syllable, repeat, *nums = fields
        # RTF stores isolated fragments of "Happines" across formatting switches.
        emotion = "Happines" if emotion == "appines" else emotion
        idx = (int(speaker)-1, EMOTIONS.index(emotion), int(tone[-1])-1,
               ("/ci/", "/fa/", "/pu/").index(syllable), int(repeat)-1)
        if np.isfinite(values[idx]).any():
            raise ValueError("Duplicate observation")
        values[idx] = np.array(nums, float)
    if len(raw) != 960 or not np.isfinite(values).all() or np.min(values) <= 0:
        raise ValueError("Expected a complete, positive 8×5×4×3×2 array")
    return values


def contrasts(values):
    """Matched repeated measures. Use a relative range, not a Hz-as-semitones shortcut."""
    f0, span, amp, seconds = np.moveaxis(values, -1, 0)
    x = np.stack((12*np.log2(f0), np.log(span/f0), amp, np.log(seconds)), axis=-1)
    delta = x[:, 1:] - x[:, :1]
    tone = np.median(delta, axis=(3,4))
    speaker = tone.mean(axis=2, keepdims=True)
    return speaker, tone - speaker


def table(residual):
    # Shrink mainly where talkers disagree in sign. Keep tone averages centered.
    slope = np.median(residual, axis=0)
    sign = np.abs(np.mean(np.sign(residual), axis=0))
    slope *= sign
    return slope - slope.mean(axis=1, keepdims=True)


def main():
    data = read_experiment()
    speaker, residual = contrasts(data)
    cross = np.stack([table(np.delete(residual, i, 0)) for i in range(8)])
    before = np.mean(abs(residual), axis=(1,2))
    after = np.mean(abs(residual - cross), axis=(1,2))
    usable = (after.mean(axis=0) < before.mean(axis=0)) & ((after < before).sum(axis=0) >= 5)
    raw = table(residual)
    # Small correction at expressive nuclei. Do not impose the actors' registers on a new speaker.
    limited = np.clip(raw * [0.24, 0.22, 0.28, 0.45],
                      [-.85, -.10, -.65, -.06], [.85, .10, .65, .06]) * usable
    limited -= limited.mean(axis=1, keepdims=True)
    report = {"source":SOURCE, "sha256":SHA256, "N":960, "fields":METRICS,
              "emotion_order":EMOTIONS[1:], "speaker_median":np.median(speaker[:, :, 0], axis=0),
              "per_speaker_offset":speaker[:, :, 0], "raw_tone_interaction":raw,
              "cv_before":before, "cv_after":after, "wins":(after < before).sum(axis=0),
              "selected":usable,"limited":limited.round(4)}
    write_report("tone_interaction.json",report)
    print("Speaker leave-one-out MAE", before.mean(axis=0), after.mean(axis=0), report["wins"])
    print("Tone interactions for the runtime",limited.round(4))
    print("Speaker-balanced median",report["speaker_median"])


if __name__ == "__main__":
    main()
