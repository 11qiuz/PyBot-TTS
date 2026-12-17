"""Recover just the two path decisions on the R5.2 text clock; no raw audio capture."""

from __future__ import annotations
from dataclasses import dataclass, replace
import sys
import numpy as np
from ..c0_dynamics.control import clean, HOP
from ..c0_dynamics.public import pcm_hash, FIELDS
from ..c0_dynamics.render import speech
from . import corpus


@dataclass(frozen=True)
class Trace:
    seed: int
    reading: object
    aligned: object
    track: object
    ref: object
    hz: float
    rate: float
    steps: np.ndarray
    accent: np.ndarray
    stress: np.ndarray
    vowel: np.ndarray
    full: np.ndarray


def capture(row):
    from pybot_cyber_larynx import _connected as layer
    from ..cyber_r52.render import Voices, MandarinCloner

    if sys.getprofile() is not None:
        raise ValueError("Active profiler")
    data = {}

    def inspect(frame, event, result):
        if event != "return":
            return
        code = frame.f_code
        if code is layer.track.__code__ and result is not None:
            d = frame.f_locals
            a = d["aligned"]
            data.update(
                aligned=replace(a, control=a.control.copy()), track=result, full=d["path"].copy()
            )
        elif code is layer._vowels.__code__ and result is not None:
            data.update(vowel=frame.f_locals["path"].copy())
        elif code is layer.convert.__code__ and result is not None:
            d = frame.f_locals
            data.update(
                reading=d["reading"],
                ref=d["ref"],
                hz=d["hz"],
                rate=d["sig"]["syl_rate"],
                seed=d["seed"],
                steps=d["steps"],
                accent=d["accent"],
                stress=d["stress"],
            )

    if row["sp"] != "welt":
        raise ValueError("Not the current target")
    voices = corpus.voices()
    if not isinstance(voices, Voices):
        raise ValueError("Unexpected renderer")
    key = (MandarinCloner, row["sp"])
    if MandarinCloner not in voices.engines:
        voices.engines[MandarinCloner] = MandarinCloner()
    if key not in voices.voices:
        voices.voices[key] = voices.engines[MandarinCloner].enroll_dev(row["sp"])
    try:
        sys.setprofile(inspect)
        out = voices.speak("Calibrated", {k: row[k] for k in ("uid", "text", "sp", "seed")})
    finally:
        sys.setprofile(None)
    trace = Trace(**data)
    if (
        trace.seed != row["seed"]
        or len(trace.vowel) != len(trace.aligned.frames)
        or len(trace.full) != len(trace.track.level)
    ):
        raise ValueError("Incomplete trace")
    clean()
    orig = out.ctrl.copy()
    orig.n_samples = len(out.wav)
    if pcm_hash(speech(orig, row["seed"])) != pcm_hash(out.wav):
        raise ValueError("Control differs")
    return trace, orig


def connect(t, track=None):
    from pybot_cyber_larynx import _connected as layer

    a = replace(t.aligned, control=t.aligned.control.copy())
    return layer._connect(a, t.track if track is None else track, t.ref, t.hz, t.accent, t.stress)


def finish(t, c):
    from pybot_cyber_larynx import _connected as layer
    from pybot_cyber_larynx.mandarin._voice import map_spans, calibrate, balance

    d = (1.0 + 0.78 * (t.aligned.duration - 1.0)) * (1.0 + 0.27 * (t.steps - 1.0))
    u = c.copy()
    dt = layer.release(u, t.reading, d, t.hz, t.rate, t.ref.breath, t.ref.pitch_range, t.seed)
    out = layer.reflow(u, layer.suffix_timing(t.reading, dt))
    if out.n_samples is None:
        out.n_samples = len(out.voiced) * HOP
    sp = map_spans(t.reading.spans, t.reading.control.voiced, out.voiced)
    calibrate(out, speech(out, t.seed), t.ref)
    v = out.voiced
    out.rd[v] = np.clip(out.rd[v], 0.61, 1.76)
    balance(out, t.reading.units, sp)
    return out


def verify(t, orig):
    y = finish(t, connect(t))
    diff = [k for k in FIELDS if not np.array_equal(getattr(y, k), getattr(orig, k))]
    if diff or y.n_samples != orig.n_samples:
        raise ValueError(("R5.2 mismatch", diff, y.n_samples, orig.n_samples))
    return y


def events(t):
    v = t.aligned.control.voiced
    i = t.aligned.frames
    u = t.full
    voiced = t.ref.context.voiced[u]
    j = t.ref.frames[t.vowel]

    def count(x):
        return (np.diff(x) < 0) | (np.diff(x) > 2)

    a = count(j)
    b = count(u[i])
    both = np.diff(i) == 1
    return dict(
        n=len(v),
        v=int(v.sum()),
        agreement=float(np.mean(voiced[i])),
        same=float(np.mean(j == u[i])),
        close=float(np.mean(abs(j - u[i]) <= 6)),
        quiet=float(np.mean(t.track.confidence[i] < 0.5)),
        full_jump=float(b[both].mean()),
        rime_jump=float(a[both].mean()),
        dual=float((a & b)[both].mean()),
        anywhere=float((a | b)[both].mean()),
    )


if __name__ == "__main__":
    for r in corpus.rows("probe", "welt"):
        t, c = capture(r)
        verify(t, c)
        if pcm_hash(speech(c, r["seed"])) != pcm_hash(speech(corpus.load(r, True), r["seed"])):
            raise ValueError("Cache changed")
        print(r["uid"], events(t), flush=True)
