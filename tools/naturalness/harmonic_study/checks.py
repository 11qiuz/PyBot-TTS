"""Waveform and segment readouts shared by subsequent open text experiments."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.fft import rfft
from ..c0_dynamics.control import SR, HOP
from ..register_study import gestures as gs, corpus, stop_meter


@dataclass(frozen=True)
class Windows:
    vowel: np.ndarray
    onset: np.ndarray
    times: np.ndarray
    finish: np.ndarray


def power(y, n, real=False, second=False):
    points = np.arange(n) * HOP + (0 if real else HOP // 2)
    win = np.blackman(1080) if second else np.hanning(792)
    hz = np.fft.rfftfreq(2048, 1.0 / SR)
    indices = np.searchsorted(hz, gs.CHECK if second else gs.EDGES)
    padded = np.pad(np.asarray(y, float), len(win) // 2 + HOP)
    result = []
    for j in range(0, n, 256):
        seg = padded[points[j : j + 256, None] + np.arange(len(win))]
        v = abs(rfft(seg * win, 2048, axis=1)) ** 2
        result.append(np.add.reduceat(v, indices, axis=1)[:, :-1])
    p = np.concatenate(result)
    base = np.percentile(p.sum(1), 90.0)
    if not np.isfinite(base) or base <= 0:
        raise ValueError("No signal")
    return p / base


def parts(p, w, t):
    def mean(lo, hi):
        return p[lo:hi].mean(0) if hi > lo else np.zeros(p.shape[1])

    cells = gs.make_cells(w, t)
    z = np.array([mean(lo, hi) for lo, hi in cells])
    top = gs.db(z.sum(1))
    values = np.c_[top, gs.db(z) - top[:, None]].clip(-55.0, 15.0)
    tail = []
    for j, (_, m, b) in enumerate(t):
        if j == len(w) - 1 or w[j]["punctuation"]:
            tail.append(mean(max(m, b - 16), b))
    f = np.stack(tail)
    return Windows(
        values[1::2],
        values[::2],
        np.diff(cells, axis=1).ravel(),
        gs.db(f.sum(1)).clip(-55.0, 15.0),
    )


def reference(r, info, second=False):
    c, s, w, b = info
    n, t = gs.aligned(r, c, w, b, "bands" if r["part"] == "probe" else "soft")
    p = power(corpus.reference(r), n, True, second)
    return parts(p, w, t)


def rmse(x):
    if not x.size or not np.isfinite(x).all():
        raise ValueError("Empty or invalid observations")
    return float(np.sqrt(np.mean(x * x)))


def scores(win, ref):
    c = gs.contrasts(win.vowel)
    r = gs.contrasts(ref.vowel)
    used = (ref.times[1::2] >= 3) & (ref.vowel[:, 0] > -31.0)
    onset = ref.times[::2] >= 2
    adj = used[1:] & used[:-1]
    error = win.vowel[:, 1:] - ref.vowel[:, 1:]
    body = c["body"] - r["body"]
    tone = c["pressure"] - r["pressure"]
    # Fallback to all cells for vanishingly short test prompts only.
    if not np.any(adj):
        adj[:] = True
    if not np.any(onset):
        onset[:] = True

    def diff(z):
        return np.diff(z, axis=0)[adj]

    return dict(
        vowel=rmse(error[used]),
        vowel_step=rmse(diff(error)),
        thickness=rmse(body[used]),
        thickness_step=rmse(diff(body)),
        thickness_sd=float(np.std(c["body"][used])),
        ref_thickness_sd=float(np.std(r["body"][used])),
        thickness_spread=float(abs(np.std(c["body"][used]) - np.std(r["body"][used]))),
        chest=rmse((c["bass"] - r["bass"])[used]),
        loud=rmse(tone[used]),
        loud_step=rmse(diff(tone)),
        tail=rmse(win.finish - ref.finish),
        onset=rmse((win.onset[onset] - ref.onset[onset])[:, 1:]),
        onset_loud=rmse((win.onset[onset] - ref.onset[onset])[:, 0]),
        front_shift=float(np.mean(body[used][: max(1, int(used.sum()) // 2)])),
        back_shift=float(np.mean(body[used][-max(1, int(used.sum()) // 2) :])),
        count=int(used.sum()),
    )


def word_test(y, c, w, t, ref, second=False):
    p = power(y, len(c.voiced), False, second)
    return scores(parts(p, w, t), ref)


def tian(y, w, t):
    if len(w) < 19 or w[17]["pinyin"] != "tian1":
        raise ValueError("Different test")
    return {k: float(v) for k, v in stop_meter.flatten(stop_meter.marks(y, t[16:18])).items()}
