"""W28b. Estimate expected band-power error per syllable and render a controlled correction.

The optional input readback is always the *first text synthesis*, never a recording.
"""

from __future__ import annotations
from dataclasses import replace
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import DB
from ..c0_dynamics.corpus import read, fingerprint
from ..c0_dynamics.excitation import HZ
from . import gestures as gs, corpus, legato, pressure, coherent, recital, budget_test, channels

PROFILE = corpus.DOCS / "articulation-welt.npz"
INDEX = corpus.DOCS / "articulation-welt.json"
LEARN = ("constant", "plan", "ear", "paired")
TESTS = (
    "local",
    *LEARN,
    "pressure",
    "shade",
    "onset",
    "rime",
    "shift",
    "opposite",
    "mild",
    "react",
    "free",
    "free_ear",
    "free_constant",
    "free_shift",
    "both",
    "level_only",
)
LABELS = ("sib", "vowel")


def valid(w, chart, label):
    if label == "sib":
        return gs.group(w)["sib"] & chart.valid[::2]
    if label == "vowel":
        return chart.valid[1::2]
    raise ValueError(label)


def summaries(chart, label):
    if label not in LABELS:
        raise ValueError(label)
    return chart.voice() if label == "vowel" else chart.consonant()


def feedback(a):
    z = a[:, 1:]
    diff = np.diff(z, axis=1)
    return np.column_stack(
        (
            ((a[:, 0] + 4.0) / 6.0).clip(-2.0, 2.0),
            ((z + 19.0) / 10.0).clip(-2.3, 1.9),
            0.43 * (diff / 7.0).clip(-2.0, 2.0),
        )
    )


def inputs(w, chart, label, mode):
    if mode not in LEARN or label not in LABELS:
        raise ValueError("Unknown learning mode")
    x = gs.design(w)
    out = [4.0 * x["intercept"]]
    if mode in ("plan", "paired"):
        out.extend([x["phone"], 0.62 * x["position"], 0.56 * x["tone"], 0.29 * x["adjacent"]])
    if mode in ("ear", "paired"):
        a = summaries(chart, label)
        val = feedback(a)
        prior = feedback(chart.voice())
        neighbor = np.vstack((np.zeros((1, prior.shape[1])), prior[:-1]))
        neighbor[coherent.numbering(w)[0] == 0] = 0.0
        out.extend([0.93 * val, 0.29 * neighbor])
        if label == "sib":
            out.append(0.38 * prior)
    return np.column_stack(out)


@lru_cache(maxsize=1)
def load():
    m = read(INDEX)
    if fingerprint(PROFILE) != m["sha256"]:
        raise ValueError("Articulation profile changed")
    with np.load(PROFILE, allow_pickle=False) as f:
        obj = {name: f[name] for name in f.files}
    if set(obj) != {a + "_" + b for a in LABELS for b in LEARN} or any(
        not np.isfinite(a).all() for a in obj.values()
    ):
        raise ValueError("Wrong profile")
    return obj


def predict(w, obs, mode, models=None):
    models = load() if models is None else models
    h = np.zeros_like(obs.bands)
    for label, k in zip(LABELS, [0, 1]):
        mask = valid(w, obs, label)
        ids = 2 * np.flatnonzero(mask) + k
        if len(ids):
            h[ids] = inputs(w, obs, label, mode)[mask] @ models[label + "_" + mode]
    return h


def amount(w, q, mode, models=None):
    if mode not in TESTS:
        raise ValueError(mode)
    if mode == "local":
        return np.zeros_like(q.bands)
    how = mode if mode in LEARN else "plan"
    how = {"free_ear": "paired", "free_constant": "constant"}.get(mode, how)
    h = predict(w, q, how, models)
    if mode == "mild":
        h = 0.75 * h + 0.25 * predict(w, q, "paired", models)
    if mode == "react":
        h = predict(w, q, "paired", models)
        h[1::2] = 0.5 * (h[1::2] + predict(w, q, "plan", models)[1::2])
    if mode == "pressure":
        h[:, 1:] = 0.0
    if mode == "shade":
        h[:, 0] = 0.0
    if mode == "onset":
        h[1::2] = 0.0
    if mode == "rime":
        h[::2] = 0.0
    if mode.startswith("free") or mode in ("both", "level_only"):
        # A predicted mean log shape need not sum to unit power. For strong fricatives
        # a uniform negative high-band correction can otherwise be canceled by normalization.
        old = 10.0 ** (0.1 * q.bands[:, 1:])
        expected = old * 10.0 ** (0.1 * h[:, 1:])
        cost = gs.db(expected.sum(1)) - gs.db(old.sum(1))
        if mode != "both":
            cost[1::2] = 0.0
        h[:, 0] += cost
        if mode == "level_only":
            h[:, 1:] = 0.0
    if mode in ("shift", "free_shift"):
        for k, label in enumerate(LABELS):
            ids = 2 * np.flatnonzero(valid(w, q, label)) + k
            h[ids] = np.roll(h[ids], len(ids) // 2, axis=0)
    if mode == "opposite":
        h = -h
    return h


def smooth_gain(w, t, src, cmd):
    """Interpolate in dB on event intervals, leaving unselected consonants alone."""
    c = src.control
    if cmd.shape != (len(w) * 2, gs.SIZE + 1) or not np.isfinite(cmd).all():
        raise ValueError("Invalid articulation commands")
    limits = np.full_like(cmd, 5.4)
    limits[:, 0] = 3.4
    gain = limits * np.tanh(cmd / limits)
    intervals = gs.make_cells(w, t)
    d = np.zeros((len(c.voiced), cmd.shape[1]))
    for j, (a, b) in enumerate(intervals):
        if b <= a:
            continue
        if j % 2:
            d[a:b] = gain[j]
        else:
            d[a:b] = gain[j] * (~c.voiced[a:b, None])
    active = channels.fade((coherent.pressure_at(c) + 38.0) / 18.0)
    return gaussian_filter1d(d * active[:, None], 1.55, axis=0, mode="nearest")


def apply(src, w, t, commands, level=0.84, shade=0.77):
    if not np.any(commands):
        return src
    dense = smooth_gain(w, t, src, commands)
    x = src
    if np.any(dense[:, 1:]) and shade:
        freq = np.log(gs.FREQUENCIES)
        axis = np.log(HZ.clip(40.0))
        bank = np.stack([np.interp(axis, freq, a) for a in np.eye(gs.SIZE)])
        scale = dense[:, 1:] @ bank
        scale *= 1.0 - channels.fade((HZ - 7900.0) / 2500.0)
        mult = np.exp(DB * shade * scale)
        x = replace(src, magnitude_h=src.magnitude_h * mult, magnitude_n=src.magnitude_n * mult)
        x = legato.power(x, pressure.predict(src)["comb"])
    if np.any(dense[:, 0]) and level:
        x = coherent.change(x, level * dense[:, 0])
    return x


def first(src, t, w):
    y = budget_test.render(src, "bands")
    return y, gs.chart(y, len(src.control.voiced), w, t)


def infer(c, s, w, b, mode="plan"):
    _, t, src, _ = recital.prepare(c, s, w, b)
    y, q = first(src, t, w)
    if mode == "local":
        return y
    a = apply(src, w, t, amount(w, q, mode))
    return budget_test.render(a, "bands")
