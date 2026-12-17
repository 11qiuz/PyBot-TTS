"""Local waveform comparison against text carriers with and without a neutral le."""

from __future__ import annotations
import numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import HOP
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from . import (
    loops,
    interval_audio,
    interval_test,
    corpus,
    extended,
    stop_meter,
    le_words,
    inflection,
    budget_test,
    source_pairs,
)


def details(w):
    tokens = source_pairs.voice().tokens

    def describe(j):
        tok = tokens[j]
        return [
            int(j),
            int(tok[0]),
            int(tok[1]),
            str(tok[2]),
            str(tok[3]),
            str(tok[4]),
            int(tok[5]),
        ]

    return [
        dict(
            letter=q["hanzi"],
            syllable=q["pinyin"],
            head=describe(q["head"]),
            tail=describe(q["tail"]),
        )
        for q in w
    ]


def feature(y, t, truth, other=False):
    # Use outer landmarks only. Do not supply the inner split or length to
    # either the spectral or the peak comparator.
    a = int(t[-3 - truth, 0])
    b = int(t[-2, 1])
    r = loops.observe(y, (len(y) + HOP - 1) // HOP, False, other)[a:b]
    z = np.linspace(0, len(r) - 1, 32)
    total = np.log10((10 ** r[:, 1:5]).sum(axis=1)) * 10
    total = gaussian_filter1d(total, 1.5)
    peaks, summary = find_peaks(total, prominence=0.5, distance=10)
    p = summary["prominences"]
    second = sorted([*p, 0.0, 0.0])[-2]
    db = r[:, 8]
    spec = r[:, :8] - db[:, None]
    # Remove overall pressure variation for one diagnostic.
    v = np.column_stack((spec, db - np.max(db), r[:, 9]))
    v = np.array([np.interp(z, np.arange(len(r)), col) for col in v.T])
    return v, dict(
        interval=[a * 5, b * 5],
        peaks=(5 * (a + peaks) + 2.5).tolist(),
        drop=p.tolist(),
        second=second,
    )


def readings():
    for r in le_words.cases():
        c, w, b = le_words.load(r)
        a = inflection.initialize(c, r["seed"], w, b)
        y = budget_test.render(inflection.adjusted(a, w, inflection.TRIALS["base"]), "bands")
        yield r["uid"], r["truth"], w, a.t, y
    r = corpus.rows("probe", "welt")[0]
    w, _ = extended.plan(r)
    d = read(interval_test.ROOT / (r["uid"] + ".json"))
    note = read(interval_audio.INDEX)[1]
    if note["uid"] != r["uid"]:
        raise ValueError("Wrong 48")
    for k, y in stop_meter.cuts(note).items():
        yield "48_" + k, 0, w, np.array(d["notes"][k]), y


def run():
    out = {}
    features = {}
    for key, truth, w, t, y in readings():
        line = out[key] = dict(
            truth=truth,
            phonemes=details(w[-(4 + truth) :]),
            spans=(t[-(4 + truth) :] * 5).tolist(),
            pcm=pcm_hash(y),
        )
        features[key] = {}
        for k, other in (("primary", False), ("wide", True)):
            u, line[k] = feature(y, t, truth, other)
            features[key][k] = u
    for key, label in out.items():
        # Leave both members of a pair out together.
        for k, u in features[key].items():
            for name, high in (("shape", 8), ("joint", 10)):
                dist = []
                for j in (0, 1):
                    other = [
                        x[k]
                        for tag, x in features.items()
                        if tag.startswith("le_")
                        and tag.endswith("_" + str(j))
                        and tag[:-1] != key[:-1]
                    ]
                    dist.append(
                        float(np.mean((u[:high] - np.mean(other, axis=0)[:high]) ** 2) ** 0.5)
                    )
                label[k][name] = dict(
                    distance=dist, choice=int(np.argmin(dist)), margin=dist[0] - dist[1]
                )
    return out
