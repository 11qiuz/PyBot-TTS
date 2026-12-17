"""Probe stressed syllables on text and aligned clocks. Open-study analysis only."""

from __future__ import annotations
import argparse
import numpy as np
from scipy.fft import rfft
from ..c0_dynamics.control import HOP, SR, DB, level, stream, clean
from ..c0_dynamics.render import speech
from ..c0_dynamics.corpus import save, read
from . import corpus, body, lingual, shadows, oracle, open_controls, meter


def align(t, u, spans, key):
    # Map the boundaries of the planned syllables to an estimated reference clock.
    # The path is monotone. The class-specific repair in W4 is deliberately not used.
    d = shadows.costs(t, u, key)
    i, j = shadows.path(d)
    at = np.bincount(j, weights=i) / np.bincount(j)
    where = np.rint(np.interp(spans - 0.5, np.arange(len(at)), at) + 0.5).astype(int)
    quality = []
    for a, m, b in spans:
        z = (j >= m) & (j < b)
        quality.append(float(np.mean(d[i[z], j[z]] < 2.5)) if z.any() else 0.0)
    return where, np.array(quality)


def tensor(y, n, real=False):
    a = np.arange(n) * HOP + (0 if real else HOP // 2)
    w = 720
    samples = np.pad(y, (w // 2, w // 2 + HOP))[a[:, None] + np.arange(w)]
    p = abs(rfft(samples * np.hanning(w), n=1024)) ** 2
    f = np.fft.rfftfreq(1024, d=1 / SR)

    def band(lo, hi):
        return meter.db(p[:, (f >= lo) & (f < hi)].sum(1))

    db = band(55, 8800)
    core = band(300, 2700)
    return np.stack(
        [
            db - np.percentile(db, 92),
            core - np.percentile(core, 92),
            band(55, 193) - core,
            band(2800, 8400) - core,
        ],
        1,
    )


def peaks(c, y, spans, real=False):
    z = tensor(y, len(c.voiced), real)
    base = level(c.log_env) / DB
    base -= np.percentile(base, 92)
    hz = c.f0_hz
    v = c.voiced & (hz >= 62) & (hz < 190)
    pitch = 12 * np.log2(np.maximum(hz, 55) / np.median(hz[v]))
    d = []
    for a, m, b in spans:
        h = np.arange(m, b)
        if not len(h):
            h = np.array([max(0, min(m, len(z) - 1))])
        phrase = h[(z[h, 0] > -28) & v[h]]
        eligible = h[z[h, 0] >= np.percentile(z[h, 0], 42)]
        core = eligible[v[eligible]]
        good = core if len(core) >= 3 else eligible
        ptr = int(h[np.argmax(z[h, 0])])
        q = np.array_split(phrase, 3)
        change = (
            float(np.median(pitch[q[-1]]) - np.median(pitch[q[0]])) if len(phrase) >= 5 else None
        )
        d.append(
            dict(
                n=int(b - a),
                r=int(b - m),
                on=int(m - a),
                voice=int(len(phrase)),
                at=ptr,
                level=float(np.percentile(z[h, 0], 75)),
                peak=float(np.max(z[h, 0])),
                command=float(np.percentile(base[h], 75)),
                body=float(np.percentile(z[h, 1], 75)),
                bass=float(np.median(z[good, 2])),
                tilt=float(np.median(z[good, 3])),
                hz=float(np.median(pitch[phrase])) if len(phrase) >= 3 else None,
                slope=change,
            )
        )
    for i in range(1, len(d)):
        a, b = d[i - 1]["at"], d[i]["at"]
        d[i]["gap"] = int(b - a)
        d[i]["dip"] = float(min(d[i - 1]["peak"], d[i]["peak"]) - np.min(z[a : b + 1, 0]))
    return d


def one(r):
    if r not in oracle.selected():
        raise ValueError("Only open recordings")
    t = open_controls.load(r)
    ref = corpus.reference(r)
    s = r["seed"]
    c = corpus.load(r)
    u = body.control(c, "welt")
    w, spans = lingual.load(r)
    pos = lingual.project(spans, c)
    rows = [
        dict(
            **w[i],
            uid=r["uid"],
            part=r["part"],
            index=i,
            end=bool(i + 1 == len(w) or w[i]["pause"] >= 35),
            start=bool(i == 0 or w[i - 1]["pause"] >= 35),
        )
        for i in range(len(w))
    ]
    seen = dict(base=peaks(c, speech(c, s), spans), w3=peaks(u, body.infer(c, s, "welt"), pos))
    for name in ("bands", "events"):
        where, quality = align(t, u, pos, name)
        seen[name] = peaks(t, ref, where, True)
        if name == "bands":
            seen["c0"] = peaks(t, speech(t, s), where)
        for d, value in zip(rows, quality, strict=True):
            d[name + "_support"] = float(value)
    clean()
    for name, metrics in seen.items():
        for d, m in zip(rows, metrics, strict=True):
            d[name] = m
    return rows


def run(workers):
    z = []
    for d in stream(one, oracle.selected(), workers):
        z.extend(d)
    file = corpus.DOCS / "accents-open.json"
    if not file.exists():
        save(file, z)
    if read(file) != z:
        raise ValueError("Changed syllabic analysis")
    print(len(z), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", default=1, type=int)
    run(p.parse_args().workers)
