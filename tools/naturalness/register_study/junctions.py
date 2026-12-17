"""W9a. Acoustic gradients at syllable junctions. No source samples are saved."""

from __future__ import annotations
import argparse
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import find_peaks
from ..c0_dynamics.control import DB, level, stream, clean
from ..c0_dynamics.render import speech
from ..c0_dynamics.corpus import read, save
from . import oracle, lingual, open_controls, accents, cadence, body, corpus, pressure, release

NAME = "junctions"
PATH = corpus.DOCS / (NAME + "-open.json")


def onset(w):
    k = w["onset"]
    if not k:
        return "zero"
    if k in ("m", "n", "l", "r"):
        return "soft"
    if k in ("p", "b", "d", "t", "k", "g", "j"):
        return "close"
    return "other"


def rhythm(y):
    db = cadence.level_curve(y)
    lo, hi = np.flatnonzero(db > -26)[[0, -1]]
    t = np.arange(len(db))
    live = (t >= lo + 36) & (t < hi - 40) & (maximum_filter1d(db, 25) > -11)
    if not live.any():
        live = (t >= lo) & (t <= hi)
    x = np.maximum(db, -30)
    out = {"below_" + str(u): float(np.mean(db[live] < -u)) for u in (9, 14, 20, 25)}
    pts, _ = find_peaks(-db, prominence=7, distance=14)
    pts = pts[live[pts]]
    out["rate"] = float(200 * len(pts) / live.sum())
    out["depth"] = float(np.median(x[pts])) if len(pts) else 0.0
    for j, (n, m) in enumerate(((0, 3.5), (3.5, 9), (9, 20), (20, 40), (40, 85))):
        h = gaussian_filter1d(x, n) if n else x
        z = gaussian_filter1d(x, m)
        out["motion" + str(j)] = float(np.mean((h - z)[live] ** 2) ** 0.5)
    return out


def change(x):
    return np.mean(np.square(x[1:] - x[:-1]), axis=1) ** 0.5


def features(c, y, spans, real):
    table = accents.peaks(c, y, spans, real)
    db = level(c.log_env) / DB
    hz = c.f0_hz
    f = 12 * np.log2(np.maximum(hz, 60) / 100.0)
    v = c.voiced & (hz > 62) & (hz < 190) & (db > np.percentile(db, 92) - 24)
    # Use RMS-removed dB motion in the first four kHz.
    shape = c.log_env[:, 9:170] / DB - db[:, None]
    e = accents.tensor(y, len(v), real)
    spec = change(shape)
    dot = np.diff(db)
    step = np.diff(f)
    data = []
    for i in range(1, len(table)):
        # Restrict to at most 65 ms on each side of a non-paused boundary.
        h = spans[i, 0]
        a, b = max(0, h - 13), min(len(v), h + 14)
        t = np.arange(a, b - 1, dtype=int)
        u = t[v[t] & v[t + 1]]
        begin = table[i - 1]["at"]
        end = table[i]["at"]
        g = slice(begin, end + 1)

        def dip(x):
            return float(min(x[begin], x[end]) - x[g].min())

        def med(x):
            return float(np.median(x)) if len(x) > 0 else None

        def peak(x):
            return float(np.max(x)) if len(x) > 0 else None

        data.append(
            dict(
                gap=int(end - begin),
                n=int(len(u)),
                v=float(np.mean(v[a:b])),
                wav=dip(e[:, 0]),
                core=dip(e[:, 1]),
                param=dip(db),
                speed=med(spec[u]),
                rapid=peak(spec[u]),
                high=peak(spec[t]),
                pitch=med(abs(step[u])),
                sudden=peak(abs(step[u])),
                pressure=med(abs(dot[u])),
                edge=peak(abs(np.diff(e[a:b, 0]))),
                abrupt=peak(abs(np.diff(e[a:b, 1]))),
                shift=med(abs(np.diff(e[a:b, 2]))),
                covary=med(abs(step[u]) * spec[u]),
            )
        )
    return data


def one(r):
    if r not in oracle.selected():
        raise ValueError("Only open texts")
    c = corpus.load(r, True)
    u = body.control(c, "welt")
    s = r["seed"]
    w, sp = lingual.load(r)
    where = lingual.project(sp, c)
    v = body.excitation(u, s, "welt")
    w3 = body.infer(c, s, "welt")
    w8 = release.infer(c, s, w, sp)
    base = speech(c, s)
    ref = corpus.reference(r)
    t = open_controls.load(r)
    c0 = speech(t, s)
    profiles = {
        key: rhythm(y)
        for key, y in (("ref", ref), ("c0", c0), ("w3", w3), ("w8", w8), ("base", base))
    }
    see = {"base": features(c, base, sp, False), "w3": features(u, w3, where, False)}
    for name in ("bands", "events"):
        edge, _ = accents.align(t, u, where, name)
        see[name] = features(t, ref, edge, True)
        if name == "bands":
            see["c0"] = features(t, c0, edge, False)
    db = pressure.db(pressure.average(pressure.predict(v)["comb"]))
    speech_peaks = accents.peaks(u, w3, where)
    items = []
    for i in range(1, len(w) - 1):
        if w[i - 1]["pause"] >= 35 or w[i]["pause"] >= 35:
            continue
        d = {k: row[i - 1] for k, row in see.items()}
        m, n = speech_peaks[i - 1]["at"], speech_peaks[i]["at"]
        d["comb"] = float(min(db[m], db[n]) - min(db[m : n + 1]))
        items.append(dict(index=i, group=onset(w[i]), seam=w[i]["seam"] >= 0, **d))
    clean()
    return dict(uid=r["uid"], part=r["part"], source=r["source"], rhythm=profiles, events=items)


def run(workers):
    data = list(stream(one, oracle.selected(), workers))
    if not PATH.exists():
        save(PATH, data)
    if read(PATH) != data:
        raise ValueError("Changed exploratory measurements")
    print(len(data), sum(len(x["events"]) for x in data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    run(p.parse_args().workers)
