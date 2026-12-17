"""W41a. Diagnose re-crossings perceived on takes of 20 at several time scales."""

from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import split, level, DB, validate
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.render import speech
from ..c0_dynamics.corpus import read
from . import realign, corpus, motion_response, accents, lingual, stop_meter

WINDOWS = dict(
    before=(915, 1010),
    at=(1000, 1062),
    closure=(1055, 1145),
    after=(1130, 1200),
    qu=(1840, 1965),
    breath=(1940, 2110),
    fei=(2600, 2795),
)
REPAIRS = dict(
    first=(930, 997),
    second=(1000, 1047),
    double=(930, 1047),
    late=(1065, 1195),
    tail=(1830, 2100),
    rise=(2580, 2810),
)
TAKES = ("0010", "near", "0110")
SCALES = (4.0, 7.5, 12.0)


def intensity(y, scale):
    y = np.asarray(y, float)
    p = np.mean(np.pad(y * y, (0, -len(y) % 24)).reshape(-1, 24), axis=1)
    d = 10 * np.log10(gaussian_filter1d(p, scale).clip(1.0e-18))
    return d - np.percentile(d, 90.0)


def dips(x):
    left = np.maximum.accumulate(x)
    right = np.maximum.accumulate(x[::-1])[::-1]
    return np.maximum(0.0, np.minimum(left, right) - x)


def events(x):
    d = dips(x)
    # Coarea. One down-and-up or up-and-down contributes once per threshold.
    excess = 0.5 * (abs(np.diff(x)).sum() - abs(x[-1] - x[0]))
    return dict(dip=d.max(), where=int(np.argmax(d)), extra=excess, peak=dips(-x).max())


def mask(n, lo, hi):
    time = np.arange(n) * 5.0
    a = np.clip(np.maximum(lo - time, time - hi) / 16, 0.0, 1.0)
    return 0.5 + 0.5 * np.cos(np.pi * a)


def match(lev, w):
    # Redistribute gain within the exact experimental support. The matching
    # constraint uses broadband command power, not measured output power.
    p = np.exp(2 * lev)
    return np.sum(p * w)


def counter(c, goal, lo, hi, reverse=False):
    x = level(c.log_env)
    w = mask(len(x), lo, hi)
    y = level(goal.log_env)
    if reverse:
        y = realign.sample(y, np.clip((lo + hi) / 5.0 - np.arange(len(y)), 0, len(y) - 1))
    # Integral of exp(2 (x + w (y + gain - x))) over support = integral exp(2 x).
    # Omit the unchanged part to avoid cancellation on weak sounds.
    use = w > 1.0e-10
    total = match(x, use)
    left, right = -30.0, 30.0
    for _ in range(56):
        shift = (left + right) / 2.0
        if match(x + w * (y + shift - x), use) < total:
            left = shift
        else:
            right = shift
    p = x + w * (y + shift - x)
    if not np.isclose(match(p, use), total, rtol=1e-10, atol=0):
        raise ValueError("Invalid power constraint")
    return validate(realign.with_level(c, p))


def experiments(z):
    cs = dict(realign.controls(z))
    out = {k: cs[k] for k in (*TAKES, "1111", "mono", "smooth")}
    for key, (a, b) in REPAIRS.items():
        for rev in (False, True):
            out[("back_" if rev else "fix_") + key] = counter(cs["0010"], cs["0110"], a, b, rev)
        out["break_" + key] = counter(cs["0110"], cs["0010"], a, b)
    # Except 1111 all pitch, voicing, noise and normalized spectra are fixed.
    a = cs["0010"]
    s = split(a.log_env)[1]
    for k, c in out.items():
        if k == "1111":
            continue
        if any(
            not np.array_equal(getattr(c, f), getattr(a, f)) for f in ("f0_hz", "voiced", "bap")
        ) or not np.allclose(split(c.log_env)[1], s, rtol=0.0, atol=1.0e-10):
            raise ValueError("Channel leakage")
    return out


def scores(y):
    readings = {}
    for scale in SCALES:
        db = intensity(y, scale).clip(-38, 4)
        result = {}
        for key, (a, b) in WINDOWS.items():
            t = db[a:b]
            m = events(t)
            result[key] = {**m, "where": m["where"] + a, "min": t.min(), "max": t.max()}
        readings[str(scale)] = result
    return readings


def body(r, z):
    words, b = lingual.load(r)
    spans = lingual.project(b, corpus.load(r))
    estimates = {}
    for m in ("bands", "events"):
        t, f = accents.align(z.pair.expected, z.text, spans, m)
        estimates[m] = [
            dict(hanzi=q["hanzi"], span=(g * 5).tolist(), conf=float(h))
            for q, g, h in zip(words, t, f, strict=True)
        ]
    db = {k: level(c.log_env) / DB for k, c in realign.controls(z) if k in TAKES}
    t = np.arange(len(z.position))
    x = np.flatnonzero(z.event)
    jumps = []
    for j in x:
        if not any(a <= 5 * (j + 1) < b for a, b in WINDOWS.values()):
            continue
        group = (t >= j - 1) & (t <= j + 2)
        jumps.append(
            dict(
                at=5 * (j + 1),
                index=z.pair.index[group].tolist(),
                pos=z.position[group].tolist(),
                db={k: d[group].tolist() for k, d in db.items()},
            )
        )
    return dict(bounds=estimates, changes=jumps)


def run():
    r = corpus.rows("probe", "welt")[2]
    z = realign.make(r)
    d = body(r, z)
    note = read(motion_response.INDEX)[0]
    played = stop_meter.cuts(note)
    if tuple(played) != TAKES or note["uid"] != r["uid"]:
        raise ValueError("Line mismatch")
    d.update(
        uid=r["uid"],
        labels=list(TAKES),
        limits=WINDOWS,
        areas=REPAIRS,
        played={k: scores(u) for k, u in played.items()},
        mic=scores(corpus.reference(r)),
        trials=[],
    )
    hashes = {q["label"]: q["input_sha256"] for q in note["takes"]}
    options = experiments(z)
    for seed in (r["seed"], r["seed"] + 1, r["seed"] + 2):
        results = {}
        for k, c in options.items():
            y = speech(c, seed)
            if seed == r["seed"] and k in hashes and hashes[k] != pcm_hash(y):
                raise ValueError("Wrong audio")
            results[k] = dict(pcm=pcm_hash(y), scores=scores(y))
        d["trials"].append(dict(seed=seed, results=results))
    return d
