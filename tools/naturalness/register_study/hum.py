"""A closed-mouth option for isolated Mandarin hesitation 唔, trained on aggregate shapes."""

from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import DB, compose, split, validate
from ..c0_dynamics.excitation import HZ
from ..c0_dynamics.corpus import read, save
from . import channels, corpus, matching, extended, path_fit, coupling_fit

FILE = corpus.DOCS / "hum-welt.json"
MODES = ("old", "nasal", "gesture", "oral", "combined", "single")
GRID = np.geomspace(500.0, 10140.0, 42) - 460.0


def shape(x):
    # One coarse vector per occurrence before robust pooling across occurrences.
    typical = gaussian_filter1d(np.median(x, 0), 1.35)
    return np.interp(GRID, HZ, typical)


def pool(r):
    c, w, b = coupling_fit.inputs(r)
    a = path_fit.load(r)
    y = extended.labels(r)
    lev, tone = split(y.log_env)
    db = (lev - np.percentile(lev, 90.0)) / DB
    for d, (p, m, e) in zip(w, b, strict=True):
        if d["onset"] == "m":
            k = "m"
            side = (p, m)
        elif d["rime"] == "u" and d["onset"] not in ("n", "l"):
            k = "single" if d["hanzi"] == "唔" else "u"
            side = (m, e)
        else:
            continue
        lo, hi = a.ref_at[np.clip(side, 0, len(c.voiced) - 1)]
        sel = np.arange(int(np.ceil(lo)), int(hi))
        if len(sel) < 4:
            continue
        sel = sel[(y.voiced[sel]) & (y.f0_hz[sel] < 175) & (db[sel] > -21.0)]
        if len(sel) < 3:
            continue
        item = dict(color=shape(tone[sel]))
        if k == "single":
            # Keep only the span, four group summaries and one stationary spectral profile.
            blocks = np.array_split(sel, 4)
            item.update(
                frames=len(sel),
                hz=[float(np.median(y.f0_hz[g])) for g in blocks],
                db=[float(np.median(db[g])) for g in blocks],
            )
        yield k, item


def fit():
    records = matching.train_rows()
    table = {k: [] for k in ("m", "u", "single")}
    for r in records:
        for k, a in pool(r):
            table[k].append(a)
    if len(table["single"]) != 1 or min(len(table[k]) for k in ("m", "u")) < 20:
        raise ValueError("Missing enrollment comparisons")
    item = table["single"][0]
    out = dict(
        utts=[r["uid"] for r in records],
        count={k: len(v) for k, v in table.items()},
        template={k: np.median([d["color"] for d in v], 0).tolist() for k, v in table.items()},
        gesture={k: item[k] for k in ("frames", "hz", "db")},
    )
    if not FILE.exists():
        save(FILE, out)
    if read(FILE) != out:
        raise ValueError("Changed hesitation model")
    return out


@lru_cache(maxsize=1)
def profile():
    d = read(FILE)
    if d["utts"] != [r["uid"] for r in matching.train_rows()]:
        raise ValueError("Changed enrollment")
    return d


def targets(w):
    return [
        j
        for j, d in enumerate(w)
        if d["hanzi"] == "唔"
        and (j == 0 or bool(w[j - 1]["punctuation"]))
        and (bool(d["punctuation"]) or j + 1 == len(w))
    ]


def apply(c, w, b, mode="combined"):
    if mode not in MODES:
        raise ValueError("Unknown hesitation option")
    indices = targets(w)
    if mode == "old" or not indices:
        return c
    out = c.copy()
    e, tone = split(c.log_env)
    peak = np.percentile(e, 90.0)
    p = profile()
    for j in indices:
        lo, mid, hi = b[j]
        t = np.arange(lo, hi)
        v = t[c.voiced[t]]
        if len(v) < 6:
            continue
        if mode in ("nasal", "oral", "combined", "single"):
            kind = "u" if mode == "oral" else "single" if mode == "single" else "m"
            model = np.interp(HZ, GRID, p["template"][kind])
            g = channels.fade(((e[t] - peak) / DB + 34.0) / 18.0)
            tone[t] += 0.93 * g[:, None] * (model[None, :] - tone[t])
        if mode in ("gesture", "oral", "combined", "single"):
            # The isolated nasal gesture descends and loses intensity. Preserve sample count,
            # all voiced runs, and all other syllables' original command values.
            d = p["gesture"]
            duration = np.clip(d["frames"], len(v) * 0.65, len(v) * 1.25)
            time = (t - v[0] + 0.5) / duration
            center = (np.arange(4) + 0.5) / 4.0
            f = np.interp(time, center, d["hz"])
            target = np.interp(time, center, d["db"]) - 0.8
            target -= 12.0 * channels.fade((time - 0.82) / 0.32)
            target -= 8.0 * channels.fade((0.11 - time) / 0.14)
            off = np.minimum(0.0, (e[t] - peak) / DB + 7.0)
            e[t] = peak + DB * (target + off)
            out.f0_hz[v] = np.interp(v, t, f)
        out.log_env[t] = compose(e[t], tone[t])
    return validate(out)


if __name__ == "__main__":
    z = fit()
    print(z["count"], z["gesture"])
