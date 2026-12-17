"""W9. Reduce excess changes between syllables without moving their attacks.

Solve a weighted first-difference problem on the logarithmic spectral shape
and semitone contours. Then use the model of synthesized pressure to steer
the 300-2700 Hz share and total power separately at the syllabic time scale.
"""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from scipy.linalg import solve_banded
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import DB, split, compose, validate
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.excitation import HZ
from . import release, corpus, pressure, junctions, channels, source, body

PROFILE = corpus.DOCS / "junction-welt.json"
MODES = ("w8", "speed", "volume", "surface", "joint", "swapped", "matched", "fixed")
CORE = channels.fade((HZ - 220.0) / 165.0) * (1.0 - channels.fade((HZ - 2370.0) / 670.0))


def calibrate():
    items = corpus.rows("enroll", "welt")
    uses = [r for r in read(junctions.PATH) if r["part"] == "enroll"]
    if [z["source"] for z in uses] != [r["source"] for r in items]:
        raise ValueError("Wrong open recordings")
    groups = {}
    for key in ("zero", "soft", "close", "other"):
        data = [a for r in uses for a in r["events"] if a["group"] == key]

        def gap(k):
            return float(
                np.mean(
                    [
                        np.median([a["w3"][k] - a[name][k] for a in data])
                        for name in ("bands", "events")
                    ]
                )
            )

        # Shrink toward a shared 3 dB correction for small groups. Limit
        # the gain near sibilants and stop closures.
        def shrink(k):
            return (len(data) * gap(k) + 3.0 * 12.0) / (len(data) + 12.0)

        limited = key in ("close", "other")
        groups[key] = dict(
            n=len(data),
            measured=gap("wav"),
            body=gap("core"),
            level=float(np.clip(shrink("wav"), 0.0, 4.75 if limited else 6.0)),
            core=float(np.clip(shrink("core"), 0.0, 5.75 if limited else 7.0)),
        )
    return dict(enrollment=[r["source"] for r in items], groups=groups)


def load():
    d = read(PROFILE)
    if d["enrollment"] != [r["source"] for r in corpus.rows("enroll", "welt")]:
        raise ValueError("Changed training data")
    return d["groups"]


def membrane(x, a):
    """Unique minimizer of ||y-x||^2 + sum_i a_i ||y[i+1]-y[i]||^2."""
    if len(x) < 2:
        return x.copy()
    if len(a) != len(x) - 1 or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError("Not a convex bridge")
    tri = np.array([np.r_[0.0, -a], 1.0 + np.r_[0.0, a] + np.r_[a, 0.0], np.r_[-a, 0.0]])
    return solve_banded((1, 1), tri, x)


def repair(u, w, sp):
    c = u.copy()
    n = len(c.voiced)
    loc = np.arange(n)
    shade = np.zeros(n)
    for j in range(1, len(w)):
        if w[j - 1]["pause"] >= 35:
            continue
        a, m, b = sp[j]
        first = max(0, a - 11)
        last = min(n, m + 13)
        r = loc[first:last]
        shade[r] = np.maximum(
            shade[r], np.exp(-0.5 * (np.maximum(0, np.maximum(a - r, r - m)) / 4.8) ** 2)
        )
    rms, x = split(u.log_env)
    mask = u.voiced[:-1] & u.voiced[1:]
    strength = channels.fade(((rms - np.percentile(rms, 92)) / DB + 25) / 12.0)
    usable = mask * np.minimum(strength[1:], strength[:-1])
    delta = np.diff(x[:, 8:190], axis=0) / DB
    shock = np.sqrt(np.mean(delta * delta, 1))
    near = 0.5 * (shade[1:] + shade[:-1])
    a = (0.16 + 0.92 * near) * channels.fade((shock - 2.5) / 3.5)
    # Diffuse a sharp edge over neighbours. Restore the original level exactly.
    change = membrane(x, usable * gaussian_filter1d(a, 1.15))
    c.log_env = compose(rms, change)
    f = np.log2(np.maximum(60, u.f0_hz)) * 12.0
    corrected = membrane(f, usable * (0.98 + 1.26 * near))
    c.f0_hz[u.voiced] = np.exp2(corrected[u.voiced] / 12.0)
    return validate(c)


def contours(src):
    whole = pressure.predict(src)["comb"]
    part = replace(
        src,
        magnitude_h=src.magnitude_h * np.sqrt(CORE),
        magnitude_n=src.magnitude_n * np.sqrt(CORE),
    )
    return np.stack(
        [pressure.db(pressure.average(z)) for z in (whole, pressure.predict(part)["comb"])], 1
    )


def fill(d, w, sp, groups, mode):
    peaks = [
        m + int(np.argmax(d[m : max(b, m + 1), 0])) if m < len(d) else len(d) - 1 for a, m, b in sp
    ]
    out = np.zeros_like(d)
    gate = channels.fade((d[:, 0] - np.percentile(d[:, 0], 92) + 35.0) / 13.0)
    for j in range(1, len(w)):
        a, b = peaks[j - 1], peaks[j]
        if w[j - 1]["pause"] >= 35 or b - a < 4:
            continue
        key = junctions.onset(w[j])
        flex = key in ("soft", "zero")
        lim = groups[key]
        scale = np.array([lim["level"], lim["core"]])
        slope = np.array([0.87, 0.84]) if flex else np.array([0.39, 0.37])
        # Target the excursion below the quieter peak. Ignore small ripples.
        path = slice(a, b + 1)
        excursion = (np.minimum(d[a], d[b]) - d[path] - 0.34).clip(0)
        gain = scale * np.tanh(excursion * slope / (scale + 1e-6))
        # A gain cannot recover silence. Avoid amplifying quiet microphone-like floor.
        gain *= gate[path, None]
        if not flex:
            gain *= 0.84
        if mode == "swapped":
            gain = np.roll(gain, (b - a + 1) // 2, axis=0)
        out[path] = gain
    return gaussian_filter1d(out, 1.68, axis=0, mode="nearest")


def shape(src, db, mode):
    total = pressure.predict(src)["comb"]
    if mode == "volume":
        b = src
    else:
        diff = np.clip(db[:, 1] - db[:, 0], -3.8, 4.2)
        e = np.exp(DB * 1.54 * diff[:, None] * CORE)
        b = replace(src, magnitude_h=src.magnitude_h * e, magnitude_n=src.magnitude_n * e)
    return power(b, total * np.exp(2 * DB * db[:, 0]))


def power(src, want):
    prev = pressure.predict(src)["comb"]
    g = np.sqrt(np.divide(want, prev, out=np.ones_like(prev), where=prev > 0))
    if not np.isfinite(g).all() or g.max() > 8:
        raise ValueError("Unstable level")
    return replace(
        src, magnitude_h=src.magnitude_h * g[:, None], magnitude_n=src.magnitude_n * g[:, None]
    )


def branches(c, seed, w, b, keys=MODES):
    if not keys or set(keys) - set(MODES):
        raise ValueError("Bad intervention")
    u, s, sp, p = release.parts(c, w, b, seed)
    g = release.envelope(w, sp, len(u.voiced), p)
    a = release.adjust(s, g, p, "joint")
    r = repair(u, w, sp)
    t = release.adjust(body.excitation(r, seed, "welt"), g, p, "joint")
    d = contours(s)
    base = fill(d, w, sp, load(), "joint")
    modes = dict(w8=a, speed=t)
    for k in ("volume", "surface", "joint", "swapped"):
        if k in keys or k == "joint":
            db = base if k != "swapped" else fill(d, w, sp, load(), k)
            modes[k] = shape(t if k in ("joint", "swapped") else a, db, k)
    top = modes["joint"]
    if "matched" in keys:
        expected = pressure.predict(top)["comb"]
        modes["matched"] = power(a, expected)
        if not np.allclose(
            pressure.predict(modes["matched"])["comb"], expected, rtol=1e-8, atol=1e-14
        ):
            raise ValueError("Command power differs")
    if "fixed" in keys:

        def budget(q):
            return np.sum(q.magnitude_h**2 + q.magnitude_n**2, axis=0)

        x, y = budget(top), budget(a)
        h = np.sqrt(np.divide(x, y, out=np.ones_like(y), where=y > 0))
        modes["fixed"] = replace(a, magnitude_h=a.magnitude_h * h, magnitude_n=a.magnitude_n * h)
        if not np.allclose(budget(modes["fixed"]), x, rtol=1e-9, atol=1e-13):
            raise ValueError("Different modeled energy")
    return u, sp, {k: modes[k] for k in keys}


def infer(c, seed, w, b, mode="joint"):
    _, _, choices = branches(c, seed, w, b, (mode,))
    return source.render(choices[mode]).normalized


if __name__ == "__main__":
    z = calibrate()
    if not PROFILE.exists():
        save(PROFILE, z)
    if read(PROFILE) != z:
        raise ValueError("Changed training")
    print(load())
