"""W37b. Can unrelated processes queried at the hidden times predict duration?"""

from __future__ import annotations
import argparse
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.corpus import read
from ..c0_dynamics.control import clean
from . import corpus, matching, extended, syllabic as sy, stats, length_fit as lf, path_length as pl
from .freeze import lock

NAME = "length_null"
FILE = corpus.DOCS / (NAME + ".json")
CODES = (
    "target",
    "control",
    "joint",
    "rolled",
    "reversed",
    "offset",
    "white",
    "noise",
    "resized",
    "random",
    "probe",
    "compensated",
    "advance",
    "near",
)
MAIN = tuple(
    ("target", k, v) for k in CODES if k != "target" for v in ("all", "ordinary", "log", "lag")
) + tuple(
    (k, "control", v) for k in CODES if k not in ("target", "control") for v in ("all", "ordinary")
)


def verify(record=False):
    return lock(
        NAME,
        {"a": lf.verify()},
        ("length_null",),
        record=record,
        observed=FILE.exists(),
        extras=(pl.FILE, lf.NOTE),
    )


def unrelated(n, seed, sigma):
    rng = np.random.default_rng(seed + 45617)
    x = rng.normal(size=(n, 10))
    if sigma > 0:
        x = gaussian_filter1d(x, sigma, axis=0)
        x /= x.std(0, keepdims=True).clip(1.0e-6)
    a = 0.64 * x[:, :8] + 0.86 * x[:, 8:9] - 1.92
    b = np.log10((10.0**a).sum(1))
    return np.column_stack((a, b, 1.6 + 0.85 * x[:, 9]))


def phase_test(n):
    # An unrelated 2.5 Hz oscillator. On any interval, measuring distance
    # along this path is approximately equivalent to reading a clock.
    t = 2.0 * np.pi * 2.5 * np.arange(n) / 200.0
    return np.column_stack(
        [-2.0 + 0.5 * np.sin(t + j * 0.73) for j in range(8)]
        + [0.55 * np.sin(t), 1.5 + 0.95 * np.cos(t)]
    )


def controls(x, src, dst, ids, k, seed):
    y = x
    if k in ("offset", "advance", "near"):
        y = np.roll(x, {"offset": -40, "advance": 23, "near": 6}[k], axis=0)
    if k == "reversed":
        y = x[::-1]
    if k == "rolled":
        y = np.roll(x, len(x) // 2, axis=0)
    if k in ("white", "noise", "resized"):
        y = unrelated(len(x), seed, 0.0 if k == "white" else 2.7)
    if k == "probe":
        y = phase_test(len(x))
    if k == "random":
        z = unrelated(len(ids) * (1 + pl.STEPS), seed, 2.7)
        return pl.distance(z.reshape(len(ids), 1 + pl.STEPS, 10))
    d = pl.segments(y, dst, ids)
    if k == "resized":
        rng = np.random.default_rng(seed + 786)
        m = np.diff(dst)[ids]
        y = unrelated(len(ids) * 64, seed, 2.7)
        a = np.arange(len(ids)) * 64
        q = (
            a[:, None]
            + np.linspace(0.0, 1.0, pl.STEPS + 1)[None, :] * rng.permutation(m.clip(1, 58))[:, None]
        )
        d = np.stack([np.interp(q, np.arange(len(y)), v) for v in y.T], axis=2)
    if k == "compensated":
        # Smooth sampled energy on a uniform phase clock before finding lengths.
        d = gaussian_filter1d(d, 1.6, axis=1, mode="nearest")
    return pl.distance(d)


def data(rows, other):
    line, pos, x, y, q = lf.sample(rows, other)
    inputs = {k: q[k] for k in ("target", "control", "joint")}
    alt = {k: [] for k in CODES if k not in inputs}
    tag = read(lf.ld.INDEX)["version"]
    for index, r in enumerate(rows):
        w, _ = extended.plan(r)
        z = lf.ld.load(r, tag, other, other)[0]
        src = sy.anchors(w, z["plan"])[1]
        dst = sy.anchors(w, z["mic"])[1]
        ids = pos[line == index]
        for k in alt:
            alt[k].append(controls(z["mic"].curve, src, dst, ids, k, r["seed"]))
    for k, t in alt.items():
        inputs[k] = q["target"][0], np.concatenate(t)
    return line, pos, x, y, inputs


def run(tag, check):
    rows = matching.train_rows()
    for other in (False, True):
        tail = "_wide" if other else ""
        ix, pos, base, y, inputs = data(rows, other)
        panel = {}
        for k, (x, d) in inputs.items():
            pred = np.zeros_like(y, float)
            for j in range(6):
                use = ix % 6 != j
                m = pl.fit(x[use], d[use], y[use])
                pred[~use] = m.predict(x[~use], d[~use])[0]
            panel[k] = pred
        result = []
        for i, r in enumerate(rows):
            mask = ix == i
            z = {k: lf.scores(y[mask], base[mask], v[mask], pos[mask]) for k, v in panel.items()}
            result.append(dict(uid=r["uid"], part=r["part"], sp=r["sp"], scores=z))
        h = stats.describe(result, MAIN)
        original = read(corpus.DOCS / (lf.NAME + tail + ".json"))["means"]
        if any(original[k] != h["means"][k] for k in ("target", "control", "joint")):
            raise ValueError("W37a no longer exact")
        stats.export(NAME + tail, result, dict(version=tag, **h))
        for k, d in h["means"].items():
            print(k, *[round(v, 3) for v in list(d.values())[:4]], flush=True)
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.task == "report")
