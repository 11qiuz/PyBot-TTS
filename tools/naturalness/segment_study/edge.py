"""W78b. Independent measurements of d/b and d/l release cues, no lexical labels at readout."""

from __future__ import annotations
from functools import lru_cache
import argparse
import numpy as np
from ..articulation_study import meter, validation
from ..c0_dynamics.control import HOP, SR, stream, clean
from ..c0_dynamics.corpus import read, reference
from . import study as st, gates

NAME = "edge"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*gates.DEPS, NAME)
H = 132
F = np.fft.rfftfreq(512, 1 / SR)
RANGES = (0, 480, 990, 1600, 2460, 3420, 4550, 6050, 8000, 10100, 12000)
FILTERS = np.asarray([(F >= lo) & (F < hi) for lo, hi in zip(RANGES, RANGES[1:])], float)
WINDOW = np.hanning(H * 2)
NAMES = ("onset", "relative", "rime", "both")
BOOST = ("closure", "strike", "rise", "sharp", "place")
LENS = (10, 10, 5, 15)


def tag(record=False):
    if gates.tag() != read(gates.INDEX)["version"]:
        raise ValueError("Pairs changed")
    return st.lock(NAME, DEPS, record, (gates.INDEX,))


def db(q):
    return 10 * np.log10(q.clip(1.0e-15))


def spectrum(x, n):
    # Hann windows are strictly inside the requested region. Never pad from another syllable.
    if len(x) < H * 2:
        raise ValueError("Insufficient observation")
    ids = np.rint(np.linspace(H, len(x) - H, n)).astype(int)[:, None] + np.arange(-H, H)
    e = abs(np.fft.rfft(x[ids] * WINDOW, n=512, axis=1)) ** 2 / (256 * np.sum(WINDOW**2))
    return e @ FILTERS.T


def observe(y, span):
    a, m, b = map(int, span)
    if not 0 <= a < m < b or (b - 1) * HOP > len(y):
        raise ValueError("Bad onset location")
    x = np.array(y[a * HOP : b * HOP], float, copy=True)
    x /= max(1.0e-12, np.max(abs(x)))
    mid = (m - a) * HOP
    head = spectrum(x[:mid], 10)
    body = spectrum(x[mid : mid + 7 * HOP], 5)
    level = db(spectrum(x[mid:], 10).sum(1))
    ref = np.percentile(level, 75)
    onset = db(head)
    onset -= onset.mean()
    shape = onset - onset.mean(1, keepdims=True)
    after = db(body)
    after -= after.mean()
    both = db(np.concatenate((head, body)))
    both -= both.mean()
    e = db(head.sum(1))
    top = db(head[:, 4:9].sum(1))
    low = db(head[:, :3].sum(1))
    ix = int(top[3:].argmax()) + 3
    stat = np.array(
        [
            ref - np.percentile(e[:7], 20),
            top[ix] - ref,
            top[ix] - np.min(top[:ix]),
            top[ix] - low[ix],
            np.average(RANGES[1:], weights=head[ix].clip(1.0e-19)),
        ]
    )
    return np.concatenate((onset, shape, after, both)), stat


def score(data, fits):
    x, stats = data
    series = np.split(x, np.cumsum(LENS)[:-1], axis=-2)
    z = {k: meter.apply(v, fits[k]) for v, k in zip(series, NAMES)}
    z["reverse"] = meter.apply(series[0][..., ::-1, :], fits["onset"])
    z.update({k: stats[..., i] for i, k in enumerate(BOOST)})
    return z


def extract(rows):
    out = []
    for r in rows:
        y = reference(r)
        a, m, b = r["span"]
        raw = observe(y, (a, m, b))
        plus = observe(y, (a, m + 2, b))[0][: LENS[0]]
        out.append((*raw, plus))
    clean()
    return out


def data(rows, workers):
    flat = [r for pair in rows for r in pair]
    chunks = [flat[j : j + 32] for j in range(0, len(flat), 32)]
    z = [v for batch in stream(extract, chunks, workers) for v in batch]
    return [
        np.stack(v).reshape((len(rows), 2, *v[0].shape)).round(8) for v in zip(*z, strict=True)
    ]


@lru_cache(maxsize=1)
def calibrated():
    return read(INDEX)["models"]


def measure(y, span):
    d = observe(y, span)
    result = {}
    for phone, mdl in calibrated().items():
        for k, x in score(d, mdl).items():
            result[k if k in BOOST else phone + "_" + k] = float(x)
    return result


def check(workers):
    groups = read(gates.INDEX)["groups"]
    out = {}
    models = {}
    passed = {}
    for other in gates.OTHERS:
        keys = [k + "_" + other for k in ("fit", "test", "front", "male")]
        rows = [p for k in keys for p in groups[k]]
        x, stat, plus = data(rows, workers)
        n = len(groups[keys[0]])
        mdl = {
            k: meter.fit(v, "path")
            for v, k in zip(np.split(x[:n], np.cumsum(LENS)[:-1], axis=-2), NAMES)
        }
        models[other] = mdl
        values = score((x, stat), mdl)
        values["late10"] = meter.apply(plus, mdl["onset"])
        start = 0
        for k in keys:
            g = groups[k]
            stop = start + len(g)
            metrics = {a: meter.accuracy(z[start:stop]) for a, z in values.items()}
            subsets = {}
            for name, fn in (
                ("equal", lambda a, b: a["frames"] == b["frames"]),
                ("ian", lambda a, b: a["rime"] == "ian"),
                ("mid", lambda a, b: not a["start"]),
            ):
                mask = [fn(a, b) for a, b in g]
                if sum(mask) >= 12:
                    subsets[name] = {
                        a: meter.accuracy(z[start:stop][mask]) for a, z in values.items()
                    }
            out[k] = dict(metrics=metrics, subsets=subsets)
            start = stop
        passed[other] = {
            k: all(validation.check(out[g]["metrics"][k]) for g in keys[1:]) for k in values
        }
    return dict(groups=out, models=models, passed=passed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    print(h, flush=True)
    if a.task in ("run", "report"):
        if a.task == "report" and not INDEX.exists():
            raise FileNotFoundError(INDEX)
        q = check(a.workers)
        st.preserve(INDEX, dict(version=h, **q))
        print(q["passed"])
        for k, g in q["groups"].items():
            print(k, [round(v["auc"], 3) for v in g["metrics"].values()])


if __name__ == "__main__":
    main()
