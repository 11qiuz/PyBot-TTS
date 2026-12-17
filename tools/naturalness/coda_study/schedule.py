"""W81d. Exchange the original and revoiced schedules then rerender paired seeds."""

from __future__ import annotations
from dataclasses import replace
from functools import lru_cache
from unittest.mock import patch
import numpy as np

from ..c0_dynamics.corpus import read, fingerprint
from ..c0_dynamics.public import pcm_hash
from ..register_study import cadence, recital
from ..harmonic_study import mixture, performance as pf, flow, examples as ex
from ..source_study import ear
from ..segment_study import material as ma, meters
from . import study as st, panel, upstream, gate

NAME = "schedule"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*upstream.DEPS, NAME)
OFFSETS = (0, 413, 802, 1329, 1986, 2789, 3434, 4311)
ARMS = ("00", "10", "01", "11")
CASES = tuple(("welt", f"t_{j}_{i}") for j in range(8) for i in range(4))
FIELDS = ("detected", "accurate", "voiced", "periods", "strength", "corr", "arc", "motion")


def tag(record=False):
    if upstream.tag() != read(upstream.INDEX)["version"]:
        raise ValueError("Source change")
    return st.lock(
        NAME,
        DEPS,
        record,
        (
            upstream.INDEX,
            ma.INDEX,
            gate.INDEX,
            upstream.restore.invariance.INDEX,
            upstream.restore.validation.INDEX,
            ear.LIB,
        ),
    )


@lru_cache(maxsize=1)
def changed():
    return read(upstream.INDEX)["cases"]


def pair(sp, u):
    z = ma.load(sp, u)
    meta = changed()[st.key(sp, u)]
    if not meta["ms"]:
        return z, z, meta
    p = upstream.path(sp, u)
    if fingerprint(p) != meta["file"]:
        raise ValueError("New controls changed")
    return z, ma.decode(p), meta


def locked(x, z):
    """R5.2 reading x at timing z. Never interpolate across a new V/UV boundary."""
    c = x.fields["r52"]
    v = c.voiced
    d = z.data
    if not all(np.array_equal(x.data[k], d[k]) for k in ("grid", "dt", "r52grid")):
        raise ValueError("Text positions changed")
    grid = cadence.grid(d["scale"], d["revoiced"])
    p = grid.astype(int)
    q = np.minimum(len(v) - 1, p + 1)
    g = np.where(v[p] != v[q], np.floor(grid + 0.5), grid)
    if np.any(np.diff(g) < 0) or not np.array_equal(
        np.searchsorted(g, d["r52grid"] - 0.5), d["spans"]
    ):
        raise ValueError("Crossed a boundary")
    with patch.object(recital, "clock", return_value=d["scale"]), patch.object(
        cadence, "grid", return_value=g
    ):
        a = mixture.setup(c, int(d["seed"]), z.words, d["legacy"])
        r = flow.voice(a, "moving")
    return pf.time(r, d["spans"])


def measure(t, k, y, hz):
    v = t.src.control
    d = meters.measure(t, y, k, hz)
    a, b = t.spans[k, 1:]
    ix = np.flatnonzero(v.voiced[a:b]) + a
    return [
        d["detected_ms"],
        5.0 * len(ix) * d["accurate"],
        d["voiced_ms"],
        float(v.f0_hz[ix].sum() / 200),
        d["end_db"],
        d["correlation"],
        d["arc"],
        d["motion"],
    ]


def test(s, u):
    z, x, meta = pair(s, u)
    k = ma.CASES[u]["index"]
    endpoints = {"00": ma.info()[st.key(s, u)]["pcm"], "11": meta["pcm"]["moving"]}
    pcm = {}
    items = {}
    spans = {}
    for mode in ARMS:
        if x is z and mode != "00":
            items[mode] = items["00"]
            spans[mode] = spans["00"]
            pcm[mode] = pcm["00"]
            continue
        t = locked((z, x)[int(mode[0])], (z, x)[int(mode[1])])
        h = []
        data = []
        for offset in OFFSETS:
            r = replace(t.src, seed=t.src.seed + offset)
            y = ex.render(r)
            h.append(pcm_hash(y))
            data.append(measure(t, k, y, float(z.data["center"])))
        if mode in endpoints and h[0] != endpoints[mode]:
            raise ValueError("Endpoint mismatch")
        pcm[mode] = h
        items[mode] = data
        spans[mode] = t.spans[k].tolist()
    return dict(pcm=pcm, items=items, spans=spans, touched=bool(meta["ms"]), end=meta["end"])


def summarize(g):
    use = [z for z in g if z["touched"]]
    d = np.asarray([[r["items"][a] for a in ARMS] for r in use])
    scores = {}
    for j, k in enumerate(FIELDS):
        tests = {}
        b, v, c, both = d[:, :, :, j].transpose(1, 0, 2)
        for name, t in dict(
            fixed=v - b,
            clock=c - b,
            all=both - b,
            gate=0.5 * (v - b + both - c),
            time=0.5 * (c - b + both - v),
            interaction=both - v - c + b,
        ).items():
            per = t.mean(0)
            tests[name] = dict(
                original=float(per[0]),
                mean=float(t.mean()),
                across=per.tolist(),
                seed_positive=int((per > 0).sum()),
                case_positive=int((t.mean(1) > 0).sum()),
                within_sd=float(t.std(1).mean()),
            )
        scores[k] = dict(mean=d[:, :, :, j].mean((0, 2)).tolist(), effects=tests)
    return dict(n=len(g), touched=len(use), scores=scores)


def summary(rows):
    layout = dict(
        cards=[r for r in rows if r["uid"].startswith("t_0_")],
        end=[r for r in rows if r["end"] and not r["uid"].startswith("t_0_")],
        mid=[r for r in rows if not r["end"]],
    )
    return dict(
        offsets=OFFSETS,
        arms=ARMS,
        fields=FIELDS,
        groups={k: summarize(g) for k, g in layout.items()},
    )


def show(q):
    for k, v in q["groups"].items():
        print(k, v["touched"])
        for j in ("detected", "accurate", "voiced"):
            print(j, [(a, round(row["mean"], 2)) for a, row in v["scores"][j]["effects"].items()])


if __name__ == "__main__":
    panel.main(NAME, tag, CASES, test, summary, show)
