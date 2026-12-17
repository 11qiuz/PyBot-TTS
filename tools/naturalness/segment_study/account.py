"""W74c. Which changes remove pitch evidence and ian versus ie cues?"""

from __future__ import annotations
from math import comb

import numpy as np
from ..c0_dynamics.corpus import read
from ..source_study import ear
from ..articulation_study import invariance, validation
from . import study as st, panel, material as ma, exchange as ex, meters

NAME = "account"
DEPS = (*ma.DEPS, "panel", "exchange", "meters", NAME)
CASES = tuple((s, f"t_{j}_{i}") for s in st.SP for j in range(8) for i in range(4))
INDEX = st.DOCS / (NAME + ".json")
DELTA = ("path", "pole", "motion", "arc", "grid")
METRICS = (
    "duration_ms",
    "voiced_ms",
    "active_ms",
    "pitch",
    "slope",
    "periodic",
    "accurate",
    "correlation",
    "end_correlation",
    "ratio",
    "rime_db",
    "end_db",
    "contrast_db",
    "center_ms",
    *DELTA,
)


def tag(record=False):
    if ma.tag() != read(ma.INDEX)["version"]:
        raise ValueError("Changed inputs")
    return st.lock(NAME, DEPS, record, (ma.INDEX, invariance.INDEX, validation.INDEX, ear.LIB))


def test(sp, u):
    x = ma.load(sp, u)
    ref = ma.info()[st.key(sp, u)]
    k = ref["index"]
    out, pcm = {}, {}
    if ref["group"] != "old" or ref["tone"] != 1:
        raise ValueError("Wrong reading")
    cache = {}
    for clock in (0, 1):
        p = ex.pair(x, sp, clock)
        for a in ex.ALL:
            if int(a[0]) != clock:
                continue
            if sp != "welt" and clock:
                # No clock transformation is used for either local client.
                # Verify the second model at fixed time before reusing readings.
                if a == ex.NEW:
                    y = ex.render(p.new, 1)
                    ex.check(y, a, ref)
                pcm[a] = pcm["0" + a[1:]]
                out[a] = out["0" + a[1:]]
                continue
            if not sp == "welt" and a[1] == "1":
                if not np.array_equal(p.old.control.f0_hz, p.new.control.f0_hz):
                    raise ValueError("Unexpected female retuning")
                pcm[a] = pcm["00" + a[2:]]
                out[a] = out["00" + a[2:]]
                continue
            t = p.item(a)
            y = ex.render(t.src, int(a[-1]))
            h = ex.check(y, a, ref)
            if h not in cache:
                cache[h] = meters.measure(t, y, k, float(x.data["center"]))
            pcm[a] = h
            out[a] = cache[h]
    if pcm[ex.NEW] != ref["pcm"] or pcm[ex.OLD] != ref["r52"]:
        raise ValueError("Changed reference")
    return dict(
        pcm=pcm, items=out, carrier=ref["carrier"], letter=ref["letter"], unique=len(cache)
    )


def attribution(values):
    """Average a factor's effect over all insertion orders. Tensor axes precede the metrics."""
    x = np.asarray(values, float)
    if x.shape[0] != len(ex.ALL):
        raise ValueError("Incomplete grid")
    parts = []
    d = len(ex.AXES)
    for j in range(d):
        step = 1 << (d - 1 - j)
        part = sum(
            (x[i + step] - x[i]) / (d * comb(d - 1, a.count("1")))
            for i, a in enumerate(ex.ALL)
            if a[j] == "0"
        )
        parts.append(part)
    y = np.stack(parts)
    np.testing.assert_allclose(y.sum(axis=0), x[-1] - x[0], rtol=1e-8, atol=1e-8)
    return y


def parts(table):
    if len(table) % 4:
        raise ValueError("Unmatched")
    group = np.asarray(table, float).reshape(-1, 4, len(ex.ALL), len(METRICS))
    first = group.mean(axis=1)
    for key in DELTA:
        j = METRICS.index(key)
        first[:, :, j] = 0.5 * (
            group[:, 0, :, j] + group[:, 2, :, j] - group[:, 1, :, j] - group[:, 3, :, j]
        )
    return first


def analyze(group, selected):
    sample = group[list(selected)]
    primary = sample.mean(0)
    effects = attribution(primary)
    alt = np.stack([attribution(g) for g in sample])
    ids = [ex.ALL.index(x) for x in (ex.OLD, ex.CLEAR, ex.FAST, ex.NEW)]
    inter = primary[ids[0]] + primary[ids[3]] - primary[ids[1]] - primary[ids[2]]
    return dict(
        carriers=list(selected),
        group={
            k: dict(
                cells={a: float(primary[i, j]) for i, a in enumerate(ex.ALL)},
                interaction=float(inter[j]),
                contribution=dict(zip(ex.AXES, effects[:, j].tolist(), strict=True)),
                signs=np.sum(alt[:, :, j] < -1e-8, axis=0).tolist(),
            )
            for j, k in enumerate(METRICS)
        },
    )


def summary(rows):
    results = {}
    for sp in st.SP:
        chosen = [r for r in rows if r["sp"] == sp]
        if [r["uid"] for r in chosen] != [u for s, u in CASES if s == sp]:
            raise ValueError("Changed order")
        table = [[[r["items"][a][k] for k in METRICS] for a in ex.ALL] for r in chosen]
        g = parts(table)
        results[sp] = {
            label: analyze(g, indices)
            for label, indices in (
                ("cards", (0,)),
                ("others", range(1, 8)),
                ("end", (1, 5, 7)),
                ("mid", (2, 3, 4, 6)),
            )
        }
    return dict(groups=results, rendered=sum(r["unique"] for r in rows))


def show(q):
    print(q["rendered"])
    d = q["groups"]["welt"]["others"]["group"]
    for k in ("accurate", "correlation", "rime_db", "motion", "arc"):
        print(
            k,
            np.round([d[k]["cells"][a] for a in ex.CROSS], 3),
            np.round(list(d[k]["contribution"].values()), 3),
        )


if __name__ == "__main__":
    panel.main(NAME, tag, CASES, test, summary, show)
