"""W78c. Separate closure, analytic jet and an alternate synthesized release spectrum."""

from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..harmonic_study import examples as ex, mixture as m
from . import study as st, spread, material as ma, panel, edge, burst, meters

NAME = "contact"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*edge.DEPS, *spread.DEPS, "burst", NAME)
ARMS = ("moving", "closure", "jet", "joint", "dull", "other")
FIELDS = ("closure", "strike", "rise", "sharp", "place", "syllable_db", "duration")
GROUPS = {**spread.CARRIERS, "extra": [9, 10, 11]}
SETS = tuple(f"{w}_{i}" for w in ("word", "pause", "line") for i in (2, 3))
CASES = tuple(
    (s, u)
    for s in st.SP
    for u in (*[spread.code(j, i) for j in range(9) for i in (2, 3, 5)], *SETS)
)


def tag(record=False):
    if edge.tag() != read(edge.INDEX)["version"] or spread.tag() != read(spread.INDEX)["version"]:
        raise ValueError("Prior changed")
    return st.lock(NAME, DEPS, record, (edge.INDEX, ma.INDEX, spread.INDEX, spread.low.INDEX))


@lru_cache(maxsize=9)
def alternate(sp, final):
    # A diagnostic direction from another synthetic control, never a waveform.
    s = ma.load(sp, "solo_2" if final == "ian" else "solo_3").current.item
    a, b, _ = s.spans[0]
    q = s.src.magnitude_n[a:b]
    row = int(np.argmax(np.mean(q[:, 110:325] ** 2, axis=1)))
    return gaussian_filter1d(q[row], 2.2)


def variants(t, k, sp, rime):
    yield "moving", t, []
    for name, opts in (
        ("closure", dict(jet=0.0)),
        ("jet", dict(seal=0.0)),
        ("joint", {}),
        ("dull", dict(spectrum=burst.shape(burst.DULL))),
        ("other", dict(spectrum=alternate(sp, rime))),
    ):
        out, info = burst.articulate(t, [k], **opts)
        yield name, out, info


def verify(t, new, ids):
    a, b = t.src, new.src
    if not (
        a.control is b.control and a.seed == b.seed and t.spans is new.spans and t.pos is new.pos
    ):
        raise ValueError("Control or clock changed")
    keep = np.ones(len(a.control.voiced), bool)
    for k in ids:
        left, right = t.spans[k, :2]
        keep[left:right] = False
    for field in ("magnitude_h", "magnitude_n"):
        if not np.array_equal(getattr(a, field)[keep], getattr(b, field)[keep]):
            raise ValueError("Nonlocal edge")


def measure(y, span):
    a, b, e = map(int, span)
    w = edge.observe(y, span)[1]
    return dict(
        zip(edge.BOOST, w.tolist()),
        syllable_db=float(
            meters.db(np.mean(y[a * meters.HOP : e * meters.HOP].astype(float) ** 2))
        ),
        duration=(b - a) * 5,
    )


def test(sp, u):
    z, r = spread.take(sp, u)
    k = r["index"]
    t = z.current.item
    word = z.words[k]
    a, b, e = map(int, t.spans[k])
    if word["onset"] != "d" or r["actual"] != r["expected"]:
        raise ValueError("Unexpected onset")
    status = burst.status(m.power(t.src), a, b, e)
    pcm, rows = {}, {}
    for arm, item, info in variants(t, k, sp, word["rime"]):
        verify(t, item, [k])
        if arm != "moving" and not info:
            if item is not t:
                raise ValueError("Silent intervention")
            pcm[arm] = pcm["moving"]
            rows[arm] = rows["moving"]
        else:
            y = ex.render(item.src)
            pcm[arm] = pcm_hash(y)
            rows[arm] = measure(y, item.spans[k])
        if arm == "moving" and pcm[arm] != r["pcm"]:
            raise ValueError("Baseline")
    i, j = z.data["grid"][k, :2]
    group = int(u.split("_")[1]) if u.startswith(("t_", "low_")) else 8
    if u in SETS:
        group = 9 + SETS.index(u) // 2
    return dict(
        pcm=pcm,
        rows=rows,
        arm=word["rime"],
        group=group,
        open=bool(status and status[2] > 0),
        donor=r["head"],
        voiced=float(np.mean(z.fields["native"].voiced[i:j])),
        status=status,
        changed=pcm["joint"] != pcm["moving"],
    )


def subset(x):
    if not x:
        return dict(n=0)
    stats = {}
    for name in ARMS:
        v = np.array([[r["rows"][name][k] for k in FIELDS] for r in x])
        stats[name] = dict(zip(FIELDS, v.mean(0).tolist()))
    return dict(
        n=len(x),
        distinct=len({r["donor"] for r in x}),
        full=sum(r["voiced"] == 1 for r in x),
        changed=sum(r["changed"] for r in x),
        mean=stats,
    )


def summary(rows):
    if any(r["open"] != r["changed"] for r in rows):
        raise ValueError("Failed selective application")
    groups = {}
    for s in st.SP:
        by = {}
        for label, ids in GROUPS.items():
            v = [r for r in rows if r["sp"] == s and r["group"] in ids]
            by[label] = {k: subset([r for r in v if r["arm"] == k]) for k in ("i", "ie", "ian")}
            by[label].update(
                active=subset([r for r in v if r["open"]]),
                inactive=subset([r for r in v if not r["open"]]),
            )
        groups[s] = by
    return dict(
        groups=groups,
        total=subset(rows),
        active=[st.key(r["sp"], r["uid"]) for r in rows if r["open"]],
    )


def show(q):
    print(q["total"]["n"], q["total"]["changed"])
    for sp, g in q["groups"].items():
        a = g["other"]["active"]
        print(sp, a["n"])
        if a["n"]:
            for k, v in a["mean"].items():
                print(k, np.round(list(v.values())[:4], 2))


if __name__ == "__main__":
    panel.main(NAME, tag, CASES, test, summary, show)
