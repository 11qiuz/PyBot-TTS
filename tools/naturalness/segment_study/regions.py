"""W76f. Cross the two spectral regions with the excitation F0 before conditioning."""

from __future__ import annotations
import itertools
import numpy as np
from ..articulation_study import axis
from ..c0_dynamics.control import split
from ..c0_dynamics.excitation import HZ
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.render import speech
from . import study as st, spread, panel

NAME = "regions"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*spread.DEPS, NAME)
AXES = ("low", "high", "pitch")
ARMS = tuple("".join(p) for p in itertools.product("01", repeat=3))
LOW = 0.5 + 0.5 * np.cos(np.pi * np.clip((HZ - 850.0) / 450.0, 0, 1))
IE = ("ie_path", "ie_middle", "ie_late", "ie_pole", "ie_open", "middle", "peak", "lead")
IAN = ("motion", "arc", "path", "pole")


def tag(record=False):
    if spread.tag() != read(spread.INDEX)["version"]:
        raise ValueError("Prior changed")
    return st.lock(
        NAME,
        DEPS,
        record,
        (spread.INDEX, spread.vowel.INDEX, axis.trace.validation.INDEX, axis.invariance.INDEX),
    )


def views(z):
    a = z.fields["native"]
    c = z.fields["aligned"]
    v = c.voiced
    if not np.array_equal(v, a.voiced):
        raise ValueError("Changed articulation")
    lv = split(c.log_env[v])[0]
    raw = a.log_env[v]
    other = axis.warp(a, axis.center(c))[v]
    for key in ARMS:
        lo, hi, pitch = map(int, key)
        weight = lo * LOW + hi * (1.0 - LOW)
        x = raw * (1.0 - weight) + weight * other
        b = c.copy()
        b.log_env[v] = split(x)[1] + lv[:, None]
        if not pitch:
            b.f0_hz[:] = a.f0_hz
        if not np.allclose(split(b.log_env[v])[0], lv, rtol=0, atol=1e-9):
            raise ValueError("Level changed")
        yield key, b
    yield "aligned", c


def test(sp, u):
    z, r = spread.take(sp, u)
    skip = bool(r.get("overlap") or r["expected"] != r["actual"] or r["tone"] != 1)
    if skip:
        return dict(skip=True, pcm={}, rows={})
    rows, pcm = {}, {}
    span = z.data["grid"][r["index"]]
    for name, c in views(z):
        y = speech(c, r["seed"])
        pcm[name] = pcm_hash(y)
        rows[name] = {**spread.inspect(y, c, span), **axis.measure(y, span)}
    old = read(st.CACHE / spread.NAME / (st.key(sp, u) + ".json"))
    if old["pcm"]["aligned"] != pcm["aligned"]:
        raise ValueError("Reproduction mismatch")
    return dict(skip=False, pcm=pcm, rows=rows)


def effects(x):
    # One sample, eight cells and the observed endpoint, several metrics.
    q = []
    for h in (4, 2, 1):
        y = sum(
            (x[i + h] - x[i]) * (1 / 6 if i.bit_count() == 1 else 1 / 3)
            for i in range(8)
            if not (i & h)
        )
        q.append(y)
    q = np.stack(q)
    np.testing.assert_allclose(q.sum(0), x[7] - x[0], atol=1e-8)
    return q


def compare(d, keys, left, right, names):
    items = []
    for j in keys:
        a, b = (d[spread.code(j, k)] for k in (left, right))
        if a["skip"] or b["skip"]:
            continue
        items.append(
            [[a["rows"][arm][k] - b["rows"][arm][k] for k in names] for arm in (*ARMS, "aligned")]
        )
    x = np.asarray(items)
    at = np.stack([effects(z) for z in x])
    q = x.mean(0)
    return dict(
        n=len(x),
        metrics={
            k: dict(
                cells=dict(zip((*ARMS, "aligned"), q[:, i].tolist())),
                change=dict(zip(AXES, at[:, :, i].mean(0).tolist())),
                negative=dict(zip(AXES, (at[:, :, i] < 0).sum(0).tolist())),
                low_pitch=float((q[7, i] - q[3, i]) - (q[6, i] - q[2, i])),
                high_pitch=float((q[7, i] - q[5, i]) - (q[6, i] - q[4, i])),
                finish=float(q[8, i] - q[7, i]),
            )
            for i, k in enumerate(names)
        },
    )


def summary(rows):
    groups = {}
    for sp in st.SP:
        d = {r["uid"]: r for r in rows if r["sp"] == sp}
        groups[sp] = {
            name: {
                letter: dict(
                    ie=compare(d, keys, 2 * i + 1, 4 + i, IE),
                    ian=compare(d, keys, 2 * i, 2 * i + 1, IAN),
                )
                for i, letter in enumerate(("t", "d"))
            }
            for name, keys in spread.CARRIERS.items()
        }
    return dict(groups=groups)


def show(q):
    for sp in st.SP:
        for letter, p in q["groups"][sp]["other"].items():
            print(
                sp,
                letter,
                *(
                    np.round(list(p[n]["metrics"][k]["change"].values()), 2)
                    for n, k in (("ie", "ie_path"), ("ian", "motion"), ("ian", "arc"))
                ),
            )


if __name__ == "__main__":
    panel.main(NAME, tag, spread.CASES, test, summary, show)
