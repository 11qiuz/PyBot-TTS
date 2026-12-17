"""W79a. Frozen interventions, with explicit longer diagnostic separate from same-clock tests."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from ..articulation_study import axis
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..harmonic_study import examples as ex
from . import (
    study as st,
    panel,
    material as ma,
    meters,
    contact,
    location,
    edge,
    vowel,
    last,
    support,
    diction as dc,
)

NAME = "frozen"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*location.DEPS, *contact.DEPS, *last.DEPS, NAME, "diction")
BASIC = dc.Options(motion=1.0, aspiration=0.64, stop=1.0)
CORE = replace(BASIC, support=1.0)
READ = replace(CORE, first=0.62)
ARMS = {
    "moving": dc.Options(),
    "joint": dc.Options(motion=1.0, aspiration=1.0),
    "basic": BASIC,
    "core": CORE,
    "read": READ,
    "long": READ,
}
FIELDS = (
    "duration_ms",
    "voiced_ms",
    "correlation",
    "accurate",
    "rime_db",
    "pitch",
    "slope",
    "motion",
    "arc",
    "path",
    "pole",
    "ie_path",
    "closure",
    "strike",
    "rise",
    "sharp",
)
SCORES = ("motion", "arc", "path", "pole")
CASES = tuple((s, u) for s in st.SP for u in ma.HELDOUT)


def tag(record=False):
    if any(x.tag() != read(x.INDEX)["version"] for x in (location, contact, last)):
        raise ValueError("Previous panel changed")
    return st.lock(
        NAME,
        DEPS,
        record,
        (
            ma.INDEX,
            last.INDEX,
            location.INDEX,
            contact.INDEX,
            edge.INDEX,
            vowel.INDEX,
            axis.trace.validation.INDEX,
            axis.invariance.INDEX,
            support.seq.account.ear.LIB,
        ),
    )


def intervention(v, k, cost, arm):
    t = v.item
    q, info = dc.perform(t, v.words, [k], ARMS[arm], center=v.hz, delta=v.motion, cost=cost)
    s = q.src
    a, b, e = map(int, t.spans[k])
    outside = np.ones(len(s.control.voiced), bool)
    outside[a:e] = False
    if not np.array_equal(s.control.voiced, t.src.control.voiced) or not np.array_equal(
        s.control.f0_hz[outside], t.src.control.f0_hz[outside]
    ):
        raise ValueError("Nonlocal pitch")
    if not ARMS[arm].first and not np.array_equal(s.control.f0_hz, t.src.control.f0_hz):
        raise ValueError("Unauthorized pitch")
    for field in ("magnitude_h", "magnitude_n"):
        if not np.array_equal(getattr(s, field)[outside], getattr(t.src, field)[outside]):
            raise ValueError("Out of bounds")
    if arm == "long":
        n = int(s.control.voiced[b:e].sum())
        q = last.voiced(q, k, round(1.36 * n))
    return q, info


def variants(sp, u, arms=ARMS):
    z = ma.load(sp, u)
    r = ma.CASES[u]
    v = z.current
    k = r["index"]
    if v.words[k]["pinyin"] != r["expected"] or v.words[k]["tone"] != 1:
        raise ValueError("Unexpected target")
    cost = support.cost(z) if sp == "welt" else None
    for arm in arms:
        q, info = intervention(v, k, cost, arm)
        yield arm, q, info, v.hz


def test(sp, u):
    r = ma.info()[st.key(sp, u)]
    k = r["index"]
    pcm, rows, detail = {}, {}, {}
    for arm, q, info, hz in variants(sp, u):
        y = ex.render(q.src)
        pcm[arm] = pcm_hash(y)
        if arm == "moving" and pcm[arm] != r["pcm"]:
            raise ValueError("Baseline mismatch")
        raw = meters.measure(q, y, k, hz)
        raw.update(contact.measure(y, q.spans[k]))
        raw.update(vowel.measure(y, q.spans[k]))
        rows[arm] = {x: raw[x] for x in FIELDS}
        detail[arm] = info
    return dict(pcm=pcm, rows=rows, details=detail, head=r["head"], tail=r["tail"])


def summarize(rows, keys, other):
    groups = []
    for j in keys:
        batch = [rows[f"hold_{j}_{i}"] for i in range(4)]
        groups.append(batch)
    n = len(groups)
    seen = [(w["head"], w["tail"]) in other for g in groups for w in g]
    table = {}
    base = np.array(
        [[[r["rows"][a][x] for x in FIELDS] for g in groups for r in g] for a in ARMS]
    )
    for x in SCORES:
        p = FIELDS.index(x)
        base[:, :, p] = np.repeat(base[:, ::2, p] - base[:, 1::2, p], 2, axis=1)
    for i, a in enumerate(ARMS):
        matrix = base[i].reshape(n, 4, -1)
        table[a] = dict(
            mean=dict(zip(FIELDS, base[i].mean(0).tolist())),
            changed=sum(r["pcm"][a] != r["pcm"]["moving"] for g in groups for r in g),
            release=sum(bool(r["details"][a]["closure"]) for g in groups for r in g),
            raised=sum(bool(r["details"][a]["lift"]) for g in groups for r in g),
            pairs={x: matrix[:, ::2, FIELDS.index(x)].tolist() for x in SCORES},
        )
    return dict(n=n, shared=sum(seen), arms=table)


def summary(rows):
    result = {}
    for sp in st.SP:
        d = {r["uid"]: r for r in rows if r["sp"] == sp}
        prior = {
            (r["head"], r["tail"])
            for k, r in ma.info().items()
            if k.startswith(sp + "_") and r["group"] != "hold"
        }
        panels = {"all": list(range(4)), "end": [2], "mid": [0, 1, 3]}
        result[sp] = {key: summarize(d, v, prior) for key, v in panels.items()}
    goals = {}
    for s, g in result.items():
        q = g["all"]["arms"]
        tests = {}
        for k in ("motion", "arc"):
            v, w = [np.asarray(q[a]["pairs"][k]) for a in ("moving", "core")]
            tests[k] = dict(
                gain=float(np.mean(w - v)),
                positive=int(np.sum(w > v)),
                ordered=int(np.sum(w > 0)),
            )
        for k in ("rime_db", "correlation", "accurate"):
            tests[k] = float(q["core"]["mean"][k] - q["basic"]["mean"][k])
        goals[s] = tests
    return dict(groups=result, checks=goals)


def show(q):
    for s, g in q["checks"].items():
        print(s, g)


if __name__ == "__main__":
    panel.main(NAME, tag, CASES, test, summary, show)
