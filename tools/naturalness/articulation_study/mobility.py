"""W71c. Dynamic spectrum interventions, holding word clocks and speaker constant."""

from __future__ import annotations
import numpy as np
from ..c0_dynamics.control import DB, HOP
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read, fingerprint
from ..harmonic_study import examples as ex
from . import panel, study as st, axis, bend, clocks, capture, mapping

NAME = "movement"
FIRST = st.DOCS / "mobility.json"
LOCK = st.DOCS / "mobility-lock.json"
FROZEN = st.DOCS / "mobility-frozen.py.txt"
INDEX = st.DOCS / (NAME + ".json")
ARMS = ("base", *bend.KINDS)
DEPS = (*axis.DEPS, "bend", "mobility")


def tag(record=False):
    if axis.tag() != read(axis.INDEX)["version"]:
        raise ValueError("Axis changed")
    return st.lock(
        NAME,
        DEPS,
        record,
        (
            *mapping.inputs(),
            axis.INDEX,
            capture.INDEX,
            axis.invariance.INDEX,
            FIRST,
            LOCK,
            FROZEN,
        ),
    )


def materials(sp, uid):
    a, t = mapping.generate(sp, uid, False)
    c, _, _, _ = mapping.base(sp, uid)
    raw, d = capture.load(sp, uid)
    p = bend.project(d["dt"], c.voiced, a.stage.scale if sp == "welt" else None)
    delta = bend.coordinates(raw["native"], axis.center(raw["aligned"]), p, t)
    return a, t, delta


def edit(t, ids, delta, label):
    if label == "base":
        return t, dict(used=[], db=0.0)
    field, used = bend.shape(t, ids, delta, label)
    z = bend.apply(t, field)
    return z, dict(used=used, db=float(np.max(abs(field)) / DB))


def test(sp, uid):
    key = st.key(sp, uid)
    original = mapping.prior()["pcm"][key]
    if not original:
        return dict(pcm={}, items=[])
    a, t, delta = materials(sp, uid)
    ids = [i for i, w in enumerate(a.words) if w["rime"] in ("ian", "ie")]
    items = [
        dict(
            index=i, rime=a.words[i]["rime"], name=a.words[i]["hanzi"], scores={}, gain={}, air={}
        )
        for i in ids
    ]
    pcm = {}
    regs = {}
    for label in ARMS:
        updated, regs[label] = edit(t, ids, delta, label)
        y = ex.render(updated.src)
        pcm[label] = pcm_hash(y)
        if len(y) != t.src.control.n_samples or (
            label == "base" and original["moving"] != pcm[label]
        ):
            raise ValueError("Unexpected audio")
        for w in items:
            i = w["index"]
            span = t.spans[i]
            w["scores"][label] = axis.measure(y, span)
            _, left, right = span * HOP
            w["gain"][label] = float(
                10 * np.log10(np.mean(y[left:right].astype(float) ** 2).clip(1.0e-15))
            )
            if (sp, uid) in clocks.SKY and i == clocks.target(a):
                w["air"][label] = clocks.aspiration(y, t, i)["air"]["delay"]
    return dict(pcm=pcm, items=items, regs=regs)


def distribution(d):
    return dict(
        mean=float(d.mean()),
        mae=float(abs(d).mean()),
        max_abs=float(max(abs(d))),
        p95=float(np.percentile(abs(d), 95)),
    )


def summary(rows):
    groups = {}
    for s in st.SP:
        words = [
            w
            for row in rows
            if row["sp"] == s and row["uid"] != clocks.ORIG
            for w in row["items"]
        ]
        by = {}
        for label in ARMS:
            z = axis.metrics([dict(rime=w["rime"], **w["scores"][label]) for w in words])
            gain = distribution(np.array([w["gain"][label] - w["gain"]["base"] for w in words]))
            vot = distribution(
                np.array([w["air"][label] - w["air"]["base"] for w in words if w["air"]])
            )
            by[label] = dict(metrics=z, gain=gain, air=vot)
        groups[s] = by
    old = read(FIRST)
    old_lock = read(LOCK)
    previous = (st.HERE / "mobility.py").relative_to(st.WORKSPACE).as_posix()
    if (
        fingerprint(FROZEN) != old_lock["inputs"][previous]
        or old["version"] != old_lock["sha256"]
    ):
        raise ValueError("Original experiment changed")
    regenerated = {st.key(t["sp"], t["uid"]): t["pcm"] for t in rows}
    if old["groups"] != groups or old["pcm"] != regenerated:
        raise ValueError("Rerun disagrees with original")
    return dict(groups=groups)


def show(q):
    for s, d in q["groups"].items():
        print(
            s,
            [
                (k, *[round(v["metrics"][j]["gap"], 3) for j in ("motion", "arc")])
                for k, v in d.items()
            ],
        )


if __name__ == "__main__":
    panel.main(NAME, tag, clocks.CASES, test, summary, show)
