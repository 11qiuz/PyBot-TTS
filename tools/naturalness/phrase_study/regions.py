"""Re-audit W67a by intended state and by largest effective weight."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read
from ..source_study import ear
from . import actor, drama as d, panel, probe, states, study as st

NAME = "regions"
MODULES = (*d.MODULES, NAME)
LABELS = {
    "cry": ("cry", "choked", "restrained"),
    "hold": ("suppressed",),
    "angry": ("angry",),
    "shout": ("shout", "loud"),
}
ARMS = ("off", "pitch", "colour", "level", "light", "bounded")
METHODS = ("prior", "intended", "largest")
RECORD = st.DOCS / "drama.json"


def tag(record=False):
    d.tag()
    return st.lock(NAME, MODULES, record, (RECORD, ear.LIB))


def label(b, mark, method):
    if b.truncate:
        return ""
    if method == "intended":
        tags = set(mark.direction.styles)
        return next((k for k, v in LABELS.items() if tags.intersection(v)), "")
    weights = {k: sum(map(b.weight, v)) for k, v in LABELS.items()}
    if method == "prior":
        return next((k for k, w in weights.items() if w > 0.0), "")
    if method == "largest":
        k = max(weights, key=weights.get)
        return k if weights[k] > 0.01 else ""
    raise ValueError("Unknown grouping")


def groups(s, t, ref, method):
    a = np.full(len(ref.voice), "", dtype="U10")
    flags = []
    for (_, u, w), b, m in zip(t.item.spans, s.score.beats, s.parsed.marks, strict=True):
        k = label(b, m, method)
        a[u:w] = k
        flags.append(k)
    v = ref.voice & (ref.level > -23.0)
    return {k: v & (a == k) for k in LABELS if np.sum(v & (a == k)) >= 7}, flags


def compare(sp, uid):
    a, s, t = d.prepare(sp, uid)
    c = a.plan.control
    hz = np.median(c.f0_hz[c.voiced])
    targets = read(RECORD)["pcm"][st.key(sp, uid)]
    scores, pcm = {}, {}
    for k in ARMS:
        mode, level = d.ARMS[k]
        q, _ = states.apply(a, s, t, level, component=mode)
        y, z = actor.emit(s, q, True)
        pcm[k] = pcm_hash(z.y)
        if pcm[k] != targets[k]:
            raise ValueError("W67a audio changed")
        x = ear.detect(y, q.item, a.words, hz)
        h = probe.hnr(q.item.src)
        if k == "off":
            ref = replace(x)
            old = h
            where = {m: groups(s, t, ref, m) for m in METHODS}
            check = d.locations(s, t, ref)
            if where["prior"][0].keys() != check.keys() or not all(
                np.array_equal(values, where["prior"][0][key]) for key, values in check.items()
            ):
                raise ValueError("W67a grouping changed")
        scores[k] = {
            m: {str(g): d.region(x, ref, h, old, v) for g, v in where[m][0].items()}
            for m in METHODS
        }
    return dict(pcm=pcm, labels={k: r[1] for k, r in where.items()}, scores=scores)


def summarize(rows, arm, method):
    out = {}
    for k in LABELS:
        tab = [q["scores"][arm][method][k] for q in rows if k in q["scores"][arm][method]]
        result = {}
        for var in tab[0]:
            p = [z[var] for z in tab if z[var] is not None]
            result[var] = dict(n=len(p), mean=float(np.mean(p)), negative=sum(t < 0 for t in p))
        out[k] = result
    return out


def summary(rows):
    stats = {m: {k: summarize(rows, k, m) for k in ARMS} for m in METHODS}
    old = read(RECORD)["statistics"]["all"]
    for k in ARMS:
        for name, entry in stats["prior"][k].items():
            if any(
                abs(f["mean"] - old[k]["region"][name][metric]) > 1.0e-9
                for metric, f in entry.items()
            ):
                raise ValueError("W67a values changed")
    diffs = {
        m: sum(
            x != y
            for r in rows
            for x, y in zip(r["labels"][m], r["labels"]["intended"], strict=True)
        )
        for m in METHODS
    }
    return dict(
        stats=stats, differences=diffs, units=sum(len(r["labels"]["intended"]) for r in rows)
    )


def show(q):
    print(q["differences"], q["units"])
    for m, v in q["stats"].items():
        for name, tab in v["bounded"].items():
            print(
                m,
                name,
                tab["delta"]["n"],
                *[round(tab[k]["mean"], 3) for k in ("delta", "high", "level")],
            )


if __name__ == "__main__":
    panel.main(NAME, tag, d.CASES, compare, summary, show)
