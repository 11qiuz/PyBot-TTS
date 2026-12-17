"""W72b. Paired, identical carriers and local changes only."""

from __future__ import annotations
from functools import lru_cache
import numpy as np
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..harmonic_study import examples as ex
from . import study as st, axis, cards, clocks, panel, spell

NAME = "contrast"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*axis.DEPS, *cards.DEPS, "spell", NAME)
CASES = tuple((s, u) for s in st.SP for u, d in cards.CASES.items() if d["family"] != "scene")
ARMS = ("base", "free", "follow", "retrace", "release", "joint")


@lru_cache(maxsize=1)
def prior():
    return read(cards.INDEX)


def tag(record=False):
    if cards.tag() != prior()["version"] or axis.tag() != read(axis.INDEX)["version"]:
        raise ValueError("Prior drift")
    return st.lock(
        NAME,
        DEPS,
        record,
        (cards.INDEX, axis.INDEX, axis.invariance.INDEX, axis.trace.validation.INDEX),
    )


def edit(t, ids, label):
    if label not in ARMS:
        raise ValueError("Unknown control")
    return spell.edit(
        t.item,
        t.words,
        t.motion,
        ids,
        motion={"joint": "follow", "release": "base"}.get(label, label),
        release=float(label in ("release", "joint")),
    )


def test(sp, uid):
    q = prior()["cases"][st.key(sp, uid)]
    t = cards.load(sp, uid)
    k = q["index"]
    good = q["actual"] == q["expected"]
    pcm, detail = {}, {}
    for key in ARMS:
        if q["onset"] != "t" and key in ("release", "joint"):
            m = "base" if key == "release" else "follow"
            pcm[key], detail[key] = pcm[m], detail[m]
            continue
        z, used, air = edit(t, [k], key)
        if (
            len(z.pos) != len(t.item.pos)
            or not np.array_equal(z.spans, t.item.spans)
            or not np.array_equal(z.src.control.f0_hz, t.item.src.control.f0_hz)
        ):
            raise ValueError("Lost locked clock")
        y = ex.render(z.src)
        pcm[key] = pcm_hash(y)
        if key == "base" and pcm[key] != q["pcm"]:
            raise ValueError("Reproduction failed")
        score = axis.measure(y, z.spans[k]) if good else {}
        note = clocks.aspiration(y, z, k) if q["family"] == "t" else {}
        detail[key] = dict(score=score, used=bool(used), changes=air, **note)
    return dict(pcm=pcm, correct=good, letter=q["letter"], variants=detail)


def stats(x):
    v = np.array(x)
    if v.ndim != 1 or not len(v):
        raise ValueError("No contrasts")
    return dict(
        n=len(v),
        mean=float(v.mean()),
        median=float(np.median(v)),
        positive=int((v > 0).sum()),
        values=v.tolist(),
    )


def matched(keys, group, onsets=False):
    pairs = []
    for u in keys:
        family, j, i = u.split("_")
        if family != group:
            continue
        if onsets:
            if int(i) > 1:
                continue
            v = f"t_{j}_{int(i)+2}"
        else:
            if int(i) % 2:
                continue
            v = f"{family}_{j}_{int(i)+1}"
        if keys[u]["correct"] and keys[v]["correct"]:
            pairs.append((u, v))
    return pairs


def contrast(keys, group):
    pairs = matched(keys, group)
    out = {}
    for arm in ARMS:
        q = {}
        for k in axis.MODES:
            vals = np.array(
                [[keys[u]["variants"][arm]["score"][k] for u in pair] for pair in pairs]
            )
            q[k] = dict(**stats(vals[:, 0] - vals[:, 1]), means=vals.mean(axis=0).tolist())
        out[arm] = q
    return dict(pairs=pairs, metrics=out)


def stops(keys):
    pairs = matched(keys, "t", True)
    out = {}
    for arm in ARMS:
        q = {}
        for k in ("air", "check"):
            vals = np.array(
                [[keys[u]["variants"][arm][k]["delay"] for u in pair] for pair in pairs]
            )
            q[k] = dict(**stats(vals[:, 0] - vals[:, 1]), means=vals.mean(axis=0).tolist())
        out[arm] = q
    return dict(pairs=pairs, metrics=out)


def summary(rows):
    out = {}
    for s in st.SP:
        keys = {r["uid"]: r for r in rows if r["sp"] == s}
        out[s] = dict(
            t=contrast(keys, "t"),
            other=contrast(keys, "x"),
            stops=stops(keys),
            changed=sum(bool(r["variants"]["joint"]["changes"]) for r in keys.values()),
        )
    return dict(groups=out)


def show(q):
    for s, g in q["groups"].items():
        for k in ("t", "other", "stops"):
            print(
                s,
                k,
                [
                    (m, round(z["air" if k == "stops" else "arc"]["mean"], 2))
                    for m, z in g[k]["metrics"].items()
                ],
            )


if __name__ == "__main__":
    panel.main(NAME, tag, CASES, test, summary, show)
