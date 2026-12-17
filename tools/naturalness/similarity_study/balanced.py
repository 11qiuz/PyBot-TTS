"""Post-hoc check of unequal centroid sizes, with every 1-clip verification set."""

from __future__ import annotations
from itertools import product
from collections import Counter
import numpy as np

from . import study as st, registry as reg, observations as ob, collect, stats


def enumerate_sets(own, others):
    """Each column denotes one clip. A draw holds the same clips for all queries."""
    scores = [np.asarray(o, float) for o in (own, *others)]
    if not others or any(
        a.ndim != 2 or not a.size or len(a) != len(scores[0]) or not np.isfinite(a).all()
        for a in scores
    ):
        raise ValueError("Bad verification matrices")
    combinations = np.array(list(product(*(range(a.shape[1]) for a in scores))))
    v = scores[0][:, combinations[:, 0]]
    best = scores[1][:, combinations[:, 1]]
    for j in range(2, len(scores)):
        np.maximum(best, scores[j][:, combinations[:, j]], out=best)
    margin = v - best
    direct = (margin > 0).mean(axis=0)
    expected = np.zeros_like(scores[0])
    expected[:] = 1.0
    for o in scores[1:]:
        expected *= (scores[0][:, :, None] > o[:, None, :]).mean(axis=-1)
    if abs(direct.mean() - expected.mean()) > 1e-12:
        raise ValueError("Enumeration mismatch")
    return direct, margin.mean(axis=0)


def per_condition(rows, v, lookup, centroids, m):
    sp = rows[0]["sp"]
    q = collect.vectors(rows, v, m)
    candidates = [sp, *(s for s in reg.VOICES if s != sp)]
    scores = {s: q @ np.stack([v[k][m] for k in lookup[s, "prompt"]]).T for s in candidates}
    own = scores[sp]
    single, margin = enumerate_sets(own, [scores[s] for s in candidates[1:]])
    cosine = q @ np.stack([centroids[s, "prompt", m] for s in candidates]).T
    first = cosine[:, 0] - cosine[:, 1:].max(axis=1)
    if not np.allclose(first, [r[m + "_margin"] for r in rows], atol=1.0e-9, rtol=0):
        raise ValueError("Mismatched centroid controls")
    lost = Counter(
        candidates[j]
        for x, j in zip(first, 1 + cosine[:, 1:].argmax(axis=1), strict=True)
        if x <= 0
    )
    pair = {}
    for k, s in enumerate(candidates[1:], 1):
        d = own[:, :, None] - scores[s][:, None, :]
        pair[s] = dict(
            centroid=float((cosine[:, 0] > cosine[:, k]).mean()),
            single=float((d > 0).mean()),
            single_gap=float(d.mean()),
        )
    return (
        dict(
            centroid_margin=float(first.mean()),
            centroid_best=float((first > 0).mean()),
            centroid_misses=dict(lost),
            sets=len(single),
            single_best=stats.stat(single),
            single_margin=stats.stat(margin),
            pairwise=pair,
        ),
        single,
    )


def main():
    q, v, _ = ob.load("main")
    measurements = st.CACHE / "measures/main.json"
    rows = st.read(measurements)["data"]
    if [r["id"] for r in q if r["panel"] != "real"] != [r["id"] for r in rows]:
        raise ValueError("Unexpected corpus")
    lookup, centroids = ob.targets(q, v)
    sizes = {s: len(lookup[s, "prompt"]) for s in reg.VOICES}
    out = {}
    changes = {}
    for s in st.SP:
        prev = {}
        for arm in reg.BASE:
            subset = collect.selected(rows, s, arm)
            if len(subset) != 162:
                raise ValueError("Missing text")
            d = out[s + "." + arm] = {}
            for m in ob.MODELS:
                d[m], vec = per_condition(subset, v, lookup, centroids, m)
                if d[m]["sets"] != int(np.prod(list(sizes.values()))):
                    raise ValueError("Incomplete enrollment sweep")
                if arm == "r52":
                    prev[m] = vec
                if arm == "read":
                    changes.setdefault(s, {})[m] = stats.stat(vec - prev[m])
    obj = dict(
        source=st.sha(measurements),
        code=st.sha(st.HERE / "balanced.py"),
        prompts=sizes,
        groups=out,
        read_minus_r52=changes,
    )
    st.save(ob.DOC / "main-balanced.json", obj)
    print(
        sizes,
        len(out),
        "conditions",
        int(np.prod(list(sizes.values()))),
        "prompt sets",
        flush=True,
    )


if __name__ == "__main__":
    main()
