"""Text-paired estimates of register effects and their interaction with performance."""

from __future__ import annotations
import numpy as np
from . import study as st, observations as ob, collect, stats, crosscheck as ck


def grid(g):
    # Order is low-neutral, high-neutral, low-acting, high-acting.
    expected = [r["uid"] for r in g[0]]
    if (
        any([r["uid"] for r in z] != expected for z in g[1:])
        or len(expected) != len(set(expected))
        or len(g) != 4
    ):
        raise ValueError("Full four-condition grid required")
    for quartet in zip(*g, strict=True):
        n, h, lowered, a = quartet
        if len({(r["sp"], r["text"], r["n"]) for r in quartet}) != 1:
            raise ValueError("Matched sentences required")
        for u, w in ((n, h), (lowered, a)):
            if u["clock"] != w["clock"] or u["frames"] != w["frames"]:
                raise ValueError("Time change")
        for u, w in ((n, lowered), (h, a)):
            if abs(u["command"] - w["command"]) > 1.0e-5:
                raise ValueError("Dose error")
    return len(expected)


def interaction(g, field):
    n, h, lowered, a = (collect.matrix(z, field) for z in g)
    return stats.means((a - lowered) - (h - n))


def cer_interaction(g):
    n, h, lowered, a = (collect.matrix(z, "edits") for z in g)
    d = (a - lowered) - (h - n)
    size = collect.matrix(g[0], "n")
    w = stats.weights(len(d))
    return dict(
        delta=float(100 * d.sum() / size.sum()),
        interval=stats.distribution(100 * (w @ d) / (w @ size)),
    )


def register(base, strong, high, low):
    g = [sorted(q, key=lambda r: r["uid"]) for q in (base, high, low, strong)]
    n = grid(g)
    result = dict(count=n, cer=cer_interaction(g), operators={})
    for m in ob.MODELS:
        result[m] = {
            k: interaction(g, m + "_" + k) for k in ("prompt", "ind") if m + "_" + k in g[0][0]
        }
    for name, new, source, goal in (("raised", g[1], g[0], g[3]), ("lowered", g[2], g[3], g[0])):
        difference = 12 * np.log2(collect.matrix(new, "f50") / collect.matrix(goal, "f50"))
        result["operators"][name] = dict(
            residual_st=stats.stat(difference),
            median_abs_st=float(np.median(abs(difference))),
            guarded=int(collect.matrix(new, "guarded").sum()),
            active=int(collect.matrix(new, "active").sum()),
            command_shift=stats.stat(collect.matrix(new, "offset")),
            max_rms_delta=float(
                abs(collect.matrix(new, "rms_db") - collect.matrix(source, "rms_db")).max()
            ),
        )
    return result


def measure(rows, v):
    groups = {}
    changes = {}
    interactions = {}
    for s in st.SP:
        by = {arm: collect.selected(rows, s, arm) for arm in ck.ARMS}
        if any(len(items) != 22 for items in by.values()):
            raise ValueError("Study incomplete")
        for arm, q in by.items():
            groups[s + ".focus." + arm] = collect.summarize(q, v)
        for k in ("call", "urgent"):
            low = k + "_lowered"
            high = k + "_raised"
            key = s + "." + k
            for before, after in (
                ("stage", k),
                ("stage", high),
                ("stage", low),
                (low, k),
                (high, k),
            ):
                changes[key + "." + after + "-" + before] = collect.compare(
                    by[before], by[after], v
                )
            interactions[key] = register(by["stage"], by[k], by[high], by[low])
    return dict(groups=groups, changes=changes, interactions=interactions)


def main():
    _, v, _ = ck.load()
    source = st.CACHE / "measures/crossing.json"
    raw = st.read(source)
    if raw["code"] != st.sha(st.HERE / "crosscheck.py"):
        raise ValueError("Changed observation code")
    out = measure(raw["data"], v)
    original = st.read(ob.DOC / "main-summary.json")
    for s in st.SP:
        for arm in ("call", "urgent", "stage"):
            if out["groups"][s + ".focus." + arm] != original["groups"][s + ".act." + arm]:
                raise ValueError("SV1 estimates changed")
    out.update(code=st.sha(st.HERE / "cross_results.py"), source=st.sha(source))
    st.save(ob.DOC / "crossing-summary.json", out)
    st.store(ob.DOC / "crossing-groups.csv", ob.table(list(collect.compact(out))))
    st.store(ob.DOC / "crossing-changes.csv", ob.table(list(collect.paired(out))))
    print(len(out["groups"]), len(out["changes"]), len(out["interactions"]), flush=True)


if __name__ == "__main__":
    main()
