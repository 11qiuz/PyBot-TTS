"""Independent fixed-carrier frequency/time decomposition for SV9."""

from __future__ import annotations

from itertools import combinations
from math import comb
import numpy as np
from . import (
    study as st,
    band_check as ck,
    observations as ob,
    collect as c,
    stats,
    part_results as pr,
)

BANDS = ("low", "mid", "high")
COMPARISONS = (
    ("000", "111"),
    ("000", "static"),
    ("000", "variation"),
    ("static", "111"),
    ("variation", "111"),
    ("reverse", "111"),
    ("000", "reverse"),
)


def split(x):
    if (
        set(x) != set(ck.KINDS)
        or len({a.shape for a in x.values()}) != 1
        or any(a.ndim != 1 or not np.isfinite(a).all() for a in x.values())
    ):
        raise ValueError("Full grid required")
    total = x["111"] - x["000"]
    parts = {"full": total}
    for i, key in enumerate(BANDS):
        change = 0.0
        for k in ck.CELLS:
            if k[i] == "0":
                paired = k[:i] + "1" + k[i + 1 :]
                weight = 1 / (3 * comb(2, k.count("1")))
                change += weight * (x[paired] - x[k])
        parts[key] = change
        parts[key + "_first"] = x["000"[:i] + "1" + "000"[i + 1 :]] - x["000"]
        parts[key + "_last"] = x["111"] - x["111"[:i] + "0" + "111"[i + 1 :]]
    for i, j in combinations(range(3), 2):
        parts[BANDS[i] + "_" + BANDS[j]] = (
            np.sum([x[k] * (1 if k[i] == k[j] else -1) for k in ck.CELLS], axis=0) * 0.5
        )
    parts["static"] = (x["static"] - x["000"] + x["111"] - x["variation"]) / 2
    parts["variation"] = (x["variation"] - x["000"] + x["111"] - x["static"]) / 2
    parts["joint"] = x["111"] - x["static"] - x["variation"] + x["000"]
    parts["timing"] = x["111"] - x["reverse"]
    if not np.allclose(
        sum(parts[k] for k in BANDS), total, rtol=0, atol=1e-11
    ) or not np.allclose(parts["static"] + parts["variation"], total, rtol=0, atol=1e-11):
        raise ValueError("Incomplete decomposition")
    return parts


def measure(data, old, v):
    groups = {}
    changes = {}
    terms = {}
    checks = {}
    effects = []
    details = []
    markers = None
    for t in (0, 1):
        label = str(t)
        panel = {}
        for k in ck.KINDS:
            r = sorted(
                [r for r in data if r["carrier"] == t and r["shape"] == k], key=lambda r: r["uid"]
            )
            u = [(s["uid"], s["seed"], s["text"], s["n"]) for s in r]
            if markers is None:
                markers = u
            if u != markers or len(r) != 22 or sum(s["n"] for s in r) != 300:
                raise ValueError("Unbalanced cases")
            panel[k] = r
            groups[label + "." + k] = c.summarize(r, v)
        for a, b in COMPARISONS:
            changes[f"{t}.{b}-{a}"] = c.compare(panel[a], panel[b], v)
        parent = {}
        for j, name in enumerate(ck.PARENT[t]):
            parent[j] = sorted([r for r in old if r["cell"] == name], key=lambda r: r["uid"])
            if [r["uid"] for r in parent[j]] != [x[0] for x in markers]:
                raise ValueError("SV8 sampling")
        if [r["sha256"] for r in parent[t]] != [r["sha256"] for r in panel[ck.HOME[t]]]:
            raise ValueError("Changed fixed point")
        changes[label + ".sv8"] = c.compare(parent[0], parent[1], v)
        changes[label + ".metadata"] = c.compare(panel[ck.HOME[1 - t]], parent[1 - t], v)
        den = c.matrix(panel["000"], "n")
        raw = {"cer": {k: c.matrix(r, "edits") for k, r in panel.items()}}
        for m in ob.MODELS:
            for field in ("ind", "prompt"):
                raw[m + "_" + field] = {k: c.matrix(r, m + "_" + field) for k, r in panel.items()}
            raw[m + "_pairs"] = {k: stats.leave(c.vectors(r, v, m)) for k, r in panel.items()}
        for measure, x in raw.items():
            name = label + "." + measure
            result = terms[name] = {}
            values = split(x)
            for key, curve in values.items():
                v0 = pr.ci(curve, measure, den)
                result[key] = v0
                effects.append(
                    dict(
                        carrier=t,
                        **pr.effect(
                            measure,
                            key,
                            "average" if key in (*BANDS, "static", "variation") else "contrast",
                            v0,
                        ),
                    )
                )
            for j, item in enumerate(markers):
                details.append(
                    dict(
                        carrier=t,
                        metric=measure,
                        uid=item[0],
                        unit="omitted" if measure.endswith("_pairs") else "text",
                        n=item[3],
                        **{k: float(q[j]) for k, q in values.items()},
                    )
                )
            for step, contrast in (("full", "111-000"), ("timing", "111-reverse")):
                expected = changes[label + "." + contrast]
                goal = (
                    expected["cer"]
                    if measure == "cer"
                    else expected[measure.split("_")[0]][measure.split("_")[1]]
                )
                for key in ("delta", "interval"):
                    if not np.allclose(result[step][key], goal[key], atol=1e-10, rtol=0):
                        raise ValueError("Unexpected endpoint")
        indices = st.read(ck.FILE)["metadata"]
        meta = [indices[x[0] + "_" + label] for x in markers]
        checks[label] = dict(
            highpass=stats.stat([r["highpass"] for r in meta]),
            change_highpass=stats.stat([r["other_highpass"] - r["highpass"] for r in meta]),
            max_shift=max(r["maximum"] for r in meta),
            weighted_db=np.mean([r["meandb"] for r in meta], axis=0).tolist(),
        )
    return dict(groups=groups, changes=changes, terms=terms, controls=checks), effects, details


def main():
    p = st.CACHE / "measures/bands.json"
    old = st.CACHE / "measures/components.json"
    d = st.read(p)
    if (
        d["source"] != st.sha(ck.FILE)
        or d["code"] != st.sha(st.HERE / "band_check.py")
        or d["prior"] != st.sha(old)
    ):
        raise ValueError("Changed observations")
    items, v, _ = ck.load()
    _, prior, _ = ck.prior.load()
    for h in v.keys() & prior.keys():
        if any(not np.array_equal(v[h][m], prior[h][m]) for m in ob.MODELS):
            raise ValueError("Different vectors")
    v.update(prior)
    if [r["id"] for r in items if r["panel"] != "real"] != [r["id"] for r in d["data"]]:
        raise ValueError("Different measurements")
    result, effects, details = measure(d["data"], st.read(old)["data"], v)
    result.update(source=st.sha(p), prior=st.sha(old), code=st.sha(st.HERE / "band_results.py"))
    st.save(ob.DOC / "bands-summary.json", result)
    st.store(ob.DOC / "bands-effects.csv", ob.table(effects))
    st.store(ob.DOC / "bands-marginals.csv", ob.table(details))
    st.store(ob.DOC / "bands-changes.csv", ob.table(list(c.paired(result))))
    print("Conditions", len(result["groups"]), "effects", len(effects))


if __name__ == "__main__":
    main()
