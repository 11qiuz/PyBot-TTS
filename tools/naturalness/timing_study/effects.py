"""Paired timing penalties. Loss >0 means lower cosine or higher CER."""

from __future__ import annotations

from itertools import permutations
import numpy as np
from scipy.stats import binomtest
from ..similarity_study import (
    collect as c,
    observations as ob,
    part_results as pr,
    stats,
    study as st,
)
from . import score, base as b
from .base import check

SECTIONS = ("B", "C", "I")
FAMILY = ("011", "inside", "smooth", "matched_IE", "matched_IL")


def decompose(values):
    check(
        set(values) == set(b.KINDS) and len({np.shape(z) for z in values.values()}) == 1,
        "Complete design required",
    )
    check(
        all(z.ndim == 1 and np.isfinite(z).all() for z in values.values()), "Invalid observations"
    )
    origin = values["000"]
    delta = {k: values[k] - origin for k in b.KINDS if k != "000"}
    terms = {k: np.zeros_like(origin, dtype=float) for k in SECTIONS}
    for order in permutations(range(3)):
        mask = 0
        for i in order:
            nxt = mask | (4 >> i)
            terms[SECTIONS[i]] += (values[f"{nxt:03b}"] - values[f"{mask:03b}"]) / 6
            mask = nxt
    for i, key in enumerate(SECTIONS):
        bit = 4 >> i
        terms[key + "_last"] = values["111"] - values[f"{7-bit:03b}"]
        terms[key + "_first"] = delta[f"{bit:03b}"]
        # Independent closed form for the three-feature Shapley value.
        mid = [m for m in (4, 2, 1) if m != bit]
        second = sum(values[f"{i+bit:03b}"] - values[f"{i:03b}"] for i in mid) * 0.5
        estimate = (terms[key + "_first"] + second + terms[key + "_last"]) / 3
        check(np.allclose(estimate, terms[key], rtol=0, atol=1e-12), "Contribution formula")
    check(
        np.allclose(sum(terms[k] for k in SECTIONS), delta["111"], rtol=0, atol=1e-12),
        "Incomplete decomposition",
    )
    terms["inner_minus_edge"] = delta["011"] - delta["100"]
    terms["soft_difference"] = delta["inside"] - delta["edge"]
    terms["matched_IE"] = delta["rim_inside"] - delta["rim_edge"]
    terms["matched_IL"] = delta["core_inside"] - delta["core_rime"]
    terms["edge_interaction"] = delta["111"] - delta["011"] - delta["100"]
    terms["internal_interaction"] = delta["011"] - delta["010"] - delta["001"]
    return {**delta, **terms}


def holm(p):
    check(len(p) > 0 and all(0 <= x <= 1 for x in p.values()), "Malformed probabilities")
    out = {}
    last = 0.0
    for j, k in enumerate(sorted(p, key=p.get)):
        last = max(last, min(1.0, p[k] * (len(p) - j)))
        out[k] = last
    return out


def sign(v):
    pos = int((v > 1e-10).sum())
    neg = int((v < -1e-10).sum())
    return dict(
        positive=pos,
        negative=neg,
        tied=len(v) - pos - neg,
        p=float(binomtest(pos, pos + neg, 0.5).pvalue) if pos + neg else 1.0,
    )


def effects(rows, vectors):
    parent = st.read(st.DOCS / "results/bands-summary.json")
    groups = {}
    effects = {}
    signs = {}
    text = []
    sample = None
    seq = {}
    for t in ("0", "1"):
        grid = {}
        for k in b.KINDS:
            z = sorted(
                (r for r in rows if r["carrier"] == int(t) and r["shape"] == k),
                key=lambda r: r["uid"],
            )
            info = [(r["uid"], r["text"], r["seed"], r["n"]) for r in z]
            if sample is None:
                sample = info
            check(info == sample and len(z) == 22 and sum(r["n"] for r in z) == 300, "Not paired")
            grid[k] = z
            groups[t + "." + k] = c.summarize(z, vectors)
            if k in b.END:
                old = parent["groups"][t + "." + b.END[k]]
                got = groups[t + "." + k]
                check(got["cer"] == old["cer"], "Previous errors")
                check(
                    all(
                        abs(got[m][j]["mean"] - old[m][j]["mean"]) < 1e-10
                        for m in ob.MODELS
                        for j in ("ind", "prompt", "pairs")
                    ),
                    "Previous scores",
                )
        den = c.matrix(grid["000"], "n")
        seq[t] = {"cer": {k: c.matrix(q, "edits") for k, q in grid.items()}}
        for m in ob.MODELS:
            for field in ("ind", "prompt"):
                key = m + "_" + field
                seq[t][key] = {k: -c.matrix(q, key) for k, q in grid.items()}
            seq[t][m + "_pairs"] = {
                k: -stats.leave(c.vectors(q, vectors, m)) for k, q in grid.items()
            }
    seq["paired"] = {
        metric: {k: (seq["0"][metric][k] + seq["1"][metric][k]) * 0.5 for k in b.KINDS}
        for metric in seq["0"]
    }
    for t, grid in seq.items():
        for metric, raw in grid.items():
            token = t + "." + metric
            parts = decompose(raw)
            effects[token] = {k: pr.ci(vals, metric, den) for k, vals in parts.items()}
            if t != "paired":
                known = parent["terms"][token]["timing"]
                change = effects[token]["111"]
                ref = 1 if metric != "cer" else -1
                check(
                    abs(change["delta"] - ref * known["delta"]) < 1e-10
                    and np.allclose(
                        change["interval"],
                        sorted(np.asarray(known["interval"]) * ref),
                        rtol=0,
                        atol=1e-9,
                    ),
                    "Timing sign or population",
                )
                if metric.endswith("_ind"):
                    for k in FAMILY:
                        signs[token + "." + k] = sign(parts[k])
            for j, item in enumerate(sample):
                text.append(
                    dict(
                        carrier=t,
                        metric=metric,
                        uid=item[0],
                        n=item[3],
                        unit="omitted" if metric.endswith("_pairs") else "text",
                        **{k: float(z[j]) for k, z in parts.items()},
                    )
                )
    check(len(signs) == 30, "Wrong comparison family")
    for k, p in holm({k: v["p"] for k, v in signs.items()}).items():
        signs[k]["holm"] = p
    return dict(terms=effects, groups=groups, signs=signs), text


def controls(s):
    result = {}
    dose = []
    area = []
    for t in ("0", "1"):
        rows = [(k[:-2], x) for k, x in sorted(s["metadata"].items()) if k.endswith("_" + t)]
        check(len(rows) == 22, "Wrong frame sources")
        budget = np.zeros((3, 4))
        count = np.zeros((3, 4))
        for uid, z in rows:
            for part in z["parts"]:
                i, j = part["part"], part["relation"]
                budget[i, j] += part["budget"]
                count[i, j] += part["moved"]
                area.append(dict(uid=uid, carrier=t, **part))
            for k, x in z["actions"].items():
                dose.append(dict(uid=uid, carrier=t, condition=k, **x))
        sizes = {}
        for k in b.KINDS:
            acts = [r["actions"][k] for _, r in rows]
            sizes[k] = dict(
                nonzero=sum(a["gain_db"] > 1e-10 for a in acts),
                **{j: stats.stat([a[j] for a in acts]) for j in acts[0]},
            )
        for left, right in (("rim_edge", "rim_inside"), ("core_inside", "core_rime")):
            check(
                all(
                    abs(r["actions"][left]["gain_db"] - r["actions"][right]["gain_db"]) <= 1e-9
                    for _, r in rows
                ),
                "Dose mismatch",
            )
        check(
            all(r["roundtrip"]["restored"] == r["roundtrip"]["reencoded"] for _, r in rows),
            "Undo mismatch",
        )
        result[t] = dict(
            actions=sizes,
            budget=budget.tolist(),
            moved=count.astype(int).tolist(),
            restored=sum(
                r["roundtrip"]["restored"] == r["roundtrip"]["original"] for _, r in rows
            ),
            max_diff=max(r["roundtrip"]["peak_difference"] for _, r in rows),
            frames=sum(r["frames"] for _, r in rows),
        )
    return result, dose, area


def main():
    version = score.versions(offline=False)
    inputs = score.rows()
    v, pred = score.load(inputs, version)
    obj = st.read(score.RAW)
    data = obj["data"]
    check(
        obj["version"] == version
        and obj["source"] == st.sha(b.MANIFEST)
        and obj["groups"] == {k: st.sha(score.receipt(k)) for k in score.ju.GROUPS},
        "Results changed",
    )
    check(
        [x["id"] for x in data] == [x["id"] for x in inputs if x["panel"] != "real"],
        "Wrong order",
    )
    check(all(x["prediction"] == pred[x["sha256"]] for x in data), "Transcript changed")
    check(ob.table(data) == (b.DATA / "utterances.csv").read_bytes(), "Changed CSV")
    s, details = effects(data, v)
    z = st.read(b.MANIFEST)
    s["control"], scale, area = controls(z)
    s.update(version=version, source=st.sha(score.RAW), code=st.sha(b.HERE / "effects.py"))
    statsrows = []
    for key, y in s["terms"].items():
        for cond, u in y.items():
            statsrows.append(
                dict(
                    measure=key,
                    contrast=cond,
                    delta=u["delta"],
                    lo=u["interval"][0],
                    hi=u["interval"][1],
                    **s["signs"].get(key + "." + cond, {}),
                )
            )
    for name, vv in [
        ("marginals", details),
        ("effects", statsrows),
        ("dose", scale),
        ("pairs", area),
    ]:
        st.store(b.DATA / (name + ".csv"), ob.table(vv))
    st.save(b.DATA / "summary.json", s)
    print("Paired", len(s["groups"]), len(statsrows), "signs", len(s["signs"]))


if __name__ == "__main__":
    main()
