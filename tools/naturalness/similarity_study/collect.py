"""Paired summaries. Positive deltas always mean right minus left."""

from __future__ import annotations
import argparse
import re
import numpy as np
from . import observations as ob, registry as reg, stats, study as st

CHANNELS = ("prompt", "ind", "f5ref", "extra", "margin", "other", "other_mean", "own_first")


def vectors(group, v, m):
    return np.stack([v[r["sha256"]][m] for r in group])


def matrix(records, key):
    return np.array([r[key] for r in records], float)


def series(x, y, sort=True):
    by = {r["uid"]: r for r in x}
    to = {r["uid"]: r for r in y}
    if len(by) != len(x) or len(to) != len(y):
        raise ValueError("Duplicate text ID")
    ids = sorted(set(by) & set(to)) if sort else [key for key in by if key in to]

    def norm(r):
        return re.sub("[^一-鿿0-9]", "", r["text"])

    if (
        not ids
        or any(norm(by[i]) != norm(to[i]) for i in ids)
        or len({norm(by[i]) for i in ids}) != len(ids)
    ):
        raise ValueError("Inconsistent matched sentences")
    return [by[k] for k in ids], [to[k] for k in ids]


def summarize(texts, v):
    if (
        len({r["uid"] for r in texts}) != len(texts)
        or len({(r["target"], r["arm"]) for r in texts}) != 1
    ):
        raise ValueError("Mixed speakers, treatments or duplicate texts")
    summary = dict(
        count=len(texts), unique=len(set(r["sha256"] for r in texts)), cer=stats.cer(texts)
    )
    for key in ("seconds", "range_st", "f50", "rms_db", "at_limit", "voiced_s"):
        summary[key] = stats.stat(matrix(texts, key))
    for model in ob.MODELS:
        desc = dict(pairs=stats.stability(vectors(texts, v, model)))
        for k in CHANNELS:
            name = model + "_" + k
            if name in texts[0]:
                desc[k] = stats.stat(matrix(texts, name))
        summary[model] = desc
    return summary


def compare(before, after, v):
    a, b = series(before, after)
    if any(u["sp"] != w["sp"] for u, w in zip(a, b, strict=True)):
        raise ValueError("Unexpected identity change")
    same = sum(w["sha256"] == u["sha256"] for u, w in zip(a, b, strict=True))
    result = dict(
        count=len(a),
        available=[len(before), len(after)],
        identical=same,
        cer=stats.change(a, b),
        f0_st=stats.stat(12 * np.log2(matrix(b, "f50") / matrix(a, "f50"))),
        length_ratio=stats.stat(matrix(b, "seconds") / matrix(a, "seconds")),
        rms_db=stats.stat(matrix(b, "rms_db") - matrix(a, "rms_db")),
    )
    for model in ob.MODELS:
        q, z = (vectors(rows, v, model) for rows in (a, b))
        desc = dict(aligned=stats.stat(np.sum(q * z, axis=1)))
        if len(a) >= 3:
            desc["pairs"] = stats.compare_stability(q, z)
        for k in ("prompt", "ind", "f5ref", "extra", "margin", "own_first"):
            name = model + "_" + k
            if name in a[0]:
                desc[k] = stats.means(matrix(b, name) - matrix(a, name))
        result[model] = desc
    return result


def between(first, second, v):
    a, b = series(first, second)
    if a[0]["sp"] == b[0]["sp"]:
        raise ValueError("Expected other speakers")
    result = dict(count=len(a))
    for m in ob.MODELS:
        x, y = (vectors(g, v, m) for g in (a, b))
        prod = x @ y.T
        same = np.diagonal(prod)
        different = (prod.sum() - same.sum()) / (len(a) * (len(a) - 1))
        within = (stats.stability(x)["mean"] + stats.stability(y)["mean"]) * 0.5
        result[m] = dict(
            same=stats.stat(same),
            other=float(different),
            within=float(within),
            gap=float(within - same.mean()),
            text_advantage=float(same.mean() - different),
        )
    return result


def real(inputs, v):
    from itertools import combinations, product

    refs, centers = ob.targets(inputs, v)
    own = {}
    other = {}
    for sp in reg.VOICES:
        roles = [k for q, k in refs if q == sp]
        for i, j in combinations(roles, 2):
            key = sp + "." + i + "." + j
            first, second = refs[sp, i], refs[sp, j]
            if set(first) & set(second):
                raise ValueError("Repeated real speech")
            d = own[key] = dict(count=[len(first), len(second)])
            for m in ob.MODELS:
                x, y = (np.stack([v[h][m] for h in keys]) for keys in (first, second))
                d[m] = dict(
                    centers=float(centers[sp, i, m] @ centers[sp, j, m]),
                    single_pairs=stats.stat((x @ y.T).ravel()),
                    left_to_right=stats.stat(x @ centers[sp, j, m]),
                    right_to_left=stats.stat(y @ centers[sp, i, m]),
                )
        for k in roles:
            hs = refs[sp, k]
            if len(hs) < 2:
                continue
            d = own[sp + "." + k + ".within"] = dict(count=len(hs))
            for m in ob.MODELS:
                d[m] = stats.stability([v[h][m] for h in hs])
    for a, b in product(reg.VOICES, repeat=2):
        if a == b:
            continue
        q = other[a + "." + b] = {}
        for m in ob.MODELS:
            q[m] = dict(
                centers=float(centers[a, "prompt", m] @ centers[b, "prompt", m]),
                single=stats.stat([v[h][m] @ centers[b, "prompt", m] for h in refs[a, "prompt"]]),
            )
    return dict(same=own, other=other)


def selected(rows, target, arm, corpora=None):
    return [
        r
        for r in rows
        if r["target"] == target
        and r["arm"] == arm
        and (corpora is None or r["corpus"] in corpora)
    ]


def measure_main(rows, v):
    from itertools import combinations

    groups = {}
    changes = {}
    across = {}

    def register(target, label, names, seq, base):
        for arm in names:
            key = target + "." + label + "." + arm
            data = selected(seq, target, arm)
            groups[key] = summarize(data, v)
            if base and arm != base:
                changes[key + "-" + base] = compare(selected(seq, target, base), data, v)

    dev = [r for r in rows if r["corpus"] == "dev10"]
    focus = [r for r in rows if r["corpus"] in reg.FOCUS]
    for sp in st.SP:
        register(sp, "full", reg.BASE, rows, "r52")
        register(sp, "dev10", reg.BASE, dev, "r52")
        for s in reg.CORPORA[1:]:
            register(sp, s, ("r52", "read"), [r for r in rows if r["corpus"] == s], "r52")
        register(sp, "act", ("stage", *reg.ACT), focus, "stage")
        register(sp, "fixed", ("read", *reg.PITCH, *reg.SEED), focus, "read")
        a, b = series(selected(rows, sp, "moving"), selected(rows, sp, "read"))
        ids = [i for i in range(len(a)) if a[i]["sha256"] != b[i]["sha256"]]
        changes[sp + ".full.read-moving"] = compare(a, b, v)
        changes[sp + ".full.stage-read"] = compare(b, selected(rows, sp, "stage"), v)
        if ids:
            changes[sp + ".changed.read-moving"] = compare(
                [a[i] for i in ids], [b[i] for i in ids], v
            )
        changes[sp + ".act.call-contained"] = compare(
            selected(focus, sp, "contained"), selected(focus, sp, "call"), v
        )
    for sp in ("one", "native12"):
        register(sp, "dev10", reg.BASE, dev, "r52")
    f5 = selected(dev, "welt", "f5")
    groups["welt.dev10.f5"] = summarize(f5, v)
    for arm in ("read", "r52", "stage"):
        for sp in ("welt", "one", "native12"):
            changes[sp + ".dev10." + arm + "-f5"] = compare(f5, selected(dev, sp, arm), v)
        changes["native12.dev10." + arm + "-one"] = compare(
            selected(dev, "one", arm), selected(dev, "native12", arm), v
        )
        changes["welt.dev10." + arm + "-native12"] = compare(
            selected(dev, "native12", arm), selected(dev, "welt", arm), v
        )
    for a, b in combinations(st.SP, 2):
        for arm in (*reg.BASE, *reg.PITCH, *reg.ACT):
            across[a + "." + b + "." + arm] = between(
                selected(rows, a, arm), selected(rows, b, arm), v
            )
    return dict(groups=groups, changes=changes, across=across)


def measure_bank(rows, v):
    groups = {}
    changes = {}
    for name, seq in (
        ("all", rows),
        ("train", [r for r in rows if r["train_id"]]),
        ("outside", [r for r in rows if not r["train_id"]]),
    ):
        raw = selected(seq, "welt", "f5")
        common = set.intersection(
            *(
                set(r["uid"] for r in selected(seq, target, arm))
                for target, arm in (
                    ("welt", "f5"),
                    ("welt", "r52"),
                    ("welt", "read"),
                    ("one", "r52"),
                    ("one", "read"),
                )
            )
        )
        if len(raw) != len(common):
            groups["welt." + name + "_unpaired.f5"] = summarize(raw, v)
        seq = [r for r in seq if r["uid"] in common]
        f5 = selected(seq, "welt", "f5")
        groups["welt." + name + ".f5"] = summarize(f5, v)
        for target in ("welt", "one"):
            for arm in ("r52", "read"):
                key = target + "." + name + "." + arm
                d = selected(seq, target, arm)
                groups[key] = summarize(d, v)
                changes[key + "-f5"] = compare(f5, d, v)
            changes[target + "." + name + ".read-r52"] = compare(
                selected(seq, target, "r52"), selected(seq, target, "read"), v
            )
        changes["welt." + name + ".read-one"] = compare(
            selected(seq, "one", "read"), selected(seq, "welt", "read"), v
        )
    return dict(groups=groups, changes=changes)


def measure_contexts(rows, v):
    tags = {}
    for r in rows:
        key = ".".join((r["sp"], r["corpus"], r["uid"], r["arm"]))
        tags[key] = r
    if len(tags) != len(rows):
        raise ValueError("Duplicate stimulus")
    changes = {}
    for sp in st.SP:
        for script, base, arms in (
            ("touch", "neutral", ("inward", "outward")),
            ("touch", "inward", ("outward",)),
            ("back", "neutral", ("warn",)),
            ("day", "performed", ("neutral", "flat", "rime", "fixed")),
            ("rain", "performed", ("neutral", "low", "fall")),
            ("star", "r52", ("read",)),
            ("short", "r52", ("read",)),
            ("label", "r52", ("read",)),
        ):
            if script == "label" and sp == "welt":
                continue
            pref = sp + ".revisit." + script + "."
            for name in arms:
                changes[pref + name + "-" + base] = compare(
                    [tags[pref + base]], [tags[pref + name]], v
                )
    changes["zhuang.past.touch.outward-inward"] = compare(
        [tags["zhuang.past.touch.inward"]], [tags["zhuang.past.touch.outward"]], v
    )
    return dict(changes=changes)


def compact(results):
    for k, data in results.get("groups", {}).items():
        target, subset, arm = k.split(".")
        q = dict(target=target, subset=subset, arm=arm, count=data["count"], **data["cer"])
        for m in ob.MODELS:
            for ch in CHANNELS:
                if ch in data[m]:
                    q[m + "_" + ch] = data[m][ch]["mean"]
            if data[m]["pairs"]:
                q[m + "_cross"] = data[m]["pairs"]["mean"]
                q[m + "_cross_p05"] = data[m]["pairs"]["p05"]
        for a in ("f50", "seconds", "range_st", "rms_db", "at_limit"):
            q[a] = data[a]["median"]
        yield q


def separate(q, pref, z):
    q[pref] = z["delta"]
    if z["interval"] is not None:
        q[pref + "_lo"], q[pref + "_hi"] = z["interval"]


def paired(results):
    for k, z in results["changes"].items():
        q = dict(
            key=k,
            count=z["count"],
            identical=z["identical"],
            shift_st=z["f0_st"]["median"],
            seconds_ratio=z["length_ratio"]["median"],
            db_change=z["rms_db"]["median"],
        )
        separate(q, "cer_pp", z["cer"])
        for m in ob.MODELS:
            q[m + "_same_text"] = z[m]["aligned"]["mean"]
            q[m + "_same_text_p05"] = z[m]["aligned"]["p05"]
            for k1 in (*CHANNELS, "pairs"):
                if k1 in z[m]:
                    separate(q, m + "_" + k1, z[m][k1])
        yield q


def run(panel):
    q, v, _ = ob.load(panel)
    measures = st.read(st.CACHE / "measures" / (panel + ".json"))
    if measures["code"] != st.sha(st.HERE / "observations.py"):
        raise ValueError("Changed metrics")
    rows = measures["data"]
    if [r["id"] for r in rows] != [r["id"] for r in q if r["panel"] != "real"]:
        raise ValueError("Summary set drift")
    results = dict(main=measure_main, contexts=measure_contexts, bank=measure_bank)[panel](
        rows, v
    )
    st.save(ob.DOC / "human-controls.json", real(q, v))
    dest = ob.DOC / (panel + "-summary.json")
    st.save(dest, results)
    if "groups" in results:
        st.store(ob.DOC / (panel + "-groups.csv"), ob.table(list(compact(results))))
    st.store(ob.DOC / (panel + "-changes.csv"), ob.table(list(paired(results))))
    print(
        panel, len(results.get("groups", {})), len(results["changes"]), st.sha(dest), flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=reg.PANELS)
    run(parser.parse_args().panel)
