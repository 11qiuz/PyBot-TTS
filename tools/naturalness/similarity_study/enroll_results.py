"""SV7 paired reference sensitivity on fixed text sets. No file selection."""

from __future__ import annotations
import itertools
import numpy as np
from . import (
    study as st,
    enroll_check as ck,
    collect as c,
    observations as ob,
    registry as reg,
    stats,
)


def double_sample(d, den=None):
    # d = new minus old, shape texts x input clips. Same basis per cell.
    d = np.asarray(d, dtype=float)
    if d.ndim != 2 or d.shape[1] != 12 or len(d) < 2 or not np.isfinite(d).all():
        raise ValueError("Expected every prompt")
    n, k = d.shape
    t = stats.weights(n)
    a = np.random.default_rng(85091).multinomial(k, np.full(k, 1 / k), size=stats.REPS)
    factor = 1 if den is None else 100
    den = np.ones(n) if den is None else np.asarray(den, float)
    if den.shape != (n,) or not np.isfinite(den).all() or min(den) <= 0:
        raise ValueError("Invalid text denominators")
    b = t @ den
    fixed = (t @ d.mean(axis=1)) * factor / b
    both = np.sum((t @ d) * a, axis=1) * factor / (k * b)
    effects = d.sum(0) * factor / den.sum()
    return dict(
        delta=float(effects.mean()),
        by_clip=stats.stat(effects),
        above=int((effects > 0).sum()),
        interval=stats.distribution(fixed),
        both=stats.distribution(both),
    )


def contrast(baseline, delta, n):
    # net change across paths G and W, W - G relative to their own R5.2 points
    d = delta - baseline
    if n is None:
        return stats.means(d)
    t = stats.weights(len(d))
    return dict(
        delta=float(100 * d.sum() / n.sum()), interval=stats.distribution(100 * (t @ d) / (t @ n))
    )


def markers(data):
    return [(r["uid"], r["seed"], r["text"], r["n"]) for r in data]


def compare_same(rows):
    native, active, w0, w1 = rows
    if any(markers(x) != markers(native) for x in rows):
        raise ValueError("Text mismatch")
    n = c.matrix(native, "n")
    out = {}
    for m in (*ob.MODELS, "cer"):
        col = m + "_ind" if m != "cer" else "edits"
        x, y, a, b = [c.matrix(x, col) for x in (native, active, w0, w1)]
        out[m] = contrast(y - x, b - a, n if m == "cer" else None)
    return out


def multi_grid(batch, v):
    # Compare merged, external single, built-in, and each member used separately.
    clips = [batch[k] for k in ck.CLIPS]
    base = batch["native12"]
    if not all(markers(t) == markers(base) for t in batch.values()):
        raise ValueError("Wrong prompt grid")
    out = {}
    n = c.matrix(base, "n")
    for m in (*ob.MODELS, "cer"):
        col = m + "_ind" if m != "cer" else "edits"
        items = np.stack([c.matrix(rows, col) for rows in clips], axis=1)
        overall = items.sum(0) * 100 / n.sum() if m == "cer" else items.mean(0)
        summary = out[m] = dict(
            across={
                **stats.stat(overall),
                "lowest": float(min(overall)),
                "highest": float(max(overall)),
            },
            variation_by_sentence=stats.stat(items.std(1, ddof=1)),
        )
        for name in ck.FULL:
            z = c.matrix(batch[name], col)
            summary[name] = double_sample(z[:, None] - items, n if m == "cer" else None)
        if m == "cer":
            continue
        x = np.stack([c.vectors(rows, v, m) for rows in clips])
        if x.shape[:2] != (12, 22):
            raise ValueError("Identity grid")
        # Hold words fixed and change only which single recording enrolled this voice.
        cross = []
        diff = []
        within = []
        for i, j in itertools.combinations(range(len(x)), 2):
            scores = x[i] @ x[j].T
            cross.append(np.diag(scores))
            diff.append((scores.sum() - np.trace(scores)) / (len(n) * (len(n) - 1)))
        for z in x:
            within.append(stats.stability(z)["mean"])
        summary["between_same"] = stats.stat(np.concatenate(cross))
        summary["between_different"] = stats.stat(diff)
        summary["within_different"] = stats.stat(within)
    return out


def measure(data, v):
    groups = {}
    changes = {}
    mix = {}
    singles = {}
    for label, inside, n in (
        ("all", None, 162),
        ("focus", reg.FOCUS, 22),
        ("more", reg.CORPORA[1:], 152),
    ):
        grid = {}
        sources = (*ck.FULL, *ck.CLIPS) if label == "focus" else ck.FULL
        for src in sources:
            for arm in ck.ARMS:
                key = src + "." + arm
                rows = sorted(
                    [
                        r
                        for r in data
                        if r["source_id"] == src
                        and r["method"] == arm
                        and (inside is None or r["corpus"] in inside)
                    ],
                    key=lambda r: r["uid"],
                )
                if len(rows) != n or len(set(r["uid"] for r in rows)) != n:
                    raise ValueError("Invalid panel " + key)
                grid[key] = rows
                g = groups[label + "." + key] = c.summarize(rows, v)
                for m in ob.MODELS:
                    g[m]["input"] = stats.stat(c.matrix(rows, m + "_input"))
        if any(markers(x) != markers(grid["welt.read"]) for x in grid.values()):
            raise ValueError("Unmatched texts")
        for name in sources:
            before = grid[name + ".r52"]
            after = grid[name + ".read"]
            changes[label + "." + name + ".read-r52"] = c.compare(before, after, v)
        for arm in ck.ARMS:
            for a, b in (("native12", "welt"), ("one", "native12")):
                changes[label + "." + arm + "." + b + "-" + a] = c.compare(
                    grid[a + "." + arm], grid[b + "." + arm], v
                )
            if label == "focus":
                singles[arm] = multi_grid({name: grid[name + "." + arm] for name in sources}, v)
        mix[label] = compare_same(
            [grid[k] for k in ("native12.r52", "native12.read", "welt.r52", "welt.read")]
        )
    return dict(groups=groups, changes=changes, net=mix, individual=singles)


def main():
    q = st.CACHE / "measures/enrollment.json"
    if st.read(q)["code"] != st.sha(st.HERE / "enroll_check.py") or st.read(q)[
        "source"
    ] != st.sha(ck.FILE):
        raise ValueError("Input changed")
    base = st.CACHE / "measures/main.json"
    data = st.read(q)["data"]
    inputs, v, _ = ck.load()
    if [r["id"] for r in inputs if r["panel"] != "real"] != [r["id"] for r in data]:
        raise ValueError("Missing treated rows")
    _, old, _ = ob.load("main")
    for k in old.keys() & v.keys():
        for m in ob.MODELS:
            if not np.array_equal(old[k][m], v[k][m]):
                raise ValueError("Embedding drift")
    v.update(old)
    for r in st.read(base)["data"]:
        if r["target"] == "welt" and r["arm"] in ck.ARMS:
            r.update(source_id="welt", method=r["arm"])
            for m in ob.MODELS:
                r[m + "_input"] = r[m + "_prompt"]
            data.append(r)
    if len(data) != 1500:
        raise ValueError("Incomplete comparison")
    out = measure(data, v)
    out.update(new=st.sha(q), old=st.sha(base), code=st.sha(st.HERE / "enroll_results.py"))
    legacy = st.read(ob.DOC / "main-summary.json")
    for a in ck.ARMS:
        t = out["groups"]["all.welt." + a]
        ref = legacy["groups"]["welt.full." + a]
        if t["cer"] != ref["cer"] or any(
            abs(t[m]["ind"]["mean"] - ref[m]["ind"]["mean"]) > 1e-10 for m in ob.MODELS
        ):
            raise ValueError("Baseline drift")
    st.save(ob.DOC / "enrollment-summary.json", out)
    st.store(ob.DOC / "enrollment-changes.csv", ob.table(list(c.paired(out))))
    st.store(
        ob.DOC / "enrollment-groups.csv",
        ob.table(
            [
                dict(
                    key=k,
                    count=r["count"],
                    rate=r["cer"]["rate"],
                    f50=r["f50"]["median"],
                    seconds=r["seconds"]["median"],
                    **{
                        m + "_" + f: r[m][f]["mean"]
                        for m in ob.MODELS
                        for f in ("ind", "input", "pairs", "f5ref")
                    },
                )
                for k, r in out["groups"].items()
            ]
        ),
    )
    print("Groups", len(out["groups"]), "comparisons", len(out["changes"]))


if __name__ == "__main__":
    main()
