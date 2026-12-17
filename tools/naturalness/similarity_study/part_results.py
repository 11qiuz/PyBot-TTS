"""SV8. Text-clustered contrasts and exact five-factor Shapley decomposition."""

from __future__ import annotations

from itertools import combinations, permutations
import math
import numpy as np
from scipy.stats import t

from . import study as st, part_check as ck, observations as ob, collect as c, stats

N = len(ck.AXES)
PANEL = ck.ARMS


def label(mask):
    return "".join("1" if j in mask else "0" for j in range(N))


def coefficients():
    # Enumerate all 120 orders, no Monte Carlo and no assumption of additivity.
    index = {k: i for i, k in enumerate(PANEL)}
    sh = np.zeros((N, len(index)))
    for order in permutations(range(N)):
        mask = set()
        for bit in order:
            sh[bit, index[label(mask)]] -= 1
            mask.add(bit)
            sh[bit, index[label(mask)]] += 1
    sh /= math.factorial(N)
    result = {}
    for j, k in enumerate(ck.AXES):
        first = np.zeros(len(index))
        first[index[label([j])]] = 1
        first[0] = -1
        last = np.zeros_like(first)
        last[-1] = 1
        last[index[label(set(range(N)) - {j})]] = -1
        result[k] = dict(average=sh[j], first=first, last=last)
    direct = np.zeros(len(index))
    direct[0], direct[-1] = -1, 1
    if not np.allclose(sh.sum(0), direct, atol=1e-13, rtol=0):
        raise ValueError("Attribution sum")
    result["total"] = dict(average=direct)
    pairs = {}
    for i, j in combinations(range(N), 2):
        direction = np.zeros_like(direct)
        n = 0
        for k in PANEL:
            if k[i] == k[j] == "0":
                have = {q for q, a in enumerate(k) if a == "1"}
                direction[index[k]] += 1
                direction[index[label(have | {i, j})]] += 1
                direction[index[label(have | {i})]] -= 1
                direction[index[label(have | {j})]] -= 1
                n += 1
        if n != 8:
            raise ValueError("Unbalanced interaction")
        pairs[ck.AXES[i] + "_" + ck.AXES[j]] = direction / n
    return result, pairs


def ci(d, method, den):
    a = np.asarray(d, float)
    if a.ndim != 1 or not np.isfinite(a).all() or len(a) != len(den) or len(a) < 3:
        raise ValueError("Mismatched sentence set")
    n = len(a)
    if method == "cer":
        if np.any(den <= 0):
            raise ValueError("Wrong count")
        w = stats.weights(n)
        return dict(
            delta=float(100 * a.sum() / den.sum()),
            interval=stats.distribution(100 * (w @ a) / (w @ den)),
        )
    if method.endswith("_pairs"):
        point = float(a.mean())
        se = float(np.sqrt((n - 1) / n * np.sum((a - point) ** 2)))
        step = float(t.ppf(0.975, n - 1)) * se
        return dict(delta=point, se=se, interval=[point - step, point + step])
    return stats.means(a)


def measure(values, n):
    matrix = np.asarray(values, float)
    if matrix.shape != (len(PANEL), n) or not np.isfinite(matrix).all():
        raise ValueError("Missing factorial observations")
    axes, pairs = coefficients()
    # Verify each sentence, not just the grand mean.
    parts = {k: {term: vec @ matrix for term, vec in row.items()} for k, row in axes.items()}
    target = matrix[-1] - matrix[0]
    total = np.sum([parts[k]["average"] for k in ck.AXES], axis=0)
    if not np.allclose(total, target, atol=1e-10, rtol=0):
        raise ValueError("Lost endpoint")
    mixes = {k: vec @ matrix for k, vec in pairs.items()}
    return parts, mixes, float(np.max(np.abs(total - target)))


def grid(data):
    if any(not isinstance(r.get("uid"), str) or not r["uid"].isidentifier() for r in data):
        raise ValueError("Invalid sentence identifier")
    if len(data) != 34 * 22 or {r["cell"] for r in data} != set((*PANEL, *ck.PITCH)):
        raise ValueError("Incomplete experiment")
    cases = {}
    for k in (*PANEL, *ck.PITCH):
        cases[k] = sorted([r for r in data if r["cell"] == k], key=lambda r: r["uid"])
    base = [(r["uid"], r["seed"], r["text"], r["n"]) for r in cases[ck.BASE[0]]]
    if len(base) != 22 or len(set(r[0] for r in base)) != 22 or sum(r[-1] for r in base) != 300:
        raise ValueError("Wrong unit of inference")
    for k, z in cases.items():
        if [(r["uid"], r["seed"], r["text"], r["n"]) for r in z] != base:
            raise ValueError("Paired texts required")
        i = int(k[0]) if k in PANEL else ck.PITCH.index(k)
        same = cases[ck.BASE[i]]
        if [(r["frames"], r["clock"], r["voiced"]) for r in z] != [
            (r["frames"], r["clock"], r["voiced"]) for r in same
        ]:
            raise ValueError("Clock mismatch")
        target = cases[ck.BASE[1 - i] if k in ck.PITCH else k[0] + k[1] * 4]
        if not np.allclose(
            c.matrix(z, "command"), c.matrix(target, "command"), rtol=0, atol=1e-5
        ):
            raise ValueError("Pitch donor mismatch")
    return cases


def analyze(data, v):
    cells = grid(data)
    groups = {k: c.summarize(z, v) for k, z in cells.items()}
    before, after = ck.BASE
    changes = {}
    matches = {}
    for k in (*ck.PITCH, after):
        for ref in (before, after):
            if k != ref:
                changes[k + "-" + ref] = c.compare(cells[ref], cells[k], v)
    for i, k in enumerate(ck.PITCH):
        wanted = cells[ck.BASE[1 - i]]
        z = cells[k]
        matches[k] = dict(
            guarded=int(c.matrix(z, "guarded").sum()),
            shift=stats.stat(c.matrix(z, "offset")),
            base_error=stats.stat(
                abs(12 * np.log2(c.matrix(cells[ck.BASE[i]], "f50") / c.matrix(wanted, "f50")))
            ),
            error=stats.stat(abs(12 * np.log2(c.matrix(z, "f50") / c.matrix(wanted, "f50")))),
        )
    denom = c.matrix(cells[before], "n")
    raw = {"cer": np.stack([c.matrix(cells[k], "edits") for k in PANEL])}
    for m in ob.MODELS:
        for y in ("ind", "prompt", "f5ref"):
            raw[m + "_" + y] = np.stack([c.matrix(cells[k], m + "_" + y) for k in PANEL])
        raw[m + "_pairs"] = np.stack([stats.leave(c.vectors(cells[k], v, m)) for k in PANEL])
    out = {}
    marginal = []
    effects = []
    for name, matrix in raw.items():
        parts, mixes, err = measure(matrix, len(denom))
        q = out[name] = dict(terms={}, mixed={}, max_sum_error=err)
        for axis, terms in parts.items():
            row = q["terms"][axis] = {}
            for step, x in terms.items():
                item = row[step] = ci(x, name, denom)
                effects.append(effect(name, axis, step, item))
        for k, x in mixes.items():
            q["mixed"][k] = ci(x, name, denom)
            effects.append(effect(name, k, "mixed", q["mixed"][k]))
        for j, r in enumerate(cells[before]):
            marginal.append(
                dict(
                    metric=name,
                    unit="omitted" if name.endswith("_pairs") else "text",
                    uid=r["uid"],
                    n=r["n"],
                    **{k: float(z["average"][j]) for k, z in parts.items()},
                )
            )
        overall = changes[after + "-" + before]
        expected = (
            overall["cer"] if name == "cer" else overall[name.split("_")[0]][name.split("_")[1]]
        )
        for key in ("delta", "interval"):
            if not np.allclose(
                expected[key], q["terms"]["total"]["average"][key], atol=1e-10, rtol=0
            ):
                raise ValueError("Wrong direct contrast " + name)
    return (
        dict(groups=groups, changes=changes, matching=matches, contributions=out),
        marginal,
        effects,
    )


def effect(name, axis, step, q):
    low, high = q["interval"]
    return dict(metric=name, operation=axis, step=step, delta=q["delta"], low=low, high=high)


def main():
    path = st.CACHE / "measures/components.json"
    data = st.read(path)
    if data["prior"] != st.sha(st.CACHE / "measures/enrollment.json"):
        raise ValueError("Changed SV7 observations")
    if data["source"] != st.sha(ck.FILE) or data["code"] != st.sha(st.HERE / "part_check.py"):
        raise ValueError("Changed observations")
    items, v, _ = ck.load()
    if [r["id"] for r in data["data"]] != [r["id"] for r in items if r["panel"] != "real"]:
        raise ValueError("Measurements missing")
    out, marginal, effects = analyze(data["data"], v)
    out.update(code=st.sha(st.HERE / "part_results.py"), source=st.sha(path))
    st.save(ob.DOC / "components-summary.json", out)
    st.store(ob.DOC / "components-marginals.csv", ob.table(marginal))
    st.store(ob.DOC / "components-effects.csv", ob.table(effects))
    st.store(ob.DOC / "components-changes.csv", ob.table(list(c.paired(out))))
    print(len(out["groups"]), "conditions", len(effects), "effects")


if __name__ == "__main__":
    main()
