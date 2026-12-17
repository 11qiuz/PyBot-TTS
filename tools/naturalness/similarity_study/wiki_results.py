"""SV6 re-evaluation. No wave generation and no feedback into any synthesis path."""

from __future__ import annotations

import argparse
import numpy as np

from . import (
    study as st,
    observations as ob,
    registry as reg,
    wiki_check as wk,
    collect,
    stats,
    crosscheck as ck,
    cross_results,
)


def bootstrap(old, new, real):
    # Project each reference separately, then normalize after each resampled sum.
    a, b, z = (stats.unit_vectors(r) for r in (old, new, real))
    n, k = len(a), len(z)
    if len(b) != n or a.shape != b.shape or k != 12:
        raise ValueError("Paired grid required")
    ref = (
        np.random.default_rng(85073).multinomial(k, np.ones(k) / k, size=stats.REPS).astype(float)
    )
    scale = np.sqrt(((ref @ (z @ z.T)) * ref).sum(axis=1))
    if not (scale > 1e-6).all():
        raise ValueError("Empty resampled center")
    s = (b - a) @ z.T
    scores = (stats.weights(n) @ s / n * ref).sum(1) / scale
    x = s.mean(axis=0)
    return dict(
        delta=float((b - a).mean(axis=0) @ ob.center(z)),
        interval=stats.distribution(scores),
        fixed_text_interval=stats.distribution(ref @ x / scale),
        single_deltas=stats.stat(x),
        improved_anchors=int((x > 0).sum()),
        first=float((b - a).mean(axis=0) @ ob.center(z[:6])),
        last=float((b - a).mean(axis=0) @ ob.center(z[6:])),
    )


def supplement(panel):
    if panel == "crossing":
        q, v, _ = ck.load()
    else:
        q, v, _ = ob.load(panel)
    anchor, w = wk.load()
    if set(v) & set(w):
        raise ValueError("Repeated content")
    v.update(w)
    refs, centers = ob.targets(q + anchor, v)
    if any(len(refs[s, "ind"]) != 12 for s in st.SP):
        raise ValueError("Unbalanced anchors")
    raw = st.CACHE / "measures" / (panel + ".json")
    data = st.read(raw)["data"]
    if [r["id"] for r in q if r["panel"] != "real"] != [r["id"] for r in data]:
        raise ValueError("Unmatched stimuli")
    for r in data:
        for m in ob.MODELS:
            x = v[r["sha256"]][m]
            owned = centers[r["sp"], "ind", m]
            z = float(x @ owned)
            if m + "_ind" in r and abs(r[m + "_ind"] - z) > 1.0e-10:
                raise ValueError("Welt changed")
            r[m + "_ind"] = z
            r[m + "_individual"] = float(np.mean([x @ v[k][m] for k in refs[r["sp"], "ind"]]))
            distance = {s: float(x @ centers[s, "ind", m]) for s in st.SP if s != r["sp"]}
            r[m + "_nearest"] = max(distance, key=distance.get)
            r[m + "_ind_margin"] = z - max(distance.values())
            r[m + "_ind_first"] = int(r[m + "_ind_margin"] > 0)
    return data, refs, centers, v, st.sha(raw)


def real_rows(refs, centers, v):
    data = {}
    for sp in st.SP:
        d = data[sp] = {}
        for m in ob.MODELS:
            x = np.stack([v[k][m] for k in refs[sp, "ind"]])
            y = np.stack([v[k][m] for k in refs[sp, "prompt"]])
            centroid = centers[sp, "ind", m]
            loo = [float(a @ ob.center(np.delete(x, i, axis=0))) for i, a in enumerate(x)]
            d[m] = dict(
                within=stats.stability(x),
                loo=stats.stat(loo),
                half_cos=float(ob.center(x[:6]) @ ob.center(x[6:])),
                prompt_to_ind=stats.stat(y @ centroid),
                real_pairs=stats.stat((x @ y.T).ravel()),
                other_ind={s: float(centroid @ centers[s, "ind", m]) for s in st.SP if s != sp},
                other_single={s: stats.stat(x @ centers[s, "ind", m]) for s in st.SP if s != sp},
            )
    return data


def main_grid(rows, refs, centers, v):
    groups = {}
    changes = {}
    outcome = {}
    real = real_rows(refs, centers, v)
    for sp in st.SP:
        for label, corpora, reference, arms in (
            ("full", None, "r52", reg.BASE),
            ("act", reg.FOCUS, "stage", ("stage", *reg.ACT)),
            ("fixed", reg.FOCUS, "read", ("read", *reg.SEED, *reg.PITCH)),
            *((name, [name], "r52", ("r52", "read")) for name in reg.CORPORA),
        ):
            base = collect.selected(rows, sp, reference, corpora)
            for arm in arms:
                key = sp + "." + label + "." + arm
                raw = collect.selected(rows, sp, arm, corpora)
                a, b = collect.series(base, raw)
                g = groups[key] = dict(count=len(b))
                for m in ob.MODELS:
                    g[m] = {
                        name: stats.stat(collect.matrix(b, m + "_" + name))
                        for name in ("prompt", "ind", "individual", "ind_margin", "ind_first")
                    }
                if arm != reference:
                    changes[key + "-" + reference] = collect.compare(a, b, v)
                if label == "full" and arm == "read":
                    d = outcome[sp] = {}
                    for m in ob.MODELS:
                        trial = bootstrap(
                            collect.vectors(a, v, m),
                            collect.vectors(b, v, m),
                            np.stack([v[k][m] for k in refs[sp, "ind"]]),
                        )
                        if (
                            abs(
                                trial["delta"] - changes[key + "-" + reference][m]["ind"]["delta"]
                            )
                            > 1.0e-9
                        ):
                            raise ValueError("Contrasts differ")
                        d[m] = trial
    original = st.read(ob.DOC / "main-summary.json")
    for key, g in groups.items():
        if key.startswith("welt."):
            for m in ob.MODELS:
                if abs(g[m]["ind"]["mean"] - original["groups"][key][m]["ind"]["mean"]) > 1.0e-10:
                    raise ValueError("Welt mismatch")
    return dict(real=real, groups=groups, changes=changes, both=outcome)


def run(panel):
    data, refs, c, v, h = supplement(panel)
    if panel == "main":
        out = main_grid(data, refs, c, v)
    elif panel == "crossing":
        out = cross_results.measure(data, v)
    elif panel == "contexts":
        out = collect.measure_contexts(data, v)
    else:
        raise ValueError(panel)
    out.update(supplement=st.sha(wk.hd.FILE), source=h, code=st.sha(st.HERE / "wiki_results.py"))
    base = ob.DOC / ("holdout-" + panel)
    st.save(base.with_suffix(".json"), out)
    keys = [
        "id",
        "sha256",
        "sp",
        "target",
        "corpus",
        "uid",
        "arm",
        *(
            m + "_" + k
            for m in ob.MODELS
            for k in ("prompt", "ind", "individual", "nearest", "ind_margin", "ind_first")
        ),
    ]
    st.store(base.with_suffix(".csv"), ob.table([{k: r[k] for k in keys} for r in data]))
    st.store(base.with_name(base.name + "-changes.csv"), ob.table(list(collect.paired(out))))
    print(panel, len(data), len(out["changes"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel", choices=("main", "contexts", "crossing"))
    run(p.parse_args().panel)
