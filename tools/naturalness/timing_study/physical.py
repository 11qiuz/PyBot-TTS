"""Paired text-level comparisons before and after matching realized spectral distance."""

import csv
import numpy as np
from ..similarity_study import study as st, observations as ob, part_results as pr, stats
from . import score, physical_check as ck, effects, base as b
from .base import check

MEASURES = ("hellinger40", "hellinger20", "level_db40", "level_db20")
MODELS = tuple(m + "_" + j for m in ob.MODELS for j in ("ind", "prompt"))
CATEGORIES = (*MODELS, *MEASURES, "cer", "gain_db", "f0st")


def paired(origin, edge, inside):
    check(all(len(z) == 22 for z in (origin, edge, inside)), "Incomplete design")
    for z in (edge, inside):
        check(
            all(
                all(x[k] == r[k] for k in ("uid", "text", "frames", "seed", "n", "carrier"))
                for x, r in zip(origin, z, strict=True)
            ),
            "Mismatched word",
        )

    def series(seq, metric):
        if metric == "cer":
            return np.asarray([r["edits"] for r in seq], float)
        if metric == "f0st":
            return np.array(
                [abs(12 * np.log2(r["f50"] / x["f50"])) for x, r in zip(origin, seq, strict=True)]
            )
        if metric in MODELS:
            return np.array([x[metric] - r[metric] for x, r in zip(origin, seq, strict=True)])
        return np.asarray([r[metric] for r in seq], float)

    return {k: tuple(series(q, k) for q in (edge, inside)) for k in CATEGORIES}


def compare(data):
    base = {k: edge - inside for k, (edge, inside) in data["control"].items()}
    output = {k: edge - inside for k, (edge, inside) in data["physical"].items()}
    change = {k: output[k] - v for k, v in base.items()}
    return dict(control=base, physical=output, difference=change)


def setup():
    h = ck.version(offline=False)
    src = st.read(ck.RAW)
    check(
        src["version"] == h
        and src["source"] == st.sha(ck.FILE)
        and src["groups"] == {k: st.sha(ck.receipt(k)) for k in ob.judge.GROUPS},
        "Changed score",
    )
    check(ob.table(src["data"]) == (b.DATA / "physical-new.csv").read_bytes(), "Changed table")
    inputs = ck.inputs()
    with ck.destination():
        vec, words = score.load(inputs, h)
    _, centers = ob.targets(inputs, vec)
    original = st.read(score.RAW)["data"]
    pre = {
        (r["uid"], r["carrier"], r["shape"]): dict(r)
        for r in original
        if r["shape"] in ("000", *ck.TREATMENTS)
    }
    incoming = {(r["uid"], r["carrier"]): dict(r) for r in src["data"]}
    with (b.DATA / "waveform.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            k = (row["uid"], int(row["carrier"]), row["shape"])
            if k in pre:
                check(pre[k]["sha256"] == row["sha256"], "Original file changed")
                pre[k].update({s: float(row[s]) for s in MEASURES})
    signal = st.read(ck.SOUND)
    current = st.read(ck.FILE)
    previous = st.read(b.MANIFEST)
    for (u, t, key), r in pre.items():
        r["gain_db"] = previous["metadata"][u + "_" + str(t)]["actions"][key]["gain_db"]
        r["coefficient"] = 1.0 if key != "000" else 0.0
    for q in signal["measured"]:
        u, t = q["uid"], q["carrier"]
        z = incoming[u, t]
        code = z["sha256"]
        check(q["sha256"] == code and z["prediction"] == words[code], "Missing measurement")
        check(
            all(
                abs(float(vec[code][m] @ centers["welt", j]) - z[m + "_" + j]) < 1e-12
                for m in ob.MODELS
                for j in ("ind", "prompt")
            ),
            "Embedding mismatch",
        )
        z.update({k: q[k] for k in MEASURES})
        meta = current["metadata"][u + "_" + str(t)]
        z["gain_db"] = z["coefficient"] * meta["base_dose"]
        ref = pre[u, t, z["shape"]]
        check(abs(ref["gain_db"] - meta["base_dose"]) < 1e-10, "Unexpected dose")
        for k, v in zip(ck.TREATMENTS, ("edge", "inside"), strict=True):
            check(abs(pre[u, t, k]["hellinger40"] - meta[v]) < 1e-12, "Wrong reference")
    check(len(pre) == 132 and len(incoming) == 44, "Coverage")
    return pre, incoming, h


def run():
    pre, incoming, ver = setup()
    old = st.read(b.DATA / "summary.json")
    allrows = []
    statsrows = []
    sign = {}
    groups = {}
    pairs = []
    for t in (0, 1):
        ids = sorted(u for u, idx in incoming if idx == t)
        baseline = [pre[u, t, "000"] for u in ids]
        den = np.array([z["n"] for z in baseline])
        check(len(ids) == len(set(ids)) == 22 and int(den.sum()) == 300, "Sample changed")
        collections = {}
        for mode in ("control", "physical"):
            conditions = []
            for k in ck.TREATMENTS:
                y = [
                    (
                        incoming[u, t]
                        if mode == "physical" and incoming[u, t]["shape"] == k
                        else pre[u, t, k]
                    )
                    for u in ids
                ]
                conditions.append(y)
                group = f"{t}.{mode}.{k}"
                groups[group] = dict(
                    n=22, cer=stats.cer(y), adjusted=sum(z["coefficient"] < 1 for z in y)
                )
                for field in (*MODELS, *MEASURES, "gain_db", "coefficient", "f50", "rms_db"):
                    groups[group][field] = stats.stat([z[field] for z in y])
                allrows.extend([dict(comparison=mode, **z) for z in y])
            collections[mode] = paired(baseline, *conditions)
        terms = compare(collections)
        for mode, block in terms.items():
            groups[f"{t}.{mode}"] = {}
            for k, x in block.items():
                r = pr.ci(x, k, den)
                groups[f"{t}.{mode}"][k] = r
                if mode == "physical" and k.endswith("_ind"):
                    sign[f"{t}.{k}"] = effects.sign(x)
                if mode == "control" and k in (*MODELS, "cer"):
                    check(
                        abs(old["terms"][f"{t}.{k}"]["matched_IE"]["delta"] + r["delta"]) < 1e-10,
                        "Sign or group mismatch",
                    )
                statsrows.append(
                    dict(
                        carrier=t,
                        mode=mode,
                        metric=k,
                        delta=r["delta"],
                        lo=r["interval"][0],
                        hi=r["interval"][1],
                    )
                )
            for i, u in enumerate(ids):
                pairs.append(
                    dict(
                        carrier=t,
                        uid=u,
                        comparison=mode,
                        n=int(den[i]),
                        **{k: float(x[i]) for k, x in block.items()},
                    )
                )
        calib = terms["physical"]["hellinger40"]
        groups[str(t) + ".quality"] = dict(
            max_abs=float(np.max(abs(calib))),
            passed=int(np.sum(abs(calib) < 1e-5)),
            new_unique=len({incoming[u, t]["sha256"] for u in ids}),
        )
    check(len(sign) == 6 and len(allrows) == 176, "Wrong family")
    for k, p in effects.holm({k: q["p"] for k, q in sign.items()}).items():
        sign[k]["holm"] = p
    ret = dict(
        version=ver,
        groups=groups,
        signs=sign,
        source=st.sha(ck.RAW),
        code=st.sha(b.HERE / "physical.py"),
    )
    for name, rows in (
        ("physical-cells", allrows),
        ("physical-effects", statsrows),
        ("physical-contrasts", pairs),
    ):
        st.store(b.DATA / (name + ".csv"), ob.table(rows))
    st.save(b.DATA / "physical.json", ret)
    print("Positions", len(allrows), groups["0.quality"], groups["1.quality"])


if __name__ == "__main__":
    run()
