"""W69c. Validate a contrast before looking at text-only synthesis. Aggregate statistics only."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import clean, stream
from ..c0_dynamics.corpus import read, reference
from . import study as st, rimes, meter

NAME = "validation"
INDEX = st.DOCS / (NAME + ".json")


def tag(record=False):
    return st.lock(NAME, (NAME, "meter", "rimes", "clocks", "panel"), record, (rimes.INDEX,))


def extract(rows):
    a = []
    for r in rows:
        y = reference(r)
        i, m, b = r["span"]
        q = meter.observe(y, (i, m, b))
        clipped = meter.observe(y, (i, m, b - 2))
        a.append((q["bands"], q["poles"], q["level"], clipped["bands"]))
    clean()
    return a


def observations(rows, workers):
    items = [x for p in rows for x in p]
    jobs = [items[i : i + 36] for i in range(0, len(items), 36)]
    seq = [v for batch in stream(extract, jobs, workers) for v in batch]
    return [
        np.stack(a).reshape((len(rows), 2, *np.shape(a[0]))).round(8)
        for a in zip(*seq, strict=True)
    ]


def check(s):
    return s["auc"] >= 0.75 and s["balanced"] >= 0.65 and s["interval"][0] > 0.5


def slices(pairs):
    for key, fn in (
        ("no_gap", lambda y, x: not y["released"]),
        ("same_next", lambda y, x: y["nxt"] == x["nxt"]),
        ("equal", lambda y, x: y["dt"] == x["dt"]),
        ("brief", lambda y, x: max(y["dt"], x["dt"]) <= 25),
        ("shorter_ian", lambda y, x: y["dt"] <= x["dt"]),
        ("t", lambda y, x: y["onset"] == "t"),
        ("d", lambda y, x: y["onset"] == "d"),
    ):
        mask = [fn(y, x) for y, x in pairs]
        if sum(mask) >= 12:
            yield key, mask
    for s in sorted({p[0]["sp"] for p in pairs}):
        if s != "BZ":
            yield s, [p[0]["sp"] == s for p in pairs]


def evaluate(pairs, workers):
    flat = [p for v in pairs.values() for p in v]
    if any(y["rime"] != "ian" or x["rime"] != "ie" or y["uid"] == x["uid"] for y, x in flat):
        raise ValueError("Class ordering")
    bands, poles, level, crop = observations(flat, workers)
    # Never share calibration speakers or t/d sentences with test panels.
    n = len(pairs["fit"])
    models = {k: meter.fit((poles if k == "pole" else bands)[:n], k) for k in meter.MODES}
    raw = {k: meter.apply(poles if k == "pole" else bands, m) for k, m in models.items()}
    raw.update(
        reverse=meter.apply(bands[:, :, ::-1], models["path"]),
        crop10=meter.apply(crop, models["path"]),
    )
    out = {}
    a = 0
    for g, rows in pairs.items():
        b = a + len(rows)
        metrics = {k: meter.accuracy(v[a:b]) for k, v in raw.items()}
        parts = {p: meter.accuracy(raw["path"][a:b][mask]) for p, mask in slices(rows)}
        out[g] = dict(metrics=metrics, parts=parts)
        if g == "fit":
            out[g].update(
                means=bands[a:b].mean(axis=0).tolist(), levels=level[a:b].mean(axis=0).tolist()
            )
        a = b
    gates = {k: all(check(out[g]["metrics"][k]) for g in ("bz", "dental", "male")) for k in raw}
    return dict(models=models, groups=out, passed=gates)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    print(h, flush=True)
    if a.task in ("run", "report"):
        if a.task == "report" and not INDEX.exists():
            raise FileNotFoundError(INDEX)
        d = read(rimes.INDEX)
        if (
            d["version"] != rimes.tag()
            or tuple(d["pairs"]) != rimes.GROUPS
            or d["counts"] != rimes.summary(d["pairs"])
        ):
            raise ValueError("Bad match manifest")
        q = evaluate(d["pairs"], a.workers)
        st.preserve(INDEX, dict(version=h, **q))
        for k, v in q["groups"].items():
            print(k, v["metrics"]["path"])
        print(q["passed"])


if __name__ == "__main__":
    main()
