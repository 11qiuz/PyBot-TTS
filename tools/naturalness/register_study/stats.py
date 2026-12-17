"""Paired, utterance-weighted estimates. Strata are fixed, speakers are kept separate."""

from __future__ import annotations
from functools import lru_cache
from io import StringIO
import csv
import numpy as np
from ..c0_dynamics.corpus import save
from .corpus import DOCS

REPEATS = 20000


@lru_cache(maxsize=16)
def weights(sizes):
    if not sizes or min(sizes) < 1:
        raise ValueError("Empty resampling cell")
    rng = np.random.default_rng(16120614)
    return np.column_stack(
        [rng.multinomial(n, np.full(n, 1 / n), size=REPEATS) for n in sizes]
    ) / sum(sizes)


def summarize(values, sizes, n=1):
    x = np.asarray(values, dtype=float)
    if x.shape != (sum(sizes),) or not np.isfinite(x).all():
        raise ValueError("Wrong paired vectors")
    tail = 0.025 / n
    lo, hi = np.quantile(weights(sizes) @ x, [tail, 1 - tail])
    return dict(
        mean=float(x.mean()),
        median=float(np.median(x)),
        lo=float(lo),
        hi=float(hi),
        coverage=1 - 2 * tail,
        negative=int((x < 0).sum()),
        zero=int((x == 0).sum()),
    )


def describe(records, main, extras=()):
    strata = tuple(dict.fromkeys(r["part"] for r in records))
    ordered = [r for s in strata for r in records if r["part"] == s]
    sizes = tuple(sum(r["part"] == s for r in records) for s in strata)
    labels = list(records[0]["scores"])
    metrics = list(records[0]["scores"][labels[0]])
    if (
        len(set(r["uid"] for r in records)) != len(ordered)
        or any(set(r["scores"]) != set(labels) for r in ordered)
        or any(set(z) != set(metrics) for r in ordered for z in r["scores"].values())
    ):
        raise ValueError("Unbalanced comparison panel")
    data = {a: {k: np.array([r["scores"][a][k] for r in ordered]) for k in metrics} for a in labels}
    means = {a: {k: float(x.mean()) for k, x in d.items()} for a, d in data.items()}
    tests = tuple((*main, *extras))
    if len(set(tests)) != len(tests):
        raise ValueError("Duplicate contrast")
    contrasts = {}
    for a, b, k in tests:
        x = data[a][k] - data[b][k]
        contrasts.setdefault(a + "-" + b, {})[k] = summarize(
            x, sizes, len(main) if (a, b, k) in main else 1
        )
    return dict(
        count=len(records),
        strata=dict(zip(strata, sizes, strict=True)),
        means=means,
        contrasts=contrasts,
        primary=main,
    )


def raw(records):
    labels = list(records[0]["scores"])
    fields = list(records[0]["scores"][labels[0]])
    buffer = StringIO(newline="")
    out = csv.writer(buffer, lineterminator="\n")
    out.writerow(["sp", "part", "uid", "arm", *fields])
    for r in records:
        for arm in labels:
            z = r["scores"][arm]
            vals = [float(z[k]) for k in fields]
            if not np.isfinite(vals).all():
                raise ValueError("Nonfinite measure")
            out.writerow([r["sp"], r["part"], r["uid"], arm, *vals])
    return buffer.getvalue().encode("utf8")


def export(name, records, summary):
    path = DOCS / (name + ".csv")
    body = raw(records)
    if path.exists() and path.read_bytes() != body:
        raise ValueError("Result table changed")
    if not path.exists():
        path.write_bytes(body)
    file = DOCS / (name + ".json")
    if not file.exists():
        save(file, summary)
    import json

    if json.loads(file.read_text(encoding="utf8")) != json.loads(json.dumps(summary)):
        raise ValueError("Result report changed")
