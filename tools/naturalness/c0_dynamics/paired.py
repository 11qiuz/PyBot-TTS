"""Paired reporting for the six within-speaker TRAIN strata and the DEV22 panel."""

from __future__ import annotations

from collections import defaultdict
import csv
import time
import numpy as np
from .stats import bootstrap
from .domain_study import weights
from .corpus import DOCS, SPEAKERS, save
from .control import stream


def matrix(rows, text=False):
    if text:
        prompts = sorted({(r["corpus"], r["uid"]) for r in rows})
        speakers = sorted({r["sp"] for r in rows})
        if (len(speakers), len(prompts), len(rows), sum(t[0] == "dev10" for t in prompts)) != (
            5,
            22,
            110,
            10,
        ):
            raise ValueError("Unbalanced R5.2 development panel")
        lookup = {(r["corpus"], r["uid"], r["sp"]): i for i, r in enumerate(rows)}
        return {s: np.array([lookup[g, u, s] for g, u in prompts]) for s in speakers}
    lookup = defaultdict(list)
    for i, r in enumerate(rows):
        lookup[r["sp"]].append(i)
    if (
        len({len(ix) for ix in lookup.values()}) != 1
        or set(lookup) != set(SPEAKERS)
        or len({r["uid"] for r in rows}) != len(rows)
    ):
        raise ValueError("Unbalanced TRAIN")
    return {s: np.array(lookup[s]) for s in SPEAKERS}


def summaries(x, keys, index, *, text=False, primary=(), n_primary=0):
    """Compute each column from whole utterances only."""
    if x.shape != (sum(map(len, index.values())), len(keys)) or not np.isfinite(x).all():
        raise ValueError("Wrong panel or non-finite measures")
    y = np.stack([x[ix] for ix in index.values()])
    out = {}
    for voice, group in (
        (("all", y), ("clones", y[np.array(list(index)) != "studio"])) if text else (("all", y),)
    ):
        avg = group.mean(axis=(0, 1))
        if text:
            boot = weights() @ group.mean(0)
        else:
            boot = bootstrap(tuple(map(len, index.values()))) @ group.reshape(-1, len(keys))
        low, high = np.quantile(boot, [0.025, 0.975], axis=0)
        for j, k in enumerate(keys):
            adjust = k in primary and voice == ("clones" if text else "all")
            tail = 0.025 / n_primary if adjust else 0.025
            if adjust:
                low[j], high[j] = np.quantile(boot[:, j], [tail, 1 - tail])
            d = dict(
                mean=float(avg[j]),
                lo=float(low[j]),
                hi=float(high[j]),
                coverage=1.0 - 2.0 * tail,
                negative=int(np.sum(group[:, :, j] < 0.0)),
            )
            if text:
                d["negative_texts"] = int(np.sum(group[:, :, j].mean(0) < 0))
            if voice == "all":
                d["by_speaker"] = {s: float(v[:, j].mean()) for s, v in zip(index, y, strict=True)}
                out[k] = d
            else:
                out[k]["clones"] = d
    return out


def describe(rows, pairs, *, text=False, primary=()):
    index = matrix(rows, text)
    arms = list(rows[0]["scores"])
    keys = list(rows[0]["scores"][arms[0]])
    if any(
        set(r["scores"]) != set(arms) or any(set(m) != set(keys) for m in r["scores"].values())
        for r in rows
    ):
        raise ValueError("Panel schema changed")
    x = {a: np.array([[r["scores"][a][k] for k in keys] for r in rows], float) for a in arms}
    means = {a: summaries(z, keys, index, text=text) for a, z in x.items()}
    contrasts = {}
    for a, b in pairs:
        select = [
            m
            for family, left, right, m in primary
            if left == a and right == b and family == ("text" if text else "train")
        ]
        contrasts[a + "-" + b] = summaries(
            x[a] - x[b], keys, index, text=text, primary=select, n_primary=len(primary)
        )
    return dict(
        count=len(rows), sites=sum(r["sites"] for r in rows), scores=means, contrasts=contrasts
    )


def export(name, rows, summary, dest=DOCS):
    fields = list(dict.fromkeys(k for r in rows for v in r["scores"].values() for k in v))
    with (dest / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["corpus", "speaker", "uid", "arm", "sites", *fields])
        for r in rows:
            for a, vals in r["scores"].items():
                w.writerow(
                    [
                        r["corpus"],
                        r["sp"],
                        r["uid"],
                        a,
                        r["sites"],
                        *(vals.get(k, "") for k in fields),
                    ]
                )
    save(dest / (name + ".json"), summary)


def collect(jobs, workers, one):
    t = time.monotonic()
    rows = []
    for r in stream(one, jobs, workers):
        rows.append(r)
        if len(rows) % 12 == 0 or len(rows) == len(jobs):
            print(len(rows), round(time.monotonic() - t, 1), flush=True)
    return rows
