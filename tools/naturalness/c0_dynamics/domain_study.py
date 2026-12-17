"""Check transport of output constraints. A text proxy is examined against paired C0 first."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import time

import numpy as np

from .control import load, select, stream, clean
from .corpus import DOCS, read, save, reference
from .decoding import make, final, reverse_voice
from .domain import ROOT, create, neighborhood, observe
from .expected import calculate
from .features import bands, context
from .intervention import PAD
from .inverse import Rule
from .moment_fit import predict
from .moment_study import version
from .public import examples, pcm_hash, load_public, Example
from .readout import rms
from .stats import summarize
from .study_lock import lock

PAIRS = (("power", "base"), ("joint", "base"), ("joint", "power"), ("joint", "reverse"))
ARMS = ("base", "power", "joint", "reverse")


def verify(record=False):
    version()
    return lock(
        "domain",
        ("domain", "domain_study", "public"),
        extra=(DOCS / "joint-lock.json",),
        record=record,
        started=ROOT.exists(),
    )


def emissions(c, seed, speaker, guard):
    engine = make(c, seed, guard)
    target = predict(calculate(c), speaker)
    return engine.origin, {
        "base": engine.initial.normalized,
        "power": final(engine, target, rule=Rule(correlation=False))[0],
        "joint": final(engine, target)[0],
        "reverse": final(engine, reverse_voice(target, c))[0],
    }


def identity(row):
    if isinstance(row, Example):
        return row.sp, row.uid, row.corpus, row.digest
    if row["fold"] != "restore":
        raise ValueError("C0 proxy validation is restricted to restore")
    return row["sp"], row["uid"], "restore", row["source"]


def address(row):
    sp, uid, group, _ = identity(row)
    return ROOT / group / (sp + "_" + uid + ".json")


def one(job):
    row, tag = job
    text = isinstance(row, Example)
    sp, uid, group, source = identity(row)
    dest = address(row)
    if dest.exists():
        out = read(dest)
        if (out["version"], out["source"]) != (tag, source):
            raise ValueError("Obsolete trial")
        return out
    if text:
        c = load_public(row)
        origin, waves = emissions(c, row.seed, "BZ" if sp == "studio" else "transfer", 0)
        if pcm_hash(waves["base"]) != source:
            raise ValueError("Not frozen R5.2")
    else:
        c = load(row)
        origin, waves = emissions(c, row["seed"], sp, PAD)
    # The target waveform (C0 only) and the bank are used only here, after synthesis.
    ix, radius, expected = neighborhood(c, tag)
    scores = {}
    if not text:
        ref = reference(row)
        v, truth, energy = observe(c, ref, 0, tag, ix, expected)
        actual = context(bands(ref, len(c.voiced), 0))[ix]
        scores["recording"] = v
    for name, y in waves.items():
        if y.shape != waves["base"].shape or not np.all(np.isfinite(y)) or np.max(abs(y)) > 1:
            raise ValueError("Invalid output")
        v, z, u = observe(c, y, origin, tag, ix, expected)
        if not text:
            v["actual"] = rms(z - truth)
            v["actual_one"] = rms(z[:, :2] - truth[:, :2])
            v["actual_three"] = rms(z[:, 2:] - truth[:, 2:])
            v["actual_power"] = float(np.std(u - energy))
            v["actual_context"] = rms(context(bands(y, len(c.voiced), origin))[ix] - actual)
        scores[name] = v
    out = dict(
        sp=sp,
        uid=uid,
        corpus=group,
        source=source,
        version=tag,
        sites=len(ix),
        radius=radius.tolist(),
        scores=scores,
    )
    clean()
    save(dest, out)
    return out


@lru_cache(maxsize=1)
def weights():
    rng = np.random.default_rng(411957)
    return np.column_stack([rng.multinomial(n, np.ones(n) / n, size=10000) for n in (10, 12)]) / 22


def text_summary(rows, values):
    prompts = sorted({(r["corpus"], r["uid"]) for r in rows})
    sp = sorted({r["sp"] for r in rows})
    if (len(rows), len(sp), len(prompts), sum(p[0] == "dev10" for p in prompts)) != (
        110,
        5,
        22,
        10,
    ):
        raise ValueError("Incomplete R5.2 development set")
    d = {(r["corpus"], r["uid"], r["sp"]): x for r, x in zip(rows, values, strict=True)}
    arr = np.array([[d[g, u, s] for s in sp] for g, u in prompts])
    if not np.all(np.isfinite(arr)):
        raise ValueError("Numerical failure")
    a = arr.mean(axis=1)
    lo, hi = np.quantile(weights() @ a, [0.025, 0.975])
    return dict(
        mean=float(a.mean()),
        lo=float(lo),
        hi=float(hi),
        negative=int((arr < 0.0).sum()),
        texts_lower=int((a < 0.0).sum()),
        by_speaker=dict(zip(sp, arr.mean(0).tolist(), strict=True)),
    )


def summarize_group(rows, text):
    def report(values):
        if text:
            return text_summary(rows, values)
        group = defaultdict(list)
        for r, value in zip(rows, values, strict=True):
            group[r["sp"]].append(value)
        out = summarize(group)
        out["negative"] = int(np.sum(np.asarray(values) < 0.0))
        return out

    scores = {}
    contrasts = {}
    for name in rows[0]["scores"]:
        scores[name] = {
            k: report([r["scores"][name][k] for r in rows]) for k in rows[0]["scores"][name]
        }
    for a, b in PAIRS:
        delta = {
            k: np.array([r["scores"][a][k] - r["scores"][b][k] for r in rows]) for k in scores[a]
        }
        out = {k: report(x) for k, x in delta.items()}
        if not text:
            for s, t in (
                ("command", "actual_power"),
                ("neighbors", "actual"),
                ("trajectory", "actual_context"),
                ("one", "actual_one"),
                ("three", "actual_three"),
            ):
                out[s]["agreement"] = report(((delta[s] < 0) == (delta[t] < 0)).astype(float))
                out[s]["correlation"] = float(np.corrcoef(delta[s], delta[t])[0, 1])
        contrasts[a + "-" + b] = out
    return dict(
        count=len(rows),
        sites=sum(r["sites"] for r in rows),
        coverage=report([r["coverage"] for r in rows]),
        scores=scores,
        contrasts=contrasts,
    )


def export(rows, tag):
    calibration = [r for r in rows if r["corpus"] == "restore"]
    synth = [r for r in rows if r["corpus"] != "restore"]
    if len(calibration) != 72 or len(synth) != 110:
        raise ValueError("Unbalanced")
    threshold = float(np.percentile(np.concatenate([r["radius"] for r in calibration]), 95))
    for r in rows:
        r["coverage"] = float(np.mean(np.array(r["radius"]) <= threshold))
    ans = dict(
        version=tag,
        radius=threshold,
        restore=summarize_group(calibration, False),
        text=summarize_group(synth, True),
    )
    save(DOCS / "domain.json", ans)
    fields = list(calibration[0]["scores"]["base"])
    with (DOCS / "domain.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["corpus", "speaker", "uid", "arm", "sites", "coverage", *fields])
        for r in rows:
            for a, v in r["scores"].items():
                w.writerow(
                    [
                        r["corpus"],
                        r["sp"],
                        r["uid"],
                        a,
                        r["sites"],
                        r["coverage"],
                        *(v.get(k, "") for k in fields),
                    ]
                )
    for name in ("restore", "text"):
        q = ans[name]
        print(name, q["sites"], round(q["coverage"]["mean"], 3))
        for arm, m in q["scores"].items():
            print(
                arm,
                *(
                    round(m[k]["mean"], 4)
                    for k in (
                        "command",
                        "neighbors",
                        "trajectory",
                        "minimum_missing",
                        "minimum_octave",
                        "first_far",
                        "actual",
                    )
                    if k in m
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["record", "verify", "run", "report"])
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    tag = verify(args.task == "record")
    print(tag, flush=True)
    if args.task in ("run", "report"):
        items = [*select(["restore"]), *examples()]
        if args.task == "report" and any(not address(r).is_file() for r in items):
            raise ValueError("Incomplete")
        start = time.monotonic()
        if args.task == "run":
            print(
                "Atlas",
                sum(stream(create, [(r, tag) for r in select(["test"])], args.workers)),
                flush=True,
            )
        rows = []
        for row in stream(one, [(r, tag) for r in items], args.workers):
            rows.append(row)
            if len(rows) % 12 == 0:
                print(len(rows), round(time.monotonic() - start, 1), flush=True)
        export(rows, tag)
