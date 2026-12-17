"""Calibrate readouts on C0, then measure R5.2 DEV22 without assuming a matched human utterance."""

from __future__ import annotations
import argparse

import numpy as np

from ..c0_dynamics import domain, domain_study, paired, public, stats
from ..c0_dynamics.control import clean, load, select
from ..c0_dynamics.corpus import read, save, reference
from ..c0_dynamics.readout import rms
from . import atlas, depth, moments, synth
from .corpus import CACHE, DOCS
from .evaluation import compare
from .registry import lock

ROOT = CACHE / "transfer-study"
PAIRS = (
    ("local", "base"),
    ("local", "flat"),
    ("local", "reverse"),
    ("anchor", "base"),
    ("anchor", "local"),
    ("joint", "anchor"),
    ("joint", "base"),
    ("joint", "local"),
)
MAIN = (
    ("local", "base", "pulse"),
    ("local", "base", "kurtosis"),
    ("local", "base", "sync"),
    ("local", "flat", "pulse"),
    ("local", "reverse", "pulse"),
    ("local", "raw", "pulse"),
    ("local", "base", "minimum_far"),
    ("anchor", "base", "command"),
    ("anchor", "local", "pulse"),
    ("joint", "anchor", "neighbors"),
    ("joint", "anchor", "minimum_missing"),
    ("joint", "local", "first_far"),
)


def verify(record=False):
    domain_study.verify()
    return lock(
        "transfer",
        ("labels", "features", "depth", "evaluation", "moments", "atlas", "synth", "transfer"),
        record=record,
        observed=ROOT.exists(),
        extra=tuple(DOCS / (name + "-lock.json") for name in ("depth", "controls")),
        models=depth.files() + moments.files() + [atlas.path(r) for r in select(["test"])],
    )


def path(row):
    sp, uid, group, _ = domain_study.identity(row)
    return ROOT / group / (sp + "_" + uid + ".json")


def one(job):
    row, tag, dtag = job
    text = isinstance(row, public.Example)
    sp, uid, group, source = domain_study.identity(row)
    dest = path(row)
    if dest.exists():
        entry = read(dest)
        if (entry["version"], entry["source"], entry["sp"], entry["uid"]) != (tag, source, sp, uid):
            raise ValueError("Stale proxy trial")
        return entry
    if text:
        c, seed, key = public.load_public(row), row.seed, ("BZ" if sp == "studio" else "transfer")
    else:
        c, seed, key = load(row), row["seed"], sp
    engine = synth.Renderer(c, seed, key, text=text)
    takes = {arm: engine.render(arm) for arm in (synth.TEXT_ARMS if text else synth.ARMS)}
    if text and public.pcm_hash(takes["base"].signal) != source:
        raise ValueError("R5.2 waveform mismatch")
    ix, radius, cycles = domain.neighborhood(c, dtag)
    rr, expected = atlas.expect(c, ix)
    np.testing.assert_allclose(rr, radius, atol=1.0e-9, rtol=1.0e-9)
    other_radius, other = atlas.expect(engine.command, ix)
    if not text:
        ref = reference(row)
        human = atlas.describe(c, ref, ix, 0)
        true_cycles = domain.per_frame(ref, c, ix, 0)
    v = engine.q.core.analysis.voiced
    scores = {}
    for arm, take in takes.items():
        y = take.signal
        out, z, _ = domain.observe(c, y, engine.origin, dtag, ix, cycles)
        a = atlas.describe(c, y, ix, engine.origin)
        for j, name in enumerate(atlas.METRICS):
            out[name] = rms(a[:, j] - expected[:, j])
            out[name + "_root"] = rms(a[:, j] - other[:, j])
            out[name + "_level"] = float(a[:, j].mean())
            out[name + "_spread"] = float(a[:, j].std())
            if not text:
                out[name + "_truth"] = rms(a[:, j] - human[:, j])
        if not text:
            out["neighbors_truth"] = rms(z - true_cycles)
        out["gate"] = float(np.mean(take.gain[v]))
        out["predicted"] = float(take.depth[v].mean())
        out["following"] = rms((engine.q.meter.encode(y) - engine.m)[v])
        scores[arm] = out
    clean()
    data = dict(
        version=tag,
        source=source,
        sp=sp,
        uid=uid,
        corpus=group,
        sites=len(ix),
        scores=scores,
        radius=radius.tolist(),
        other_radius=other_radius.tolist(),
    )
    save(dest, data)
    return data


def agreement(items):
    index = paired.matrix(items)

    def check(x, y):
        a = np.sign(x) == np.sign(y)
        by_voice = {s: a[i].astype(float) for s, i in index.items()}
        result = stats.summarize(by_voice)
        result.update(
            hits=int(a.sum()),
            actual=float(y.mean()),
            proxy=float(x.mean()),
            correlation=float(np.corrcoef(x, y)[0, 1]),
        )
        return result

    report = {}
    for left, right in PAIRS:

        def delta(k):
            return np.array([r["scores"][left][k] - r["scores"][right][k] for r in items])

        report[left + "-" + right] = {
            k: check(delta(k), delta(k + "_truth")) for k in (*atlas.METRICS, "neighbors")
        }
    return report


def calibration(records, tag):
    radius = float(np.percentile(np.concatenate([r["radius"] for r in records]), 95))
    data = agreement(records)
    compare("validation", records, tag, (), PAIRS, metadata=dict(agreement=data, radius=radius))
    print("support", radius, flush=True)
    for key in data:
        print(key, [v["hits"] for v in data[key].values()], flush=True)
    return radius


def report(records, tag, radius):
    panels = {}
    for key in ("radius", "other_radius"):
        panels[key] = {}
        for sp in sorted({r["sp"] for r in records} | {"all"}):
            keep = [r for r in records if sp == "all" or r["sp"] == sp]
            panels[key][sp] = float(np.mean([np.mean(np.array(r[key]) <= radius) for r in keep]))
    print(panels)
    compare(
        "transfer",
        records,
        tag,
        MAIN,
        (*PAIRS, ("raw", "base")),
        text=True,
        metadata=dict(support=panels, radius=radius),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "validate", "text", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    tag = verify(args.task == "record")
    print(tag, flush=True)
    if args.task in ("validate", "text", "run", "report"):
        dtag = domain_study.verify()

        def trials(items, required):
            if required and any(not path(r).exists() for r in items):
                raise ValueError("Incomplete prior panel")
            return paired.collect([(r, tag, dtag) for r in items], args.workers, one)

        threshold = calibration(trials(select(["restore"]), args.task in ("text", "report")), tag)
        if args.task != "validate":
            report(trials(public.examples(), args.task == "report"), tag, threshold)
