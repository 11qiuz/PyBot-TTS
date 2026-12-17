"""W30a. Check cycle direction separately from power, skew, peakedness and repetition."""

from __future__ import annotations
import argparse
from dataclasses import replace, asdict
import numpy as np
from ..c0_dynamics.control import analyse, clean, stream
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import save, read
from ..c0_dynamics.render import speech
from ..c0_dynamics.excitation import prepare
from . import arrow, pulse_form as pf, corpus, stats, mod_test, open_controls, rank_test, rank_audio
from .freeze import lock

NAME = "arrow_test"
ROOT = corpus.CACHE / NAME
METRICS = (
    "orientation",
    "bias_orientation",
    "fixed_orientation",
    "bias_fixed_orientation",
    "cubic",
    "energy",
    "sharpness",
    "asymmetry",
    "repeat",
    "power",
    "spectral",
)
PRIMARY = tuple(
    (a, b, k)
    for a, b, keys in [
        ("no_lf", "base", METRICS),
        ("no_lf", "neutral", METRICS[:6]),
        ("no_lf", "no_tract", METRICS[:6]),
        ("no_lf", "no_poles", METRICS[:6]),
        ("minimum", "base", METRICS),
        ("even", "base", METRICS[:9]),
        ("back", "base", ("bias_orientation", "bias_fixed_orientation", "spectral", "repeat")),
    ]
    for k in keys
)
EXTRA = tuple(
    (k, "base", m)
    for k in pf.FORMS
    if k != "base"
    for m in (
        *METRICS,
        "spread_orientation",
        "fixed_energy",
        "fixed_cubic",
        "mean_repeat",
        "mean_asymmetry",
        "mean_sharpness",
    )
    if (k, "base", m) not in PRIMARY
)


def verify(record=False):
    return lock(
        NAME,
        {"a": rank_test.verify()},
        ("arrow", "pulse_form", "arrow_test", "rank_audio"),
        record=record,
        observed=ROOT.exists(),
        extras=(rank_audio.INDEX,),
    )


def meter(y, sites, real):
    return {**arrow.observe(y, sites, real), **arrow.spectrum(y, sites, real)}


def summary(panel):
    return {k: float(np.mean([d[k] for d in panel])) for k in panel[0]}


def curves(panel):
    return {
        k: np.mean([d[k].mean(0) for d in panel], 0).tolist()
        for k in ("orientation", "cubic", "energy", "fixed_orientation")
    }


def measure(r, tag):
    y = corpus.reference(r)
    c = analyse(y) if r["part"] == "eval" else open_controls.load(r)
    spots = arrow.choose(c)
    ref = meter(y, spots, True)
    a = prepare(c, r["seed"])
    hashes = {}
    panel = {k: [] for k in pf.FORMS}
    for seed in mod_test.SEEDS:
        new = replace(a, seed=a.seed + seed)
        eng = pf.build(new)
        h = {}
        for k, style in pf.FORMS.items():
            wave = pf.render(eng, style)
            if k == "base" and not np.array_equal(wave, speech(c, new.seed)):
                raise ValueError("Cycle reconstruction failed")
            panel[k].append(meter(wave, spots, False))
            h[k] = pcm_hash(wave)
        hashes[str(seed)] = h
    scores = {"ref": arrow.compare(ref, ref)}
    scores.update(
        {k: summary([arrow.compare(ref, x) for x in items]) for k, items in panel.items()}
    )
    readings = {"ref": curves([ref]), **{k: curves(v) for k, v in panel.items()}}
    clean()
    return dict(
        uid=r["uid"],
        sp=r["sp"],
        part=r["part"],
        source=r["source"],
        version=tag,
        hashes=hashes,
        scores=scores,
        sites=len(spots.ix),
        means=readings,
    )


def one(job):
    r, tag, report, root, func = job
    p = root / (r["uid"] + ".json")
    if not report and not p.exists():
        save(p, func(r, tag))
    z = read(p)
    if tuple(z[k] for k in ("uid", "sp", "part", "source", "version")) != (
        r["uid"],
        r["sp"],
        r["part"],
        r["source"],
        tag,
    ):
        raise ValueError("Changed observation")
    return z


def report_group(rows, tag, name):
    obj = {}
    for sp in mod_test.VOICES:
        sub = [r for r in rows if r["sp"] == sp]
        group = stats.describe(
            sub, PRIMARY if sp == "welt" else (), EXTRA if sp == "welt" else PRIMARY + EXTRA
        )
        group["curves"] = {
            k: {f: np.mean([r["means"][k][f] for r in sub], 0).tolist() for f in fields}
            for k, fields in sub[0]["means"].items()
        }
        obj[sp] = group
        for k in ("base", "no_lf", "minimum"):
            print(
                name,
                sp,
                k,
                *[
                    round(group["means"][k][m], 4)
                    for m in (
                        "orientation",
                        "bias_orientation",
                        "fixed_orientation",
                        "sharpness",
                        "repeat",
                    )
                ],
            )
    stats.export(
        name,
        rows,
        dict(
            version=tag,
            speakers=obj,
            controls=arrow.example(),
            sites={r["uid"]: r["sites"] for r in rows},
            forms={k: asdict(d) for k, d in pf.FORMS.items()},
            pcm={r["uid"]: r["hashes"] for r in rows},
        ),
    )


def run(tag, workers, report, part="open", name=NAME):
    if (part == "eval") == (name == NAME):
        raise ValueError("Separate registration required")
    pool = mod_test.selection(part)
    rows = []
    for z in stream(one, [(r, tag, report, corpus.CACHE / name, measure) for r in pool], workers):
        rows.append(z)
        print(name, z["uid"], flush=True)
    if part == "open":
        for k in ("enroll", "probe"):
            report_group([r for r in rows if r["part"] == k], tag, name + "_" + k)
    else:
        report_group(rows, tag, name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
