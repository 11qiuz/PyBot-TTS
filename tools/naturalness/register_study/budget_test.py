"""W18c. Restore noise power without using the local observations from a microphone."""

from __future__ import annotations
from dataclasses import replace
import argparse
import numpy as np
from ..c0_dynamics.control import stream, clean, analyse
from ..c0_dynamics.corpus import save, read
from ..c0_dynamics.excitation import prepare
from ..c0_dynamics.public import pcm_hash
from . import (
    air_budget,
    air_meter,
    corpus,
    open_controls,
    coincidence,
    modulation,
    mod_test,
    event_test,
    stats,
)
from .freeze import lock

NAME = "budget_test"
ROOT = corpus.CACHE / NAME
# Keys of event_test as the excitation, followed by the air-only projection.
ARMS = {
    "base": ("base", "none", 26, 1),
    "both": ("both", "none", 26, 1),
    "air": ("air", "none", 26, 1),
    "normal": ("base", "expected", 26, 3),
    "control": ("air", "control", 26, 3),
    "broad": ("air", "expected", 1, 3),
    "once": ("air", "expected", 26, 1),
    "bands": ("air", "expected", 26, 3),
    "fine": ("air", "expected", 58, 3),
    "twin": ("both", "expected", 26, 3),
    "drift": ("gentle", "expected", 26, 3),
}
PRIMARY = tuple(
    (a, b, k)
    for a, b, features in (
        ("bands", "air", ("joint", "level", "other", "other_u", "other_motion")),
        ("bands", "broad", ("joint", "other_u")),
        ("bands", "control", ("joint", "other_u")),
        ("bands", "normal", ("off_curve", "off_spread", "joint", "other_u")),
        ("normal", "base", ("other_u",)),
        (
            "twin",
            "base",
            (
                "joint",
                "curve",
                "err_gap",
                "period_local",
                "other",
                "other_motion",
                "err_tone",
                "err_velocity",
            ),
        ),
    )
    for k in features
)
EXTRA = tuple(
    (a, b, k)
    for a, b in [
        *((a, "base") for a in ARMS if a != "base"),
        ("twin", "both"),
        ("bands", "air"),
        ("fine", "bands"),
        ("bands", "normal"),
    ]
    for k in (
        "level",
        "color",
        "change",
        "joint",
        "v_curve",
        "on_curve",
        "off_curve",
        "uv_curve",
        "curve",
        "err_gap",
        "period_local",
        "other",
        "other_u",
        "other_v",
        "other_motion",
        "err_velocity",
        "err_rapid",
        "err_tone",
        "err_tail",
        "err_flat",
        "crest",
    )
    if (a, b, k) not in PRIMARY
)


def verify(record=False):
    return lock(
        NAME,
        {"a": event_test.verify()},
        ("air_meter", "air_budget", "budget_test"),
        record=record,
        observed=ROOT.exists(),
    )


def render(src, arm):
    key, mode, count, passes = ARMS[arm]
    return air_budget.render(src, event_test.ARMS[key], mode=mode, count=count, passes=passes)


def measure(r, tag):
    x = corpus.reference(r)
    c = open_controls.load(r) if r["part"] != "eval" else analyse(x)
    z = modulation.sites(c)
    ref = coincidence.read(x, c, z, True)
    alt = air_meter.describe(x, c, True)
    src = prepare(c, r["seed"])
    hashes = {}
    panel = {k: [] for k in ARMS}
    for d in mod_test.SEEDS:
        gen = replace(src, seed=r["seed"] + d)
        hs = {}
        for k in ARMS:
            y = render(gen, k)
            hs[k] = pcm_hash(y)
            q = coincidence.score(ref, coincidence.read(y, c, z), c)
            q.update(air_meter.compare(alt, air_meter.describe(y, c)))
            panel[k].append(q)
        hashes[str(d)] = hs
    clean()
    scores = {"ref": {**coincidence.score(ref, ref, c), **air_meter.compare(alt, alt)}}
    for k, v in panel.items():
        scores[k] = {m: float(np.mean([q[m] for q in v])) for m in v[0]}
    return dict(
        uid=r["uid"],
        sp=r["sp"],
        part=r["part"],
        source=r["source"],
        version=tag,
        hashes=hashes,
        scores=scores,
    )


def one(job):
    r, tag, root, report = job
    p = root / (r["uid"] + ".json")
    if not report and not p.exists():
        save(p, measure(r, tag))
    z = read(p)
    if (r["uid"], r["sp"], r["part"], r["source"], tag) != tuple(
        z[k] for k in ("uid", "sp", "part", "source", "version")
    ):
        raise ValueError("Stale result")
    return z


def report_group(rows, tag, name):
    sp = {}
    for s in mod_test.VOICES:
        subset = [r for r in rows if r["sp"] == s]
        p = PRIMARY if s == "welt" else ()
        sp[s] = stats.describe(subset, p, EXTRA if p else PRIMARY + EXTRA)
    obj = dict(version=tag, speakers=sp, pcm={r["uid"]: r["hashes"] for r in rows}, arms=ARMS)
    stats.export(name, rows, obj)
    for a, b, k in PRIMARY:
        d = sp["welt"]["contrasts"][a + "-" + b][k]
        print(name, a, b, k, *[round(d[j], 5) for j in ("mean", "lo", "hi", "negative")])


def run(tag, workers, report, part="open", name=NAME, baseline="event_test"):
    if (part == "eval") == (name == NAME) or (part == "eval") == (baseline == "event_test"):
        raise ValueError("Separate registration required")
    for subset in (("enroll", "probe") if part == "open" else ("eval",)):
        suffix = "_" + subset if part == "open" else ""
        prior = read(corpus.DOCS / (baseline + suffix + ".json"))["pcm"]
        pool = [r for r in mod_test.selection(part) if r["uid"] in prior and r["part"] == subset]
        if set(prior) != {r["uid"] for r in pool}:
            raise ValueError("Unexpected baseline")
        rows = []
        for z in stream(one, [(r, tag, corpus.CACHE / name, report) for r in pool], workers):
            if any(
                prior[z["uid"]][d][k] != v[k]
                for d, v in z["hashes"].items()
                for k in ("base", "air", "both")
            ):
                raise ValueError("Changed matched excitation")
            rows.append(z)
            print(name, z["uid"], flush=True)
        report_group(rows, tag, name + suffix)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
