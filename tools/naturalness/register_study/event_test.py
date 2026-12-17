"""W18b. Analytic group delays and innovations of unequal variance, on the C0 clock."""

from __future__ import annotations
import argparse
from dataclasses import replace, asdict
import numpy as np
from ..c0_dynamics.control import stream, clean, analyse
from ..c0_dynamics.excitation import prepare
from ..c0_dynamics.render import speech
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read, save
from .innovations import render, Settings
from . import corpus, coincidence, modulation as mod, mod_test, open_controls, stats
from .freeze import lock

NAME = "event_test"
ROOT = corpus.CACHE / NAME
LATE = Settings(0.62)
BREATH = Settings(strength=0.78, width=8.0, balance=240, edge=0.52)
FULL = replace(BREATH, delay=LATE.delay)
ARMS = {
    "base": Settings(),
    "plus": Settings(0.4, "plus"),
    "minus": Settings(0.4, "minus"),
    "clock": Settings(0.62, "clock"),
    "slow": LATE,
    "island": Settings(0.62, "island"),
    "drift": Settings(0.62, "drift"),
    "iid": Settings(0.62, "iid"),
    "open": replace(BREATH, balance=0),
    "air": BREATH,
    "same": replace(BREATH, noise="joint"),
    "apart": replace(BREATH, noise="apart"),
    "both": FULL,
    "gentle": replace(FULL, pattern="drift"),
}
PRIMARY = tuple(
    (a, b, k)
    for a, b, features in (
        ("slow", "base", ("v_curve", "on_curve", "period_local")),
        ("slow", "plus", ("v_tips",)),
        ("slow", "minus", ("v_tips",)),
        ("slow", "clock", ("v_curve",)),
        ("slow", "iid", ("period",)),
        ("same", "apart", ("off_curve", "uv_curve")),
        ("air", "base", ("off_curve", "uv_curve")),
        ("air", "open", ("level",)),
        ("both", "base", ("curve", "err_gap", "joint", "period_local")),
        ("gentle", "both", ("period_local",)),
    )
    for k in features
)
OTHER = (
    "curve",
    "v_tips",
    "v_curve",
    "on_curve",
    "off_curve",
    "uv_curve",
    "err_gap",
    "period",
    "period_local",
    "tol_local",
    "joint",
    "level",
    "color",
    "change",
    "crest",
)
EXTRA = tuple(
    (a, "base", k) for a in ARMS if a != "base" for k in OTHER if (a, "base", k) not in PRIMARY
)


def verify(record=False):
    return lock(
        NAME,
        {"a": mod_test.verify()},
        ("coincidence", "innovations", "event_test"),
        record=record,
        observed=ROOT.exists(),
    )


def measure(r, tag):
    real = corpus.reference(r)
    c = open_controls.load(r) if r["part"] != "eval" else analyse(real)
    z = mod.sites(c)
    if min(z.groups[k].sum() for k in coincidence.LABELS) < 4:
        raise ValueError("Check eligibility first")
    ref = coincidence.read(real, c, z, True)
    panel = {k: [] for k in ARMS}
    hashes = {}
    src = prepare(c, r["seed"])
    for d in mod_test.SEEDS:
        gen = replace(src, seed=int(r["seed"] + d))
        hs = {}
        for k, opt in ARMS.items():
            y = render(gen, opt)
            if k == "base" and not np.array_equal(y, speech(c, gen.seed)):
                raise ValueError("Unmatched C0")
            obs = coincidence.read(y, c, z)
            panel[k].append(coincidence.score(ref, obs, c))
            hs[k] = pcm_hash(y)
        hashes[str(d)] = hs
    scores = {"ref": coincidence.score(ref, ref, c)}
    for k, v in panel.items():
        scores[k] = {m: float(np.mean([q[m] for q in v])) for m in v[0]}
    clean()
    return dict(
        uid=r["uid"],
        sp=r["sp"],
        part=r["part"],
        version=tag,
        source=r["source"],
        hashes=hashes,
        scores=scores,
    )


def one(job):
    r, tag, report, root = job
    p = root / (r["uid"] + ".json")
    if not report and not p.exists():
        save(p, measure(r, tag))
    row = read(p)
    if tuple(row[k] for k in ("uid", "sp", "part", "source", "version")) != (
        r["uid"],
        r["sp"],
        r["part"],
        r["source"],
        tag,
    ):
        raise ValueError("Stale event result")
    return row


def report_group(rows, tag, name):
    speakers = {}
    for s in mod_test.VOICES:
        subset = [r for r in rows if r["sp"] == s]
        p = PRIMARY if s == "welt" else ()
        extra = EXTRA if p else PRIMARY + EXTRA
        speakers[s] = stats.describe(subset, p, extra)
    obj = dict(
        version=tag,
        speakers=speakers,
        pcm={r["uid"]: r["hashes"] for r in rows},
        settings={k: asdict(v) for k, v in ARMS.items()},
    )
    stats.export(name, rows, obj)
    for a, b, k in PRIMARY:
        d = speakers["welt"]["contrasts"][a + "-" + b][k]
        print(name, a, b, k, *[round(d[j], 5) for j in ("mean", "lo", "hi", "negative")])


def run(tag, workers, report, part="open", name=NAME, baseline="mod_test"):
    if (part == "eval") == (name == NAME) or (part == "eval") == (baseline == "mod_test"):
        raise ValueError("Separate registration required")
    sites = read(corpus.DOCS / (baseline + "_short_core.json"))
    pool = mod_test.selection(part)
    use = [r for r in pool if r["uid"] in sites["sites"]]
    rows = []
    for z in stream(one, [(r, tag, report, corpus.CACHE / name) for r in use], workers):
        if sites["pcm"][z["uid"]] != {d: v["base"] for d, v in z["hashes"].items()}:
            raise ValueError("Baseline changed")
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
