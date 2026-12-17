"""A scalar concentration cue: does it help outside the measured frequency/time bins?"""

from __future__ import annotations
import argparse
from dataclasses import replace
import numpy as np

from . import additional, paired, source_code, source_study
from .aperture import Analysis
from .coherence import interior
from .control import clean, load, pack, select, stream
from .corpus import CACHE, DOCS, save, read, reference
from .feedback import Rule
from .gating import Synth, Settings
from .intervention import runs
from .pulsation import Meter, identity, pulse_observations
from .readout import Examiner, rms
from .source_code import concentration
from .study_lock import lock

ROOT = CACHE / "pulse"
CONFIG = Settings(fit=Rule(mode="partial"), noise_only=False)
MAIN = (
    ("gate", "partial", "pulse"),
    ("gate", "partial", "kurtosis"),
    ("gate", "partial", "high_two"),
    ("gate", "reverse", "pulse"),
    ("gate", "mean", "pulse"),
    ("gate", "fixed", "pulse"),
    ("gate", "opposite", "sync"),
    ("gate", "partial", "sync"),
)
PRIMARY = tuple(("train", a, b, m) for a, b, m in MAIN)
PAIRS = tuple(
    dict.fromkeys(
        [(a, b) for a, b, _ in MAIN]
        + [
            ("gate", "base"),
            ("partial", "base"),
            ("air", "color"),
            ("gate", "air"),
            ("gate", "unobserved"),
            ("fixed", "partial"),
            ("color", "base"),
            ("gate", "color"),
        ]
    )
)


def verify(record=False):
    source_study.verify()
    return lock(
        "pulse",
        ("pulsation", "gating", "pulse_study"),
        extra=(DOCS / "source-lock.json",),
        record=record,
        started=(ROOT / "scores").exists() or (ROOT / "input").exists(),
    )


def where(r, tag):
    if r["fold"] == "pilot":
        return ROOT / ("pilot-" + tag[:12]) / (r["uid"] + ".npz")
    if r["fold"] != "replicate":
        raise ValueError("Unexpected concentration study split")
    return ROOT / "input" / (r["uid"] + ".npz")


def load_depth(r, tag):
    with np.load(where(r, tag), allow_pickle=False) as data:
        if set(data.files) != {"version", "source", "depth"} or (
            str(data["version"]),
            str(data["source"]),
        ) != (tag, r["source"]):
            raise ValueError("Invalid scalar observation archive")
        z = data["depth"]
        if z.ndim != 1 or not np.isfinite(z).all() or z.min() < 0 or z.max() > 1.00001:
            raise ValueError("Invalid depth")
    return z


def analyze(job):
    r, tag = job
    path = where(r, tag)
    if not path.exists():
        c = load(r)
        meter = Meter(c.f0_hz, Analysis(c.f0_hz))
        pack(path, version=tag, source=r["source"], depth=meter.encode(reference(r)))
    return len(load_depth(r, tag))


def stimuli(engine, t, m):
    yield "base", engine.core.output.normalized
    yield "color", engine.core.solve(t).signal
    yield "partial", engine.core.solve(t, CONFIG.fit).signal
    yield "air", engine.solve(t, m)[0]
    yield "gate", engine.solve(t, m, CONFIG)[0]
    yield "fixed", engine.solve(t, m, replace(CONFIG, size=0.0))[0]
    yield "unobserved", engine.solve(t, m, replace(CONFIG, level=0.0))[0]
    yield "opposite", engine.solve(t, m, replace(CONFIG, direction=-1.0))[0]
    v = engine.core.analysis.voiced
    mean = np.where(v, np.mean(m[v]), 0.0)
    yield "mean", engine.solve(t, mean, CONFIG)[0]
    rotated = m.copy()
    for a, b in runs(v):
        rotated[a:b] = m[a:b][::-1]
    yield "reverse", engine.solve(t, rotated, CONFIG)[0]


def path(r):
    return ROOT / "scores" / (r["uid"] + ".json")


def one(job):
    r, tag = job
    if r["fold"] != "replicate":
        raise ValueError("Unexpected row")
    dest = path(r)
    if dest.exists():
        rec = read(dest)
        if (rec["version"], rec["source"]) != (tag, r["source"]):
            raise ValueError("Changed source")
        return rec
    c = load(r)
    t = source_code.read(r)
    m = load_depth(r, tag)
    engine = Synth(c, r["seed"])
    waves = dict(stimuli(engine, t, m))
    if len(waves) != 10:
        raise ValueError("Missing arm")
    mask = source_study.mask_for(c, t)
    ix = interior(c)[engine.core.analysis.rows]
    ref = reference(r)
    exam = Examiner(c, ref)
    shape = concentration(ref, c, exam.index)
    other = pulse_observations(ref, c.f0_hz, exam.index, 0)
    scores = {}
    for name, y in waves.items():
        out = source_study.assess(y, c, exam, engine.core, t, mask, shape)
        measured = pulse_observations(y, c.f0_hz, exam.index, engine.core.origin)
        out["meter"] = rms((engine.meter.encode(y) - m)[ix])
        for k, v in measured.items():
            out[k] = rms(v - other[k])
            out[k + "_bias"] = float(np.mean(v - other[k]))
        scores[name] = out
    clean()
    rec = dict(
        version=tag,
        source=r["source"],
        sp=r["sp"],
        uid=r["uid"],
        corpus=r["fold"],
        sites=len(exam.index),
        scores=scores,
    )
    save(dest, rec)
    return rec


def report(rows, tag):
    if len(rows) != 72:
        raise ValueError("Incomplete")
    data = paired.describe(rows, PAIRS, primary=PRIMARY)
    data.update(primary=PRIMARY, version=tag, synthetic=identity())
    paired.export("pulse", rows, data)
    for a, b, m in MAIN:
        v = data["contrasts"][a + "-" + b][m]
        print(a, b, m, np.round([v[k] for k in ("mean", "lo", "hi")], 5), v["negative"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "analyze", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    tag = verify(args.task == "record")
    print(tag, flush=True)
    if args.task in ("analyze", "run", "report"):
        items = additional.rows("replicate")
        if args.task == "report" and any(not path(r).exists() for r in items):
            raise ValueError("Incomplete")
        if args.task == "analyze":
            print(
                sum(stream(analyze, [(r, tag) for r in [*select(["pilot"]), *items]], args.workers))
            )
        else:
            report(paired.collect([(r, tag) for r in items], args.workers, one), tag)
