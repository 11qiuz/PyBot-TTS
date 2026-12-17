"""Two independent moment controls on generated aspiration. Held-out TRAIN responses."""

from __future__ import annotations
import argparse
import numpy as np

from . import additional, paired, source_code
from .aperture import STRIDE
from .coherence import interior
from .control import clean, load
from .corpus import CACHE, DOCS, save, read, reference
from .decoding import make, final, EXTRA
from .encoding import read as previous
from .feasible import diagnostic, reverse
from .feedback import Engine, Rule
from .intervention import pad
from .moment_study import version
from .readout import Examiner, rms
from .render import speech
from .source_code import concentration
from .stats import summarize
from .study_lock import lock

ROOT = CACHE / "source"
RULES = {
    "common": Rule(mode="common"),
    "power": Rule(mode="ratio", first=0.0, second=0.0),
    "first": Rule(mode="ratio", second=0.0),
    "ratio": Rule(mode="ratio"),
    "more": Rule(mode="ratio", steps=66),
    "color1": Rule(second=0.0),
    "sham": Rule(mode="sham"),
    "twice": Rule(mode="twice"),
    "partial": Rule(mode="partial"),
    "color": Rule(),
}
MAIN = (
    ("color", "ratio", "moments"),
    ("color", "more", "moments"),
    ("color", "sham", "moments"),
    ("color", "ratio", "repeat3"),
    ("color", "color1", "repeat3"),
    ("color", "permuted", "repeat3"),
    ("color", "color1", "narrow"),
    ("color", "ratio", "pulse"),
)
PRIMARY = tuple(("train", a, b, m) for a, b, m in MAIN)
PAIRS = tuple(
    dict.fromkeys(
        [(a, b) for a, b, _ in MAIN]
        + [
            ("ratio", "first"),
            ("ratio", "common"),
            ("ratio", "power"),
            ("color", "partial"),
            ("color", "twice"),
            ("color", "base"),
            ("color", "joint"),
            ("color", "invalid"),
            ("color", "power"),
            ("permuted", "invalid"),
            ("color1", "first"),
            ("reseed", "color"),
            ("reroll", "color"),
            ("reseed", "reroll"),
            ("more", "ratio"),
            ("first", "power"),
            ("power", "base"),
            ("common", "base"),
            ("joint", "base"),
        ]
    )
)


def verify(record=False):
    version()
    return lock(
        "source",
        (
            "aperture",
            "feasible",
            "feedback",
            "source_code",
            "source_study",
            "additional",
            "paired",
            "domain_study",
        ),
        extra=(additional.PATH, DOCS / "joint-lock.json"),
        record=record,
        started=ROOT.exists(),
    )


def emissions(c, seed, target, old, engine):
    # Outputs before consulting an external measurement. The controls are the
    # sole inputs to the signal generator; the waveform reference never enters.
    y = engine.output.normalized
    if not np.array_equal(y, speech(pad(c), seed)):
        raise ValueError("Unmodified source mismatch")
    yield "base", y
    yield "joint", final(make(c, seed), old)[0]
    for name, rule in RULES.items():
        fit = engine.solve(target, rule)
        yield name, fit.signal
    if name != "color":
        raise ValueError("Ordering")
    for label, obs in zip(
        ("invalid", "permuted"), reverse(target, engine.analysis.voiced), strict=True
    ):
        yield label, engine.solve(obs).signal
    other = Engine(c, seed + EXTRA)
    yield "reroll", other.apply(fit.field, "color")
    yield "reseed", other.solve(target).signal


def mask_for(c, m):
    db = m.db
    band = np.arange(db.shape[1])
    return (
        interior(c)[::STRIDE, None]
        & (band >= 1)
        & (band <= 7)
        & (db > db.max(axis=1, keepdims=True) - 35.0)
    )


def assess(y, c, exam, engine, m, mask, true_shape):
    if y.shape != (exam.padded.n_samples,) or not np.all(np.isfinite(y)) or np.max(abs(y)) > 1.0:
        raise ValueError("Bad resynthesis")
    d = exam.compare(y)
    actual = engine.analysis.encode(y)
    d1 = (actual.first - m.first)[mask]
    d2 = (actual.second - m.second)[mask]
    d["first"] = rms(d1)
    d["second"] = rms(d2)
    d["moments"] = rms(np.hypot(d1, d2))
    z = concentration(y, c, exam.index, engine.origin)
    d["pulse"] = rms(z[:, 1] - true_shape[:, 1])
    d["pulse_bias"] = float((z[:, 1] - true_shape[:, 1]).mean())
    d["kurtosis"] = rms(z[:, 0] - true_shape[:, 0])
    d["kurtosis_bias"] = float((z[:, 0] - true_shape[:, 0]).mean())
    return d


def path(r):
    return ROOT / (r["uid"] + ".json")


def one(job):
    r, tag = job
    if r["fold"] != "source":
        raise ValueError("Wrong sample")
    dest = path(r)
    if dest.exists():
        rec = read(dest)
        if (rec["version"], rec["source"]) != (tag, r["source"]):
            raise ValueError("Changed source or code")
        return rec
    c = load(r)
    m = source_code.read(r)
    old = previous(r)[1]
    engine = Engine(c, r["seed"])
    waves = dict(emissions(c, r["seed"], m, old, engine))
    if len(waves) != 16:
        raise ValueError("Missing arm")
    mask = mask_for(c, m)
    geo = diagnostic(engine.analysis, engine.output, m, mask)
    ref = reference(r)
    exam = Examiner(c, ref)
    shape = concentration(ref, c, exam.index)
    scores = {k: assess(y, c, exam, engine, m, mask, shape) for k, y in waves.items()}
    clean()
    rec = dict(
        geometry=geo,
        version=tag,
        source=r["source"],
        uid=r["uid"],
        sp=r["sp"],
        corpus=r["fold"],
        sites=len(exam.index),
        scores=scores,
    )
    save(dest, rec)
    return rec


def report(rows, tag):
    if len(rows) != 72:
        raise ValueError("Incomplete")
    metrics = paired.describe(rows, PAIRS, primary=PRIMARY)
    geom = {}
    for field in rows[0]["geometry"]:
        geom[field] = summarize(
            {
                s: [r["geometry"][field] for r in rows if r["sp"] == s]
                for s in sorted({r["sp"] for r in rows})
            }
        )
    metrics.update(
        primary=PRIMARY, version=tag, geometry=geom, detail={r["uid"]: r["geometry"] for r in rows}
    )
    paired.export("source", rows, metrics)
    print({k: round(v["mean"], 5) for k, v in geom.items()})
    for a, b, m in MAIN:
        d = metrics["contrasts"][a + "-" + b][m]
        print(a, b, m, np.round([d[k] for k in ("mean", "lo", "hi")], 5), d["negative"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    tag = verify(args.task == "record")
    print(tag, flush=True)
    if args.task in ("run", "report"):
        items = additional.rows("source")
        if args.task == "report" and any(not path(r).exists() for r in items):
            raise ValueError("Incomplete")
        report(paired.collect([(r, tag) for r in items], args.workers, one), tag)
