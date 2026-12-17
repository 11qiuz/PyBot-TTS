"""Counterfactual: interpret aperiodicity in different units, fixing power and actuator."""

from __future__ import annotations

import argparse
import numpy as np

from . import additional, paired
from .ap_features import D_SOURCE, observation, with_rho, parameters
from .control import load, clean, HOP
from .corpus import CACHE, DOCS, save, read, reference
from .decoding import make, final
from .domain import neighborhood, observe, per_frame
from .domain_study import verify as verify_domain
from .expected import calculate
from .features import bands
from .intervention import PAD
from .inverse import Rule
from .moment_fit import predict
from .peak import describe
from .period_check import estimate, distance
from .public import Example, examples, pcm_hash, load_public
from .readout import rms
from .resolution import fine, fine_gap
from .study_lock import lock

ROOT = CACHE / "ap_units"
FITS = DOCS / "units-fits.json"
ALTS = ("raw", "half", "clip", "root", "native_d", "blind", "reverse")
PRIMARY = (
    ("train", "raw", "h", "target_error"),
    ("train", "root", "raw", "target_error"),
    ("train", "root", "raw", "repeat"),
    ("train", "native_d", "raw", "repeat"),
    ("train", "root", "reverse", "repeat"),
    ("text", "root", "raw", "minimum_missing"),
    ("text", "root", "raw", "neighbors"),
    ("text", "root", "raw", "minimum_octave"),
)
PAIRS = (
    ("raw", "power"),
    ("root", "raw"),
    ("native_d", "raw"),
    ("half", "raw"),
    ("clip", "raw"),
    ("blind", "raw"),
    ("root", "reverse"),
    ("root", "power"),
    ("native_d", "root"),
    ("root", "clip"),
    ("root", "half"),
    ("root", "blind"),
)
TRAIN = (
    ("raw", "h"),
    ("root", "h"),
    ("native_d", "h"),
    ("h", "power"),
    ("raw", "wrong"),
    ("root", "wrong"),
)


def verify(record=False):
    d = verify_domain()
    params = parameters()
    if record and not ROOT.exists() and not FITS.exists():
        save(FITS, params)
    if params != read(FITS):
        raise ValueError("Changed AP calibration")
    tag = lock(
        "units",
        ("ap_features", "ap_study", "additional", "paired"),
        extra=(FITS, D_SOURCE, additional.PATH, DOCS / "domain-lock.json"),
        record=record,
        started=ROOT.exists(),
    )
    return tag, d


def identity(r):
    if isinstance(r, Example):
        return r.sp, r.uid, r.corpus, r.digest
    if r["fold"] != "units":
        raise ValueError("Unexpected units split")
    return r["sp"], r["uid"], r["fold"], r["source"]


def location(r):
    s, i, g, _ = identity(r)
    return ROOT / g / (s + "_" + i + ".json")


def variants(c, speaker, d, train):
    primary = predict(calculate(c), speaker)
    yield "power", primary
    if train:
        yield "h", primary
        # A negative control: treat H as the direct loss D and convert twice.
        yield "wrong", with_rho(c, c.bap, speaker, "root", primary)
    for method in ALTS:
        yield method, with_rho(c, d, speaker, method, primary)


def trial(r):
    text = isinstance(r, Example)
    if text:
        c = load_public(r)
        speaker = "BZ" if r.sp == "studio" else "transfer"
        d = c.bap
        q = make(c, r.seed, guard=0)
        if pcm_hash(q.initial.normalized) != r.digest:
            raise ValueError("Changed R5.2 PCM")
    else:
        c = load(r)
        speaker = r["sp"]
        d = observation(r, c)
        q = make(c, r["seed"], guard=PAD)
    source = c.bap.copy()
    outputs = {}
    for k, t in variants(c, speaker, d, not text):
        v = final(q, t, rule=Rule(correlation=k != "power"))[0]
        if not np.isfinite(v).all() or abs(v).max() > 1:
            raise ValueError("Unstable decoder")
        outputs[k] = (v, t)
    if not np.array_equal(c.bap, source) or any(
        not np.array_equal(t.db, outputs["power"][1].db) for _, t in outputs.values()
    ):
        raise ValueError("Changed command or power target")
    return c, d, q.origin, outputs


def read_pitch(y, t):
    return estimate(y, t, first_below=0.0, tolerance=0.005)[0]


def compare(c, ix, origin, truth, truth_pitch, target, bank, active, y, t):
    pitch = read_pitch(y, ix * HOP + origin)
    z = per_frame(y, c, ix, origin)
    valid = truth_pitch > 0
    if not np.any(valid):
        raise ValueError("No reliable pitch")
    score = fine(y, np.arange(len(c.voiced)) * HOP + origin)
    return dict(
        repeat=rms(z - truth),
        repeat1=rms(z[:, :2] - truth[:, :2]),
        repeat3=rms(z[:, 2:] - truth[:, 2:]),
        target_error=rms(t.rho[ix, 2:7] - target.rho[ix, 2:7]),
        pitch_far=float((distance(pitch, truth_pitch)[valid] > 7).mean()),
        loss=float(((pitch == 0) & valid).mean()),
        spurious=float(((pitch > 0) & ~valid).mean()),
        human_missing=float((~valid).mean()),
        fine=fine_gap(bank, score, active),
    )


def one(job):
    r, tag, atlas = job
    sp, uid, group, source = identity(r)
    file = location(r)
    if file.exists():
        rec = read(file)
        if (rec["version"], rec["source"]) != (tag, source):
            raise ValueError("Stale archive")
        return rec
    c, d, origin, outputs = trial(r)
    ix, _, expect = neighborhood(c, atlas)
    train = not isinstance(r, Example)
    if train:
        raw = reference(r)
        db = bands(raw, len(c.voiced), 0)[:, -1]
        true = (
            per_frame(raw, c, ix, 0),
            read_pitch(raw, ix * HOP),
            describe(raw, c.f0_hz),
            fine(raw, np.arange(len(c.voiced)) * HOP),
            db > np.percentile(db, 90) - 26,
        )
    scores = {}
    for name, (y, t) in outputs.items():
        metrics, _, _ = observe(c, y, origin, atlas, ix, expect)
        metrics["target_mid"] = float(t.rho[ix, 2:7].mean())
        metrics["outside"] = float(np.mean(d[ix, 1] > 0.5))
        if train:
            metrics.update(compare(c, ix, origin, *true, y, t))
        scores[name] = metrics
    clean()
    rec = dict(
        version=tag, source=source, sp=sp, uid=uid, corpus=group, sites=len(ix), scores=scores
    )
    save(file, rec)
    return rec


def report(rows, tag):
    train = [r for r in rows if r["corpus"] == "units"]
    text = [r for r in rows if r["corpus"] != "units"]
    if len(train) != 72 or len(text) != 110:
        raise ValueError("Incomplete")
    data = dict(
        version=tag,
        primary=PRIMARY,
        train=paired.describe(train, PAIRS + TRAIN, primary=PRIMARY),
        text=paired.describe(text, PAIRS, text=True, primary=PRIMARY),
    )
    paired.export("units", rows, data)
    for family, a, b, k in PRIMARY:
        m = data[family]["contrasts"][a + "-" + b][k]
        if family == "text":
            m = m["clones"]
        print(family, a, b, k, np.round([m[f] for f in ("mean", "lo", "hi")], 5))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    tag, atlas = verify(args.task == "record")
    print(tag, flush=True)
    if args.task in ("run", "report"):
        items = [*additional.rows("units"), *examples()]
        if args.task == "report" and not all(location(r).exists() for r in items):
            raise ValueError("Incomplete")
        rows = paired.collect([(r, tag, atlas) for r in items], args.workers, one)
        report(rows, tag)
