"""Can a second phase-free number distinguish local diffusion from variability across cycles?"""

from __future__ import annotations
import argparse
from dataclasses import replace

import numpy as np
from ..c0_dynamics.coherence import interior
from ..c0_dynamics.control import clean, load, select
from ..c0_dynamics.corpus import reference, read, save
from ..c0_dynamics.intervention import runs
from ..c0_dynamics.paired import collect
from ..c0_dynamics.readout import Examiner, rms
from ..c0_dynamics.source_code import concentration
from . import cycle_space, cycle_fit, cycle_labels, cycle_probe, extension
from . import depth, moments
from .aperture_fit import Gain, Settings
from .corpus import CACHE, DOCS
from .evaluation import compare
from .registry import lock
from .synth import Renderer

ROOT = CACHE / "spread-study"
CONFIG = Settings()
ZERO = replace(CONFIG, variation=0.0)
MAIN = (
    ("both", "true_m", "variation"),
    ("both", "true_m", "cross"),
    ("both", "true_m", "change"),
    ("both", "true_m", "outside"),
    ("both", "true_m", "transverse"),
    ("both", "true_m", "pulse"),
    ("both", "true_m", "fine"),
    ("both", "mean", "variation"),
    ("both", "reverse", "variation"),
    ("pred", "pred_m", "variation"),
    ("pred", "pred_m", "cross"),
    ("pred", "pred_m", "change"),
    ("pred", "pred_m", "outside"),
    ("pred", "pred_m", "fine"),
    ("pred", "pmean", "variation"),
    ("pred", "preverse", "variation"),
    ("vary", "anchor", "variation"),
    ("vary", "anchor", "cross"),
    ("vary", "anchor", "kurtosis"),
    ("vary", "anchor", "pulse"),
)
EXTRA = (
    ("both", "anchor"),
    ("pred", "anchor"),
    ("pred_m", "anchor"),
    ("true_m", "anchor"),
    ("anchor", "base"),
    ("pred", "both"),
    ("pred", "vary"),
    ("both", "pred_d"),
    ("true_d", "pred"),
    ("both", "true_d"),
    ("pred_d", "true_m"),
    ("vary", "base"),
)


def verify(record=False):
    if record:
        extension.verify()
    return lock(
        "spread",
        (
            "labels",
            "features",
            "depth",
            "moments",
            "evaluation",
            "synth",
            "extension",
            "cycle_space",
            "cycle_labels",
            "cycle_fit",
            "cycle_probe",
            "aperture_fit",
            "spread",
        ),
        record=record,
        observed=ROOT.exists()
        or any(cycle_labels.path(r).exists() for r in extension.rows("spread")),
        models=depth.files() + moments.files() + cycle_fit.files(),
        extra=(extension.PATH, DOCS / "controls-lock.json"),
    )


def placebos(c, d):
    mask = interior(c)[::2]
    x = np.zeros(len(mask))
    x[mask] = d
    z = x.copy()
    u = x.copy()
    for a, b in runs(mask):
        z[a:b] = x[a:b][::-1]
        u[a:b] = x[a:b].mean()
    return u[mask], z[mask]


def bounded(m, d):
    return np.minimum(d, np.sqrt((1.0 - m * m).clip(0.0)))


def free(engine, fit, y):
    m, d = cycle_fit.estimate(engine.command, engine.voice).T
    actual = fit.cells.encode(y)
    mean, flip = placebos(engine.ctrl, d)
    return (
        dict(
            base=engine.render("base").signal,
            anchor=y,
            pred_m=fit.solve(m, d, ZERO),
            pred=fit.solve(m, d),
            pmean=fit.solve(m, bounded(m, mean)),
            preverse=fit.solve(m, bounded(m, flip)),
            vary=fit.solve(actual.concentration, bounded(actual.concentration, d)),
        ),
        m,
        d,
    )


def oracle(c, fit, actual, mp, dp):
    m, d = actual.T
    mean, flip = placebos(c, d)
    return dict(
        true_m=fit.solve(m, d, ZERO),
        both=fit.solve(m, d),
        mean=fit.solve(m, bounded(m, mean)),
        reverse=fit.solve(m, bounded(m, flip)),
        true_d=fit.solve(mp, bounded(mp, d)),
        pred_d=fit.solve(m, bounded(m, dp)),
    )


def assess(r, c, engine, waves, fit, targets):
    ref = reference(r)
    exam = Examiner(c, ref)
    shape = concentration(ref, c, exam.index)
    origin = engine.origin
    human = cycle_probe.Reader(c, 0, c.n_samples).read(ref)
    probe = cycle_probe.Reader(c, origin, len(waves["anchor"]))
    scores = {}
    for name, y in waves.items():
        if y.shape != waves["anchor"].shape or not np.isfinite(y).all() or np.max(abs(y)) > 1.0:
            raise ValueError("Invalid emission")
        z = exam.compare(y, origin)
        u = concentration(y, c, exam.index, origin)
        z["pulse"] = rms(u[:, 1] - shape[:, 1])
        z["kurtosis"] = rms(u[:, 0] - shape[:, 0])
        meter = fit.cells.encode(y)
        z["fit_m"] = rms(meter.concentration - targets[:, 0])
        z["fit_d"] = rms(meter.variation - targets[:, 1])
        for k, v in probe.read(y).items():
            z[k] = rms(v - human[k])
            z[k + "_bias"] = float(np.mean(v - human[k]))
        scores[name] = z
    return scores, {k: float(v.mean()) for k, v in human.items()}


def path(r):
    return ROOT / (r["uid"] + ".json")


def one(job):
    r, tag = job
    pilot = r["fold"] == "pilot"
    if not pilot and r["fold"] != "spread":
        raise ValueError("Unexpected cycle set")
    dest = path(r)
    if dest.exists() and not pilot:
        result = read(dest)
        if (result["version"], result["source"], result["sp"], result["uid"]) != (
            tag,
            r["source"],
            r["sp"],
            r["uid"],
        ):
            raise ValueError("Stale cycle trial")
        return result
    c = load(r)
    engine = Renderer(c, r["seed"], r["sp"])
    y = engine.render("anchor").signal
    fit = Gain(c, engine.origin, y)
    waves, mp, dp = free(engine, fit, y)
    if not pilot:
        cycle_labels.analyze(r)
    truth = cycle_labels.fetch(r, c)
    waves.update(oracle(c, fit, truth, mp, dp))
    if len(waves) != 13:
        raise ValueError("Missing variation conditions")
    scores, measurements = assess(r, c, engine, waves, fit, truth)
    mean, flip = placebos(c, truth[:, 1])
    measured = truth[:, 0]
    result = dict(
        version=tag,
        source=r["source"],
        sp=r["sp"],
        uid=r["uid"],
        corpus=r["fold"],
        sites=len(mp),
        scores=scores,
        observed=measurements,
        direct=dict(
            m_error=rms(mp - measured),
            d_error=rms(dp - truth[:, 1]),
            mean_d=rms(mean - truth[:, 1]),
            reverse_d=rms(flip - truth[:, 1]),
            clamps=int(np.sum(bounded(measured, flip) < flip)),
            sites=len(mp),
        ),
    )
    clean()
    if not pilot:
        save(dest, result)
    return result


def report(records, tag):
    z = {
        name: {k: float(np.mean([r[name][k] for r in records])) for k in records[0][name]}
        for name in ("observed", "direct")
    }
    z["clipped_reverse"] = sum(r["direct"]["clamps"] for r in records)
    z.update(synthetic=cycle_space.example(), cross=cycle_probe.illustration())
    compare("spread", records, tag, MAIN, EXTRA, metadata=z)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("pilot", "record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.task == "pilot":
        rec = one((select(["pilot"])[0], "pilot"))
        for name, x in rec["scores"].items():
            print(
                name,
                np.round([x[k] for k in ("variation", "cross", "outside", "pulse", "fine")], 5),
            )
    else:
        tag = verify(args.task == "record")
        print(tag, flush=True)
        if args.task in ("run", "report"):
            items = extension.rows("spread")
            if args.task == "report" and any(not path(r).exists() for r in items):
                raise ValueError("Missing trials")
            report(collect([(r, tag) for r in items], args.workers, one), tag)
