"""Sentence-level C0 readouts. Raw audio is consulted only after synthesizing all arms."""

from __future__ import annotations
import numpy as np

from ..c0_dynamics import source_study, paired
from ..c0_dynamics.aperture import STRIDE
from ..c0_dynamics.control import clean
from ..c0_dynamics.corpus import reference
from ..c0_dynamics.coherence import interior
from ..c0_dynamics.intervention import runs
from ..c0_dynamics.readout import Examiner, rms
from ..c0_dynamics.source_code import concentration
from ..c0_dynamics.pulsation import pulse_observations
from .corpus import DOCS


def direct(x, y):
    err = x - y
    xc, yc = x - x.mean(), y - y.mean()
    corr = xc @ yc / max(np.linalg.norm(xc) * np.linalg.norm(yc), 1e-12)
    return dict(
        target=rms(err),
        centered=rms(xc - yc),
        bias=float(err.mean()),
        corr=float(corr),
        spread=float(x.std()),
        level=float(x.mean()),
    )


def transform(x, v, mode):
    """Placebo commands preserve silence and either level, run level or the entire histogram."""
    if len(x) != len(v):
        raise ValueError("Misaligned trajectory")
    out = np.zeros_like(x)
    if mode == "mean":
        if v.any():
            out[v] = np.mean(x[v])
    elif mode in ("reverse", "run_mean"):
        for a, b in runs(v):
            out[a:b] = x[a:b][::-1] if mode == "reverse" else np.mean(x[a:b])
    else:
        raise ValueError("Unknown placebo")
    return out


def measure(r, c, engine, waves, t, m):
    core = engine.core
    mask = source_study.mask_for(c, t)
    ix = interior(c)[::STRIDE]
    ref = reference(r)
    exam = Examiner(c, ref)
    shape = concentration(ref, c, exam.index)
    other = pulse_observations(ref, c.f0_hz, exam.index, 0)
    scores = {}
    for name, y in waves.items():
        out = source_study.assess(y, c, exam, core, t, mask, shape)
        measured = pulse_observations(y, c.f0_hz, exam.index, core.origin)
        out["meter"] = rms((engine.meter.encode(y) - m)[ix])
        for k, v in measured.items():
            out[k] = rms(v - other[k])
            out[k + "_bias"] = float(np.mean(v - other[k]))
        scores[name] = out
    clean()
    return dict(
        source=r["source"],
        sp=r["sp"],
        uid=r["uid"],
        corpus=r["fold"],
        sites=len(exam.index),
        scores=scores,
    )


def compare(name, rows, tag, main, extra=(), *, text=False, family=None, metadata=None):
    if len(rows) != (110 if text else 72) or any(r["version"] != tag for r in rows):
        raise ValueError("Incomplete panel")
    pairs = tuple(dict.fromkeys([(a, b) for a, b, _ in main] + list(extra)))
    primary = tuple(
        ("text" if text else "train", a, b, m) for a, b, m in (main if family is None else family)
    )
    if not set(main).issubset({p[1:] for p in primary}):
        raise ValueError("Unregistered primary comparison")
    summary = paired.describe(rows, pairs, text=text, primary=primary)
    summary.update(primary=primary, version=tag)
    if metadata is not None:
        summary["details"] = metadata
    paired.export(name, rows, summary, dest=DOCS)
    for a, b, k in main:
        stat = summary["contrasts"][f"{a}-{b}"][k]
        if text:
            stat = stat["clones"]
        print(a, b, k, np.round([stat[key] for key in ("mean", "lo", "hi")], 6), stat["negative"])
    return summary
