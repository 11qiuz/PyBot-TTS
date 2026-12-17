"""Tone protection and expressive control with three distinct text origins."""

from __future__ import annotations
import numpy as np
from ..c0_dynamics.public import pcm_hash
from ..register_study import stats
from ..harmonic_study import flow, examples as ex, performance as pf
from . import (
    study as st,
    local,
    acting,
    score,
    direction,
    ear,
    repertoire as rep,
    ensemble,
    premiere,
    crossplay,
)

NAME = "delivery"
IDS = local.PROMPTS[1:]
CASES = tuple((s, u) for s in rep.SP for u in IDS)
STYLES = ("auto", "安抚", "惊喜", "低落", "气愤", "认真")
ARMS = (*acting.ARMS, *STYLES)
MAIN = ("risk", "alt_risk", "read_failure", "movement", "spectral", "high_gap")
BASES = ("unbounded", "unbalanced", "speech", "register", "moving")
MODULES = (*rep.MODULES, "premiere", "crossplay", "ensemble", "ear", "delivery")


def tag(record=False):
    crossplay.tag()
    return st.lock(
        NAME,
        MODULES,
        record,
        (*rep.inputs(IDS, rep.SP), ear.LIB, premiere.INDEX, crossplay.INDEX),
        False,
    )


def verify_tone(base, item, w):
    # Compare on the same output clock and in the same interpolation coordinates.
    c = item.src.control
    f = pf.interp(base.control.f0_hz, item.pos)
    if not np.array_equal(c.voiced, base.control.voiced[item.pos.astype(int)]):
        raise ValueError("Changed voicing")
    x, y = ear.st(f), ear.st(c.f0_hz)
    bad = count = 0
    for (_, a, b), word in zip(item.spans, w, strict=True):
        if word["tone"] not in (1, 2, 3, 4):
            continue
        ix = np.flatnonzero(c.voiced[a:b]) + a
        if len(ix) < 2:
            continue
        u = ix[np.argsort(x[ix], kind="stable")]
        violation = np.diff((y - 0.70 * x)[u])
        bad += int(np.sum(violation < -1.0e-6))
        count += len(violation)
    return int(bad), int(count)


def renderings(a, r, uid):
    base = flow.voice(a, "moving")
    plan = score.plan(a, score.parse(rep.script("scene", uid, r["text"])))
    d = direction.notes(a, plan)
    for key in acting.ARMS:
        item = acting.command(a, plan, key, base=base, d=None if key == "unbounded" else d)
        yield key, item
    for key in STYLES:
        q = score.plan(a, score.parse(r["text"], key))
        yield key, acting.command(a, q, base=base)


def feature(x):
    v = x.voice & (x.level > -27)
    z = x.words
    # Relative level, pitch in semitones, spectral colour, voicing and duration.
    return dict(
        words=z.tolist(),
        color=np.mean(x.shape[v], axis=0).tolist(),
        pitch=np.percentile(ear.st(x.pitch[v & (x.pitch > 0)]), [10, 50, 90]).tolist(),
        level=np.percentile(x.level[v], [10, 50, 90]).tolist(),
    )


def compare(sp, uid):
    a, r = rep.material(sp, uid)
    c = a.plan.control
    hz = float(np.median(c.f0_hz[c.voiced]))
    points = ear.anchors(a.stage.t, a.words, c.voiced)
    ref = None
    scores, details, pcm = {}, {}, {}
    for key, item in renderings(a, r, uid):
        y = ex.render(item.src)
        pcm[key] = [pcm_hash(y)]
        bad, n = verify_tone(a.plan, item, a.words)
        if key != "unbounded" and bad:
            raise ValueError("Violated pitch bound")
        x = ear.detect(y, item, a.words, hz)
        if ref is None:
            if key != "moving" or pcm[key] != [r[key]]:
                raise ValueError("History changed")
            ref = x
        scores[key] = dict(**ear.match(x, ref, points), command_bad=bad, command_pairs=n)
        details[key] = feature(x)
    return dict(
        pcm=pcm, scores=scores, features=details, center=hz, words=[q["hanzi"] for q in a.words]
    )


def summary(rows):
    tests = tuple(("full", a, k) for a in BASES for k in MAIN)
    out = stats.describe(rows, tests)
    sums = {}
    for k in ARMS:

        def tally(q):
            return sum(int(r["scores"][k][q]) for r in rows)

        sums[k] = {
            q: tally(q)
            for q in (
                "pairs",
                "missing",
                "flat",
                "reverse",
                "alt_pairs",
                "alt_missing",
                "alt_flat",
                "alt_reverse",
                "command_bad",
                "command_pairs",
            )
        }
    return {**out, "events": sums}


def show(out):
    print(*MAIN)
    for sp, e in out.items():
        for k in ("moving", "full", "unbounded", "speech"):
            print(sp, k, *[round(e["means"][k][v], 4) for v in MAIN])


if __name__ == "__main__":
    ensemble.main(NAME, tag, compare, summary, CASES, show)
