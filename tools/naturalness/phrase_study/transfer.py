"""W63. Separate purpose from duration, phoneme, speaker, register and noise addressing."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read
from ..harmonic_study import flow
from ..source_study import (
    acting,
    direction,
    ear,
    delivery,
    articulation as ar,
    local_engine as le,
    event_noise as en,
    room,
)
from . import study as st, lines, panel, intent_audit as ia, action, landmarks

NAME = "transfer"
MODULES = (*ia.MODULES, "action", "landmarks", NAME)
ARMS = ("off", "raw", "guided", "pitch", "power", "source", "reverse", "late")
CASES = ia.CASES
OLD = st.DOCS / "intent_audit.json"


def tag(record=False):
    ia.tag()
    return st.lock(NAME, MODULES, record, (*lines.inputs(lines.FOCUS), OLD, ear.LIB))


def frozen(a, p):
    d = direction.notes(a, p)
    return replace(d, clock=np.ones_like(d.clock))


def vary(a, p, d, name):
    if name in action.PATHS:
        return action.adapt(a, p, d, name)
    return action.adapt(a, p, d, "guided", channel=name)


def compare(sp, uid):
    old = read(OLD)["pcm"][st.key(sp, uid)]
    a = lines.setup(sp, uid)
    base = flow.voice(a, "moving")
    c = base.control
    hz = np.median(c.f0_hz[c.voiced])
    points = ear.anchors(a.stage.t, a.words, c.voiced)
    center = []
    data, pcm, scores = ({m: {} for m in ARMS} for _ in range(3))
    ref = y0 = None
    for k in lines.ACTS:
        p = ia.purpose(a, uid, k)
        ix = [i for i, b in enumerate(p.beats) if b.action.kind and b.action.distance == 0]
        if len(ix) != 1 or (center and ix != center):
            raise ValueError("Focus position")
        center = ix
        d = frozen(a, p)
        if ref is None:
            orig = acting.command(a, p, d=d, base=base)
            grid = ar.plan(orig, ())
            counts = en.clock(orig.src.control, orig.src.seed)
            g = landmarks.windows(orig.spans, len(orig.pos), ix[0])
        for m in ARMS:
            if m == "off" and ref is not None:
                y, item, x = y0, orig, ref
            else:
                q = vary(a, p, d, m)
                item = acting.command(a, p, base=base, d=q)
                if not np.array_equal(item.spans, a.stage.t) or not np.array_equal(
                    item.pos, orig.pos
                ):
                    raise ValueError("Clock change")
                z = le.build(orig, item, "both", counts=counts)
                y = room.render(orig, item, z, grid)
                x = ear.detect(y, item, a.words, hz)
                if ref is None:
                    y0, ref = y, x
            pcm[m][k] = pcm_hash(y)
            if (m == "off" and pcm[m][k] != old[k][1]) or len(y) != len(y0):
                raise ValueError("Baseline or time drift")
            bad, n = delivery.verify_tone(a.plan, item, a.words)
            if bad:
                raise ValueError("Mandarin constraint")
            data[m][k] = landmarks.readout(x, ref, g).tolist()
            scores[m][k] = dict(**ear.match(x, ref, points), command_pairs=n, command_bad=bad)
    return dict(pcm=pcm, center=center, sound=data, scores=scores)


def summary(rows):
    out = {}
    for m in ARMS:
        pairs = [r["scores"][m][k] for r in rows for k in lines.ACTS]
        total = {
            k: sum(p[k] for p in pairs)
            for k in (
                "command_pairs",
                "command_bad",
                "pairs",
                "missing",
                "reverse",
                "flat",
                "alt_pairs",
                "alt_reverse",
                "alt_missing",
                "alt_flat",
            )
        }
        means = {
            k: float(np.mean([p[k] for p in pairs]))
            for k in (
                "read_failure",
                "gross",
                "spectral",
                "measured",
                "movement",
                "high_gap",
                "power_gap",
                "air_gap",
            )
        }
        q = landmarks.patterns(rows, m, "full")
        out[m] = dict(
            all_unique=sum(len(set(r["pcm"][m].values())) == 8 for r in rows),
            totals=total,
            means=means,
            spread=np.mean(np.std(q, axis=1), axis=(0, 1)).tolist(),
            **{f: landmarks.transfer(rows, m, family=f) for f in ("full", "flat", "shape")},
            old=landmarks.transfer(rows, m, fold="old"),
            from_guided=landmarks.transfer(rows, "guided", m),
            shape_guided=landmarks.transfer(rows, "guided", m, "shape"),
        )
    return dict(arms=out, labels=list(lines.ACTS), held_out=list(lines.NEW))


def show(q):
    for m, u in q["arms"].items():
        print(
            m,
            u["all_unique"],
            *[
                u[k]["correct"]
                for k in ("full", "flat", "shape", "old", "from_guided", "shape_guided")
            ],
            u["totals"]["reverse"],
        )


if __name__ == "__main__":
    panel.main(NAME, tag, CASES, compare, summary, show)
