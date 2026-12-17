"""W62b. Is conversational intent distinguishable from timing alone?"""

from __future__ import annotations
from dataclasses import replace
from hashlib import sha256
import numpy as np
from ..c0_dynamics.public import pcm_hash
from ..harmonic_study import flow, examples as ex
from ..source_study import direction, acting, score, timed, scenes
from . import study as st, panel, lines

NAME = "intent_audit"
CASES = tuple((s, u) for s in st.SP for u in lines.FOCUS)
MODULES = ("panel", "lines", NAME)


def tag(record=False):
    lines.tag()
    return st.lock(NAME, MODULES, record, lines.inputs([*lines.FOCUS, *lines.SCENES]))


def layout(p):
    return [
        (b.action.kind, b.action.source, b.action.distance, b.action.strength, b.action.selected)
        for b in p.beats
    ]


def purpose(a, uid, k):
    parts = score.parse(f"[轻柔，{k}]" + lines.FOCUS[uid])
    return score.plan(a, parts)


def scenes_in(sp):
    trace = {}
    for u, text in scenes.LINES.items():
        a = lines.setup(sp, u)
        script, _ = timed.parse(text)
        p = score.plan(a, script.parts)
        trace[u] = [
            dict(
                char=w["hanzi"],
                tag=m.direction.action,
                styles=m.direction.styles,
                action=b.action.kind,
                offset=b.action.distance,
                strength=b.action.strength,
            )
            for w, m, b in zip(a.words, script.marks, p.beats, strict=True)
        ]
    return trace


def compare(sp, uid):
    a = lines.setup(sp, uid)
    base = flow.voice(a, "moving")
    trace = {}
    pcm = {}
    for k in lines.ACTS:
        p = purpose(a, uid, k)
        d = direction.notes(a, p)
        free = acting.command(a, p, d=d, base=base)
        fixed = acting.command(a, p, d=replace(d, clock=np.ones_like(d.clock)), base=base)
        if not np.array_equal(fixed.spans, a.stage.t):
            raise ValueError("Clock changed")
        pcm[k] = [pcm_hash(ex.render(v.src)) for v in (free, fixed)]
        fields = {
            name: sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
            for name, v in vars(d).items()
        }
        trace[k] = dict(
            fields=fields,
            layout=layout(p),
            duration=5 * len(free.pos),
            center=[i for i, b in enumerate(p.beats) if b.action.kind and b.action.distance == 0],
        )
    distinct = {
        name: len({t["fields"][name] for t in trace.values()})
        for name in next(iter(trace.values()))["fields"]
    }
    return dict(
        pcm=pcm,
        trace=trace,
        fields=distinct,
        free=len({v[0] for v in pcm.values()}),
        fixed=len({v[1] for v in pcm.values()}),
        centers=[v["center"] for v in trace.values()],
        extent=int(np.ptp([v["duration"] for v in trace.values()])),
    )


def summary(rows):
    keys = tuple(rows[0]["fields"])
    for row in rows:
        centers = row["centers"]
        if any(c != centers[0] or len(c) != 1 for c in centers):
            raise ValueError("Unequal focus")
    groups = {}
    for sp in st.SP:
        q = [r for r in rows if r["sp"] == sp]
        groups[sp] = dict(
            scenes=scenes_in(sp),
            fields={k: sorted({r["fields"][k] for r in q}) for k in keys},
            distinct={k: sum(r[k] for r in q) for k in ("free", "fixed")},
            extent_ms=[r["extent"] for r in q],
        )
    return dict(groups=groups)


def show(q):
    for sp, z in q["groups"].items():
        print(sp, z["fields"], z["distinct"], z["extent_ms"])


if __name__ == "__main__":
    panel.main(NAME, tag, CASES, compare, summary, show)
