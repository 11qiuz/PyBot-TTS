"""W61b. Which global dependencies still leak into other words?"""

from __future__ import annotations
import numpy as np
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..register_study import stats, pulse_form as pf
from . import study as st, locality as lc, articulation as ar, ensemble, focus_test as ft, room
from . import ear, timed, event_noise as en, local_engine as le, repertoire as rep

NAME = "room_test"
IDS = ("light", "door", "stay", "promise", "lightning", "miss", "normal", "late")
CASES = tuple((s, u) for s in rep.SP for u in IDS)
METRICS = ("far", "colour", "level", "before", "inside")
PAIRS = (("room", "base"), ("poles", "base"), ("both", "base"), ("both", "room"))
MODULES = (*lc.MODULES, NAME, "room")


def tag(record=False):
    lc.tag()
    return st.lock(
        NAME,
        MODULES,
        record,
        (*rep.inputs(IDS, rep.SP), st.DOCS / "locality.json", ear.LIB),
        False,
    )


def compare(sp, uid):
    a, _ = rep.material(sp, uid)
    plan, _ = timed.parse(ft.script(uid))
    x, _, _ = timed.perform(a, plan, accent="protected")
    prior = read(st.DOCS / "locality.json")
    if list(IDS) != prior["groups"][sp]["eligible"]:
        raise ValueError("Unexpected cases")
    want = prior["pcm"][ensemble.key(sp, uid)]
    start = np.flatnonzero([m.focus for m in plan.marks])
    i, j = int(start[0]), int(start[-1] + 1)
    lo, hi = int(x.spans[i, 0]), int(x.spans[j - 1, 2])
    regions = lc.regions(x.src, lo, hi)
    far = regions["far"][0]
    cut = regions["pre"][1]
    ref = le.build(x, x, "both")
    y0 = pf.render(ref)
    z0 = room.render(x, x, ref, ar.plan(x, ()))
    if pcm_hash(y0) != pcm_hash(z0):
        raise ValueError("Changed unedited speech")
    u0, s0, h0 = ear.spectrum(y0, len(x.pos))
    pre = np.flatnonzero(u0[:cut] > -30.0)
    use = np.flatnonzero(u0[far:] > -30.0) + far
    if len(use) < 10:
        raise ValueError("No speech follows")
    pcm = {}
    scores = {}
    hz = float(np.median(x.src.control.f0_hz[x.src.control.voiced]))
    for tag, n in (("fast", 45), ("slow", 60)):
        g = ar.plan(x, [ar.Length(i, j, (j - i) * n)])
        item = timed.transport(a, x, ar.warp(x, g), g)
        ar.verify(x, item, g)
        c = item.src.control
        offset = len(item.pos) - len(x.pos)
        engine = le.build(x, item, "both")
        cells = en.Cells.make(x, item)
        for k, z in (("", engine), ("p", room.poles(x, engine, g))):
            dry = room.before_room(z)
            for b in (False, True):
                method = ("both" if k else "room") if b else ("poles" if k else "base")
                key = tag + "_" + method
                y = room.finish(item.src, dry, cells=cells if b else None)
                pcm[key] = [pcm_hash(y)]
                if method == "base" and pcm[key] != want[tag + "_both"]:
                    raise ValueError("Changed W61a endpoint")
                u, s, h = ear.spectrum(y, len(item.pos))
                if method == "base":
                    active = (
                        np.flatnonzero((u[lo : hi + offset] > -27.0) & c.voiced[lo : hi + offset])
                        + lo
                    )
                pitch = ear.pitch(y, len(item.pos), hz)[active]
                failure = np.mean(abs(ear.st(pitch) - ear.st(c.f0_hz[active])) > 2.0)
                scores[key] = dict(
                    far=lc.compare_region(y0, y, regions["far"], offset),
                    colour=float(np.sqrt(np.mean((s[use + offset] - s0[use]) ** 2))),
                    level=float(np.std(u[use + offset] - u0[use])),
                    before=float(np.sqrt(np.mean((s[pre] - s0[pre]) ** 2))) if len(pre) else 0.0,
                    inside=float(failure),
                    brightness=float(np.sqrt(np.mean((h[use + offset] - h0[use]) ** 2))),
                )
    return dict(scores=scores, pcm=pcm)


def summary(rows):
    return stats.describe(
        rows,
        tuple(
            (speed + a, speed + b, k)
            for speed in ("fast_", "slow_")
            for a, b in PAIRS
            for k in METRICS
        ),
    )


def show(out):
    print(*METRICS)
    for sp, d in out.items():
        for k, v in d["means"].items():
            print(sp, k, *[round(v[m], 8) for m in METRICS])


if __name__ == "__main__":
    ensemble.main(NAME, tag, compare, summary, CASES, show)
