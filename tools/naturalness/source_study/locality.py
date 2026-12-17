"""W61a. Which freshly generated sources make a local duration edit travel?"""

from __future__ import annotations
import numpy as np
from ..c0_dynamics.control import HOP
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read
from ..register_study import stats, pulse_form as pf
from . import (
    study as st,
    ensemble,
    ear,
    focus_test as ft,
    delivery,
    timed,
    repertoire as rep,
    length_test as lt,
    event_noise as en,
    local_engine as le,
)

NAME = "locality"
METRICS = ("post", "far", "air", "colour", "level", "failure")
MODULES = (*lt.MODULES, "event_noise", "local_engine", NAME)


def tag(record=False):
    lt.tag()
    return st.lock(
        NAME,
        MODULES,
        record,
        (*rep.inputs(delivery.IDS, rep.SP), st.DOCS / "length_test.json", ear.LIB),
        False,
    )


def regions(src, lo, hi):
    c = src.control
    n = len(c.voiced)
    stop = hi
    if c.voiced[hi - 1]:
        while stop < n and c.voiced[stop]:
            stop += 1
    return dict(pre=(0, max(lo - 15, 0)), post=(min(hi + 15, n), n), far=(min(stop + 15, n), n))


def compare_region(y, z, region, offset):
    a, b = region
    if b - a < 10:
        return 0.0
    x = y[HOP * a : HOP * b].astype(float)
    t = z[HOP * (a + offset) : HOP * (b + offset)].astype(float)
    if len(t) != len(x):
        raise ValueError("Mismatched segments")
    d = np.linalg.norm(x) * np.linalg.norm(t)
    return float(1.0 - np.clip(np.dot(x, t) / d, -1.0, 1.0)) if d > 1.0e-10 else 0.0


def compare(sp, uid):
    a, row = rep.material(sp, uid)
    plan, _ = timed.parse(ft.script(uid))
    orig, _, _ = timed.perform(a, plan, accent="protected")
    expected = read(st.DOCS / "length_test.json")["pcm"][ensemble.key(sp, uid)]
    ix = np.flatnonzero([m.focus for m in plan.marks])
    i, j = int(ix[0]), int(ix[-1] + 1)
    lo, hi = int(orig.spans[i, 0]), int(orig.spans[j - 1, 2])
    addr = en.clock(orig.src.control, orig.src.seed)
    ref = le.build(orig, orig, "serial")
    aligned = le.build(orig, orig, "both", counts=addr)
    if any(
        not np.array_equal(getattr(ref, k), getattr(aligned, k)) for k in vars(ref) if k != "src"
    ):
        raise ValueError("Unedited engine changed")
    y0 = pf.render(ref)
    if pcm_hash(y0) != expected["original"][0]:
        raise ValueError("Unknown reading")
    regions0 = regions(orig.src, lo, hi)
    post = regions0["post"][0]
    far = regions0["far"][0]
    hz = float(np.median(orig.src.control.f0_hz[orig.src.control.voiced]))
    x0 = ear.detect(y0, orig, a.words, hz)
    v = x0.level > -30.0
    ext = np.flatnonzero(v[post:]) + post
    late = np.flatnonzero(v[far:]) + far
    pre = np.flatnonzero(v[: regions0["pre"][1]])
    profile = {}
    pcm = {}
    for name, q, n in lt.variants(a, orig, i, j):
        if name not in ("fast", "slow"):
            continue
        offset = len(q.pos) - len(orig.pos)
        for opt in le.PATHS:
            key = name + "_" + opt
            z = le.build(orig, q, opt, counts=addr)
            y = pf.render(z)
            pcm[key] = [pcm_hash(y)]
            if opt == "serial" and pcm[key][0] != expected[name][0]:
                raise ValueError("Serial baseline changed")
            x = ear.detect(y, q, a.words, hz)

            def distance(r):
                return compare_region(y0, y, regions0[r], offset if r != "pre" else 0)

            def shape(b, delta):
                if not len(b):
                    return 0.0
                return float(np.sqrt(np.mean((x0.shape[b] - x.shape[b + delta]) ** 2)))

            def level(b, delta):
                if not len(b):
                    return 0.0
                diff = x.level[b + delta] - x0.level[b]
                return float(np.std(diff))

            sel = slice(lo, hi + offset)
            inside = x.voice[sel] & (x.level[sel] > -27.0)
            delta = abs(ear.st(x.pitch[sel][inside]) - ear.st(x.command[sel][inside]))
            profile[key] = dict(
                pre=distance("pre"),
                post=distance("post"),
                far=distance("far"),
                air=compare_region(ref.air, z.air, regions0["post"], offset),
                air_far=compare_region(ref.air, z.air, regions0["far"], offset),
                colour=shape(ext, offset),
                level=level(ext, offset),
                far_colour=shape(late, offset),
                far_level=level(late, offset),
                pre_colour=shape(pre, 0),
                failure=float(np.mean(delta > 2.0)),
                body=float(np.sum(x.level[sel] > -27.0) * 5.0),
                voiced=int(len(delta)),
                offset=offset,
                near=len(ext),
                late=len(late),
                carry=far - post,
            )
    return dict(pcm=pcm, scores=profile, source=pcm_hash(y0), index=[i, j])


def summary(rows):
    use = [r for r in rows if r["scores"]["slow_both"]["late"] >= 10]
    check = tuple(
        (f"{speed}_both", f"{speed}_" + other, q)
        for speed in ("fast", "slow")
        for other in ("serial", "air", "period")
        for q in METRICS
    )
    out = stats.describe(use, check)
    return dict(
        **out,
        eligible=[r["uid"] for r in use],
        overall=stats.describe(rows, ()),
        transitions={r["uid"]: r["scores"]["slow_both"]["carry"] * 5 for r in rows},
    )


def show(out):
    for sp, d in out.items():
        print(sp, d["count"], *METRICS)
        for k, v in d["means"].items():
            print(k, *[round(v[q], 6) for q in METRICS])


if __name__ == "__main__":
    ensemble.main(NAME, tag, compare, summary, delivery.CASES, show)
