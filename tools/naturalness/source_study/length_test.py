"""W60a. Can one change a word's time without dragging later controls?"""

from __future__ import annotations
import numpy as np
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.control import HOP
from ..c0_dynamics.corpus import read
from ..register_study import stats
from ..harmonic_study import examples as ex, energy_clock
from . import (
    study as st,
    ensemble,
    repertoire as rep,
    focus,
    focus_test as ft,
    ear,
    pauses,
    rests,
    delivery,
    timed,
    articulation as ar,
)

NAME = "length_test"
ARMS = ("original", "uniform_fast", "uniform_slow", "linear_fast", "linear_slow", "fast", "slow")
MAIN = ("error", "onset", "other_time", "command_rate", "after_colour", "failure")
PAIRS = (
    ("fast", "uniform_fast"),
    ("slow", "uniform_slow"),
    ("fast", "linear_fast"),
    ("slow", "linear_slow"),
)
MODULES = (*ft.MODULES, *pauses.MODULES, "timed", "articulation", "perform", "direct", NAME)


def tag(record=False):
    ft.tag()
    pauses.tag()
    return st.lock(
        NAME,
        MODULES,
        record,
        (
            *rep.inputs(delivery.IDS, rep.SP),
            st.DOCS / "focus_test.json",
            st.DOCS / "pauses.json",
            ear.LIB,
        ),
        False,
    )


def variants(a, orig, i, j):
    yield "original", orig, int(orig.spans[j - 1, 2] - orig.spans[i, 0])
    lo, hi = map(int, (orig.spans[i, 0], orig.spans[j - 1, 2]))
    for tag, count in (("fast", 45), ("slow", 60)):
        n = count * (j - i)
        scale = np.ones(len(orig.pos))
        scale[lo:hi] = n / (hi - lo)
        yield "uniform_" + tag, energy_clock.warp(orig, scale), n
        g = ar.plan(orig, [ar.Length(i, j, n)])
        raw = ar.warp(orig, g)
        ar.verify(orig, raw, g)
        yield "linear_" + tag, raw, n
        z = timed.transport(a, orig, raw, g)
        ar.verify(orig, z, g)
        yield tag, z, n


def measure(y, ref, item, orig, a, i, j, n, obs, old, events):
    count, total = delivery.verify_tone(a.plan, item, a.words)
    w = item.spans
    time = (w[:, 2] - w[:, 0]) * ar.MS
    onset = (w[:, 1] - w[:, 0]) * ar.MS
    base = orig.spans
    outside = np.ones(len(w), bool)
    outside[i:j] = False
    lo, hi = map(int, (w[i, 0], w[j - 1, 2]))
    lev = obs.level[lo:hi]
    fun = obs.voice[lo:hi]
    use = fun & (lev > -27)
    pitch = obs.pitch[lo:hi][use]
    cmd = obs.command[lo:hi][use]
    if not use.any():
        raise ValueError("No active cells")
    err = abs(ear.st(pitch) - ear.st(cmd)) > 2.0
    diff = obs.words[:, 5:] - old.words[:, 5:]

    def rms(x):
        return float(np.sqrt(np.mean(x * x))) if len(x) else 0.0

    # Unedited pre/post material waveform comparison after removing the
    # deterministic time offset and ignoring its amplitude normalization.
    def disagreement(p, q):
        p, q = p.astype(float), q.astype(float)
        if (
            p.shape != q.shape
            or len(p) < 10 * HOP
            or min(np.linalg.norm(p), np.linalg.norm(q)) < 1.0e-4
        ):
            return 0.0
        return float(
            1.0 - np.clip(np.dot(p, q) / (np.linalg.norm(p) * np.linalg.norm(q)), -1.0, 1.0)
        )

    pre = max(0, (min(lo, base[i, 0]) - 15) * HOP)
    post = max(0, min(len(y) - (hi + 15) * HOP, len(ref) - (base[j - 1, 2] + 15) * HOP))
    return dict(
        frames=hi - lo,
        ask=n,
        waveform_pre=disagreement(y[:pre], ref[:pre]),
        waveform_post=disagreement(y[len(y) - post :], ref[len(ref) - post :]),
        error=abs(hi - lo - n) * ar.MS,
        onset=int(np.sum(abs(onset[i:j] - (base[i:j, 1] - base[i:j, 0]) * ar.MS))),
        other_time=int(
            np.sum(abs(time[outside] - (base[outside, 2] - base[outside, 0]) * ar.MS))
        ),
        audible=int((lev > -27).sum() * ar.MS),
        voiced_ms=int(use.sum() * ar.MS),
        loud_ms=int((lev > -14).sum() * ar.MS),
        wanted_ms=n * ar.MS,
        measured_rest=float(np.mean([abs(e["ms42"] - e["requested_ms"]) for e in events])),
        before_colour=rms(diff[:i]),
        after_colour=rms(diff[j:]),
        has_after=int(j < len(w)),
        outer_colour=rms(diff[outside]),
        failure=float(np.mean(err)),
        bad=count,
        pairs=total,
        command_rate=count / max(1, total),
    )


def compare(sp, uid):
    a, row = rep.material(sp, uid)
    plan, _ = timed.parse(ft.script(uid))
    item = focus.render(a, focus.prepare(a, plan.parts), "protected")
    idx = np.flatnonzero([m.focus > 0 for m in plan.marks])
    i, j = int(idx[0]), int(idx[-1] + 1)
    if not np.array_equal(idx, np.arange(i, j)):
        raise ValueError("Non-contiguous duration")
    c = a.plan.control
    ref = float(np.median(c.f0_hz[c.voiced]))
    scores, pcm, endpoints = {}, {}, {}
    default = read(st.DOCS / "focus_test.json")["pcm"][ensemble.key(sp, uid)]["protected"]
    old = reference = None
    for k, q, n in variants(a, item, i, j):
        y = ex.render(q.src)
        origin = pcm_hash(y)
        if k == "original" and [origin] != default:
            raise ValueError("Changed accent")
        out = rests._write(y, rests._locate(q, y, plan.rests), True)
        if any(v.requested != v.stop - v.start for v in out.events):
            raise ValueError("Rest not obeyed")
        obs = ear.detect(y, q, a.words, ref)
        if old is None:
            old, reference = obs, y
        ev = [pauses.info(out.y, e) for e in out.events]
        result = measure(y, reference, q, item, a, i, j, n, obs, old, ev)
        if k in ("fast", "slow") and any(
            result[m] for m in ("error", "onset", "other_time", "bad")
        ):
            raise ValueError("Length, locality or tone failed")
        scores[k] = result
        pcm[k] = [origin, pcm_hash(out.y)]
        endpoints[k] = ev
    return dict(
        pcm=pcm,
        scores=scores,
        events=endpoints,
        index=[i, j],
        chars="".join(m.char for m in plan.marks[i:j]),
    )


def summary(rows):
    out = stats.describe(rows, tuple((a, b, k) for a, b in PAIRS for k in MAIN))
    counts = {}
    for k in ARMS:
        counts[k] = {
            q: sum(int(r["scores"][k][q]) for r in rows)
            for q in ("error", "onset", "other_time", "bad", "pairs", "has_after")
        }
    plus = [r["scores"]["slow"]["audible"] - r["scores"]["fast"]["audible"] for r in rows]
    return dict(
        **out,
        counts=counts,
        active=stats.summarize(plus, (len(rows),)),
        rests=sum(len(r["events"]["original"]) for r in rows),
    )


def show(out):
    print(*MAIN)
    for sp, d in out.items():
        for k in ("uniform_fast", "uniform_slow", "fast", "slow"):
            print(sp, k, *[round(d["means"][k][q], 5) for q in MAIN])


if __name__ == "__main__":
    ensemble.main(NAME, tag, compare, summary, delivery.CASES, show)
