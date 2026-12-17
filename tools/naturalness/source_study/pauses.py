"""W57a. Distinguish sample-accurate controls from acoustically measured boundaries."""

from __future__ import annotations
import numpy as np
from ..c0_dynamics.control import SR
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read
from ..register_study import stats
from ..harmonic_study import examples as ex
from . import (
    study as st,
    repertoire as rep,
    ensemble,
    acting,
    parts,
    pause_plan as pp,
    rests,
    delivery,
)

NAME = "pauses"
ARMS = ("native", "shared", "prompt", "single", "short", "linger")
INPUT = st.DOCS / "delivery.json"
MODULES = (*rep.MODULES, "ensemble", "pause_plan", "rests", NAME)


def tag(record=False):
    return st.lock(
        NAME,
        MODULES,
        record,
        (*rep.inputs(delivery.IDS, rep.SP), INPUT, st.HERE / "delivery.py"),
        False,
    )


def edits(req, key):
    if key == "native":
        return ()
    if key == "shared":
        return req
    if key == "single":
        return (pp.Rest.ms(req[0].after, 320), *req[1:])
    if key not in ARMS:
        raise ValueError("Unknown time instruction")
    low, high = {"prompt": (320, 505.5), "short": (95, 170), "linger": (545, 795)}[key]
    return tuple(pp.Rest.ms(r.after, low if r.milliseconds < 300 else high) for r in req)


def measure(y, at, threshold=-42.0, width=10):
    # Independent 10 ms rectangular power with a one-millisecond stride.
    # Only the centre of the expected pause is given to this detector.
    m = SR // 1000
    mid = int(round(at))
    half = width * m // 2
    x = y[max(0, mid - 1500 * m) : min(len(y), mid + 1500 * m)].astype(float)
    anchor = min(mid, 1500 * m)
    first = anchor % m
    p = np.arange(first, len(x), m)
    q = np.pad(np.cumsum(np.pad(x * x, half)), (1, 0))
    silent = (q[p + 2 * half] - q[p]) / (2 * half) < 10.0 ** (threshold / 10.0)
    i = anchor // m
    if not 0 <= i < len(silent) or not silent[i]:
        return 0
    a, b = i, i + 1
    while a > 0 and silent[a - 1]:
        a -= 1
    while b < len(silent) and silent[b]:
        b += 1
    return int(b - a)


def info(y, event):
    s = event
    center = 0.5 * (s.start + s.stop)
    return {
        **s.log(),
        "ms42": measure(y, center),
        "ms36": measure(y, center, -36.0),
        "ms48": measure(y, center, -48.0),
        "window": measure(y, center, -42.0, 20),
    }


def check_edit(a, b):
    x, y = a.y, b.y
    u, v = a.events[0], b.events[0]
    if not (
        np.array_equal(x[: u.edit_start], y[: v.edit_start])
        and np.array_equal(x[u.edit_stop :], y[v.edit_stop :])
    ):
        raise ValueError("Changing one pause altered a second region")


def describe(events):
    ask = np.array([q["requested_ms"] for q in events])
    actual = np.array([q["milliseconds"] for q in events])

    def avg(k):
        return float(np.mean(abs(np.asarray([q[k] for q in events]) - ask)))

    return dict(
        n=len(events),
        requested=float(ask.mean()),
        actual=float(actual.mean()),
        held=int(np.sum(actual > ask)),
        excess=float(np.max(actual - ask)),
        measured=avg("ms42"),
        loose=avg("ms36"),
        strict=avg("ms48"),
        window=avg("window"),
    )


def compare(sp, uid):
    a, r = rep.material(sp, uid)
    plan = pp.compile_script(parts.SCENE[uid])
    item, _ = acting.perform(a, plan.annotated)
    original = ex.render(item.src)
    origin = pcm_hash(original)
    if [origin] != read(INPUT)["pcm"][ensemble.key(sp, uid)]["full"]:
        raise ValueError("Changed performance")
    req = plan.rests
    if not req:
        raise ValueError("No measurable rest")
    slots = rests._locate(item, original, req)
    table, pcm, records = {}, {}, {}
    shared = None
    for k in ARMS:
        events = edits(req, k)
        take = rests.render(item, events, strict=k != "short")
        if k == "native":
            if not np.array_equal(original, take.y):
                raise ValueError("Changed controls")
            gaps = [
                rests.Event(
                    s.after,
                    s.want,
                    s.left,
                    s.right,
                    s.left,
                    s.right,
                    s.enter,
                    s.leave,
                    s.leave - s.enter,
                )
                for s in slots
            ]
        else:
            gaps = take.events
        if k == "shared":
            shared = take
            if not np.array_equal(rests.render(item, events).y, take.y):
                raise ValueError("Non-reproducible speech")
        if k == "single":
            check_edit(shared, take)
        z = [info(take.y, e) for e in gaps]
        records[k] = z
        row = describe(z)
        if k == "native":
            row["held"] = 0
            row["excess"] = float(max(abs(q["milliseconds"] - q["requested_ms"]) for q in z))
        table[k] = dict(**row, seconds=len(take.y) / SR)
        pcm[k] = [pcm_hash(take.y)]
    return dict(pcm=pcm, scores=table, events=records)


def summary(rows):
    tests = tuple(("shared", "native", k) for k in ("measured", "loose", "strict", "window"))
    out = stats.describe(rows, tests)
    groups = {}
    for k in ARMS:
        events = [z for r in rows for z in r["events"][k]]
        errs = np.asarray([z["ms42"] - z["requested_ms"] for z in events])
        groups[k] = dict(
            n=len(events),
            held=sum(int(r["scores"][k]["held"]) for r in rows),
            absolute=float(np.mean(abs(errs))),
            median=float(np.median(abs(errs))),
            p95=float(np.percentile(abs(errs), 95.0)),
            max=float(max(abs(errs))),
        )
    return {**out, "totals": groups}


def show(out):
    for sp, d in out.items():
        for k in ARMS:
            print(sp, k, *[round(v, 3) for v in d["totals"][k].values()])


if __name__ == "__main__":
    ensemble.main(NAME, tag, compare, summary, delivery.CASES, show)
